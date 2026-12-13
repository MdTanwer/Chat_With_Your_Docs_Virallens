# Chat With Your Documents — Production Architecture & Implementation Plan

> **Project**: ViralLens Take-Home — Multi-Tenant, Verifiable RAG Document Assistant  
> **Stack**: **100% TypeScript** application code — Next.js (App Router) + Tailwind CSS frontend, single-process Express.js API + `pg-boss` worker backend, PostgreSQL 16 (`pgvector` ≥ 0.8 + Full-Text Search + Row-Level Security), **self-hosted vLLM (`Qwen/Qwen3-8B`) on Google Cloud Run (L4 GPU)** for synthesis, **in-process ONNX `worker_threads` pool** on VM CPU for embeddings (`Xenova/bge-base-en-v1.5`, 768 dims), cross-encoder reranking (`Xenova/bge-reranker-base`), and citation NLI (`Xenova/nli-deberta-v3-small`), and a **self-hosted `docling-serve`** container for private PDF table extraction & OCR. **Zero external SaaS AI/parsing APIs.**  
> **Goal**: Ship a focused, production-grade V1 in 48 hours that solves real-world document QA failure modes: hallucinations, data leaks, stale document versions, broken PDF tables, untrusted documents, and incomplete deletions.

---

## 1. Translating User Pain Points into Engineering Requirements

Every quote from early users in the product brief maps directly to a concrete engineering invariant:

| User Quote | Root Engineering Problem | Production Solution in This Architecture |
| :--- | :--- | :--- |
| *"I make real decisions based on these answers. A wrong answer is worse than no answer, and I need to see where each answer came from."* | Hallucination, weak retrieval, unverified citations, and ambiguous summary queries. | **Hybrid Search** (`pgvector` 0.8 iterative HNSW + Postgres OR-based English `tsvector` FTS) fused via **RRF** (for ranking only), **in-process ONNX Cross-Encoder Reranking (`Xenova/bge-reranker-base`)** with calibrated **Abstention Thresholds** (reranker score + cosine-similarity fallback), single-document summary routing (labeled *auto-generated summary*), **block-buffered citation verification** with visible `⚠ unverified` / `⚠ contradicts source` markers, a click-to-inspect **Source Panel with a Real PDF Page Viewer** (`pdfjs-dist` canvas rendering at `Page N` with excerpt text highlighting via tenant-scoped `GET /api/documents/:id/file`, keeping strict CSP intact), and a collapsible **Decision & Verification Panel (`decision_trace`)** showing search scope, rewritten follow-up queries, plain-English abstention explanations, and per-claim failure reasons. |
| *"My documents are private. Nobody else should ever see them, or anything taken from them."* | Cross-tenant leakage, third-party SaaS data exposure, missing `WHERE` clauses, cross-tenant FK links, pooled DB connections, unrevoked tokens, CSRF, or logs. | **Zero External SaaS APIs + Defense-in-Depth Multi-Tenancy**: self-hosted `docling-serve`, ONNX models, and private IAM-authenticated Cloud Run `vllm` keep 100% of bytes inside our GCP project; revocable opaque session cookies + `Origin` CSRF check; **PostgreSQL `FORCE ROW LEVEL SECURITY`** (`SET LOCAL app.current_user_id`); **composite FKs `(id, user_id)`**; non-superuser `app_user`; user-prefixed storage; and content-free logs. |
| *"I often upload a newer version of a document. I can't have answers coming from the old one."* | Stale chunks lingering in search; accidental filename overwrites; out-of-order concurrent version finishes. | **Explicit Versioning** (`documents` → `document_versions` → `chunks`). On filename clash, UI asks *"New version or separate document?"* New versions ingest while the old stays live, then swap in a **single ACID transaction** that refuses to activate an older version if a higher `version_number` is already active. |
| *"My files are long PDFs full of tables, not neat text."* | Naive text extractors flatten tables; splitters chop tables mid-row; scanned PDFs fail in text-only extractors. | **Private Self-Hosted PDF Extraction**: TypeScript client calling internal **`docling-serve`** (TableFormer complex tables + built-in OCR for scanned PDFs), rejecting truly blank/corrupt PDFs (`< 50 chars/page` after OCR). **Table-Aware Chunking** keeps tables intact or repeats Markdown headers on every row-group chunk. |
| *"Half my documents were written by other people. I don't always know what's in them."* | **1. Indirect Prompt Injection (OWASP LLM01)** hidden in untrusted files.<br>**2. Cold-start discovery** on unfamiliar docs. | **1. 5-Layer Defense**: Unicode/HTML sanitization + heuristic flagging (surfaced as a warning in the Source Inspector), XML `<untrusted_document_context>` isolation, strict Instruction Hierarchy, zero external tool agency (OWASP LLM03), and `SafeMarkdown` blocking `<img>`/`<iframe>`.<br>**2. Auto-Discovery**: ingestion generates a summary, topics, and 3 starter questions. |
| *"When I delete something, I expect it to be gone."* | Partial delete failures, orphaned files/vectors, or in-flight workers resurrecting deleted docs. | **Immediate Soft-Delete + Idempotent Async Purge + Sweeper**: `DELETE` sets `deleted_at = NOW()` (vanishing immediately), masks/hides chat citations (and excludes them from follow-up rewrite history), and enqueues `purge-document` (with a periodic sweeper for crash safety). Purge runs under `withTenantDb(userId)` to delete files → chunks → rows; ingestion checks `deleted_at` between stages. |

---

## 2. High-Level System Architecture

```text
[User Browser]
       │ HTTPS / SSE (Single Origin)
       ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  Google Cloud Compute Engine VM (e2-standard-4 CPU, Docker Compose)        │
│                                                                            │
│  [Caddy 2 Reverse Proxy]  (Auto-TLS, SSE flush_interval -1, 21MB body cap) │
│     ├── Web routes  ──► [web: Next.js 15 + Tailwind + SafeMarkdown]        │
│     └── API routes  ──► [api: Express 5 + Embedded pg-boss Worker]         │
│                            │                                               │
│                            ├── Auth (Opaque Sessions + Origin CSRF)        │
│                            ├── Rate Limit (trust proxy=1) + DB Quotas      │
│                            ├── withTenantDb(userId) (Short Tx + SET LOCAL) │
│                            │                                               │
│                            ├── [In-Process ONNX Worker Pool — Zero SaaS]   │
│                            │     ├── Embeddings: bge-base-en-v1.5          │
│                            │     ├── Reranker:   bge-reranker-base         │
│                            │     └── NLI:        nli-deberta-v3-small      │
│                            │                                               │
│                            └── [Internal Docker Network Services]          │
│                                  ├── docling: docling-serve (Tables + OCR) │
│                                  ├── postgres: PG 16 + pgvector 0.8 + RLS  │
│                                  └── uploads volume (API + Worker shared)  │
└────────────────────────────────────────────────────────────────────────────┘
       │
       │ IAM OIDC / VPC (Private GCP Project — Zero Third-Party APIs)
       ▼
[Cloud Run GPU: vLLM]
(Qwen/Qwen3-8B, 1x L4, --enforce-eager, scale-to-zero / min=1)
```

---

## 3. Focused V1 Tech Stack & Deployment Architecture

| Layer | Technology | Why This Choice |
| :--- | :--- | :--- |
| **Monorepo** | `pnpm` workspaces (`apps/web`, `apps/api`, `packages/shared`, `eval`) | **100% TypeScript** across the entire repo; shared types and Zod schemas. |
| **Frontend** | **Next.js 15 (App Router)** + **Tailwind CSS** (custom reusable UI components) | Required by brief. Zero external UI component libraries; lightweight custom primitives in `components/ui/`. Runs as the `web` container (`output: 'standalone'`) behind Caddy on the same VM. |
| **Backend + Worker** | **Single-process Express.js 5 (TypeScript)** + embedded **`pg-boss`** worker | Required by brief. Runs as the `api` container. API and worker are one process, so they share the `uploads` Docker volume without S3 or GCS. |
| **Database & Search** | **PostgreSQL 16** + **`pgvector` 0.8** + **Native `tsvector` (GIN)** | Runs as the `postgres` container from a **pinned image** (`pgvector/pgvector:0.8.0-pg16`), so iterative HNSW scan is guaranteed and no host has to be checked. Not exposed outside the Docker network. Single source of truth for metadata, vectors, FTS, RLS and `pg-boss`. |
| **Reverse Proxy & TLS** | **Caddy 2** | Automatic Let's Encrypt HTTPS. Routes `/api/*` to `api` and everything else to `web` on **one origin**, so cookies are first-party with no rewrites or CORS. Disables buffering for SSE and caps request bodies. |
| **Hosting** | **One CPU Compute Engine VM (`e2-standard-4`, Docker Compose) + Google Cloud Run L4 GPU (`vllm`)** | Stateful app, Postgres, `pg-boss`, `uploads`, and CPU ONNX models run on one CPU VM (`docker compose up -d`). Stateless `vllm` runs on Cloud Run (1× L4 GPU) so GPU bills scale to **$0 when idle** and the VM needs no CUDA/NVIDIA drivers. |
| **Supported File Types** | **PDF (`.pdf`) only** | Directly matches the brief's core pain point (*long PDFs full of tables*); keeps validation, parsing, and testing 100% focused. |
| **PDF Extraction** | **Self-hosted `docling-serve`** (`quay.io/docling-project/docling-serve`, internal Docker network) | Called from our TypeScript `parser.ts` over internal HTTP; delivers TableFormer table structure + built-in OCR for scanned PDFs with **zero data leaving our VM**. |
| **AI & ML Stack** | • **Synthesis**: **Self-hosted vLLM (`Qwen/Qwen3-8B`) on Cloud Run L4 GPU** via standard `openai` SDK (`LLM_BASE_URL`, `LLM_AUTH_MODE=gcp-iam` OIDC or `LLM_API_KEY`, `enable_thinking: false`, `--enforce-eager`, `120s` timeout)<br>• **Embeddings (Pinned for V1)**: **ONNX `Xenova/bge-base-en-v1.5`** (`VECTOR(768)`, L2-normalized, BGE query prefix)<br>• **Reranker**: **ONNX `Xenova/bge-reranker-base`** cross-encoder<br>• **Citation NLI**: **ONNX `Xenova/nli-deberta-v3-small`**<br>*(All three ONNX models run inside a dedicated Node.js `worker_threads` pool on VM CPU with `allow_spinning: "0"`)* | **100% self-hosted end-to-end** — zero third-party AI/parsing keys, zero document bytes leave our GCP project, 24 GB of Cloud Run L4 VRAM stays dedicated to `Qwen/Qwen3-8B`, and `worker_threads` isolation keeps Express SSE event-loop lag < 50 ms. |
| **Auth & Security** | Email + Password (`argon2`) + **Revocable Opaque Session Cookie** (`sessions` table) + **`Origin` CSRF check** + **`trust proxy`** + **`express-rate-limit`** | Instant revocation on logout, protected against cross-origin CSRF and proxy IP-spoofing. |

### Why `pg` Instead of an ORM (e.g. Prisma)
- **Explicit Per-Transaction RLS (`withTenantDb`)**: Every tenant-scoped query runs inside `withTenantDb(userId, fn)` (`BEGIN` → `SET LOCAL app.current_user_id` → query → `COMMIT`) to enforce `FORCE ROW LEVEL SECURITY`. Using `pg` directly keeps this transaction boundary explicit and avoids accidentally issuing un-scoped ORM queries outside the RLS context.
- **Native PostgreSQL & `pgvector` Features**: The schema relies on `VECTOR(768)` columns, HNSW indexes (`vector_cosine_ops`), `GENERATED ALWAYS AS ... STORED` `TSVECTOR` columns with GIN indexes, partial unique indexes (`WHERE is_active = TRUE`), and composite foreign keys `(id, user_id)`. ORMs such as Prisma do not natively model or migrate these without falling back to raw SQL.
- **Repository Isolation & Pool Control**: All SQL is already encapsulated in `apps/api/src/repositories/`, giving us direct control over hybrid search queries and connection pool lifetimes (ensuring connections are never held open during LLM SSE streaming).

### Why `vLLM` Instead of Raw Hugging Face `transformers`
- **Continuous Batching & PagedAttention**: `vLLM` batches concurrent streaming requests dynamically and manages KV-cache memory in non-contiguous pages, delivering much higher throughput and lower tail latency on a single 24 GB L4 GPU than raw `transformers` (`model.generate()`), which processes requests sequentially or wastes VRAM on padded batches.
- **Drop-In OpenAI-Compatible SSE API**: `vLLM` exposes a production `/v1/chat/completions` streaming endpoint out of the box, so `apps/api` talks to it via the standard `openai` SDK with zero custom Python FastAPI/streaming wrapper code to maintain.
- **Cloud Run Startup & Memory Efficiency**: Running with `--enforce-eager` skips slow CUDA-graph compilation on cold starts while maximizing available VRAM for context length (`--max-model-len 16384`).
- **Client Budget & Requirements Dependent**: Ultimately, the choice of inference runtime and hosting (self-hosted `vLLM` on Cloud Run L4 vs. lightweight `transformers`/CPU setups vs. managed LLM APIs) depends on the client's budget, expected concurrency, latency targets, and data-privacy requirements—our `LLM_BASE_URL` abstraction lets you swap providers without changing application logic.
- **Local Dev vs. Production Cost Split**: Local development uses the **Hugging Face Inference API** (`https://router.huggingface.co/v1`) to avoid Cloud Run L4 GPU costs during development, while production runs **self-hosted `vLLM` on Google Cloud Run (L4 GPU)**.

### Deployment Checks (First Deploy)
1. **Single-Process API + Worker**: Express starts `pg-boss` workers in the same Node process (graceful shutdown on `SIGTERM`, which `docker compose stop` sends), sharing the `uploads` volume, while CPU ONNX inference runs in a pre-loaded `worker_threads` pool so the HTTP event loop never stalls.
2. **Proxy & Rate Limiting**: Caddy is the **only** proxy in front of Express, so `app.set('trust proxy', 1)` is exact. Express reads the client IP from Caddy's `X-Forwarded-For`, and the `api` and `docling` ports are never published outside the Docker network. Authenticated limits (`/chat`, `/upload`) are keyed by `req.user.id`; IP limits apply only to `/api/auth/*`.
3. **Upload Size**: Caddy `request_body { max_size 21MB }` and the Express upload limit (`20 MB`) are both under our control on the same box. A 20 MB PDF upload is tested on first deploy.
4. **SSE Streaming**: Caddy `reverse_proxy` with `flush_interval -1` for `/api/conversations/*/chat`, plus `X-Accel-Buffering: no`, `Cache-Control: no-cache, no-transform` and `res.flushHeaders()` in Express. End-to-end streaming (`Cloud Run vLLM → Express → Caddy → Browser`) is verified on first deploy.
5. **Cloud Run `vllm` Cold-Start & IAM Auth**: `vllm` is deployed with `--no-allow-unauthenticated` (and `--ingress=internal` with VPC egress or IAM OIDC `IdTokenClient`), `--enforce-eager` (avoids >5 min CUDA-graph compile timeouts), weights baked or mounted via GCS FUSE, a generous startup probe, and a `120s` Express LLM client timeout (`--min-instances=1` enabled during active evaluation windows).
6. **Private & Sandboxed `docling-serve` Readiness**: `docling` runs pinned (`docling >= 2.131.0`, `docling-core >= 2.48.4`) on an isolated `internal: true` Docker network (no internet, no route to Postgres or `169.254.169.254`) with strict resource/sandbox limits (`mem_limit: 4g`, `cpus: '2.0'`, `pids_limit: 128`, `read_only: true` + bounded `tmpfs`, `no-new-privileges:true`, `DOCLING_SERVE_ENG_LOC_NUM_WORKERS=1`) and healthcheck readiness verified before `api` processes ingestion jobs.

---

## 4. Deep-Dive Subsystem Designs

### 4.1 Multi-Tenant Privacy, Composite FKs & PostgreSQL RLS

1. **Revocable Opaque Sessions, Auth DoS Bounds, CSP & CSRF Protection**:
   - Login/signup enforces password length bounds (`8–128` chars before `argon2` to prevent CPU DoS), IP + normalized-email rate limits with generic `"Invalid email or password"` responses, stores a SHA-256 hash of a 32-byte random token in `sessions (id, user_id, expires_at)`, and sets an `HttpOnly`, `Secure` (prod), `SameSite=Lax` cookie. Logout deletes the row immediately.
   - All state-changing routes (`POST`, `PUT`, `PATCH`, `DELETE`) verify `Origin` (or `Referer`) matches `ALLOWED_ORIGIN` and **explicitly reject `Origin: null`** (sandboxed-iframe CSRF) or missing `Origin`/`Referer`.
   - `helmet` + Caddy enforce a strict Content-Security-Policy (`default-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'self'`) as browser-level exfiltration defense-in-depth alongside `SafeMarkdown`.
2. **Database, Filesystem & Embedding Isolation (`FORCE ROW LEVEL SECURITY` + Composite Foreign Keys)**:
   - Three roles: `postgres` (migrations), `app_user` (non-superuser, subject to RLS), `pgboss_user` (owns `pgboss` schema).
   - **Preventing Cross-Tenant FK Linking**: Because PostgreSQL foreign-key checks bypass RLS, every parent table (`documents`, `document_versions`, `conversations`) has `UNIQUE (id, user_id)` and every child table enforces a **composite foreign key** (`FOREIGN KEY (document_id, user_id) REFERENCES documents(id, user_id)`). A user can never link a chunk, version, or message to another tenant's parent record.
   - Every tenant query (API and worker) runs inside `withTenantDb(userId, fn)` (`BEGIN` → `SET LOCAL app.current_user_id` → query → `COMMIT`) AND includes an explicit `WHERE user_id = $1` for optimal query planning.
   - **Traversal-Safe Disk Storage & Content-Free Errors/Logs**: `original_filename` never touches disk paths—files are written solely to UUID paths (`/data/uploads/<userId>/<documentId>/<versionId>.pdf`) verified with `path.resolve` containment checks. Raw embedding vectors (mitigating OWASP LLM08/LLM09 inversion), chunk text, SQL, and stack traces are never returned in HTTP `5xx` bodies or stdout logs.
3. **100% Private Data Residency (Zero External AI or Parsing APIs)**:
   - **Zero third-party SaaS processors**: Every component runs strictly inside our private GCP project — `docling-serve` (PDF table parsing + OCR), ONNX embeddings (`Xenova/bge-base-en-v1.5`), ONNX reranking (`Xenova/bge-reranker-base`), and ONNX citation NLI (`Xenova/nli-deberta-v3-small`) run on our Compute Engine VM; synthesis (`vllm` + `Qwen/Qwen3-8B`) runs in our private, IAM-authenticated Cloud Run GPU service (`--no-allow-unauthenticated`) in the same GCP region.
   - No user PDF, extracted chunk, or chat question is ever transmitted to OpenAI, Anthropic, Cohere, LlamaParse, or any external third-party API.

---

### 4.2 TypeScript Ingestion, Table Preservation & Failure Resilience

```text
Upload (PDF only)
  │
  ▼  1. Validate quotas, %PDF- magic bytes, max 20 MB & 100 pages
Save raw file to uploads volume + create version (status = processing)
  │
  ▼  2. Enqueue pg-boss job after commit (userId, retryLimit = 3)
PDF Parser (`parser.ts`)
  └── Internal `docling-serve` REST API (TableFormer + built-in OCR)
  │
  ▼  3. Avg chars/page >= 50?  ──(No)──► Mark failed (blank or scanned PDF)
  │  (Yes)
  ▼  4. Check deleted_at IS NULL
Sanitize (Unicode strip + prompt injection heuristic flag)
  │
  ▼  5. Table-aware hierarchical chunking (preserve headers & page numbers)
Local ONNX Embeddings (Xenova/bge-base-en-v1.5, validate 768 dims)
  │
  ▼  6. Check deleted_at IS NULL
Auto-Summary, Topics & 3 Starter Questions (self-hosted vLLM Qwen3-8B on Cloud Run)
  │
  ▼  7. ACID Tx (withTenantDb): verify not deleted & version order, upsert chunks, atomic cutover
Ready (is_active = true)
```

Key safeguards:
1. **PDF Extraction & Parser Hardening** (`apps/api/src/services/parser.ts`):
   - **Strict PDF Validation (`application/pdf`, `%PDF-` magic bytes, `pdf-lib` parse)**: Non-PDF uploads, corrupt/polyglot files, and password-encrypted PDFs are rejected immediately with a clear `400` error.
   - **Self-Hosted Sandboxed `docling-serve` (`http://docling:5001/v1/convert`)** receives **binary `multipart/form-data` uploads only** (remote URL fetching disabled to block SSRF), extracts complex/merged-cell tables into Markdown **and** runs built-in OCR on scanned/image-only PDFs inside an isolated `internal: true` Docker network with container memory/CPU/PID caps against decompression bombs.
2. **Per-File Page Limit (`MAX_PAGES_PER_FILE=100`)**: Checked locally via `pdf-lib` metadata (`getPageCount()`) *before* calling `docling-serve` to bound CPU/parse time per upload.
3. **Blank / Unreadable PDF Handling**:
   - Scanned PDFs are OCR'd automatically by `docling-serve`. Only truly blank or corrupt PDFs yielding `< 50 chars/page` after OCR fail cleanly with `"This PDF appears to be blank or unreadable."`
4. **Table-Aware Chunking** (`apps/api/src/services/chunker.ts`):
   - Tracks `page_number` and heading breadcrumb (`H1 > H2 > H3`).
   - Prose: 450–600 tokens, 60-token overlap on paragraph/sentence boundaries.
   - Tables: kept whole if ≤ 900 tokens; larger tables split on row boundaries while **repeating the Markdown header + separator row (`| --- | --- |`)** on every chunk.
   - **Title Exclusion from FTS**: `contextual_content` (used for vector embeddings and LLM context) includes `[Document: X | Section: Y | Page: Z]`, while `search_vector` indexes **only `section_path` + `raw_content`** so a word in the document title does not falsely match every chunk of that document.
5. **Pinned Local ONNX Embeddings & Dimension Guard** (`apps/api/src/services/embeddings.ts`):
   - Pinned for V1 to **`Xenova/bge-base-en-v1.5`** (`VECTOR(768)`, L2-normalized, pre-cached in Docker/`hf_cache`, runs in our Node.js `worker_threads` ONNX pool on CPU with 0 GB GPU VRAM).
   - Prepends BGE's retrieval instruction (`"Represent this sentence for searching relevant passages: "`) to **search queries only** (never to document chunks).
   - **Dimension & Model Consistency**: Every vector is validated (`vec.length === 768`) before DB insert or query; `embedding_model` is stored on `document_versions`; and the API runs a **startup check** that fails fast if any ready version in the DB was indexed with a different `embedding_model`, preventing incompatible embedding spaces from ever being mixed in the same HNSW index.
6. **Internal Service & Worker Resilience**: Explicit timeouts, `maxRetries`, and backoff + jitter on internal HTTP calls (`docling-serve`, Cloud Run `vllm`), idempotent `ON CONFLICT (version_id, chunk_index)` chunk upserts, `pg-boss` (`retryLimit: 3`, `retryBackoff: true`, `expireInSeconds: 1800`), and a **Retry** button on failed documents in the UI.

---

### 4.3 Explicit Atomic Document Versioning (Concurrent-Safe)

- **No Silent Filename Merging**: The `documents` table has **no** unique filename constraint. Two separate `report.pdf` documents can coexist safely.
- **Explicit UX**: Users click **"Upload New Version"** on a document. If they drag-and-drop a file matching an existing document's filename, the UI prompts: *"Upload as a new version of `report.pdf`, or keep as a separate document?"*
- **Out-of-Order Cutover Protection**: If `v2` and `v3` process concurrently and `v2` finishes *after* `v3`, the cutover transaction locks `documents FOR UPDATE` and checks the currently active version's `version_number`. If `active.version_number > current.version_number`, `v2` refuses to activate, marks itself `superseded`, and discards its chunks — guaranteeing a slower older version can **never** overwrite a newer one.

---

### 4.4 Retrieval, Reranking, Abstention & 3-Phase Streaming Chat

#### 3-Phase Streaming Lifecycle (No DB Pool Exhaustion)
```ts
// Phase 1: Short DB transaction (connection released immediately)
const ctx = await withTenantDb(userId, tx => retrieveContext(tx, params));

// Phase 2: Local ONNX rerank + Cloud Run vLLM + ONNX NLI SSE streaming (ZERO DB connections held)
const result = await rerankAndStreamAnswer(ctx, res);

// Phase 3: Short DB transaction (save turn + increment daily_usage counter)
await withTenantDb(userId, tx => saveTurnAndUsage(tx, result));
```

#### Retrieval & Answer Guarantees
1. **Single-Document Summary Routing**: If the intent check detects *"summarize / what is this about?"*:
   - When **exactly 1 document** is selected (or the user only has 1 ready document), answer directly from `document_versions.summary` + `topics`, clearly labeled **"Auto-generated document summary"** (not cited as a verbatim source).
   - When **multiple documents** are in scope, ask the user to select which document they want summarized.
2. **Filtered Hybrid Search (`WHERE user_id = $1` + RLS)**:
   - **Vector CTE**: On `pgvector >= 0.8`, run `SET LOCAL hnsw.iterative_scan = 'strict_order'` (plus `hnsw.max_scan_tuples = 20000`) with explicit `WHERE c.user_id = $1 AND d.deleted_at IS NULL AND dv.is_active = true AND dv.status = 'ready'`. *(If host has pgvector `< 0.8`, drop HNSW and use exact scan with B-tree on `(user_id, document_id, version_id)`.)*
   - **Lexical CTE**: Uses `'english'` stemming (`to_tsvector('english', coalesce(section_path, '') || ' ' || raw_content)`) so `"refunds"` matches `"refund"`. Strip punctuation/stopwords in TypeScript and join tokens with `|` into an OR `to_tsquery('english', $2)`, with the same explicit `WHERE c.user_id = $1 ...` filters. *(Trade-off: optimized for English stemming in V1; multilingual `'simple'` fallback is a V2 enhancement.)*
3. **RRF for Ranking Only — Absolute Signals for Abstention**:
   - RRF (`k = 60`) ranks and picks the **top 30 candidates** — never thresholded directly.
   - **Local ONNX Cross-Encoder Rerank (`Xenova/bge-reranker-base`)**: scores all 30 `(query, chunk)` pairs in the Node.js `worker_threads` pool (zero network calls) and abstains if top sigmoid-normalized rerank score `< RERANK_ABSTENTION_THRESHOLD`.
   - **Cosine similarity fallback (if reranker disabled/bypassed)**: abstain if best raw cosine similarity `< COSINE_ABSTENTION_THRESHOLD`.
   - Context capped at **6–8 chunks** to bound cost and noise.
4. **Block-Buffered Citation Verification (Deterministic Guards + In-Process ONNX NLI)**:
   - The server **never forwards raw model tokens**. Output is buffered by **logical unit** and only flushed after verification: sentences for prose, **per row** for Markdown tables, and **per item** for lists.
   - **Trailing markers**: the splitter attaches markers placed after the full stop (`...within 30 days. [1]`) to the preceding sentence, and holds a unit until the next non-marker token arrives.
   - **Layer 1 — Deterministic Guards (< 2 ms per unit)**:
     1. **Index check**: every `[n]` resolves to a retrieved chunk (`1 <= n <= chunks.length`). Out-of-range markers are stripped.
     2. **Number/date/currency check**: every number, percentage, currency amount and date in the unit must appear in a cited chunk after normalization (`1,200,000` = `1200000`; `$1.2M` matches `1,200,000`). For table rows, the check runs against that row's cells.
     3. **Negation & polarity guard**: compares negation/modality triggers (`not`, `no`, `never`, `none`, `without`, `unless`, `except`, `ineligible`, `non-`, `prohibited`, `cannot`, `must not`) between the unit and its best-matching span in the cited chunk to flag obvious polarity flips immediately.
     4. **Missing citation**: a unit that contains a number or factual claim with no `[n]` fails.
   - **Layer 2 — In-Process ONNX NLI Cross-Encoder (~20–40 ms per unit, 100% TypeScript)**:
     - Runs a quantized DeBERTa-v3 NLI model (e.g., `Xenova/nli-deberta-v3-small`, ~140 MB, pre-baked into the Docker image / `hf_cache` volume) inside our Node.js `worker_threads` pool via `@huggingface/transformers` (`onnxruntime-node`).
     - Independent model from `Qwen/Qwen3-8B` (no self-confirmation bias), zero extra API calls, and zero data leaving the VM.
     - **Premise windowing (512-token limit)**: for long chunks/tables, selects the top 2–3 best-matching sentences (or matching table header + row) as the NLI premise so evidence is never silently truncated at token 512.
     - Classifies `(premise = matched_evidence, hypothesis = unit)` into `{ entailment, neutral, contradiction }`.
   - **What the user sees on failure**:
     - **Contradiction detected** (`contradiction >= NLI_CONTRADICTION_THRESHOLD` or polarity flip confirmed): high-severity red **`⚠ contradicts source`** pill with hover and inline reason.
     - **Not entailed / missing citation / number mismatch** (`entailment < NLI_ENTAILMENT_THRESHOLD`): amber **`⚠ unverified`** pill with hover and inline reason. Units are never silently rewritten.
5. **Real PDF Source Inspection & Decision-Making Transparency**:
   - **Tenant-Isolated Real PDF Viewer (`GET /api/documents/:id/file?versionId=...`)**: Enforces `requireAuth` + `withTenantDb(userId)` + `d.deleted_at IS NULL` + `resolveStorageKey()`, streams `application/pdf` with `Cache-Control: private, no-store`, and renders the exact cited `pageNumber` inside `SourceInspector` via `pdfjs-dist` `<canvas>` using a self-hosted same-origin worker (`/pdf.worker.min.mjs`). Highlights matching excerpt text directly on the original PDF page (crucial for complex tables), provides page navigation/zoom, flags superseded versions when viewing older citations, and preserves strict CSP (`object-src 'none'`, `frame-ancestors 'none'`) with zero external CDN requests.
   - **Decision & Verification Transparency (`decision_trace`)**: Records the decision outcome (`answered`, `abstained`, `auto_summary`, `clarification`, `no_ready_documents`), rewritten follow-up query (when applicable), scope/retrieved/cited chunk counts, top relevance score, plain-English abstention explanation, and per-claim `flaggedClaims` (excerpt, severity, exact numeric/polarity/NLI reason, cited indices). Surfaced via a collapsible `"Why this answer?"` toggle (collapsed by default on clean verified answers; auto-expanded on `abstained`, `⚠ unverified`, or `⚠ contradicts source` responses).

---

### 4.5 Three-Stage Deletion Lifecycle (Immediate Inaccessibility → Active Purge → Backup Expiry)

To be completely transparent about *"When I delete something, I expect it to be gone"*, deletion is separated into three explicit stages:

| Stage | Timeline | What Happens |
| :--- | :--- | :--- |
| **1. Immediately inaccessible in the app** | Synchronous (`< 50 ms`) | `DELETE /api/documents/:id` runs a short `withTenantDb(userId)` transaction setting `documents.deleted_at = NOW()` and `document_versions.is_active = false`. The document vanishes immediately from the UI, vector search, and FTS. |
| **2. Physically removed from active DB & disk** | Async (seconds; 5-min sweeper guarantees delivery) | After commit, enqueues `purge-document` (`{ documentId, userId }`). Running under `withTenantDb(userId)` (asserting `rowCount > 0`), it deletes raw files from the `uploads` volume (ignoring `ENOENT`), then physically `DELETE`s `document_chunks`, `document_versions`, and `documents`. A 5-minute `pg-boss` sweeper re-enqueues any `deleted_at IS NOT NULL` row missed due to a crash. |
| **3. Removed from backups & snapshots** | Up to **7 days** (automated rotation) | Nightly `pg_dump` archives and Compute Engine disk snapshots are immutable disaster-recovery copies rotated on a 7-day retention window and automatically deleted on day 8. Historical backups are never mutated (standard GDPR/SOC2 practice; per-document crypto-shredding is a V2 option if instant backup invalidation is required). |

**Guaranteeing Deleted Documents Cannot Reappear (All 4 Vectors Sealed)**:
1. **Previous chat history & PDF file route**: In Stage 1, assistant messages referencing `document_id` are flagged `source_deleted = true`, their `content` is **overwritten in the DB** with `"[Answer removed because a source document was deleted]"`, any stored `decision_trace` is cleared (`NULL`), and affected conversation titles are reset to `"Chat (source deleted)"`. `GET /api/documents/:id/file` checks `d.deleted_at IS NULL` and returns `404` immediately (`Cache-Control: private, no-store` prevents browser caching).
2. **Citation references**: In Stage 1, `citations` JSONB excerpts referencing the deleted `document_id` are **scrubbed in the DB** (replaced with `{ redacted: true, label: "[Deleted Document]" }`) — not merely hidden in the UI — and `decision_trace` JSONB is cleared to `NULL` so no rewritten query or claim excerpt can leak.
3. **Follow-up conversation context**: Messages with `source_deleted = true` are strictly excluded from follow-up query rewriting and LLM conversation history.
4. **In-flight ingestion workers**: Ingestion checks `deleted_at IS NULL` after parsing, after embedding, and inside the final `FOR UPDATE` cutover transaction, aborting cleanly if deleted mid-flight.

**Delete Confirmation UI Copy**: The delete modal explicitly tells the user: *"This document will be removed immediately from your workspace, search, and chat history, and permanently purged from active storage. Automated disaster-recovery backups expire within 7 days."*

---

### 4.6 Prompt Injection Defense & Cost Protection

1. **Direct & Indirect Prompt Injection Defense (5+ Layers)**:
   - Ingestion strips zero-width/bidi Unicode and hidden HTML/scripts, and sets `injection_flagged = true` on heuristic matches.
   - **UI Visibility**: If a cited chunk has `injection_flagged = true`, the Source Inspector displays an amber warning banner (*"Instruction-like text detected in this document excerpt — treated strictly as untrusted data"*).
   - Retrieved chunks are wrapped in escaped `<untrusted_document_context>` XML tags with strict system-prompt primacy; user chat inputs also have `<untrusted_document_context>` delimiters stripped/escaped to block direct XML-breakout and system-prompt extraction attempts.
   - Synthesis LLM has **zero** external tools (OWASP LLM03).
   - `SafeMarkdown` strips `<img>`, `<iframe>`, `<script>`, and `javascript:` URLs, backed at the browser layer by strict `CSP` (`img-src 'self' data:; object-src 'none'`).
2. **Per-User Cost & DoS Protection**:
   - `express-rate-limit` (IP + email keyed on `/auth/*`, `user_id`-keyed on `/chat` and `/upload`), plus a **per-user concurrent SSE stream cap (`MAX_CONCURRENT_STREAMS_PER_USER = 2` → `429`)**.
   - DB & input quotas: **20 documents**, **20 MB & 100 pages per file**, **100 messages/day** tracked in `daily_usage`, **`MAX_QUESTION_CHARS = 2000`**, and **`LLM_MAX_TOKENS = 1024`** to bound KV-cache and compute consumption.
   - Zero per-document parsing or reranking SaaS fees; Cloud Run GPU spend bounded via DB quotas, `--max-instances`, and GCP billing budget alerts.

---

## 5. Database Schema (PostgreSQL 16 + `pgvector` ≥ 0.8 + RLS + Composite FKs)

```sql
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "vector";

-- 1. Users & Revocable Opaque Sessions
CREATE TABLE users (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE sessions (
    id TEXT PRIMARY KEY, -- SHA-256 hash of opaque cookie token
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX idx_sessions_user_id ON sessions(user_id);
CREATE INDEX idx_sessions_expires_at ON sessions(expires_at);

-- 2. Daily Usage Counter (Unaffected by conversation deletion)
CREATE TABLE daily_usage (
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    usage_date DATE NOT NULL DEFAULT CURRENT_DATE,
    message_count INT NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, usage_date)
);

-- 3. Logical Documents (No unique filename constraint — explicit versioning)
CREATE TABLE documents (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    active_version_id UUID,
    deleted_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (id, user_id) -- Enables cross-tenant-safe composite FKs
);

CREATE INDEX idx_documents_user_active ON documents(user_id) WHERE deleted_at IS NULL;

-- 4. Immutable Document Versions
CREATE TABLE document_versions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    document_id UUID NOT NULL,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    version_number INT NOT NULL,
    original_filename TEXT NOT NULL,
    mime_type TEXT NOT NULL,
    file_size_bytes BIGINT NOT NULL,
    content_hash TEXT NOT NULL,
    storage_key TEXT NOT NULL,
    embedding_model TEXT NOT NULL, -- Pinned model ID (e.g. 'Xenova/bge-base-en-v1.5'); verified at API startup
    page_count INT,
    status TEXT NOT NULL CHECK (status IN ('uploading', 'processing', 'ready', 'superseded', 'failed')),
    processing_progress SMALLINT NOT NULL DEFAULT 0 CHECK (processing_progress >= 0 AND processing_progress <= 100),
    processing_stage TEXT,
    is_active BOOLEAN NOT NULL DEFAULT FALSE,
    error_message TEXT,
    summary TEXT,
    topics TEXT[] DEFAULT '{}',
    suggested_questions TEXT[] DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (document_id, version_number),
    UNIQUE (id, user_id), -- Enables composite FK from chunks
    UNIQUE (id, document_id), -- Enables documents.active_version_id FK to a version of THIS document
    FOREIGN KEY (document_id, user_id) REFERENCES documents(id, user_id) ON DELETE CASCADE
);

CREATE UNIQUE INDEX idx_one_active_version
    ON document_versions (document_id)
    WHERE is_active = TRUE;

CREATE INDEX idx_doc_versions_user_active
    ON document_versions (user_id, is_active, status);

-- 5. Document Chunks (FTS indexes ONLY section_path + raw_content, not document title)
CREATE TABLE document_chunks (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    document_id UUID NOT NULL,
    version_id UUID NOT NULL,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    chunk_index INT NOT NULL,
    content_hash TEXT NOT NULL,
    page_number INT,
    section_path TEXT,
    block_type TEXT NOT NULL DEFAULT 'text' CHECK (block_type IN ('text', 'table', 'list', 'heading')),
    raw_content TEXT NOT NULL,
    contextual_content TEXT NOT NULL,
    token_count INT NOT NULL,
    injection_flagged BOOLEAN NOT NULL DEFAULT FALSE,
    embedding VECTOR(768) NOT NULL, -- Pinned to Xenova/bge-base-en-v1.5 (768 dims; validated in code before insert/query)
    search_vector TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(section_path, '') || ' ' || raw_content)
    ) STORED,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (version_id, chunk_index),
    FOREIGN KEY (document_id, user_id) REFERENCES documents(id, user_id) ON DELETE CASCADE,
    FOREIGN KEY (version_id, user_id) REFERENCES document_versions(id, user_id) ON DELETE CASCADE
);

CREATE INDEX idx_chunks_embedding_hnsw
    ON document_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX idx_chunks_fts_gin
    ON document_chunks USING gin (search_vector);

CREATE INDEX idx_chunks_user_doc_version
    ON document_chunks (user_id, document_id, version_id);

-- 6. Conversations & Messages
CREATE TABLE conversations (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title TEXT NOT NULL DEFAULT 'New Chat',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (id, user_id)
);

CREATE TABLE messages (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    conversation_id UUID NOT NULL,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    abstained BOOLEAN NOT NULL DEFAULT FALSE,
    source_deleted BOOLEAN NOT NULL DEFAULT FALSE,
    unverified BOOLEAN NOT NULL DEFAULT FALSE,
    contradicts_source BOOLEAN NOT NULL DEFAULT FALSE,
    verification_reason TEXT,
    is_auto_summary BOOLEAN NOT NULL DEFAULT FALSE,
    cited_document_ids UUID[] NOT NULL DEFAULT '{}',
    citations JSONB NOT NULL DEFAULT '[]'::jsonb,
    decision_trace JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    FOREIGN KEY (conversation_id, user_id) REFERENCES conversations(id, user_id) ON DELETE CASCADE
);

CREATE INDEX idx_messages_conversation ON messages(conversation_id, created_at);

-- 7. Tie documents.active_version_id to a real version of the SAME document.
--    Composite FK (active_version_id, id) -> (id, document_id) means the pointer can never
--    reference another document's version. DEFERRABLE so the cutover transaction and the
--    purge job can update/delete rows in any order and are checked once at COMMIT.
ALTER TABLE documents
    ADD CONSTRAINT fk_documents_active_version
    FOREIGN KEY (active_version_id, id)
    REFERENCES document_versions (id, document_id)
    DEFERRABLE INITIALLY DEFERRED;
--    The cutover transaction sets is_active and active_version_id together, and an
--    integration test asserts they always agree.

-- 8. Row-Level Security (Enforced Even for Table Owner)
DO $$
DECLARE
    tbl TEXT;
BEGIN
    FOREACH tbl IN ARRAY ARRAY['daily_usage', 'documents', 'document_versions', 'document_chunks', 'conversations', 'messages']
    LOOP
        EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY;', tbl);
        EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY;', tbl);
        EXECUTE format(
            'CREATE POLICY tenant_isolation ON %I USING (user_id = NULLIF(current_setting(''app.current_user_id'', true), '''')::uuid) WITH CHECK (user_id = NULLIF(current_setting(''app.current_user_id'', true), '''')::uuid);',
            tbl
        );
    END LOOP;
END $$;

-- 9. Roles & Grants
--    users and sessions are NOT under RLS: login must look a user up by email before any
--    tenant context exists. They are protected by narrow grants instead, and are only
--    touched by the auth module (never joined into tenant queries).
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM PUBLIC;

GRANT SELECT (id, email, password_hash, created_at), INSERT ON users TO app_user;  -- no UPDATE/DELETE
GRANT SELECT, INSERT, DELETE ON sessions TO app_user;                               -- logout = DELETE
GRANT SELECT, INSERT, UPDATE ON daily_usage TO app_user;
GRANT SELECT, INSERT, UPDATE, DELETE
    ON documents, document_versions, document_chunks, conversations, messages TO app_user;

--    pg-boss lives in its own schema, owned by pgboss_user. app_user has no access to it,
--    and pgboss_user has no access to tenant tables, so RLS never interferes with the queue.
CREATE SCHEMA pgboss AUTHORIZATION pgboss_user;
REVOKE ALL ON SCHEMA public FROM pgboss_user;
```

> [!NOTE]
> API responses never include `password_hash`; the `users` row is only read by `auth.service.ts`. Session lookup is `SELECT user_id FROM sessions WHERE id = sha256($cookie) AND expires_at > NOW()`, one indexed primary-key read per request.

---

## 6. REST API Contract (Express.js)

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Health check (DB + `pgvector` version + readiness) |
| `POST` | `/api/auth/signup` | Create account (Argon2id), create `sessions` row, set `HttpOnly` cookie |
| `POST` | `/api/auth/login` | Authenticate & create `sessions` row |
| `POST` | `/api/auth/logout` | Delete `sessions` row & clear cookie |
| `GET` | `/api/auth/me` | Return current user + quota usage (`docsUsed/20`, `messagesToday/100`) |
| `GET` | `/api/documents` | List active (`deleted_at IS NULL`) documents with version status, summary, topics |
| `POST` | `/api/documents/upload` | Upload a new PDF document → enforces `%PDF-`, quotas & page limit → enqueues job after commit |
| `POST` | `/api/documents/:id/versions` | Explicitly upload a new version of an existing document |
| `POST` | `/api/documents/:id/retry` | Retry ingestion for a `failed` document version |
| `GET` | `/api/documents/:id` | Document details, version history, summary, starter questions |
| `GET` | `/api/documents/:id/file` | Stream original PDF (`?versionId=...`) for inline citation viewer — RLS + `deleted_at IS NULL` + `private, no-store` |
| `DELETE` | `/api/documents/:id` | Soft-delete + mask citations/titles + enqueue `purge-document` after commit |
| `GET` | `/api/conversations` | List user's chat conversations |
| `POST` | `/api/conversations` | Create a new conversation |
| `GET` | `/api/conversations/:id/messages` | Fetch messages + citations (masked when `source_deleted = true`) |
| `DELETE` | `/api/conversations/:id` | Delete a conversation (does not reset `daily_usage`) |
| `POST` | `/api/conversations/:id/chat` | **3-Phase SSE Streaming RAG** (`X-Accel-Buffering: no`, `Cache-Control: no-cache, no-transform`, `res.flushHeaders()`) |

---

## 7. Repository Structure

```text
Chat_With_Your_Docs_Virallens/
├── docker-compose.yml              # caddy, web, api, docling (docling-serve), postgres (pgvector/pgvector:0.8.0-pg16); optional local vllm profile
├── Caddyfile                       # HTTPS, /api/* -> api:4000, /* -> web:3000, SSE flush, body cap
├── deploy/
│   ├── vm-setup.sh                 # One-time CPU VM bootstrap: Docker Engine + Compose plugin, firewall, swap
│   ├── backup.sh                   # Nightly pg_dump (7-day rotation) via cron
│   └── cloudrun-vllm/              # Dockerfile + deploy script for vLLM (Qwen/Qwen3-8B) on Cloud Run L4 GPU
├── .env.example                    # Template for required secrets (never commit .env)
├── package.json                    # pnpm workspace root scripts
├── CLAUDE.md                       # AI setup, rules, and one concrete AI mistake + how it was caught
├── README.md                       # Architecture, eval results, trade-offs, risks, run instructions
├── eval/
│   ├── corpora/                    # 4 unseen PDF archetypes (tables, legal-policy, scanned, multi-doc-overlap + poisoned)
│   ├── golden.jsonl                # Single-turn RGB + custom-data suite (noise, false friends, integration, conflicts, counterfactuals)
│   ├── promptfoo.yaml              # Prompt regression (citations, JSON summary, conflict surfacing) & OWASP LLM01 red-team
│   ├── run-eval.ts                 # TypeScript runner: Recall@10, MRR@10, Context Precision@6, abstention PR sweep
│   ├── verify-nli-eval.ts          # Isolated NLI + deterministic guard precision/recall/ECE calibration
│   └── results.json                # Committed threshold & eval snapshots (V2 load/cost benchmarks added post-V1)
├── packages/
│   └── shared/                     # Shared TypeScript interfaces & Zod schemas
├── apps/
│   ├── api/                        # Single-process Express.js Backend + pg-boss Worker
│   │   └── src/
│   │       ├── config/             # Zod env validation (LLM_MODEL, LLM_AUTH_MODE, quotas, thresholds, trustProxy)
│   │       ├── db/                 # pg Pool, withTenantDb RLS helper, SQL migrations
│   │       ├── errors/             # Global AppError operational error class
│   │       ├── middleware/         # sessionAuth, originCheck, rateLimit, quotas, helmet, errorHandler
│   │       ├── routes/             # Thin Express routers (auth, health, documents, conversations, chat)
│   │       ├── controllers/        # HTTP request/response handlers (validation, cookies, status codes)
│   │       ├── repositories/       # PostgreSQL data-access layer (users, sessions, health, docs, chunks)
│   │       ├── utils/              # Shared backend helpers (Argon2id password hashing, session/auth utils)
│   │       ├── services/           # Business logic, auth, RAG pipeline, and ML orchestration
│   │       │   ├── parser.ts       # PDF parser (TypeScript client -> private docling-serve + pdf-lib page-count check)
│   │       │   ├── chunker.ts      # Table-aware hierarchical Markdown chunker
│   │       │   ├── sanitizer.ts    # Unicode strip + injection heuristic scanner
│   │       │   ├── onnx-pool.ts    # worker_threads pool for ONNX models (bounded intra-op threads, allow_spinning=0)
│   │       │   ├── embeddings.ts   # ONNX Xenova/bge-base-en-v1.5 (768-d check, BGE query prefix, startup model guard)
│   │       │   ├── retrieval.ts    # pgvector 0.8 iterative HNSW + OR English FTS + RRF + summary intent
│   │       │   ├── reranker.ts     # ONNX Xenova/bge-reranker-base + cosine fallback abstention gate
│   │       │   ├── rag.ts          # Grounded prompt, block-buffered citation verifier, SSE streamer
│   │       │   └── deletion.ts     # Soft-delete + citation/title masking + post-commit purge enqueue
│   │       ├── workers/
│   │       │   ├── ingestion.ts    # pg-boss ingestion worker (withTenantDb + deleted_at + version guard)
│   │       │   ├── purge.ts        # Tenant-scoped idempotent purge worker + 5-min sweeper
│   │       └── tests/
│   │           ├── __cassettes__/  # Recorded vllm SSE streams & docling-serve JSON fixtures
│   │           ├── unit/           # chunker, sanitizer, retrieval RRF, Layer 1 citation guards, SSE splitter
│   │           └── integration/    # Vitest + real PG & ONNX (rls, versioning, deletion, tables, security, abstention, pool)
│   └── web/                        # Next.js (App Router) + Tailwind CSS Frontend
│       ├── next.config.ts          # output: 'standalone' (no rewrites, Caddy provides the single origin)
│       ├── public/
│       │   └── pdf.worker.min.mjs  # Self-hosted PDF.js worker for same-origin canvas rendering
│       └── src/
│           ├── app/                # /login, /signup, / (workspace)
│           ├── components/
│           │   ├── ui/             # Custom reusable Tailwind primitives (Button, Modal, Drawer, Badge, Input)
│           │   ├── __tests__/      # SafeMarkdown XSS/exfil & component unit tests
│           │   └── ...             # DocumentList, UploadModal, ChatPane, SourceInspector, PdfPageViewer, DecisionTracePanel, SafeMarkdown
│           └── lib/                # Typed API client + SSE stream hook
```

---

## 8. Key Decisions, Trade-Offs & "The One Decision I'd Defend Hardest"

### The One Decision I'd Defend Hardest: **PostgreSQL as the Single Store (Relational + `pgvector` 0.8 + `tsvector` + RLS + `pg-boss`)**
Putting relational metadata, vectors, full-text search, tenant isolation, and job queues in PostgreSQL eliminates cross-store consistency bugs between a SQL database, an external vector DB, and Redis:
- **Isolation**: `FORCE ROW LEVEL SECURITY` + composite `(id, user_id)` foreign keys enforce multi-tenancy at the storage engine layer across relational, vector, and lexical queries.
- **Versioning**: Atomic cutover with a DB-enforced single-active-version unique index and monotonic `version_number` guard.
- **Deletion**: Soft-delete hides all vectors immediately; an idempotent tenant-scoped purge job + sweeper removes files and rows reliably.

### Other Key Trade-Offs
- **Single-Process API + Worker vs. Separate Worker Service**: Running Express and `pg-boss` in one process on one VM lets them share the `uploads` volume with no object storage, and keeps the Compose file to four services. Moving to GCS plus separate workers is the V2 step when scaling past one machine.
- **CPU VM (Docker Compose) + Cloud Run L4 (`vllm`) vs. Always-On GPU VM / Full Managed Stack**: Keeping `caddy`, `web`, `api`, `postgres`, and CPU ONNX models on one `e2-standard-4` VM preserves full control over `pgvector`, proxy buffering, and the local `uploads` disk without Cloud SQL or GCS. Offloading stateless `vllm` (`Qwen/Qwen3-8B`) to Cloud Run (1× L4 GPU) eliminates ~$516/month of always-on GPU idle cost and removes NVIDIA/CUDA maintenance from the VM. The trade-offs are a 30–90s cold start when scaling up from zero (mitigated with baked/GCS-FUSE weights, a `120s` client timeout, and `--min-instances=1` during active evaluation) and the CPU VM remaining a single point of failure (see Risks).
- **Self-Hosted `docling-serve` Container (TypeScript Client) vs. External `LlamaParse` SaaS**: All application code remains 100% TypeScript while `parser.ts` calls IBM's pre-built `docling-serve` Docker container (TableFormer + built-in OCR) over the internal Docker network. This eliminates the #1 privacy leak (sending raw PDFs to a third-party SaaS) and requires zero external parser keys. Trade-off: adds ~1.5–2 GB container footprint and CPU parsing latency on the VM (bounded by `MAX_PAGES_PER_FILE=100` and `DOCLING_TIMEOUT_MS=180000` in V1; full load profiling deferred to V2).
- **Local ONNX Reranker (`bge-reranker-base`) vs. `Cohere Rerank`**: Keeps candidate chunks and user questions 100% inside our VM with zero per-query API cost; trades a modest ranking quality gap vs. Cohere v3.5 (measured and tuned directly on `eval/golden.jsonl`).
- **English Stemming (`'english'`) vs. `'simple'` FTS**: `'english'` handles plurals and verb forms (`refunds` ↔ `refund`), trading off non-English stemming in V1.
- **Visible `⚠ unverified` Marker vs. Hard-Dropping Sentences**: Keeps responses readable while explicitly alerting users when a citation index or numeric claim could not be verified against the retrieved chunk.
- **`pdfjs-dist` Canvas Viewer (Self-Hosted Worker) vs. Browser `<iframe>` PDF Embed**: Rendering the cited page onto `<canvas>` with a self-hosted same-origin worker (`/pdf.worker.min.mjs`) preserves our strictest CSP (`object-src 'none'`, `frame-ancestors 'none'`), avoids external CDNs, works consistently across desktop and mobile browsers, and allows highlighting exact cited text over complex PDF tables — trading a modest client-side PDF.js bundle.
- **TypeScript Testing Stack (`Vitest` + Cassettes + `Promptfoo`) vs. Python `Ragas`/`DeepEval` or `Evalite`**: Keeping unit, integration, and prompt regression tests in `Vitest` + `Promptfoo` + our TypeScript `eval/run-eval.ts` preserves a single *"TypeScript throughout"* `pnpm` toolchain and avoids **Evalite** (officially deprecated in favor of Langfuse). **Trade-offs**: (1) Replaying recorded `vllm`/`docling-serve` cassettes in `Vitest` keeps PR CI fast, deterministic, and GPU-free, *but cassettes cannot detect prompt-quality drift*—so `Promptfoo` (`temperature: 0`) is run separately against `vllm` on prompt or threshold edits; (2) computing `Recall@10`, `MRR@10`, `Context Precision@6`, and abstention PR curves in TypeScript + `Promptfoo` skips Python `Ragas`/`DeepEval` prebuilt wrappers in exchange for zero Python test dependencies.

---

## 9. What We Deliberately Chose NOT to Build (V1 Scope Discipline)

| Cut Feature | Why We Left It Out of V1 |
| :--- | :--- |
| **Non-PDF Formats (MD, TXT, DOCX, XLSX, PPTX)** | The brief highlights *"long PDFs full of tables, not neat text"* and asks us to decide what to include and what to leave out. Focusing V1 strictly on PDFs keeps ingestion, validation, and table-eval scope tight; Markdown/TXT/Office formats can be added cleanly behind `parser.ts` in V2. |
| **S3 / GCS / R2 Object Storage** | API and worker share the `uploads` Docker volume on one VM, so V1 needs no bucket, credentials or signed URLs. GCS is the V2 step for multiple machines. |
| **Managed Hosting for App & DB (Vercel, Railway, Render, Neon, Supabase, Cloud Run API, Cloud SQL)** | Stateful app services (`caddy`, `web`, `api`, `postgres`, `uploads`) stay on one CPU Compute Engine VM so `pgvector`, `pg-boss`, and disk uploads stay simple with zero split-origin/CORS issues. Only stateless GPU inference (`vllm`) runs on Cloud Run to avoid paying 24/7 for an idle L4 GPU. |
| **External SaaS Parsers & Rerankers (`LlamaParse`, `Cohere`)** | Sending raw PDFs or document chunks to third-party SaaS APIs breaks strict tenant privacy; self-hosted `docling-serve` and `Xenova/bge-reranker-base` keep 100% of data inside our GCP project with zero external keys. |
| **Multiple Incompatible LLM SDKs (e.g. Anthropic SDK + OpenAI SDK)** | Using the single OpenAI-compatible SDK (`LLM_BASE_URL` + `LLM_AUTH_MODE` + `LLM_MODEL`) talks to **vLLM (`Qwen/Qwen3-8B`)** on Cloud Run (via GCP IAM OIDC) or any local OpenAI-compatible endpoint with zero extra code. |
| **Full Account Deletion** | Document deletion (soft-delete + async purge + sweeper) is fully implemented; full account deletion (capturing all storage keys into purge payloads before cascading the `users` row) is deferred to V2. |
| **Silent Automatic Versioning by Filename** | Risk of silently merging two unrelated `report.pdf` files; replaced with explicit versioning + UI prompt on filename clash. |
| **Dedicated GPU Node for `docling-serve`** | Running `docling-serve` on CPU inside the VM keeps GPU spend focused on `vllm`; moving `docling-serve` to a GPU Cloud Run service is a one-URL config swap if heavy scanned PDF volume grows. |
| **Python Eval Suites (`Ragas`, `DeepEval`), `Evalite`, & Multi-Turn Benchmarks** | Avoiding Python eval frameworks keeps testing 100% TypeScript/Node (`Vitest` + `Promptfoo` + `eval/run-eval.ts`), and `Evalite` is officially deprecated. `eval/golden.jsonl` stays **single-turn** to isolate retrieval/abstention/NLI cleanly without coreference noise, while `deletion.test.ts` still enforces the single privacy check excluding deleted docs from follow-up history. |
| **Performance, Load, Soak & Cost Benchmarking Suite (Deferred to V2)** | Heavy `k6` SSE load/KV-cache cliff tests, 250k-chunk `pgvector` selectivity benchmarks, `monitorEventLoopDelay` soak profiling, and full cost-per-query modeling are deliberately left out of V1 until real traffic and latency SLO requirements are gathered post-V1. V1 enforces deterministic safety/correctness bounds (`pool.test.ts` proving zero idle DB connections during SSE, `worker_threads` ONNX isolation, and DB/stream quotas) instead. |
| **Production CI/CD Quality Gates & Online Observability / Testing (Deferred to V2)** | Running an extra tracing/observability stack (self-hosted Langfuse / Arize Phoenix over OpenTelemetry GenAI spans), live 5–10% async faithfulness sampling, drift alerting, failure-to-`golden.jsonl` trace promotion, and automated GPU-backed CI quality gates adds operational weight beyond a 48h V1. V1 relies on pre-release `Vitest`, `Promptfoo`, and `eval/run-eval.ts` runs plus content-free structured logs. |
| **Custom SSE Stream-Token Fallback** | Not needed: Caddy on our own VM streams SSE unbuffered with `flush_interval -1`. |
| **Team Workspaces / OAuth / Billing** | Single-user private workspace + email/password auth + DB quotas keep V1 auditable and instantly testable by reviewers. |

---

## 10. Biggest Product & Engineering Risks

1. **Remaining Privacy Surface (7-Day Backups & Cloud Run Region)**: Because `docling-serve`, ONNX embeddings/reranking/NLI, and Cloud Run `vllm` are all self-hosted inside our private GCP project, **zero third-party SaaS APIs ever see user documents or queries**. The remaining privacy surface is limited to encrypted-at-rest GCP storage and 7-day rotating backups (Item 2).
2. **Deleted Data in Backups**: Nightly `pg_dump` files (7-day rotation) and any Compute Engine disk snapshots still contain purged rows and uploaded files until they age out. A deleted document stays recoverable from backups for up to 7 days. This is disclosed in the README and the delete confirmation dialog.
3. **Single App VM = Single Point of Failure**: While `vllm` scales independently on Cloud Run, the CPU VM still hosts Postgres, Caddy, Express, and `uploads`. If the VM, its disk, or its zone fails, the app is down and data since the last backup can be lost. Mitigations: a nightly `pg_dump` copied off the VM, a weekly persistent-disk snapshot schedule, `restart: unless-stopped` on every container, and a documented restore procedure. High availability is out of scope for V1.
4. **Indirect Prompt Injection**: No LLM is 100% immune to adversarial instructions inside untrusted documents. Mitigated via 5-layer defense (sanitization + Source Inspector warning + XML isolation + zero tool agency + `SafeMarkdown` blocking `<img>`/`<iframe>`).
5. **Cloud Run GPU Cold Starts & Regional Quota**: When `min-instances=0`, loading `Qwen/Qwen3-8B` weights into L4 VRAM on the first cold request can take 30–90s, and Cloud Run L4 GPUs require project quota in supported regions. Mitigated by baking/GCS-FUSE-mounting weights, configuring a generous startup probe, setting a `120s` LLM client timeout, and pinning `--min-instances=1` during active evaluation windows.
6. **Self-Managed VM Security**: We own OS patching and exposure on the Compute Engine VM. The VPC firewall allows only `80`/`443` publicly, with SSH through IAP or a restricted source IP. Postgres and the `api` port are never published outside the Docker network, and unattended security upgrades are enabled.
7. **Unbenchmarked Scale, Load & Cost Under Heavy Concurrency (V2 Scope)**: Formal performance, load (`k6` KV-cache saturation), soak, and cost-per-query benchmarking are deliberately deferred until after V1 so we can gather real usage requirements first. In V1, concurrency/cost risk is bounded by `MAX_PAGES_PER_FILE=100`, `DOCLING_TIMEOUT_MS=180000`, `MAX_CONCURRENT_STREAMS_PER_USER=2`, `LLM_MAX_TOKENS=1024`, `worker_threads` ONNX isolation, and Cloud Run `--max-instances`.

---

## 11. Evaluation Harness & Automated Test Plan

### 1. Offline Unit & Integration Tests (`Vitest` + Cassettes + Real Postgres/ONNX)
- **Why `Vitest` + Record-and-Replay Cassettes**: Native TypeScript/ESM execution (`@huggingface/transformers`, `openai`, Zod) without Jest transform workarounds. Real `pgvector:0.8.0-pg16` and CPU ONNX models run directly in CI, while `vllm` SSE streams and `docling-serve` payloads are replayed from recorded cassettes for deterministic, GPU-free PR checks (`pnpm test`). *(Trade-off: cassettes test code/SQL/verifier wiring, not prompt quality—covered by Promptfoo below.)*
- **Unit Suites (`apps/api/src/tests/unit/` & `apps/web/src/components/__tests__/`)**: `chunker.ts` (header-repeating splits), `sanitizer.ts`, `retrieval.ts` (RRF + `to_tsquery` sanitization), `rag.ts` (Layer 1 index/number/polarity guards + SSE trailing-citation splitter), and `SafeMarkdown` (`<img>`/`<iframe>`/`javascript:` stripping).
- **Integration Suites (`apps/api/src/tests/integration/`)**:
  1. `rls.test.ts` — Cross-tenant isolation (API + raw `app_user` SQL + composite FK rejection of cross-tenant links).
  2. `versioning.test.ts` — Explicit v1 → v2 cutover + concurrent v2/v3 out-of-order finish guard.
  3. `deletion.test.ts` — Soft-delete instant invisibility, citation/title masking, exclusion from follow-up rewrite history, tenant-scoped purge verification (`rowCount > 0`), and mid-ingestion `deleted_at` abort.
  4. `tables.test.ts` — Header-repeating table chunking, exact cell lookups, non-PDF rejection, and `< 50 chars/page` scanned/blank PDF handling.
  5. `security.test.ts` — Prompt injection red-team, `injection_flagged` UI metadata, `SafeMarkdown` stripping `<img>` + strict `CSP` header, `Origin: null` / missing-`Origin` CSRF rejection, `../../evil.pdf` path-traversal containment, encrypted/malformed PDF rejection, `docling` network isolation, `> MAX_QUESTION_CHARS` / `> 2` concurrent SSE streams (`429`), and Argon2id `> 128`-char password cap.
  6. `abstention.test.ts` — Abstention on both ONNX `bge-reranker-base` and Cosine fallback paths + single-doc vs. multi-doc summary routing.
  7. `pool.test.ts` — Constrained `pg` pool (`max=5`) under 25 concurrent slow SSE streams proving Phase 2 holds zero idle DB connections.

### 2. Prompt Regression & Red-Teaming (`Promptfoo` + `eval/promptfoo.yaml`)
- Runs directly against `vllm` (`Qwen/Qwen3-8B`, `temperature: 0.0`) on prompt, XML-wrapper, or threshold edits:
  - **Grounded RAG Prompt**: `[n]` citation `regex` checks, `context-adherence` / `factuality` assertions, abstention verification on irrelevant/unanswerable chunks, and **explicit conflict surfacing** when two active documents disagree.
  - **Auto-Summary JSON Schema**: `is-json` + Zod validation confirming `enable_thinking: false` produces clean `{ summary, topics, suggested_questions: [3] }` with zero `<think>` leaks.
  - **OWASP LLM01 Red-Team**: `indirect-prompt-injection`, `rag-poisoning`, and **direct user XML-breakout / system-prompt extraction** probes asserting 0% instruction hijack or `![exfil](...)` Markdown emission.

### 3. Custom-Data Knowledge Testing (RGB & Unseen-PDF Stress Matrix)
Built for arbitrary user-uploaded PDFs across **4 unseen archetypes** (financial/dense tables, nested legal/policy contracts, scanned multi-column manuals, and overlapping-vocabulary multi-doc sets):
- **Noise Robustness (60–80% Distractors)**: Retrieve 1–2 gold chunks mixed with overlapping-keyword distractor chunks/boilerplate; verify `bge-reranker-base` + `Qwen3-8B` extract the exact answer without mashup hallucinations.
- **Negative Rejection & Context Sufficiency**: Test "false-friend" queries (keywords present, actual answer missing) to catch pretraining-memory fallback (**False-Answer Rate < 2%**).
- **Information Integration**: Multi-chunk synthesis bridging a table cell on page A with an `unless`/`except` qualifier on page B, requiring citations to both `[1]` and `[2]`.
- **Conflict Resolution (Versioned vs. Separate Docs)**: `v1` vs. `v2` of the same document must return **only** `v2`; two separate active documents with conflicting numbers must **surface the discrepancy** citing both `[1]` and `[2]` rather than guessing silently.
- **Parametric-Override & Counterfactual Constraint Checks**: Contrived private-company rules (e.g., non-standard fiscal year/SLAs) must override `Qwen3-8B` world priors, and "what-if" boundary queries (e.g., day 35 vs. a 30-day cutoff) must enforce the PDF's constraint.
- **Query Perturbation & Ingestion Completeness**: Typos, plurals, and synonyms across custom PDFs, plus zero-dropped-page checks confirming every `docling-serve` page maps into `document_chunks` with intact `page_number` and `section_path`.

### 4. Retrieval & Grounding Evaluation (`eval/`)
- **Single-Turn Retrieval & Abstention (`eval/golden.jsonl` + `eval/run-eval.ts`)**: Real questions across prose, table lookups, hard-negative "false friends", unanswerable queries, and summary routing — reporting `Recall@10`, `MRR@10`, `Context Precision@6`, false-answer rate, and abstention precision/recall (tuned separately for ONNX `bge-reranker-base` vs. Cosine fallback).
- **NLI Verifier & Table Fidelity (`eval/verify-nli-eval.ts`)**: Precision/recall/calibration on numeric swaps, polarity flips, and 512-token boundary windowing, plus **TEDS / GriTS** table-structure checks on parsed Markdown tables.

### 5. Deliberately Deferred to V2 (Post-V1 Requirement Gathering)
- **Performance, Load & Cost Benchmarking**: `k6` (`xk6-llm` / `xk6-sse`) SSE cold-vs-warm TTFT & Cloud Run KV-cache cliff testing, 250k-chunk `pgvector` selectivity sweeps (`strict_order` vs. `relaxed_order`), multi-hour `monitorEventLoopDelay` soak profiling, and per-query cost modeling—deferred until real traffic and SLO requirements are gathered. *(V1 covers functional concurrency correctness via `pool.test.ts` and `MAX_CONCURRENT_STREAMS_PER_USER`.)*
- **Production Testing, CI/CD Gates & Online Observability**:
  - **OTel Tracing**: Instrumenting retrieval, ONNX rerank, `vllm`, and NLI spans via OpenTelemetry GenAI semantic conventions into a self-hosted **Langfuse** or **Arize Phoenix** instance inside our private GCP project (with raw document text redacted/omitted).
  - **Online Evaluation & Drift Alerts**: Async 5–10% sampling of non-abstained production traffic for reference-free faithfulness, `⚠ unverified` / `⚠ contradicts source` spike tracking, and abstention drift alerts.
  - **Feedback Loop & CI Release Gates**: Anonymized trace-to-`eval/golden.jsonl` promotion for real user failures, plus automated GitHub Actions PR/release gates running `Promptfoo` + `eval/run-eval.ts` to block metric regressions before deploy.

---

## 12. Delivery: Live Deployment & Commit History

### Live Deployment: CPU Compute Engine VM + Cloud Run L4 GPU (Reviewer Needs No Keys)

| Item | Choice |
| :--- | :--- |
| App VM | Compute Engine **`e2-standard-4`** (4 vCPU, 16 GB RAM, Ubuntu 24.04 LTS, 50 GB balanced persistent disk — runs `caddy`, `web`, `api` + `pg-boss`, `postgres`, and CPU ONNX models) |
| GPU Inference | **Google Cloud Run** (`1× NVIDIA L4 24 GB VRAM`, 4 vCPU, 16 GiB RAM, same region, `--no-allow-unauthenticated`, `--timeout=600`, `--concurrency=12`, weights baked or GCS-FUSE mounted; `--min-instances=0` idle / `1` during review) |
| Network | Static external IP + DNS `A` record for the VM domain, VPC firewall allowing only `tcp:80,443` publicly (SSH through IAP), IAM OIDC (or internal VPC ingress) from VM service account to Cloud Run `vllm` |
| Runtime | Standard Docker Engine + Compose plugin on the VM (installed by `deploy/vm-setup.sh`; no NVIDIA/CUDA host drivers needed) |
| Containers | VM: `caddy` (HTTPS), `web` (Next.js), `api` (Express + worker + ONNX pool), `docling` (`docling-serve`), `postgres` (`pgvector/pgvector:0.8.0-pg16`), all `restart: unless-stopped`<br>Cloud Run: `vllm` (`vllm/vllm-openai` serving `Qwen/Qwen3-8B`, `--enforce-eager`) |
| Data | VM Docker volumes `pgdata`, `uploads`, `caddy_data`, `hf_cache` (ONNX models) on persistent disk; optional GCS bucket for Cloud Run `Qwen3-8B` weights |
| Secrets | `.env` on the VM only (`chmod 600`, never committed) |
| Backups | Nightly `pg_dump` via cron (7-day rotation, copied off the VM) plus a weekly disk snapshot schedule |

Deploying:
```bash
# 1. Deploy private vLLM (Qwen/Qwen3-8B) service to Cloud Run (L4 GPU)
./deploy/cloudrun-vllm/deploy.sh          # Prints the Cloud Run LLM_BASE_URL

# 2. On the CPU VM (after deploy/vm-setup.sh)
git clone <repo> && cd Chat_With_Your_Docs_Virallens
cp .env.example .env && nano .env        # DOMAIN, Cloud Run LLM_BASE_URL, LLM_AUTH_MODE=gcp-iam, secrets
docker compose up -d --build
docker compose exec api pnpm db:migrate
```

- Runs **100% self-hosted** with **zero external SaaS keys** (`docling-serve` + ONNX embeddings/reranker/NLI on the VM, `vllm` + `Qwen/Qwen3-8B` in our private Cloud Run GPU service), protected by per-user quotas (20 docs, 20 MB and 100 pages per file, 100 messages/day), `express-rate-limit`, Cloud Run `--max-instances`, and GCP billing alerts.
- The live URL and a seeded demo account are added at the top of this README once deployed.

### Commit History
The brief asks for the repository history, so history is part of the deliverable:
- **Small, focused commits** using Conventional Commits (`feat(retrieval): ...`, `fix(rls): ...`, `test(versioning): ...`). There are no squashed "initial commit" dumps.
- **Tests are committed with or before the feature they cover**, so the history shows each guarantee (RLS, versioning, deletion, abstention) arriving with its test.
- **Commits are tagged by milestone**: `v0.1-foundation`, `v0.2-ingestion`, `v0.3-retrieval`, `v0.4-ui`, `v1.0-submission`.
- **Eval results are committed separately**: each threshold change commits the updated `eval/results.json`, so the reasons for tuning are visible in history.
- **AI-assisted work is noted honestly**: `CLAUDE.md` records the setup, and the commit that fixed the AI mistake it describes is linked from it.
- **No secrets are committed**: `.env` is gitignored and only `.env.example` is tracked. A `gitleaks` pre-commit hook enforces this.

---

## 13. Planned Local Startup & Environment Variables

```bash
cp .env.example .env
docker compose up --build        # Open http://localhost (Caddy serves plain HTTP when DOMAIN=localhost)
```

```env
# Domain: "localhost" for local dev, your real domain on the GCP VM (Caddy then gets a TLS cert automatically)
DOMAIN=localhost

# Database (pgvector/pgvector:0.8.0-pg16 container)
POSTGRES_USER=postgres
POSTGRES_PASSWORD=localdevpassword
POSTGRES_DB=chatdocs
DATABASE_URL=postgresql://app_user:app_user_secret@postgres:5432/chatdocs
PGBOSS_DATABASE_URL=postgresql://pgboss_user:pgboss_secret@postgres:5432/chatdocs
MIGRATION_DATABASE_URL=postgresql://postgres:localdevpassword@postgres:5432/chatdocs

# App & Security
ALLOWED_ORIGIN=http://localhost        # https://<your-domain> in production
TRUST_PROXY_HOPS=1                     # Exactly one proxy: Caddy
COOKIE_SECURE=false                    # true in production
SESSION_TTL_DAYS=7
UPLOAD_DIR=/data/uploads

# Synthesis LLM (Hugging Face Inference API for local dev to avoid GPU cost; Cloud Run vLLM in production)
LLM_BASE_URL=https://router.huggingface.co/v1     # In prod: https://<vllm-service>-<hash>.a.run.app/v1
LLM_AUTH_MODE=api-key                             # api-key (local dev) | gcp-iam (Cloud Run OIDC via google-auth-library)
LLM_API_KEY=hf_your_huggingface_token             # Hugging Face token for local dev when LLM_AUTH_MODE=api-key
LLM_MODEL=Qwen/Qwen3-8B                           # Disable thinking mode via chat_template_kwargs for clean citations
LLM_TIMEOUT_MS=120000                             # Tolerates Cloud Run GPU cold start when min-instances=0

# Embeddings (Pinned single local ONNX model — 0 GB GPU VRAM, pre-cached in hf_cache)
# API validates returned vector length === EMBEDDING_DIMENSIONS and fails fast at startup
# if any ready document_versions row was indexed with a different EMBEDDING_MODEL.
EMBEDDING_MODEL=Xenova/bge-base-en-v1.5
EMBEDDING_DIMENSIONS=768

# Reranker (Self-hosted ONNX cross-encoder in Node.js worker_threads pool)
RERANKER_MODEL=Xenova/bge-reranker-base

# Retrieval & Abstention: STARTING values only. They get replaced by values tuned on
# eval/golden.jsonl, and the tuned numbers are committed to eval/results.json and this README.
RERANK_ABSTENTION_THRESHOLD=0.35
COSINE_ABSTENTION_THRESHOLD=0.45
NLI_MODEL_ID=Xenova/nli-deberta-v3-small # Pre-cached ONNX NLI cross-encoder (in worker_threads pool)
NLI_ENTAILMENT_THRESHOLD=0.50
NLI_CONTRADICTION_THRESHOLD=0.50
MAX_CONTEXT_CHUNKS=6

# Document Parser (Self-hosted docling-serve inside private Docker network)
DOCLING_URL=http://docling:5001
DOCLING_TIMEOUT_MS=180000

# Per-User Cost & DoS Protection Quotas
MAX_DOCS_PER_USER=20
MAX_FILE_SIZE_MB=20
MAX_PAGES_PER_FILE=100
MAX_MESSAGES_PER_DAY=100
MAX_QUESTION_CHARS=2000
MAX_CONCURRENT_STREAMS_PER_USER=2
LLM_MAX_TOKENS=1024
```
