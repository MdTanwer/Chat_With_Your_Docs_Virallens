# CLAUDE.md — AI Assistant Rules, Prompts & Mistake Log

## Project Overview
Multi-tenant, verifiable RAG Document Assistant ("Chat With Your Documents") built in **100% TypeScript** (`apps/web`, `apps/api`, `packages/shared`, `eval`) for the ViralLens Take-Home Brief.

## Engineering Invariants
1. **Multi-tenant isolation**: Every tenant DB operation must run inside `withTenantDb(userId, fn)` (`SET LOCAL app.current_user_id`) AND include explicit `WHERE user_id = $1`. Never bypass RLS with a superuser role in runtime code; enforce composite foreign keys `(id, user_id)` across all parent/child tables.
2. **Zero external SaaS AI/parsing APIs**: All PDF parsing (`docling-serve` container), embeddings/reranking/NLI (in-process ONNX `worker_threads` pool running `Xenova/bge-base-en-v1.5`, `Xenova/bge-reranker-base`, and `Xenova/nli-deberta-v3-small`), and V1 synthesis (local Ollama `qwen3:4b-instruct` via OpenAI-compatible SDK; Cloud Run `vLLM` deferred to V2 due to infra constraints) stay strictly self-hosted with zero third-party keys.
3. **3-phase SSE streaming**: Never hold a Postgres pool connection open during ONNX reranking, LLM streaming, or NLI verification.
4. **Commit discipline**: Small, focused Conventional Commits; commit tests with or before the feature they cover; never commit `.env` or secrets.

---

## Key Prompts Used

### A. Runtime System Prompts (Shipped in `apps/api/src/prompts/`)
1. **Grounded RAG Synthesis Prompt** (`apps/api/src/prompts/rag.ts` → `buildGroundedRagMessages`):
   - Wraps retrieved chunks inside per-call salted `<untrusted_document_context_<salt>>` XML boundaries and conversation history inside `<conversation_history_<salt>>`, with a trailing sandwich reminder.
   - Enforces parametric override (*"If a source states a rule, date, fiscal year, or definition that contradicts common real-world knowledge, trust ONLY the source"*), verbatim preservation of numbers/units/qualifiers (`unless`, `except`, `only if`, `must not`), inline `[n]` citations on every factual sentence/row, explicit multi-document conflict reporting (`Policy A [1] vs Policy B [2]`), and topic-specific abstention when evidence is missing.
2. **Follow-Up Query Rewriter** (`apps/api/src/prompts/rag.ts` → `rewriteFollowUpQuery`):
   - Triggered only on short/anaphoric follow-ups (`needsFollowUpRewrite`) with prior non-deleted turns; resolves pronouns into a standalone search query (max 25 words) while excluding any turns with `source_deleted = true`.
3. **Auto-Discovery Metadata Prompt** (`apps/api/src/prompts/discovery.ts` → `buildDiscoveryMessages`):
   - Wraps the first document excerpt in salted `<untrusted_document_<salt>>` XML tags and outputs strict JSON (`{ summary, topics (<=5), suggestedQuestions (<=3) }`) via `jsonMode` with thinking disabled.

### B. Development Prompts Used With AI Coding Assistants (Claude Code / Cursor / Antigravity)
1. **Architecture & Schema**: *"Design a 100% TypeScript monorepo (`apps/web`, `apps/api`, `packages/shared`) using PostgreSQL 16 + `pgvector` 0.8 + `tsvector` + `FORCE ROW LEVEL SECURITY` + composite `(id, user_id)` foreign keys and `pg-boss` so multi-tenancy, atomic versioning, and deletion purge are enforced at the storage layer."*
2. **Ingestion & Table Chunking**: *"Implement a TypeScript PDF validator (`%PDF-` magic bytes, `pdf-lib` page cap `<=100`, non-encrypted), self-hosted `docling-serve` client, Unicode/injection sanitizer (`injectionFlagged`), and table-aware Markdown chunker that repeats table headers across split chunks without polling or holding DB locks."*
3. **Hybrid Retrieval, Block-Buffered NLI & Source Viewer**: *"Implement hybrid vector + OR English FTS retrieval fused with RRF, local ONNX cross-encoder reranking with abstention gating, a block-buffered SSE claim verifier (Layer 1 numeric/currency/unit/date/polarity guards + Layer 2 ONNX DeBERTa NLI), a `pdfjs-dist` canvas Source Inspector, and a collapsible `decision_trace` drawer."*
4. **Independent Evaluation & Calibration**: *"Build an offline + live TypeScript evaluation suite (`eval/run-eval.ts`, `eval/verify-nli-eval.ts`, `eval/e2e-llm-eval.ts`, `eval/golden.jsonl` with dev and holdout splits) using the real ONNX models and local Ollama to measure Recall@10, MRR@10, Context Precision, abstention FAR, NLI ECE, and OWASP LLM01 resistance."*

---

## AI Mistake Log (Required by Brief)

### Mistake 1: `shouldAbstain()` Combined Reranker & Bi-Encoder Cosine with `&&` (100% False-Answer Rate on False-Friend Queries)
- **What the AI wrote wrong**: In `apps/api/src/services/reranker.ts`, the AI implemented `shouldAbstain()` as:
  `maxRerank < env.RERANK_ABSTENTION_THRESHOLD && maxCosine < env.COSINE_ABSTENTION_THRESHOLD`
  and even generated a mocked test in `apps/api/src/tests/integration/abstention.test.ts` (`__disagree_low_rerank_high_cosine__`) asserting that a high bi-encoder cosine score (`0.85`) should rescue a low cross-encoder score (`0.15`).
- **How it was caught**: When we replaced the stubbed `eval/` runner with real cached ONNX models (`Xenova/bge-base-en-v1.5` + `Xenova/bge-reranker-base`) in `eval/run-eval.ts` against `eval/golden.jsonl`, all 5 entity-bearing unanswerable queries (`abs-01`..`abs-05`, e.g., *"What is Apex Cloud Solutions' stock ticker?"*) scored **`0.632–0.752` bi-encoder cosine similarity** simply by mentioning the company/product name, while the cross-encoder correctly scored **`0.010–0.094`**. Because `maxCosine >= 0.45`, the `&&` gate **never abstained (`0.0%` abstention recall, `100.0%` false-answer rate)**.
- **Fix & Commit**: Updated `shouldAbstain()` to be **reranker-authoritative** (`maxRerank < env.RERANK_ABSTENTION_THRESHOLD`, keeping cosine thresholding strictly on the fallback path when the reranker is disabled/unavailable), calibrated `RERANK_ABSTENTION_THRESHOLD` from `0.35` to `0.20` via a dev + holdout sweep (`0.0%` false-abstain rate, `100.0%` dev abstention recall), and updated `abstention.test.ts` and `ai-services.test.ts` in commit **`8b35d0a`** (`feat(eval,rag): add full eval suite and calibrate abstention, context precision, and NLI verification`).

### Mistake 2: NLI Hypothesis Punctuation Spacing & Compound `[1][2]` Sentences (42.9% False-Contradiction Rate)
- **What the AI wrote wrong**: In `apps/api/src/services/rag.ts`, `cleanHypothesis()` stripped inline citations with `.replace(/\[\d+\]/g, '')` without removing the preceding space, turning `"120 seconds [1]."` into `"120 seconds ."`, and verified prose-separated `[1] ... [2]` comparison sentences as a single monolith against each chunk independently.
- **How it was caught**: Running `eval/verify-nli-eval.ts` with the real `Xenova/nli-deberta-v3-small` ONNX model dropped entailment on an exact quote from `0.979` to `0.392` solely from `"120 seconds ."`, and flagged valid comparison sentences (`Policy A [1], whereas Policy B [2]`) at `contradiction = 0.94`.
- **Fix & Commit**: Fixed punctuation spacing in `cleanHypothesis()`, added `splitCitationScopedClauses()` to verify each clause against its own citation, tightened distractor filtering in `selectBestEvidenceWindow()`, and expanded `resolveConditionalExceptionContradiction()` in commits **`25e1f52`** and **`8b35d0a`** (cutting false-contradiction rate from `42.9%` to **`0.0%`** and raising ungrounded detection F1 from `0.897` to **`1.000`**).
