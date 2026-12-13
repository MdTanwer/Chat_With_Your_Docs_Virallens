import path from 'node:path';
import { fileURLToPath } from 'node:url';
import dotenv from 'dotenv';
import { z } from 'zod';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRootEnv = path.resolve(__dirname, '../../../../.env');
dotenv.config({ path: repoRootEnv });
dotenv.config();

const EnvSchema = z.object({
  NODE_ENV: z
    .enum(['development', 'production', 'test'])
    .default('development'),
  LOG_LEVEL: z
    .enum(['fatal', 'error', 'warn', 'info', 'debug', 'trace', 'silent'])
    .optional(),
  PORT: z.coerce.number().int().min(1).max(65535).default(4000),
  DATABASE_URL: z.string().min(1, 'DATABASE_URL is required'),
  MIGRATION_DATABASE_URL: z.string().min(1).optional(),
  PGBOSS_DATABASE_URL: z.string().min(1).optional(),
  ALLOWED_ORIGIN: z.string().min(1).optional(),
  TRUST_PROXY_HOPS: z.coerce.number().int().min(0).max(10).default(1),
  COOKIE_SECURE: z.enum(['true', 'false']).optional(),
  SESSION_TTL_DAYS: z.coerce.number().int().min(1).max(90).default(7),
  MAX_DOCS_PER_USER: z.coerce.number().int().min(1).default(20),
  MAX_MESSAGES_PER_DAY: z.coerce.number().int().min(1).default(100),
  DB_POOL_MAX: z.coerce.number().int().min(1).max(100).default(15),
  DB_IDLE_TIMEOUT_MS: z.coerce.number().int().min(1_000).default(30_000),
  DB_CONNECTION_TIMEOUT_MS: z.coerce.number().int().min(500).default(5_000),
  DB_STATEMENT_TIMEOUT_MS: z.coerce.number().int().min(1_000).default(30_000),
  AUTH_RATE_LIMIT_WINDOW_MS: z.coerce
    .number()
    .int()
    .min(1_000)
    .default(15 * 60 * 1000),
  AUTH_RATE_LIMIT_MAX: z.coerce.number().int().min(1).default(20),
  UPLOAD_RATE_LIMIT_WINDOW_MS: z.coerce
    .number()
    .int()
    .min(1_000)
    .default(15 * 60 * 1000),
  UPLOAD_RATE_LIMIT_MAX: z.coerce.number().int().min(1).default(30),
  CHAT_RATE_LIMIT_WINDOW_MS: z.coerce
    .number()
    .int()
    .min(1_000)
    .default(60 * 1000),
  CHAT_RATE_LIMIT_MAX: z.coerce.number().int().min(1).default(30),
  MAX_VERSIONS_PER_DOCUMENT: z.coerce.number().int().min(1).max(100).default(20),
  ARGON2_MAX_CONCURRENCY: z.coerce.number().int().min(1).max(32).default(4),
  HEALTH_CHECK_TIMEOUT_MS: z.coerce.number().int().min(200).default(2_000),
  SHUTDOWN_TIMEOUT_MS: z.coerce.number().int().min(1_000).default(10_000),
  JSON_BODY_LIMIT: z.string().min(1).default('1mb'),
  LLM_BASE_URL: z.string().url().optional(),
  // V2 (Deferred): Cloud Run L4 (vLLM) 'gcp-iam' auth is not used in V1; should be used in V2.
  // LLM_AUTH_MODE: z.enum(['api-key', 'gcp-iam']).optional(),
  LLM_AUTH_MODE: z.enum(['api-key']).optional(),
  LLM_API_KEY: z.string().optional(),
  LLM_MODEL: z.string().min(1).optional(),
  LLM_TIMEOUT_MS: z.coerce.number().int().min(1_000).default(120_000),
  LLM_MAX_TOKENS: z.coerce.number().int().min(64).max(8192).default(1024),
  DISCOVERY_MAX_EXCERPT_CHARS: z.coerce.number().int().min(200).max(20_000).default(2000),
  DISCOVERY_MAX_TOKENS: z.coerce.number().int().min(64).max(2048).default(350),
  DISCOVERY_TEMPERATURE: z.coerce.number().min(0).max(2).default(0.1),
  DISCOVERY_TIMEOUT_MS: z.coerce.number().int().min(1_000).default(90_000),
  DISCOVERY_MAX_RETRIES: z.coerce.number().int().min(0).max(5).default(0),
  REWRITE_MAX_TOKENS: z.coerce.number().int().min(32).max(512).default(120),
  REWRITE_TIMEOUT_MS: z.coerce.number().int().min(1_000).default(15_000),
  EMBEDDING_MODEL: z.string().min(1).default('Xenova/bge-base-en-v1.5'),
  EMBEDDING_DIMENSIONS: z.coerce.number().int().min(64).default(768),
  RERANKER_MODEL: z.string().min(1).default('Xenova/bge-reranker-base'),
  RERANK_MAX_CANDIDATES: z.coerce.number().int().min(1).max(100).default(25),
  RERANKER_MAX_TOKENS: z.coerce.number().int().min(64).max(512).default(512),
  RERANK_ABSTENTION_THRESHOLD: z.coerce.number().min(0).max(1).default(0.20),
  COSINE_ABSTENTION_THRESHOLD: z.coerce.number().min(0).max(1).default(0.45),
  MAX_CONTEXT_CHUNKS: z.coerce.number().int().min(1).max(20).default(4),
  HYBRID_VECTOR_LIMIT: z.coerce.number().int().min(5).max(100).default(30),
  HYBRID_FTS_LIMIT: z.coerce.number().int().min(5).max(100).default(30),
  HYBRID_RRF_K: z.coerce.number().int().min(1).max(200).default(60),
  HNSW_ITERATIVE_SCAN: z
    .enum(['strict_order', 'relaxed_order'])
    .default('strict_order'),
  HNSW_MAX_SCAN_TUPLES: z.coerce.number().int().min(100).max(200_000).default(20_000),
  NLI_MODEL_ID: z.string().min(1).default('Xenova/nli-deberta-v3-small'),
  NLI_ENTAILMENT_THRESHOLD: z.coerce.number().min(0).max(1).default(0.5),
  NLI_CONTRADICTION_THRESHOLD: z.coerce.number().min(0).max(1).default(0.5),
  ONNX_POOL_SIZE: z.coerce.number().int().min(1).max(8).optional(),
  ONNX_INTRA_OP_THREADS: z.coerce.number().int().min(1).max(8).default(2),
  HF_CACHE_DIR: z.string().optional(),
  DOCLING_URL: z.string().url().default('http://127.0.0.1:5001'),
  DOCLING_TIMEOUT_MS: z.coerce.number().int().min(1_000).default(180_000),
  MAX_FILE_SIZE_MB: z.coerce.number().int().min(1).max(100).default(20),
  MAX_PAGES_PER_FILE: z.coerce.number().int().min(1).max(1_000).default(100),
  MAX_CONCURRENT_STREAMS_PER_USER: z.coerce
    .number()
    .int()
    .min(1)
    .max(20)
    .default(2),
  UPLOAD_DIR: z.string().min(1).default('./data/uploads'),
});

const DEV_DEFAULT_ALLOWED_ORIGIN = 'http://localhost:3000,http://localhost';

function parseAllowedOrigins(raw: string): string[] {
  const origins: string[] = [];
  for (const entry of raw.split(',')) {
    const trimmed = entry.trim();
    if (!trimmed) continue;
    try {
      origins.push(new URL(trimmed).origin);
    } catch {
      throw new Error(`Invalid origin in ALLOWED_ORIGIN: "${trimmed}"`);
    }
  }
  if (origins.length === 0) {
    throw new Error('ALLOWED_ORIGIN must contain at least one valid origin');
  }
  return origins;
}

export type AppEnv = Omit<
  z.infer<typeof EnvSchema>,
  | 'COOKIE_SECURE'
  | 'ALLOWED_ORIGIN'
  | 'LLM_BASE_URL'
  | 'LLM_AUTH_MODE'
  | 'LLM_MODEL'
  | 'ONNX_POOL_SIZE'
> & {
  ALLOWED_ORIGIN: string;
  COOKIE_SECURE: boolean;
  LLM_BASE_URL: string;
  // V2 (Deferred): 'gcp-iam' for Cloud Run L4 (vLLM) should be re-enabled in V2.
  LLM_AUTH_MODE: 'api-key';
  LLM_MODEL: string;
  ONNX_POOL_SIZE: number;
  allowedOrigins: string[];
  allowedOriginSet: ReadonlySet<string>;
};

const parsed = EnvSchema.safeParse(process.env);
if (!parsed.success) {
  console.error(
    'Invalid environment configuration:',
    parsed.error.flatten().fieldErrors
  );
  process.exit(1);
}

const rawAllowedOrigin =
  parsed.data.ALLOWED_ORIGIN ??
  (parsed.data.NODE_ENV === 'production' ? '' : DEV_DEFAULT_ALLOWED_ORIGIN);

if (!rawAllowedOrigin) {
  console.error(
    'Invalid environment configuration: ALLOWED_ORIGIN is required in production'
  );
  process.exit(1);
}

let allowedOrigins: string[];
try {
  allowedOrigins = parseAllowedOrigins(rawAllowedOrigin);
} catch (err) {
  console.error(
    'Invalid environment configuration:',
    err instanceof Error ? err.message : err
  );
  process.exit(1);
}

const isProd = parsed.data.NODE_ENV === 'production';

const cookieSecure =
  parsed.data.COOKIE_SECURE !== undefined
    ? parsed.data.COOKIE_SECURE === 'true'
    : isProd;

const llmBaseUrl = parsed.data.LLM_BASE_URL ?? 'http://127.0.0.1:11434/v1';

// V2 (Deferred): Cloud Run L4 (vLLM) is not used in V1; should be used in V2.
// const llmBaseUrl =
//   parsed.data.LLM_BASE_URL ?? (isProd ? '' : 'http://127.0.0.1:11434/v1');
// if (!llmBaseUrl) {
//   console.error(
//     'Invalid environment configuration: LLM_BASE_URL is required in production (Cloud Run vLLM URL)'
//   );
//   process.exit(1);
// }
// const llmAuthMode = parsed.data.LLM_AUTH_MODE ?? (isProd ? 'gcp-iam' : 'api-key');
// const llmModel = parsed.data.LLM_MODEL ?? (isProd ? 'Qwen/Qwen3-8B' : 'qwen3:4b-instruct');

const llmAuthMode = parsed.data.LLM_AUTH_MODE ?? 'api-key';
const llmModel = parsed.data.LLM_MODEL ?? 'qwen3:4b-instruct';
const onnxPoolSize = parsed.data.ONNX_POOL_SIZE ?? (isProd ? 2 : 1);

export const env: AppEnv = {
  ...parsed.data,
  ALLOWED_ORIGIN: rawAllowedOrigin,
  COOKIE_SECURE: cookieSecure,
  LLM_BASE_URL: llmBaseUrl,
  LLM_AUTH_MODE: llmAuthMode,
  LLM_MODEL: llmModel,
  ONNX_POOL_SIZE: onnxPoolSize,
  allowedOrigins,
  allowedOriginSet: new Set(allowedOrigins),
};
