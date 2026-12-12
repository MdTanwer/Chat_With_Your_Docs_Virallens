import type { PoolClient } from 'pg';
import type {
  FtsCandidateRow,
  FtsSearchParams,
  ReadyDocumentScopeRow,
  RetrievalChunkRow,
  RetrievedChunkCandidate,
  SummaryDocumentInfo,
  VectorCandidateRow,
  VectorSearchParams,
} from '@repo/shared';
import { env } from '../config/env.ts';
import { AppError } from '../errors/AppError.ts';

const UUID_REGEX =
  /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const MAX_CANDIDATE_LIMIT = 200;

function normalizeLimit(limit: number, fallback: number): number {
  const value = Number.isFinite(limit) ? limit : fallback;
  return Math.max(1, Math.min(MAX_CANDIDATE_LIMIT, Math.floor(value)));
}

/**
 * Validates and deduplicates `documentIds`.
 * Both `undefined` and `[]` intentionally mean "search all ready documents for this tenant".
 */
function normalizeDocumentIds(documentIds?: string[]): string[] | undefined {
  if (!documentIds || documentIds.length === 0) {
    return undefined;
  }

  const seen = new Set<string>();
  const valid: string[] = [];
  for (const id of documentIds) {
    if (typeof id !== 'string' || !UUID_REGEX.test(id)) {
      throw AppError.badRequest(
        'Invalid document ID filter',
        undefined,
        'INVALID_DOCUMENT_ID'
      );
    }
    const normalized = id.toLowerCase();
    if (!seen.has(normalized)) {
      seen.add(normalized);
      valid.push(normalized);
    }
  }
  return valid;
}

function parseFiniteScore(
  raw: number | string | null | undefined,
  label: string
): number {
  if (raw === null || raw === undefined || raw === '') {
    throw new Error(`Invalid database ${label}: missing value`);
  }
  const num = typeof raw === 'number' ? raw : Number(raw);
  if (!Number.isFinite(num)) {
    throw new Error(`Invalid database ${label}: ${String(raw)}`);
  }
  return num;
}

function mapBaseChunk(row: RetrievalChunkRow): RetrievedChunkCandidate {
  return {
    id: row.id,
    documentId: row.document_id,
    documentTitle: row.document_title,
    versionId: row.version_id,
    chunkIndex: row.chunk_index,
    pageNumber: row.page_number,
    sectionPath: row.section_path,
    blockType: row.block_type,
    rawContent: row.raw_content,
    contextualContent: row.contextual_content,
    tokenCount: row.token_count,
    injectionFlagged: row.injection_flagged,
  };
}

/**
 * Lists active, non-deleted `ready` documents for the tenant.
 * Passing `undefined` or `[]` for `documentIds` returns all ready documents.
 * Intended to run inside `withTenantDb(userId, ...)`.
 */
export async function listReadyDocumentsInScope(
  client: PoolClient,
  userId: string,
  documentIds?: string[]
): Promise<SummaryDocumentInfo[]> {
  const scopedIds = normalizeDocumentIds(documentIds);
  const queryParams: unknown[] = scopedIds ? [userId, scopedIds] : [userId];
  const docFilterSql = scopedIds ? 'AND d.id = ANY($2::uuid[])' : '';

  const { rows } = await client.query<ReadyDocumentScopeRow>(
    `SELECT
       d.id,
       d.title,
       dv.id AS active_version_id,
       dv.summary,
       dv.topics
     FROM documents d
     JOIN document_versions dv
       ON dv.id = d.active_version_id
      AND dv.document_id = d.id
      AND dv.user_id = d.user_id
     WHERE d.user_id = $1
       AND d.deleted_at IS NULL
       AND dv.is_active = TRUE
       AND dv.status = 'ready'
       ${docFilterSql}
     ORDER BY d.updated_at DESC, d.id ASC`,
    queryParams
  );

  return rows.map((row) => ({
    id: row.id,
    title: row.title,
    activeVersionId: row.active_version_id,
    summary: row.summary,
    topics: row.topics ?? [],
  }));
}

/**
 * Executes filtered cosine similarity search via pgvector >= 0.8 iterative HNSW scan.
 * Intended to run inside `withTenantDb(userId, ...)`.
 */
export async function searchVectorCandidates(
  client: PoolClient,
  params: VectorSearchParams
): Promise<RetrievedChunkCandidate[]> {
  if (
    params.embedding.length !== env.EMBEDDING_DIMENSIONS ||
    !params.embedding.every((val) => Number.isFinite(val))
  ) {
    throw new Error(
      `Vector search requires a finite ${env.EMBEDDING_DIMENSIONS}-dim embedding (got ${params.embedding.length})`
    );
  }

  const safeLimit = normalizeLimit(params.limit, env.HYBRID_VECTOR_LIMIT);
  const scopedIds = normalizeDocumentIds(params.documentIds);
  const vectorLiteral = `[${params.embedding.join(',')}]`;

  await client.query(
    `SELECT
       set_config('hnsw.iterative_scan', $1, true),
       set_config('hnsw.max_scan_tuples', $2, true)`,
    [env.HNSW_ITERATIVE_SCAN, String(env.HNSW_MAX_SCAN_TUPLES)]
  );

  const queryParams: unknown[] = scopedIds
    ? [params.userId, vectorLiteral, safeLimit, scopedIds]
    : [params.userId, vectorLiteral, safeLimit];
  const docFilterSql = scopedIds ? 'AND c.document_id = ANY($4::uuid[])' : '';

  const { rows } = await client.query<VectorCandidateRow>(
    `SELECT
       c.id,
       c.document_id,
       d.title AS document_title,
       c.version_id,
       c.chunk_index,
       c.page_number,
       c.section_path,
       c.block_type,
       c.raw_content,
       c.contextual_content,
       c.token_count,
       c.injection_flagged,
       1 - (c.embedding <=> $2::vector) AS cosine_similarity
     FROM document_chunks c
     JOIN documents d
       ON d.id = c.document_id
      AND d.user_id = c.user_id
     JOIN document_versions dv
       ON dv.id = d.active_version_id
      AND dv.document_id = d.id
      AND dv.user_id = c.user_id
     WHERE c.user_id = $1
       AND d.deleted_at IS NULL
       AND c.version_id = d.active_version_id
       AND dv.is_active = TRUE
       AND dv.status = 'ready'
       ${docFilterSql}
     ORDER BY c.embedding <=> $2::vector ASC, c.id ASC
     LIMIT $3`,
    queryParams
  );

  return rows.map((row) => ({
    ...mapBaseChunk(row),
    cosineSimilarity: parseFiniteScore(
      row.cosine_similarity,
      'cosine_similarity'
    ),
  }));
}

/**
 * Executes filtered English full-text search using an OR-joined `to_tsquery` string.
 * Intended to run inside `withTenantDb(userId, ...)`.
 */
export async function searchFtsCandidates(
  client: PoolClient,
  params: FtsSearchParams
): Promise<RetrievedChunkCandidate[]> {
  if (!params.tsQuery.trim()) {
    return [];
  }

  const safeLimit = normalizeLimit(params.limit, env.HYBRID_FTS_LIMIT);
  const scopedIds = normalizeDocumentIds(params.documentIds);

  const queryParams: unknown[] = scopedIds
    ? [params.userId, params.tsQuery, safeLimit, scopedIds]
    : [params.userId, params.tsQuery, safeLimit];
  const docFilterSql = scopedIds ? 'AND c.document_id = ANY($4::uuid[])' : '';

  const { rows } = await client.query<FtsCandidateRow>(
    `SELECT
       c.id,
       c.document_id,
       d.title AS document_title,
       c.version_id,
       c.chunk_index,
       c.page_number,
       c.section_path,
       c.block_type,
       c.raw_content,
       c.contextual_content,
       c.token_count,
       c.injection_flagged,
       ts_rank_cd(c.search_vector, to_tsquery('english', $2)) AS fts_rank
     FROM document_chunks c
     JOIN documents d
       ON d.id = c.document_id
      AND d.user_id = c.user_id
     JOIN document_versions dv
       ON dv.id = d.active_version_id
      AND dv.document_id = d.id
      AND dv.user_id = c.user_id
     WHERE c.user_id = $1
       AND d.deleted_at IS NULL
       AND c.version_id = d.active_version_id
       AND dv.is_active = TRUE
       AND dv.status = 'ready'
       AND c.search_vector @@ to_tsquery('english', $2)
       ${docFilterSql}
     ORDER BY fts_rank DESC, c.chunk_index ASC, c.id ASC
     LIMIT $3`,
    queryParams
  );

  return rows.map((row) => ({
    ...mapBaseChunk(row),
    ftsRank: parseFiniteScore(row.fts_rank, 'fts_rank'),
  }));
}
