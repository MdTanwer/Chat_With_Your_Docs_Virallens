import type {
  RankedContextChunk,
  RetrievalOutcome,
  RetrieveContextOptions,
  RetrievedChunkCandidate,
} from '@repo/shared';
import { env } from '../config/env.ts';
import { logger } from '../config/logger.ts';
import { withTenantDb } from '../db/tenant.ts';
import {
  listReadyDocumentsInScope,
  searchFtsCandidates,
  searchVectorCandidates,
} from '../repositories/retrieval.ts';
import { embedSearchQuery } from './embeddings.ts';
import { rerankChunks, shouldAbstain } from './reranker.ts';

const MAX_TSQUERY_TOKENS = 20;
const MAX_SUMMARY_INTENT_CHARS = 140;
const MIN_CONTEXT_RERANK_SCORE = 0.05;
const MAX_CHUNKS_PER_DOC_PRIMARY = 2;

const ENGLISH_STOPWORDS = new Set([
  'a', 'an', 'and', 'are', 'as', 'at', 'be', 'been', 'being', 'by', 'can',
  'could', 'did', 'do', 'does', 'for', 'from', 'had', 'has', 'have', 'he',
  'her', 'here', 'hers', 'him', 'his', 'how', 'i', 'if', 'in', 'into', 'is',
  'it', 'its', 'me', 'my', 'no', 'not', 'of', 'on', 'or', 'our', 'ours',
  'pdf', 'please', 'she', 'should', 'so', 'some', 'such', 'tell', 'than',
  'that', 'the', 'their', 'theirs', 'them', 'then', 'there', 'these', 'they',
  'this', 'those', 'to', 'too', 'us', 'was', 'we', 'were', 'what', 'when',
  'where', 'which', 'who', 'whom', 'why', 'will', 'with', 'would', 'you',
  'your', 'yours',
]);

const SUMMARY_INTENT_PATTERNS: RegExp[] = [
  /^(?:(?:please|can\s+you|could\s+you)\s+)?(?:summarize|summarise)(?:\s+(?:this|the|my|these|all))?(?:\s+(?:document|documents|doc|docs|pdf|pdfs|file|files))?[.!?]*$/i,
  /^(?:(?:please|can\s+you|could\s+you)\s+)?(?:give\s+me\s+(?:a|an)\s+|provide\s+(?:a|an)\s+|what\s+is\s+the\s+)?(?:brief\s+|quick\s+|short\s+|high[- ]level\s+|executive\s+)?(?:summary|overview|tl;?dr)(?:\s+(?:of|for)\s+(?:this|the|my|these|all)(?:\s+(?:document|documents|doc|docs|pdf|pdfs|file|files))?)?[.!?]*$/i,
  /^tl;?dr[.!?]*$/i,
  /^what\s+(?:is|are)\s+(?:this|the|these|my)\s+(?:document|documents|doc|docs|pdf|pdfs|file|files)\s+about\??$/i,
  /^(?:what\s+are\s+the\s+)?(?:main|key)\s+(?:takeaways|points)(?:\s+(?:from|of|in)\s+(?:this|the|these|my)\s+(?:document|documents|doc|docs|pdf|pdfs|file|files))?\??$/i,
];

/**
 * Strips tsquery operators and English stopwords from raw user input, returning
 * an OR-joined `to_tsquery('english', ...)` expression or `null` if no usable tokens remain.
 */
export function buildOrTsQuery(rawQuery: string): string | null {
  const normalized = rawQuery.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
  if (!normalized) return null;

  const seen = new Set<string>();
  const tokens: string[] = [];

  for (const token of normalized.split(/\s+/)) {
    if (token.length < 2 || ENGLISH_STOPWORDS.has(token) || seen.has(token)) {
      continue;
    }
    seen.add(token);
    tokens.push(token);
    if (tokens.length >= MAX_TSQUERY_TOKENS) {
      break;
    }
  }

  return tokens.length > 0 ? tokens.join(' | ') : null;
}

/**
 * Detects broad document-level overview/summary requests while letting specific
 * topic or section questions (e.g., "summarize the refund penalty in section 4")
 * fall through to hybrid retrieval.
 */
export function detectSummaryIntent(query: string): boolean {
  const normalized = query.trim().replace(/\s+/g, ' ');
  if (!normalized || normalized.length > MAX_SUMMARY_INTENT_CHARS) {
    return false;
  }
  return SUMMARY_INTENT_PATTERNS.some((pattern) => pattern.test(normalized));
}

/**
 * Combines vector and full-text candidate lists using Reciprocal Rank Fusion (RRF)
 * for ranking while preserving raw `cosineSimilarity` and `ftsRank` for abstention checks.
 */
export function fuseWithRrf(
  vectorCandidates: RetrievedChunkCandidate[],
  ftsCandidates: RetrievedChunkCandidate[],
  k = env.HYBRID_RRF_K
): RetrievedChunkCandidate[] {
  const safeK = Number.isFinite(k) && k >= 1 ? k : env.HYBRID_RRF_K;
  const merged = new Map<string, RetrievedChunkCandidate>();
  const seenVectorIds = new Set<string>();
  const seenFtsIds = new Set<string>();

  let vectorRank = 0;
  for (const candidate of vectorCandidates) {
    if (seenVectorIds.has(candidate.id)) continue;
    seenVectorIds.add(candidate.id);
    vectorRank += 1;
    const score = 1 / (safeK + vectorRank);
    merged.set(candidate.id, { ...candidate, rrfScore: score });
  }

  let ftsRank = 0;
  for (const candidate of ftsCandidates) {
    if (seenFtsIds.has(candidate.id)) continue;
    seenFtsIds.add(candidate.id);
    ftsRank += 1;
    const score = 1 / (safeK + ftsRank);
    const existing = merged.get(candidate.id);
    if (existing) {
      existing.rrfScore = (existing.rrfScore ?? 0) + score;
      if (candidate.ftsRank !== undefined) {
        existing.ftsRank = candidate.ftsRank;
      }
      continue;
    }
    merged.set(candidate.id, { ...candidate, rrfScore: score });
  }

  return Array.from(merged.values()).sort((a, b) => {
    const rrfDiff = (b.rrfScore ?? 0) - (a.rrfScore ?? 0);
    if (rrfDiff !== 0) return rrfDiff;
    const cosDiff = (b.cosineSimilarity ?? -1) - (a.cosineSimilarity ?? -1);
    if (cosDiff !== 0) return cosDiff;
    return a.id.localeCompare(b.id);
  });
}

/**
 * Selects high-signal, document-diversified context chunks from reranked candidates:
 * - Always retains the top-1 reranked chunk once abstention gating passes.
 * - Caps chunks per document in pass 1 (`MAX_CHUNKS_PER_DOC_PRIMARY`) so a single verbose
 *   document cannot crowd out matching passages from other documents on comparison queries.
 * - Prunes low-relevance tail noise below `MIN_CONTEXT_RERANK_SCORE` to improve context precision.
 */
export function selectContextChunks<
  T extends { documentId: string; rerankScore: number },
>(reranked: T[], maxChunks: number): T[] {
  if (reranked.length === 0 || maxChunks <= 0) return [];

  const selected: T[] = [];
  const selectedIdx = new Set<number>();
  const perDocCount = new Map<string, number>();

  for (let i = 0; i < reranked.length && selected.length < maxChunks; i += 1) {
    const chunk = reranked[i];
    if (!chunk) continue;
    if (i > 0 && chunk.rerankScore < MIN_CONTEXT_RERANK_SCORE) {
      break;
    }
    const docCount = perDocCount.get(chunk.documentId) ?? 0;
    if (docCount >= MAX_CHUNKS_PER_DOC_PRIMARY) {
      continue;
    }
    selected.push(chunk);
    selectedIdx.add(i);
    perDocCount.set(chunk.documentId, docCount + 1);
  }

  // Pass 2: if slots remain and high-confidence chunks (>= 0.10) exist from the same doc, include them.
  for (let i = 0; i < reranked.length && selected.length < maxChunks; i += 1) {
    if (selectedIdx.has(i)) continue;
    const chunk = reranked[i];
    if (!chunk || chunk.rerankScore < 0.1) break;
    selected.push(chunk);
    selectedIdx.add(i);
  }

  return selected;
}

function normalizeDocumentIds(documentIds?: string[]): string[] | undefined {
  if (!documentIds || documentIds.length === 0) return undefined;
  const unique = Array.from(
    new Set(documentIds.map((id) => id.trim()).filter(Boolean))
  );
  return unique.length > 0 ? unique : undefined;
}

/**
 * Pool-safe RAG retrieval orchestrator:
 * 1. Short DB check for broad summary-intent routing (when applicable)
 * 2. Zero-DB-hold query embedding via ONNX worker pool
 * 3. Short DB transaction for filtered hybrid search (vector iterative HNSW + OR English FTS)
 * 4. Outside-DB RRF fusion, ONNX cross-encoder reranking (or cosine fallback), and abstention gating
 */
export async function retrieveContext(
  options: RetrieveContextOptions
): Promise<RetrievalOutcome> {
  const trimmedQuery = options.query.trim();
  const documentIds = normalizeDocumentIds(options.documentIds);
  const rawMax = options.maxContextChunks ?? env.MAX_CONTEXT_CHUNKS;
  const maxContextChunks =
    Number.isFinite(rawMax) && rawMax >= 1
      ? Math.floor(rawMax)
      : env.MAX_CONTEXT_CHUNKS;
  const useReranker = options.useReranker ?? true;

  if (!trimmedQuery) {
    return {
      kind: 'abstain',
      reason: 'Query is empty.',
      maxRerankScore: 0,
      maxCosineSimilarity: 0,
    };
  }

  if (detectSummaryIntent(trimmedQuery)) {
    const readyDocs = await withTenantDb(options.userId, (client) =>
      listReadyDocumentsInScope(client, options.userId, documentIds)
    );

    if (readyDocs.length === 0) {
      return { kind: 'no_ready_documents' };
    }
    if (readyDocs.length > 1) {
      return {
        kind: 'multi_doc_summary_clarify',
        documents: readyDocs.map((d) => ({ id: d.id, title: d.title })),
      };
    }
    const singleDoc = readyDocs[0];
    if (singleDoc && singleDoc.summary?.trim()) {
      return {
        kind: 'single_doc_summary',
        document: singleDoc,
      };
    }
  }

  const queryEmbedding = await embedSearchQuery(trimmedQuery);
  const tsQuery = buildOrTsQuery(trimmedQuery);

  const { readyDocCount, vectorRows, ftsRows } = await withTenantDb(
    options.userId,
    async (client) => {
      const readyDocs = await listReadyDocumentsInScope(
        client,
        options.userId,
        documentIds
      );
      if (readyDocs.length === 0) {
        return {
          readyDocCount: 0,
          vectorRows: [] as RetrievedChunkCandidate[],
          ftsRows: [] as RetrievedChunkCandidate[],
        };
      }

      const vec = await searchVectorCandidates(client, {
        userId: options.userId,
        embedding: queryEmbedding,
        limit: env.HYBRID_VECTOR_LIMIT,
        documentIds,
      });

      const fts = tsQuery
        ? await searchFtsCandidates(client, {
            userId: options.userId,
            tsQuery,
            limit: env.HYBRID_FTS_LIMIT,
            documentIds,
          })
        : [];

      return { readyDocCount: readyDocs.length, vectorRows: vec, ftsRows: fts };
    }
  );

  if (readyDocCount === 0) {
    return { kind: 'no_ready_documents' };
  }

  const fused = fuseWithRrf(vectorRows, ftsRows, env.HYBRID_RRF_K);
  if (fused.length === 0) {
    return {
      kind: 'abstain',
      reason: 'No matching passages found in your documents.',
      maxRerankScore: 0,
      maxCosineSimilarity: 0,
      scopeDocCount: readyDocCount,
    };
  }

  if (useReranker) {
    try {
      const reranked = await rerankChunks(
        trimmedQuery,
        fused.map((c) => ({ ...c, content: c.contextualContent })),
        { maxCandidates: env.RERANK_MAX_CANDIDATES }
      );

      const maxRerankScore =
        reranked.length > 0
          ? Math.max(...reranked.map((c) => c.rerankScore))
          : 0;
      const maxCosineSimilarity =
        reranked.length > 0
          ? Math.max(...reranked.map((c) => c.cosineSimilarity ?? 0))
          : 0;

      if (shouldAbstain(reranked)) {
        return {
          kind: 'abstain',
          reason: 'Retrieved passages did not meet confidence thresholds.',
          maxRerankScore,
          maxCosineSimilarity,
          scopeDocCount: readyDocCount,
        };
      }

      const chunks: RankedContextChunk[] = selectContextChunks(
        reranked,
        maxContextChunks
      ).map(({ content: _content, ...chunk }) => chunk);

      return {
        kind: 'context',
        chunks,
        rerankerUsed: true,
        maxRerankScore,
        maxCosineSimilarity,
        scopeDocCount: readyDocCount,
      };
    } catch (err) {
      logger.warn(
        { err },
        'Cross-encoder reranker failed; falling back to cosine similarity'
      );
    }
  }

  const sortedByCosine = [...fused].sort((a, b) => {
    const cosDiff = (b.cosineSimilarity ?? 0) - (a.cosineSimilarity ?? 0);
    if (cosDiff !== 0) return cosDiff;
    const rrfDiff = (b.rrfScore ?? 0) - (a.rrfScore ?? 0);
    if (rrfDiff !== 0) return rrfDiff;
    return a.id.localeCompare(b.id);
  });

  const maxCosineSimilarity =
    sortedByCosine.length > 0
      ? Math.max(...sortedByCosine.map((c) => c.cosineSimilarity ?? 0))
      : 0;

  if (maxCosineSimilarity < env.COSINE_ABSTENTION_THRESHOLD) {
    return {
      kind: 'abstain',
      reason: 'Retrieved passages fell below cosine similarity threshold.',
      maxRerankScore: 0,
      maxCosineSimilarity,
      scopeDocCount: readyDocCount,
    };
  }

  const chunks: RankedContextChunk[] = sortedByCosine
    .slice(0, maxContextChunks)
    .map((c) => ({
      ...c,
      rerankScore: c.cosineSimilarity ?? 0,
    }));

  return {
    kind: 'context',
    chunks,
    rerankerUsed: false,
    maxRerankScore: 0,
    maxCosineSimilarity,
    scopeDocCount: readyDocCount,
  };
}
