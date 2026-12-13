import { beforeEach, describe, expect, it, vi } from 'vitest';
import type {
  RetrievedChunkCandidate,
  SummaryDocumentInfo,
} from '@repo/shared';

const {
  mockEnv,
  mockLoggerWarn,
  mockWithTenantDb,
  mockListReadyDocumentsInScope,
  mockSearchVectorCandidates,
  mockSearchFtsCandidates,
  mockEmbedSearchQuery,
  mockRerankChunks,
  mockShouldAbstain,
} = vi.hoisted(() => ({
  mockEnv: {
    MAX_CONTEXT_CHUNKS: 2,
    HYBRID_VECTOR_LIMIT: 30,
    HYBRID_FTS_LIMIT: 30,
    HYBRID_RRF_K: 60,
    RERANK_MAX_CANDIDATES: 25,
    RERANK_ABSTENTION_THRESHOLD: 0.35,
    COSINE_ABSTENTION_THRESHOLD: 0.45,
    EMBEDDING_DIMENSIONS: 768,
    HNSW_ITERATIVE_SCAN: 'strict_order',
    HNSW_MAX_SCAN_TUPLES: 20000,
  },
  mockLoggerWarn: vi.fn(),
  mockWithTenantDb: vi.fn(),
  mockListReadyDocumentsInScope: vi.fn(),
  mockSearchVectorCandidates: vi.fn(),
  mockSearchFtsCandidates: vi.fn(),
  mockEmbedSearchQuery: vi.fn(),
  mockRerankChunks: vi.fn(),
  mockShouldAbstain: vi.fn(),
}));

vi.mock('../../config/env.ts', () => ({ env: mockEnv }));
vi.mock('../../config/logger.ts', () => ({
  logger: { info: vi.fn(), warn: mockLoggerWarn, error: vi.fn() },
}));
vi.mock('../../db/tenant.ts', () => ({ withTenantDb: mockWithTenantDb }));
vi.mock('../../repositories/retrieval.ts', () => ({
  listReadyDocumentsInScope: mockListReadyDocumentsInScope,
  searchVectorCandidates: mockSearchVectorCandidates,
  searchFtsCandidates: mockSearchFtsCandidates,
}));
vi.mock('../../services/embeddings.ts', () => ({
  embedSearchQuery: mockEmbedSearchQuery,
}));
vi.mock('../../services/reranker.ts', () => ({
  rerankChunks: mockRerankChunks,
  shouldAbstain: mockShouldAbstain,
}));

import {
  buildOrTsQuery,
  detectSummaryIntent,
  fuseWithRrf,
  retrieveContext,
  selectContextChunks,
} from '../../services/retrieval.ts';

function makeChunk(
  id: string,
  overrides: Partial<RetrievedChunkCandidate> = {}
): RetrievedChunkCandidate {
  return {
    id,
    documentId: 'doc-1',
    documentTitle: 'Employee Handbook',
    versionId: 'ver-1',
    chunkIndex: 0,
    pageNumber: 1,
    sectionPath: 'Leave Policy',
    blockType: 'text',
    rawContent: `Content for ${id}`,
    contextualContent: `[Document: Employee Handbook | Section: Leave Policy | Page: 1]\nContent for ${id}`,
    tokenCount: 12,
    injectionFlagged: false,
    ...overrides,
  };
}

function makeReadyDoc(
  id: string,
  title: string,
  summary: string | null = 'Concise document summary.'
): SummaryDocumentInfo {
  return {
    id,
    title,
    activeVersionId: `ver-${id}`,
    summary,
    topics: ['Policy'],
  };
}

describe('services/retrieval unit tests', () => {
  const fakeClient = {} as never;

  beforeEach(() => {
    vi.restoreAllMocks();
    vi.resetAllMocks();
    mockWithTenantDb.mockImplementation(
      async (_userId: string, fn: (client: unknown) => Promise<unknown>) =>
        fn(fakeClient)
    );
    mockSearchVectorCandidates.mockResolvedValue([]);
    mockSearchFtsCandidates.mockResolvedValue([]);
  });

  describe('buildOrTsQuery', () => {
    it('strips operators/punctuation, drops stopwords and 1-char tokens, deduplicates, and joins with OR', () => {
      const tsQuery = buildOrTsQuery(
        'What is the Q4 & refund | penalty! (refunds) in a PDF?'
      );
      expect(tsQuery).toBe('q4 | refund | penalty | refunds');
    });

    it('caps tokens at 20 and returns null when only stopwords or punctuation remain', () => {
      expect(buildOrTsQuery('what is the ! & | () ?')).toBeNull();
      expect(buildOrTsQuery('')).toBeNull();

      const words = Array.from({ length: 25 }, (_, i) => `term${i + 1}`).join(' ');
      const capped = buildOrTsQuery(words);
      expect(capped?.split(' | ')).toHaveLength(20);
    });
  });

  describe('detectSummaryIntent', () => {
    it('matches broad document-level summary, overview, TL;DR, and takeaways queries', () => {
      expect(detectSummaryIntent('Summarize')).toBe(true);
      expect(detectSummaryIntent('Please summarize this document.')).toBe(true);
      expect(
        detectSummaryIntent('Can you give me a quick summary of this PDF?')
      ).toBe(true);
      expect(
        detectSummaryIntent('Give me an executive summary of this document')
      ).toBe(true);
      expect(detectSummaryIntent('Overview of my documents')).toBe(true);
      expect(detectSummaryIntent('TL;DR')).toBe(true);
      expect(detectSummaryIntent('What is this document about?')).toBe(true);
      expect(detectSummaryIntent('Key takeaways from this doc?')).toBe(true);
    });

    it('returns false for targeted factual queries, empty strings, and >140 char prompts', () => {
      expect(
        detectSummaryIntent('Summarize the refund penalty in section 4')
      ).toBe(false);
      expect(
        detectSummaryIntent('What does this document say about severance?')
      ).toBe(false);
      expect(
        detectSummaryIntent('What is the cancellation fee in section 4?')
      ).toBe(false);
      expect(detectSummaryIntent('   ')).toBe(false);
      expect(detectSummaryIntent(`summarize ${'a'.repeat(140)}`)).toBe(false);
    });
  });

  describe('fuseWithRrf', () => {
    it('boosts overlapping vector + FTS hits while preserving raw scores without mutating inputs', () => {
      const v1 = makeChunk('c1', { cosineSimilarity: 0.88 });
      const v2 = makeChunk('c2', { cosineSimilarity: 0.85 });
      const f1 = makeChunk('c2', { ftsRank: 0.72 });
      const f2 = makeChunk('c3', { ftsRank: 0.65 });

      const fused = fuseWithRrf([v1, v2], [f1, f2], 60);

      expect(fused.map((c) => c.id)).toEqual(['c2', 'c1', 'c3']);
      expect(fused[0]?.cosineSimilarity).toBe(0.85);
      expect(fused[0]?.ftsRank).toBe(0.72);
      expect(v1.rrfScore).toBeUndefined();
      expect(f1.rrfScore).toBeUndefined();
    });

    it('handles empty FTS or empty vector lists and deterministic tie-breaking', () => {
      const a = makeChunk('b', { cosineSimilarity: 0.7 });
      const b = makeChunk('a', { cosineSimilarity: 0.7 });
      expect(fuseWithRrf([], [a], 60).map((c) => c.id)).toEqual(['b']);
      expect(fuseWithRrf([a], [], 60).map((c) => c.id)).toEqual(['b']);
      expect(fuseWithRrf([a], [b], 60).map((c) => c.id)).toEqual(['a', 'b']);
    });

    it('deduplicates duplicate chunk IDs within the same list and guards invalid k values', () => {
      const c1 = makeChunk('c1', { cosineSimilarity: 0.8 });
      const c2 = makeChunk('c2', { cosineSimilarity: 0.7 });

      const deduped = fuseWithRrf([c1, c1, c2], [c2, c2], 60);
      expect(deduped.map((c) => c.id)).toEqual(['c2', 'c1']);
      // c1 only ranked once in vectorCandidates -> 1 / 61, NOT 1/61 + 1/62
      expect(deduped.find((c) => c.id === 'c1')?.rrfScore).toBeCloseTo(1 / 61, 8);
      // c2 ranked #2 in vector (after dedupe) and #1 in FTS -> 1/62 + 1/61
      expect(deduped.find((c) => c.id === 'c2')?.rrfScore).toBeCloseTo(
        1 / 62 + 1 / 61,
        8
      );

      for (const badK of [Number.NaN, Number.POSITIVE_INFINITY, 0, -5]) {
        const res = fuseWithRrf([c1], [], badK);
        expect(Number.isFinite(res[0]?.rrfScore)).toBe(true);
        expect(res[0]?.rrfScore).toBeCloseTo(1 / (60 + 1), 8);
      }
    });
  });

  describe('retrieveContext', () => {
    it('abstains immediately on empty query without calling DB or ONNX', async () => {
      const result = await retrieveContext({
        userId: 'user-1',
        query: '   ',
      });

      expect(result).toEqual({
        kind: 'abstain',
        reason: 'Query is empty.',
        maxRerankScore: 0,
        maxCosineSimilarity: 0,
      });
      expect(mockWithTenantDb).not.toHaveBeenCalled();
      expect(mockEmbedSearchQuery).not.toHaveBeenCalled();
    });

    it('routes single-doc summary queries without calling embedSearchQuery or rerankChunks', async () => {
      const doc = makeReadyDoc('doc-1', 'Contract', 'Covers SLA and pricing.');
      mockListReadyDocumentsInScope.mockResolvedValueOnce([doc]);

      const result = await retrieveContext({
        userId: 'user-1',
        query: 'What is this document about?',
        documentIds: ['doc-1', 'doc-1'],
      });

      expect(result).toEqual({ kind: 'single_doc_summary', document: doc });
      expect(mockListReadyDocumentsInScope).toHaveBeenCalledWith(
        fakeClient,
        'user-1',
        ['doc-1']
      );
      expect(mockEmbedSearchQuery).not.toHaveBeenCalled();
      expect(mockRerankChunks).not.toHaveBeenCalled();
    });

    it('asks for clarification when multiple ready docs match a summary query', async () => {
      mockListReadyDocumentsInScope.mockResolvedValueOnce([
        makeReadyDoc('doc-1', 'Contract'),
        makeReadyDoc('doc-2', 'Handbook'),
      ]);

      const result = await retrieveContext({
        userId: 'user-1',
        query: 'Summarize my documents',
      });

      expect(result).toEqual({
        kind: 'multi_doc_summary_clarify',
        documents: [
          { id: 'doc-1', title: 'Contract' },
          { id: 'doc-2', title: 'Handbook' },
        ],
      });
      expect(mockEmbedSearchQuery).not.toHaveBeenCalled();
    });

    it('falls through to hybrid retrieval when single summary doc has null or whitespace summary', async () => {
      const docWithoutSummary = makeReadyDoc('doc-1', 'Resume', null);
      const docBlankSummary = makeReadyDoc('doc-1', 'Resume', '   ');
      const chunk = makeChunk('c1', { cosineSimilarity: 0.78 });
      mockListReadyDocumentsInScope
        .mockResolvedValueOnce([docWithoutSummary])
        .mockResolvedValueOnce([docWithoutSummary])
        .mockResolvedValueOnce([docBlankSummary])
        .mockResolvedValueOnce([docBlankSummary]);
      mockEmbedSearchQuery.mockResolvedValue(new Array(768).fill(0.1));
      mockSearchVectorCandidates.mockResolvedValue([chunk]);
      mockRerankChunks.mockResolvedValue([
        { ...chunk, content: chunk.contextualContent, rerankScore: 0.82 },
      ]);
      mockShouldAbstain.mockReturnValue(false);

      const resNull = await retrieveContext({
        userId: 'user-1',
        query: 'Summarize this document',
      });
      const resBlank = await retrieveContext({
        userId: 'user-1',
        query: 'Summarize this document',
      });

      expect(resNull.kind).toBe('context');
      expect(resBlank.kind).toBe('context');
      expect(mockEmbedSearchQuery).toHaveBeenCalledTimes(2);
    });

    it('returns no_ready_documents when scope has zero ready documents', async () => {
      mockEmbedSearchQuery.mockResolvedValueOnce(new Array(768).fill(0.1));
      mockListReadyDocumentsInScope.mockResolvedValueOnce([]);

      const result = await retrieveContext({
        userId: 'user-1',
        query: 'What is the PTO policy?',
      });

      expect(result).toEqual({ kind: 'no_ready_documents' });
      expect(mockSearchVectorCandidates).not.toHaveBeenCalled();
    });

    it('keeps zero DB connections held during embed/rerank, strips temp content, and caps MAX_CONTEXT_CHUNKS', async () => {
      const callOrder: string[] = [];
      const doc = makeReadyDoc('doc-1', 'Policy');
      const c1 = makeChunk('c1', { cosineSimilarity: 0.81 });
      const c2 = makeChunk('c2', { cosineSimilarity: 0.79 });
      const c3 = makeChunk('c3', { cosineSimilarity: 0.75 });

      mockEmbedSearchQuery.mockImplementationOnce(async () => {
        callOrder.push('embed');
        return new Array(768).fill(0.05);
      });
      mockWithTenantDb.mockImplementationOnce(
        async (_userId: string, fn: (client: unknown) => Promise<unknown>) => {
          callOrder.push('db:start');
          const res = await fn(fakeClient);
          callOrder.push('db:end');
          return res;
        }
      );
      mockListReadyDocumentsInScope.mockResolvedValueOnce([doc]);
      mockSearchVectorCandidates.mockResolvedValueOnce([c1, c2, c3]);
      mockSearchFtsCandidates.mockResolvedValueOnce([c2]);
      mockRerankChunks.mockImplementationOnce(
        async (_query: string, items: Array<RetrievedChunkCandidate & { content: string }>) => {
          callOrder.push('rerank');
          return items
            .map((item, i) => ({ ...item, rerankScore: 0.9 - i * 0.1 }))
            .sort((a, b) => b.rerankScore - a.rerankScore);
        }
      );
      mockShouldAbstain.mockReturnValueOnce(false);

      const result = await retrieveContext({
        userId: 'user-1',
        query: 'What is the refund deadline?',
      });

      expect(callOrder).toEqual(['embed', 'db:start', 'db:end', 'rerank']);
      expect(result.kind).toBe('context');
      if (result.kind === 'context') {
        expect(result.rerankerUsed).toBe(true);
        expect(result.chunks).toHaveLength(2);
        expect(
          result.chunks.every(
            (c) => !('content' in (c as unknown as Record<string, unknown>))
          )
        ).toBe(true);
        expect(result.maxRerankScore).toBe(0.9);
      }
      expect(mockSearchVectorCandidates).toHaveBeenCalledWith(fakeClient, {
        userId: 'user-1',
        embedding: expect.any(Array),
        limit: 30,
        documentIds: undefined,
      });
      expect(mockSearchFtsCandidates).toHaveBeenCalledWith(fakeClient, {
        userId: 'user-1',
        tsQuery: 'refund | deadline',
        limit: 30,
        documentIds: undefined,
      });
    });

    it('treats empty documentIds array as all-documents scope and clamps invalid maxContextChunks', async () => {
      const doc = makeReadyDoc('doc-1', 'Policy');
      const chunks = [
        makeChunk('c1', { cosineSimilarity: 0.9, injectionFlagged: true }),
        makeChunk('c2', { cosineSimilarity: 0.85 }),
        makeChunk('c3', { cosineSimilarity: 0.8 }),
      ];

      mockListReadyDocumentsInScope.mockResolvedValue([doc]);
      mockEmbedSearchQuery.mockResolvedValue(new Array(768).fill(0.1));
      mockSearchVectorCandidates.mockResolvedValue(chunks);
      mockRerankChunks.mockImplementation(
        async (
          _q: string,
          items: Array<RetrievedChunkCandidate & { content: string }>
        ) =>
          items.map((item, idx) => ({ ...item, rerankScore: 0.95 - idx * 0.05 }))
      );
      mockShouldAbstain.mockReturnValue(false);

      const result = await retrieveContext({
        userId: 'user-1',
        query: 'refund policy',
        documentIds: [],
        maxContextChunks: 0,
      });

      expect(mockSearchVectorCandidates).toHaveBeenCalledWith(
        fakeClient,
        expect.objectContaining({ documentIds: undefined })
      );
      expect(result.kind).toBe('context');
      if (result.kind === 'context') {
        expect(result.chunks).toHaveLength(2);
        expect(result.chunks[0]?.injectionFlagged).toBe(true);
      }
    });

    it('falls back gracefully to cosine similarity when reranker throws or times out and propagates DB errors', async () => {
      const doc = makeReadyDoc('doc-1', 'Policy');
      const chunkB = makeChunk('b', { cosineSimilarity: 0.6 });
      const chunkA = makeChunk('a', { cosineSimilarity: 0.6 });

      mockListReadyDocumentsInScope.mockResolvedValue([doc]);
      mockEmbedSearchQuery.mockResolvedValue(new Array(768).fill(0.1));
      // Equal cosine (0.6) and equal RRF rank (#1 vector vs #1 FTS) -> deterministic id tie-break ('a' before 'b')
      mockSearchVectorCandidates.mockResolvedValueOnce([chunkB]);
      mockSearchFtsCandidates.mockResolvedValueOnce([chunkA]);
      mockRerankChunks.mockRejectedValueOnce(new Error('ONNX worker timeout'));

      const fallbackRes = await retrieveContext({
        userId: 'user-1',
        query: 'termination notice',
      });

      expect(mockLoggerWarn).toHaveBeenCalled();
      expect(fallbackRes.kind).toBe('context');
      if (fallbackRes.kind === 'context') {
        expect(fallbackRes.rerankerUsed).toBe(false);
        expect(fallbackRes.chunks.map((c) => c.id)).toEqual(['a', 'b']);
      }

      mockSearchVectorCandidates.mockRejectedValueOnce(new Error('DB connection lost'));
      await expect(
        retrieveContext({ userId: 'user-1', query: 'termination notice' })
      ).rejects.toThrow('DB connection lost');
    });

    it('abstains when reranker gate triggers and supports cosine fallback path', async () => {
      const doc = makeReadyDoc('doc-1', 'Policy');
      const lowCosine = makeChunk('c1', { cosineSimilarity: 0.31 });
      const highCosine = makeChunk('c2', { cosineSimilarity: 0.72 });

      mockListReadyDocumentsInScope.mockResolvedValue([doc]);
      mockEmbedSearchQuery.mockResolvedValue(new Array(768).fill(0.1));

      // Reranker abstention
      mockSearchVectorCandidates.mockResolvedValueOnce([lowCosine]);
      mockSearchFtsCandidates.mockResolvedValueOnce([]);
      mockRerankChunks.mockResolvedValueOnce([
        { ...lowCosine, content: lowCosine.contextualContent, rerankScore: 0.12 },
      ]);
      mockShouldAbstain.mockReturnValueOnce(true);

      const rerankAbstain = await retrieveContext({
        userId: 'user-1',
        query: 'unrelated mars rover telemetry',
      });
      expect(rerankAbstain).toEqual({
        kind: 'abstain',
        reason: 'Retrieved passages did not meet confidence thresholds.',
        maxRerankScore: 0.12,
        maxCosineSimilarity: 0.31,
        scopeDocCount: 1,
      });

      // Cosine fallback abstention (< 0.45)
      mockSearchVectorCandidates.mockResolvedValueOnce([lowCosine]);
      mockSearchFtsCandidates.mockResolvedValueOnce([]);
      const cosineAbstain = await retrieveContext({
        userId: 'user-1',
        query: 'unrelated mars rover telemetry',
        useReranker: false,
      });
      expect(cosineAbstain).toEqual({
        kind: 'abstain',
        reason: 'Retrieved passages fell below cosine similarity threshold.',
        maxRerankScore: 0,
        maxCosineSimilarity: 0.31,
        scopeDocCount: 1,
      });

      // Cosine fallback success (>= 0.45) & skips FTS when stopword-only query returns null tsQuery
      mockSearchVectorCandidates.mockResolvedValueOnce([lowCosine, highCosine]);
      const cosineOk = await retrieveContext({
        userId: 'user-1',
        query: 'what is it?',
        useReranker: false,
      });
      expect(mockSearchFtsCandidates).toHaveBeenCalledTimes(2);
      expect(cosineOk.kind).toBe('context');
      if (cosineOk.kind === 'context') {
        expect(cosineOk.rerankerUsed).toBe(false);
        expect(cosineOk.chunks[0]?.id).toBe('c2');
        expect(cosineOk.maxCosineSimilarity).toBe(0.72);
      }
    });

    it('selectContextChunks diversifies across documents and prunes low-confidence noise chunks', () => {
      const candidates = [
        { documentId: 'doc-a', id: 'a1', rerankScore: 0.99 },
        { documentId: 'doc-a', id: 'a2', rerankScore: 0.88 },
        { documentId: 'doc-a', id: 'a3', rerankScore: 0.81 },
        { documentId: 'doc-a', id: 'a4', rerankScore: 0.51 },
        { documentId: 'doc-b', id: 'b1', rerankScore: 0.46 },
        { documentId: 'doc-c', id: 'c1', rerankScore: 0.002 },
      ];

      // Diversified selection picks at most 2 from doc-a in pass 1, includes doc-b, prunes c1 (< 0.05)
      const selected = selectContextChunks(candidates, 4);
      expect(selected.map((c) => c.id)).toEqual(['a1', 'a2', 'b1', 'a3']);

      // When only 1 chunk is relevant above noise floor, returns just 1 chunk instead of padding noise
      const singleHit = selectContextChunks(
        [
          { documentId: 'doc-a', id: 'a1', rerankScore: 0.92 },
          { documentId: 'doc-b', id: 'b1', rerankScore: 0.01 },
          { documentId: 'doc-c', id: 'c1', rerankScore: 0.003 },
        ],
        6
      );
      expect(singleHit.map((c) => c.id)).toEqual(['a1']);
    });
  });

  describe('repositories/retrieval validation & limit guards', () => {
    it('rejects empty/non-finite embeddings and clamps NaN, Infinity, zero, and negative limits', async () => {
      const repo = await vi.importActual<
        typeof import('../../repositories/retrieval.ts')
      >('../../repositories/retrieval.ts');

      const mockQuery = vi.fn().mockResolvedValue({ rows: [] });
      const client = { query: mockQuery } as never;

      await expect(
        repo.searchVectorCandidates(client, {
          userId: 'user-1',
          embedding: [],
          limit: 10,
        })
      ).rejects.toThrow('Vector search requires a finite 768-dim embedding (got 0)');

      await expect(
        repo.searchVectorCandidates(client, {
          userId: 'user-1',
          embedding: [0.1, Number.NaN],
          limit: 10,
        })
      ).rejects.toThrow('Vector search requires a finite 768-dim embedding (got 2)');

      await expect(
        repo.searchVectorCandidates(client, {
          userId: 'user-1',
          embedding: new Array(768).fill(0.1),
          limit: 10,
          documentIds: ['not-a-uuid'],
        })
      ).rejects.toMatchObject({
        statusCode: 400,
        code: 'INVALID_DOCUMENT_ID',
      });

      const validEmbedding = new Array(768).fill(0.1);
      await repo.searchVectorCandidates(client, {
        userId: 'user-1',
        embedding: validEmbedding,
        limit: Number.NaN,
      });
      const vecSqlCall = mockQuery.mock.calls[1];
      expect(vecSqlCall?.[1]?.[2]).toBe(30);

      await repo.searchFtsCandidates(client, {
        userId: 'user-1',
        tsQuery: 'refund',
        limit: 0,
      });
      expect(mockQuery.mock.calls[2]?.[1]?.[2]).toBe(1);

      await repo.searchFtsCandidates(client, {
        userId: 'user-1',
        tsQuery: 'refund',
        limit: Number.POSITIVE_INFINITY,
      });
      expect(mockQuery.mock.calls[3]?.[1]?.[2]).toBe(30);
    });
  });
});
