import { EventEmitter } from 'node:events';
import type { Request, Response } from 'express';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { RankedContextChunk } from '@repo/shared';

const {
  mockLogger,
  mockWithTenantDb,
  mockGetRecentActiveConversationTurns,
  mockInsertConversationMessage,
  mockTouchConversation,
  mockIncrementDailyMessageUsage,
  mockRewriteFollowUpQuery,
  mockRetrieveContext,
  mockStreamVerifiedRagAnswer,
} = vi.hoisted(() => ({
  mockLogger: {
    info: vi.fn(),
    warn: vi.fn(),
    error: vi.fn(),
  },
  mockWithTenantDb: vi.fn(),
  mockGetRecentActiveConversationTurns: vi.fn(),
  mockInsertConversationMessage: vi.fn(),
  mockTouchConversation: vi.fn(),
  mockIncrementDailyMessageUsage: vi.fn(),
  mockRewriteFollowUpQuery: vi.fn(),
  mockRetrieveContext: vi.fn(),
  mockStreamVerifiedRagAnswer: vi.fn(),
}));

vi.mock('../../config/logger.ts', () => ({ logger: mockLogger }));
vi.mock('../../db/tenant.ts', () => ({
  withTenantDb: mockWithTenantDb,
}));
vi.mock('../../repositories/conversation.ts', () => ({
  getRecentActiveConversationTurns: mockGetRecentActiveConversationTurns,
  insertConversationMessage: mockInsertConversationMessage,
  touchConversation: mockTouchConversation,
  incrementDailyMessageUsage: mockIncrementDailyMessageUsage,
}));
vi.mock('../../prompts/rag.ts', async () => {
  const actual =
    await vi.importActual<typeof import('../../prompts/rag.ts')>(
      '../../prompts/rag.ts'
    );
  return {
    ...actual,
    rewriteFollowUpQuery: mockRewriteFollowUpQuery,
  };
});
vi.mock('../../services/retrieval.ts', () => ({
  retrieveContext: mockRetrieveContext,
}));
vi.mock('../../services/rag.ts', async () => {
  const actual =
    await vi.importActual<typeof import('../../services/rag.ts')>(
      '../../services/rag.ts'
    );
  return {
    ...actual,
    streamVerifiedRagAnswer: mockStreamVerifiedRagAnswer,
  };
});

import { chatHandler } from '../../controllers/chat.ts';

function createMockSseRes(hooks?: {
  onDoneWrite?: () => void;
  onEnd?: () => void;
}) {
  const emitter = new EventEmitter() as EventEmitter & {
    statusCode: number;
    headers: Record<string, string>;
    chunks: string[];
    writableEnded: boolean;
    destroyed: boolean;
    status: (code: number) => typeof emitter;
    setHeader: (name: string, val: string) => void;
    flushHeaders: ReturnType<typeof vi.fn>;
    write: ReturnType<typeof vi.fn>;
    end: ReturnType<typeof vi.fn>;
  };

  emitter.statusCode = 200;
  emitter.headers = {};
  emitter.chunks = [];
  emitter.writableEnded = false;
  emitter.destroyed = false;
  emitter.status = vi.fn((code: number) => {
    emitter.statusCode = code;
    return emitter;
  });
  emitter.setHeader = vi.fn((name: string, val: string) => {
    emitter.headers[name.toLowerCase()] = val;
  });
  emitter.flushHeaders = vi.fn();
  emitter.write = vi.fn((chunk: string) => {
    if (chunk.includes('event: done')) {
      hooks?.onDoneWrite?.();
    }
    emitter.chunks.push(chunk);
    return true;
  });
  emitter.end = vi.fn(() => {
    hooks?.onEnd?.();
    emitter.writableEnded = true;
    return emitter;
  });

  return emitter as unknown as Response &
    EventEmitter & {
      chunks: string[];
      headers: Record<string, string>;
      destroyed: boolean;
      flushHeaders: ReturnType<typeof vi.fn>;
      write: ReturnType<typeof vi.fn>;
      end: ReturnType<typeof vi.fn>;
    };
}

function makeChunk(overrides: Partial<RankedContextChunk> = {}): RankedContextChunk {
  return {
    id: 'chunk-1',
    documentId: '11111111-1111-4111-8111-111111111111',
    documentTitle: 'Refund Policy',
    versionId: '22222222-2222-4222-8222-222222222222',
    chunkIndex: 0,
    pageNumber: 2,
    sectionPath: 'Returns',
    blockType: 'text',
    rawContent: 'Refunds are issued within 30 days.',
    contextualContent: '[Document: Refund Policy]\nRefunds are issued within 30 days.',
    tokenCount: 8,
    injectionFlagged: false,
    cosineSimilarity: 0.85,
    rerankScore: 0.9,
    ...overrides,
  };
}

describe('controllers/chat unit tests', () => {
  const userId = 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa';
  const convId = 'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb';

  let mockClient: { query: ReturnType<typeof vi.fn> };

  beforeEach(() => {
    vi.restoreAllMocks();
    vi.resetAllMocks();

    mockClient = {
      query: vi.fn(),
    };
    mockWithTenantDb.mockImplementation(
      async (_uid: string, fn: (c: typeof mockClient) => Promise<unknown>) =>
        fn(mockClient)
    );
    mockGetRecentActiveConversationTurns.mockResolvedValue([]);
    mockRewriteFollowUpQuery.mockImplementation((q: string) => Promise.resolve(q));
    mockInsertConversationMessage.mockResolvedValue({});
    mockTouchConversation.mockResolvedValue(undefined);
    mockIncrementDailyMessageUsage.mockResolvedValue(1);
  });

  it('rejects unauthenticated requests with 401 AUTH_REQUIRED and missing conversations with 404 before SSE headers', async () => {
    const res1 = createMockSseRes();
    await expect(
      chatHandler({ params: { id: convId }, body: { question: 'Hi' } } as unknown as Request, res1)
    ).rejects.toMatchObject({ statusCode: 401, code: 'AUTH_REQUIRED' });
    expect(res1.flushHeaders).not.toHaveBeenCalled();

    mockClient.query.mockResolvedValueOnce({ rows: [] });
    const res2 = createMockSseRes();
    await expect(
      chatHandler(
        {
          user: { id: userId, email: 'a@example.com', createdAt: '2026-01-01T00:00:00.000Z' },
          params: { id: convId },
          body: { question: 'Hi' },
        } as unknown as Request,
        res2
      )
    ).rejects.toMatchObject({ statusCode: 404, code: 'CONVERSATION_NOT_FOUND' });
    expect(res2.flushHeaders).not.toHaveBeenCalled();
  });

  it('emits terminal done on all branches, keeps clarify non-auto-summary, and runs Phase 3 before done', async () => {
    const req = {
      user: { id: userId, email: 'a@example.com', createdAt: '2026-01-01T00:00:00.000Z' },
      params: { id: convId },
      body: { question: 'Summarize this document' },
    } as unknown as Request;

    // 1. single_doc_summary — track exact order between insertConversationMessage and res.write('event: done')
    const eventsOrder: string[] = [];
    mockClient.query.mockResolvedValueOnce({ rows: [{ id: convId }] });
    mockRetrieveContext.mockResolvedValueOnce({
      kind: 'single_doc_summary',
      document: {
        id: '11111111-1111-4111-8111-111111111111',
        title: 'Employee Handbook',
        activeVersionId: '22222222-2222-4222-8222-222222222222',
        summary: 'Covers PTO and expense rules.',
        topics: ['PTO', 'Expenses'],
      },
    });
    mockClient.query.mockResolvedValueOnce({ rows: [] });
    mockInsertConversationMessage.mockImplementation(async () => {
      eventsOrder.push('db_insert');
      return {};
    });

    const resSummary = createMockSseRes({
      onDoneWrite: () => eventsOrder.push('sse_done'),
      onEnd: () => eventsOrder.push('sse_end'),
    });

    await chatHandler(req, resSummary);

    const summaryOut = resSummary.chunks.join('');
    expect(summaryOut).toContain('event: delta');
    expect(summaryOut).toContain('"isAutoSummary":true');
    expect(summaryOut).toContain('event: done');
    expect(summaryOut).toContain('"status":"completed"');
    expect(summaryOut).toContain('"outcome":"auto_summary"');
    expect(summaryOut).toContain('data: [DONE]');
    expect(eventsOrder).toEqual(['db_insert', 'db_insert', 'sse_done', 'sse_end']);

    // 2. multi_doc_summary_clarify has isAutoSummary: false and emits done
    mockClient.query.mockResolvedValueOnce({ rows: [{ id: convId }] });
    mockRetrieveContext.mockResolvedValueOnce({
      kind: 'multi_doc_summary_clarify',
      documents: [
        { id: 'd1', title: 'Doc A' },
        { id: 'd2', title: 'Doc B' },
      ],
    });
    const resClarify = createMockSseRes();
    await chatHandler(req, resClarify);
    const clarifyOut = resClarify.chunks.join('');
    expect(clarifyOut).toContain('"isAutoSummary":false');
    expect(clarifyOut).toContain('event: done');

    // 3. abstain emits both abstained and done
    mockClient.query.mockResolvedValueOnce({ rows: [{ id: convId }] });
    mockRetrieveContext.mockResolvedValueOnce({
      kind: 'abstain',
      reason: 'Below threshold',
      maxRerankScore: 0.1,
      maxCosineSimilarity: 0.2,
    });
    const resAbstain = createMockSseRes();
    await chatHandler(req, resAbstain);
    const abstainOut = resAbstain.chunks.join('');
    expect(abstainOut).toContain('event: abstained');
    expect(abstainOut).toContain('event: done');
    expect(abstainOut).toContain('"status":"completed"');

    // 4. topic-specific retrieval abstention formats requested topic
    const topicReq = {
      user: { id: userId, email: 'a@example.com', createdAt: '2026-01-01T00:00:00.000Z' },
      params: { id: convId },
      body: { question: 'Is there any discussion about ViralLens?' },
    } as unknown as Request;
    mockClient.query.mockResolvedValueOnce({ rows: [{ id: convId }] });
    mockRetrieveContext.mockResolvedValueOnce({
      kind: 'abstain',
      reason: 'Below threshold',
      maxRerankScore: 0.1,
      maxCosineSimilarity: 0.2,
    });
    const resTopicAbstain = createMockSseRes();
    await chatHandler(topicReq, resTopicAbstain);
    const topicAbstainOut = resTopicAbstain.chunks.join('');
    expect(topicAbstainOut).toContain('event: abstained');
    expect(topicAbstainOut).toContain(
      "I couldn't find any mention of ViralLens in your uploaded documents."
    );
  });

  it('emits error (not done) if Phase 3 persistence fails after streaming', async () => {
    const req = {
      user: { id: userId, email: 'a@example.com', createdAt: '2026-01-01T00:00:00.000Z' },
      params: { id: convId },
      body: { question: 'Hello?' },
    } as unknown as Request;

    mockClient.query.mockResolvedValueOnce({ rows: [{ id: convId }] });
    mockRetrieveContext.mockResolvedValueOnce({ kind: 'no_ready_documents' });
    mockInsertConversationMessage.mockRejectedValueOnce(new Error('DB write error'));

    const res = createMockSseRes();
    await chatHandler(req, res);

    const output = res.chunks.join('');
    expect(output).toContain('event: error');
    expect(output).toContain('"status":"failed"');
    expect(output).not.toContain('event: done');
    expect(output).not.toContain('data: [DONE]');
  });

  it('scrubs mid-stream deleted documents in DB and broadcasts correction done event', async () => {
    const docId = '11111111-1111-4111-8111-111111111111';
    const chunk = makeChunk({ documentId: docId });
    const req = {
      user: { id: userId, email: 'a@example.com', createdAt: '2026-01-01T00:00:00.000Z' },
      params: { id: convId },
      body: { question: 'What is the refund window?' },
    } as unknown as Request;

    mockClient.query
      .mockResolvedValueOnce({ rows: [{ id: convId }] }) // Phase 1 ownership
      .mockResolvedValueOnce({ rows: [{ id: docId }] }); // Phase 3 mid-stream deleted doc

    mockRetrieveContext.mockResolvedValueOnce({
      kind: 'context',
      chunks: [chunk],
      rerankerUsed: true,
      maxRerankScore: 0.9,
      maxCosineSimilarity: 0.85,
    });

    // Even if citedDocumentIds omitted docId, collectReferencedDocumentIds derives it from citations!
    mockStreamVerifiedRagAnswer.mockImplementationOnce(async ({ onUnit }) => {
      await onUnit?.({
        text: 'Refunds take 30 days. [1]',
        citedIndices: [1],
        unverified: false,
        contradictsSource: false,
        reason: null,
        verificationStatus: 'verified',
      });
      return {
        content: 'Refunds take 30 days. [1]',
        citations: [
          {
            index: 1,
            documentId: docId,
            documentTitle: 'Refund Policy',
            versionId: chunk.versionId,
            pageNumber: 2,
            sectionPath: 'Returns',
            excerpt: chunk.rawContent,
            injectionFlagged: false,
            sourceDeleted: false,
          },
        ],
        citedDocumentIds: [],
        abstained: false,
        unverified: false,
        contradictsSource: false,
        verificationReason: null,
        isAutoSummary: false,
      };
    });

    const res = createMockSseRes();
    await chatHandler(req, res);

    const sseOutput = res.chunks.join('');
    expect(sseOutput).toContain('event: done');
    expect(sseOutput).toContain('"sourceDeleted":true');
    expect(sseOutput).toContain('"decisionTrace":null');
    expect(sseOutput).toContain('[Answer removed because a source document was deleted]');

    expect(mockInsertConversationMessage).toHaveBeenLastCalledWith(
      mockClient,
      expect.objectContaining({
        role: 'assistant',
        sourceDeleted: true,
        decisionTrace: null,
        content: '[Answer removed because a source document was deleted]',
        citedDocumentIds: [],
        citations: [
          expect.objectContaining({
            sourceDeleted: true,
            documentTitle: 'Deleted document',
            excerpt: '[Source deleted]',
          }),
        ],
      })
    );
  });

  it('respects SSE write backpressure (drain) and guards against destroyed sockets', async () => {
    const req = {
      user: { id: userId, email: 'a@example.com', createdAt: '2026-01-01T00:00:00.000Z' },
      params: { id: convId },
      body: { question: 'Hello?' },
    } as unknown as Request;

    // 1. Backpressure test: write returns false once, then emits 'drain'
    mockClient.query.mockResolvedValueOnce({ rows: [{ id: convId }] });
    mockRetrieveContext.mockResolvedValueOnce({ kind: 'no_ready_documents' });

    const resDrain = createMockSseRes();
    let writeCalls = 0;
    resDrain.write = vi.fn((chunk: string) => {
      resDrain.chunks.push(chunk);
      writeCalls += 1;
      if (writeCalls === 1) {
        setTimeout(() => resDrain.emit('drain'), 5);
        return false;
      }
      return true;
    });

    await chatHandler(req, resDrain);
    expect(resDrain.chunks.join('')).toContain('event: done');
    expect(resDrain.writableEnded).toBe(true);

    // 2. Destroyed socket test: skips further writes safely
    mockClient.query.mockResolvedValueOnce({ rows: [{ id: convId }] });
    mockRetrieveContext.mockImplementationOnce(async () => {
      resDestroyed.destroyed = true;
      return { kind: 'no_ready_documents' };
    });

    const resDestroyed = createMockSseRes();
    await chatHandler(req, resDestroyed);
    expect(resDestroyed.write).not.toHaveBeenCalled();
    expect(mockInsertConversationMessage).toHaveBeenCalledTimes(2); // only from backpressure test
  });

  it('emits SSE error event with failed status when retrieval throws after headers flush', async () => {
    const req = {
      user: { id: userId, email: 'a@example.com', createdAt: '2026-01-01T00:00:00.000Z' },
      params: { id: convId },
      body: { question: 'What is the refund window?' },
    } as unknown as Request;

    mockClient.query.mockResolvedValueOnce({ rows: [{ id: convId }] });
    mockRetrieveContext.mockRejectedValueOnce(new Error('Vector index offline'));

    const res = createMockSseRes();
    await chatHandler(req, res);

    expect(res.flushHeaders).toHaveBeenCalledTimes(1);
    const out = res.chunks.join('');
    expect(out).toContain('event: error');
    expect(out).toContain('"status":"failed"');
    expect(mockInsertConversationMessage).not.toHaveBeenCalled();
  });
});
