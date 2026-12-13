import { act, cleanup, renderHook } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { CitationItem, DecisionTrace } from '@repo/shared';
import { useChatStream } from '../useChatStream';

function makeSseStream(chunks: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  return new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(encoder.encode(chunk));
      }
      controller.close();
    },
  });
}

const sampleCitation: CitationItem = {
  index: 1,
  documentId: 'doc-1',
  documentTitle: 'Annual Report',
  versionId: 'ver-1',
  pageNumber: 2,
  sectionPath: 'Revenue',
  excerpt: 'Q4 revenue grew 24% to $42M.',
  injectionFlagged: false,
  sourceDeleted: false,
};

const sampleTrace: DecisionTrace = {
  outcome: 'answered',
  scopeDocCount: 1,
  chunksRetrieved: 2,
  chunksCited: 1,
  rerankerUsed: true,
  topRelevanceScore: 0.92,
  verification: {
    status: 'verified',
    nliEnabled: true,
    flaggedClaims: [],
  },
};

describe('useChatStream', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
  });

  it('streams delta, citations, and done events and passes donePayload to onDone', async () => {
    const sseBody = makeSseStream([
      'event: delta\ndata: {"type":"delta","delta":"Q4 revenue "}\n\n',
      'event: delta\ndata: {"type":"delta","delta":"was $42M [1]."}\n\n',
      `event: citations\ndata: ${JSON.stringify({ type: 'citations', citations: [sampleCitation] })}\n\n`,
      `event: done\ndata: ${JSON.stringify({
        type: 'done',
        status: 'completed',
        content: 'Q4 revenue was $42M [1].',
        citations: [sampleCitation],
        abstained: false,
        sourceDeleted: false,
        unverified: false,
        contradictsSource: false,
        isAutoSummary: false,
        decisionTrace: sampleTrace,
      })}\n\ndata: [DONE]\n\n`,
    ]);

    const fetchMock = vi.fn().mockResolvedValue(
      new Response(sseBody, {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream' },
      })
    );
    vi.stubGlobal('fetch', fetchMock);

    const onDone = vi.fn();
    const { result } = renderHook(() => useChatStream());

    await act(async () => {
      await result.current.sendMessage({
        conversationId: 'conv-1',
        question: 'What was Q4 revenue?',
        documentIds: ['doc-1'],
        onDone,
      });
    });

    expect(result.current.error).toBeNull();
    expect(result.current.streaming).toBe(false);
    expect(result.current.messages).toHaveLength(2);
    expect(result.current.messages[0]?.role).toBe('user');
    expect(result.current.messages[0]?.content).toBe('What was Q4 revenue?');
    expect(result.current.messages[1]).toMatchObject({
      role: 'assistant',
      content: 'Q4 revenue was $42M [1].',
      citations: [sampleCitation],
      abstained: false,
      sourceDeleted: false,
      unverified: false,
      contradictsSource: false,
      decisionTrace: sampleTrace,
    });
    expect(onDone).toHaveBeenCalledWith(
      expect.objectContaining({
        type: 'done',
        status: 'completed',
        sourceDeleted: false,
      })
    );
  });

  it('handles abstained event by setting abstained true and clearing citations', async () => {
    const sseBody = makeSseStream([
      `event: abstained\ndata: ${JSON.stringify({
        type: 'abstained',
        content: 'I do not have enough information in the provided documents.',
        abstained: true,
        citations: [],
        verificationReason: 'Low retrieval similarity',
        decisionTrace: {
          ...sampleTrace,
          outcome: 'abstained',
          abstentionReason: 'Low retrieval similarity',
        },
      })}\n\n`,
    ]);

    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(sseBody, {
          status: 200,
          headers: { 'Content-Type': 'text/event-stream' },
        })
      )
    );

    const { result } = renderHook(() => useChatStream());

    await act(async () => {
      await result.current.sendMessage({
        conversationId: 'conv-1',
        question: 'What is the CEO personal address?',
      });
    });

    expect(result.current.messages[1]).toMatchObject({
      abstained: true,
      content: 'I do not have enough information in the provided documents.',
      citations: [],
      verificationReason: 'Low retrieval similarity',
      decisionTrace: expect.objectContaining({
        outcome: 'abstained',
        abstentionReason: 'Low retrieval similarity',
      }),
    });
  });

  it('applies mid-stream sourceDeleted correction from done event and notifies onDone', async () => {
    const redaction =
      'The source document for this answer was deleted before the response could be finalized.';
    const sseBody = makeSseStream([
      'event: delta\ndata: {"type":"delta","delta":"Draft answer before redaction"}\n\n',
      `event: citations\ndata: ${JSON.stringify({ type: 'citations', citations: [sampleCitation] })}\n\n`,
      `event: done\ndata: ${JSON.stringify({
        type: 'done',
        status: 'completed',
        content: redaction,
        citations: [],
        abstained: false,
        sourceDeleted: true,
        unverified: false,
        contradictsSource: false,
        decisionTrace: null,
      })}\n\ndata: [DONE]\n\n`,
    ]);

    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(sseBody, {
          status: 200,
          headers: { 'Content-Type': 'text/event-stream' },
        })
      )
    );

    const onDone = vi.fn();
    const { result } = renderHook(() => useChatStream());

    await act(async () => {
      await result.current.sendMessage({
        conversationId: 'conv-1',
        question: 'Summarize Q4',
        onDone,
      });
    });

    expect(result.current.messages[1]).toMatchObject({
      content: redaction,
      citations: [],
      sourceDeleted: true,
      decisionTrace: null,
    });
    expect(onDone).toHaveBeenCalledWith(
      expect.objectContaining({
        sourceDeleted: true,
      })
    );
  });

  it('retains partial text and marks unverified on mid-stream error event', async () => {
    const sseBody = makeSseStream([
      'event: delta\ndata: {"type":"delta","delta":"Partial verified text "}\n\n',
      `event: error\ndata: ${JSON.stringify({
        type: 'error',
        error: 'LLM provider timed out mid-stream',
      })}\n\n`,
    ]);

    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(sseBody, {
          status: 200,
          headers: { 'Content-Type': 'text/event-stream' },
        })
      )
    );

    const { result } = renderHook(() => useChatStream());

    await act(async () => {
      await result.current.sendMessage({
        conversationId: 'conv-1',
        question: 'Explain Q4',
      });
    });

    expect(result.current.error).toBe('LLM provider timed out mid-stream');
    expect(result.current.messages).toHaveLength(2);
    expect(result.current.messages[1]).toMatchObject({
      content: 'Partial verified text ',
      unverified: true,
      verificationReason: 'Response was interrupted before completion',
    });
  });

  it('rolls back both optimistic user and assistant messages on HTTP 429', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            error: 'Daily message quota exceeded',
            code: 'MESSAGE_QUOTA_EXCEEDED',
          }),
          {
            status: 429,
            headers: { 'Content-Type': 'application/json' },
          }
        )
      )
    );

    const { result } = renderHook(() => useChatStream());

    await act(async () => {
      await result.current.sendMessage({
        conversationId: 'conv-1',
        question: 'Another question',
      });
    });

    expect(result.current.error).toBe('Daily message quota exceeded');
    expect(result.current.messages).toHaveLength(0);
    expect(result.current.streaming).toBe(false);
  });

  it('invokes onUnauthorized and rolls back optimistic messages on HTTP 401', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            error: 'Authentication required',
            code: 'AUTH_REQUIRED',
          }),
          {
            status: 401,
            headers: { 'Content-Type': 'application/json' },
          }
        )
      )
    );

    const onUnauthorized = vi.fn();
    const { result } = renderHook(() => useChatStream());

    await act(async () => {
      await result.current.sendMessage({
        conversationId: 'conv-1',
        question: 'Hello?',
        onUnauthorized,
      });
    });

    expect(onUnauthorized).toHaveBeenCalledTimes(1);
    expect(result.current.error).toBe('Authentication required');
    expect(result.current.messages).toHaveLength(0);
  });

  it('removes both placeholders when aborted before any output arrives', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn((_url, init?: RequestInit) => {
        return new Promise<Response>((_resolve, reject) => {
          init?.signal?.addEventListener('abort', () => {
            reject(new DOMException('The operation was aborted', 'AbortError'));
          });
        });
      })
    );

    const { result } = renderHook(() => useChatStream());

    let pending!: Promise<void>;
    act(() => {
      pending = result.current.sendMessage({
        conversationId: 'conv-1',
        question: 'Cancelled before first token',
      });
    });

    expect(result.current.messages).toHaveLength(2);

    await act(async () => {
      result.current.stopStreaming();
      await pending;
    });

    expect(result.current.error).toBeNull();
    expect(result.current.streaming).toBe(false);
    expect(result.current.messages).toHaveLength(0);
  });

  it('marks partial assistant output unverified when aborted mid-stream', async () => {
    const encoder = new TextEncoder();

    vi.stubGlobal(
      'fetch',
      vi.fn(async (_url: string, init?: RequestInit) => {
        const sseBody = new ReadableStream<Uint8Array>({
          start(streamController) {
            streamController.enqueue(
              encoder.encode(
                'event: delta\ndata: {"type":"delta","delta":"Halfway answer"}\n\n'
              )
            );
            init?.signal?.addEventListener('abort', () => {
              streamController.error(
                new DOMException('The operation was aborted', 'AbortError')
              );
            });
          },
        });
        return new Response(sseBody, {
          status: 200,
          headers: { 'Content-Type': 'text/event-stream' },
        });
      })
    );

    const { result } = renderHook(() => useChatStream());

    let pending!: Promise<void>;
    act(() => {
      pending = result.current.sendMessage({
        conversationId: 'conv-1',
        question: 'Long question',
      });
    });

    await act(async () => {
      await new Promise((r) => setTimeout(r, 20));
      result.current.stopStreaming();
      await pending;
    });

    expect(result.current.error).toBeNull();
    expect(result.current.messages).toHaveLength(2);
    expect(result.current.messages[1]).toMatchObject({
      content: 'Halfway answer',
      unverified: true,
      verificationReason: 'Generation stopped before completion',
    });
  });

  it('clears stream error with clearError', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ error: 'Rate limit exceeded' }), {
          status: 429,
          headers: { 'Content-Type': 'application/json' },
        })
      )
    );

    const { result } = renderHook(() => useChatStream());

    await act(async () => {
      await result.current.sendMessage({
        conversationId: 'conv-1',
        question: 'Test',
      });
    });

    expect(result.current.error).toBe('Rate limit exceeded');

    act(() => {
      result.current.clearError();
    });

    expect(result.current.error).toBeNull();
  });
});
