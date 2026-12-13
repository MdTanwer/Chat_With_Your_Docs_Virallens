import { beforeEach, describe, expect, it, vi } from 'vitest';

const {
  mockEnv,
  mockQuery,
  mockRunEmbed,
  mockRunRerank,
  mockFitPassageToRerankerLimit,
  mockCountBgeTokens,
  mockCreateCompletion,
  mockOpenAIConstructor,
  mockGetIdTokenClient,
} = vi.hoisted(() => ({
  mockEnv: {
    EMBEDDING_MODEL: 'Xenova/bge-base-en-v1.5',
    EMBEDDING_DIMENSIONS: 768,
    RERANK_MAX_CANDIDATES: 25,
    RERANKER_MAX_TOKENS: 512,
    RERANK_ABSTENTION_THRESHOLD: 0.2,
    COSINE_ABSTENTION_THRESHOLD: 0.45,
    LLM_BASE_URL: 'http://127.0.0.1:11434/v1',
    LLM_AUTH_MODE: 'api-key' as 'api-key' | 'gcp-iam',
    LLM_API_KEY: 'ollama',
    LLM_MODEL: 'qwen2.5:1.5b',
    LLM_TIMEOUT_MS: 120_000,
    LLM_MAX_TOKENS: 1024,
  },
  mockQuery: vi.fn(),
  mockRunEmbed: vi.fn(),
  mockRunRerank: vi.fn(),
  mockFitPassageToRerankerLimit: vi.fn(),
  mockCountBgeTokens: vi.fn(),
  mockCreateCompletion: vi.fn(),
  mockOpenAIConstructor: vi.fn(),
  mockGetIdTokenClient: vi.fn(),
}));

vi.mock('../../config/env.ts', () => ({ env: mockEnv }));
vi.mock('../../db/pool.ts', () => ({
  appPool: { query: mockQuery },
}));
vi.mock('../../services/onnx-pool.ts', () => ({
  runEmbed: mockRunEmbed,
  runRerank: mockRunRerank,
  runNli: vi.fn(),
}));
vi.mock('../../services/tokenizer.ts', () => ({
  fitPassageToRerankerLimit: mockFitPassageToRerankerLimit,
  countBgeTokens: mockCountBgeTokens,
}));
vi.mock('openai', () => ({
  default: class MockOpenAI {
    chat = { completions: { create: mockCreateCompletion } };
    constructor(opts: unknown) {
      mockOpenAIConstructor(opts);
    }
  },
}));
vi.mock('google-auth-library', () => ({
  GoogleAuth: class MockGoogleAuth {
    getIdTokenClient = mockGetIdTokenClient;
  },
}));

import {
  assertEmbeddingModelConsistency,
  BGE_QUERY_PREFIX,
  embedDocumentChunks,
  embedSearchQuery,
} from '../../services/embeddings.ts';
import { generateCompletion, streamCompletion } from '../../services/llm.ts';
import { rerankChunks, shouldAbstain } from '../../services/reranker.ts';

describe('AI services unit tests', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.resetAllMocks();
    mockFitPassageToRerankerLimit.mockImplementation(
      async (_q: string, p: string) => p
    );
    mockCountBgeTokens.mockImplementation(
      async (t: string) => t.split(/\s+/).length
    );
    mockEnv.LLM_AUTH_MODE = 'api-key';
    mockEnv.LLM_BASE_URL = 'http://127.0.0.1:11434/v1';
    mockEnv.LLM_API_KEY = 'ollama';
    mockEnv.LLM_MODEL = 'qwen2.5:1.5b';
    mockEnv.LLM_TIMEOUT_MS = 120_000;
    mockEnv.LLM_MAX_TOKENS = 1024;
  });

  describe('embeddings.ts', () => {
    it('embedDocumentChunks embeds without BGE prefix and validates 768 dimensions', async () => {
      const vec = new Array(768).fill(0.01);
      mockRunEmbed.mockResolvedValue([vec]);

      const result = await embedDocumentChunks(['chunk text']);

      expect(mockRunEmbed).toHaveBeenCalledWith(['chunk text']);
      expect(result).toEqual([vec]);
    });

    it('embedSearchQuery prepends BGE_QUERY_PREFIX and rejects dimension mismatch', async () => {
      const vec = new Array(768).fill(0.02);
      mockRunEmbed.mockResolvedValueOnce([vec]);

      const queryVec = await embedSearchQuery('revenue growth');
      expect(mockRunEmbed).toHaveBeenCalledWith([
        `${BGE_QUERY_PREFIX}revenue growth`,
      ]);
      expect(queryVec).toHaveLength(768);

      mockRunEmbed.mockResolvedValueOnce([[0.1, 0.2]]);
      await expect(embedSearchQuery('bad dims')).rejects.toThrow(
        'Embedding dimension mismatch: expected 768, got 2'
      );
    });

    it('assertEmbeddingModelConsistency passes on match and throws on DB mismatch', async () => {
      mockQuery.mockResolvedValueOnce({
        rows: [{ embedding_model: 'Xenova/bge-base-en-v1.5' }],
      });
      await expect(assertEmbeddingModelConsistency()).resolves.toBeUndefined();

      mockQuery.mockResolvedValueOnce({
        rows: [{ embedding_model: 'some-other-model' }],
      });
      await expect(assertEmbeddingModelConsistency()).rejects.toThrow(
        'Embedding model mismatch in DB'
      );
    });

    it('embedDocumentChunks short-circuits [] and batches >8 chunks with onProgress callbacks', async () => {
      expect(await embedDocumentChunks([])).toEqual([]);
      expect(mockRunEmbed).not.toHaveBeenCalled();

      // <= 8 chunks with callback: single runEmbed call
      const smallVecs = Array.from({ length: 3 }, (_, i) => new Array(768).fill(i));
      mockRunEmbed.mockResolvedValueOnce(smallVecs);
      const smallProgress = vi.fn();
      expect(await embedDocumentChunks(['a', 'b', 'c'], smallProgress)).toEqual(
        smallVecs
      );
      expect(mockRunEmbed).toHaveBeenCalledTimes(1);
      expect(smallProgress).toHaveBeenCalledWith(3, 3);

      // 18 chunks -> batches of 8, 8, 2
      mockRunEmbed.mockClear();
      const texts = Array.from({ length: 18 }, (_, i) => `chunk-${i}`);
      const makeVecs = (n: number, offset: number) =>
        Array.from({ length: n }, (_, i) => new Array(768).fill(offset + i));
      mockRunEmbed
        .mockResolvedValueOnce(makeVecs(8, 0))
        .mockResolvedValueOnce(makeVecs(8, 8))
        .mockResolvedValueOnce(makeVecs(2, 16));

      const progressCalls: Array<[number, number]> = [];
      const result = await embedDocumentChunks(texts, (done, total) => {
        progressCalls.push([done, total]);
      });

      expect(mockRunEmbed).toHaveBeenCalledTimes(3);
      expect(result).toHaveLength(18);
      expect(result[0]?.[0]).toBe(0);
      expect(result[17]?.[0]).toBe(17);
      expect(progressCalls).toEqual([
        [8, 18],
        [16, 18],
        [18, 18],
      ]);
    });
  });

  describe('reranker.ts', () => {
    it('rerankChunks scores passages and sorts descending by rerankScore', async () => {
      mockRunRerank.mockResolvedValue([0.2, 0.9, 0.5]);

      const ranked = await rerankChunks('query', [
        { id: 'a', content: 'low' },
        { id: 'b', content: 'high' },
        { id: 'c', content: 'mid' },
      ]);

      expect(ranked.map((r) => r.id)).toEqual(['b', 'c', 'a']);
      expect(ranked[0]?.rerankScore).toBe(0.9);
    });

    it('enforces candidate limit and rejects mismatched or non-finite reranker scores', async () => {
      mockRunRerank.mockResolvedValueOnce([0.8, 0.4]);
      const limited = await rerankChunks(
        'query',
        [
          { id: '1', content: 'one' },
          { id: '2', content: 'two' },
          { id: '3', content: 'three' },
        ],
        { maxCandidates: 2 }
      );
      expect(limited).toHaveLength(2);
      expect(mockRunRerank).toHaveBeenCalledWith('query', ['one', 'two']);

      mockRunRerank.mockResolvedValueOnce([0.8]);
      await expect(
        rerankChunks('query', [
          { id: '1', content: 'one' },
          { id: '2', content: 'two' },
        ])
      ).rejects.toThrow('Reranker score count mismatch: expected 2, got 1');

      mockRunRerank.mockResolvedValueOnce([0.8, Number.NaN]);
      await expect(
        rerankChunks('query', [
          { id: '1', content: 'one' },
          { id: '2', content: 'two' },
        ])
      ).rejects.toThrow('Invalid reranker score at index 1');
    });

    it('shouldAbstain is order-independent and treats cross-encoder rerankScore as authoritative', () => {
      expect(shouldAbstain([])).toBe(true);
      expect(
        shouldAbstain([{ rerankScore: 0.15, cosineSimilarity: 0.3 }])
      ).toBe(true);
      // Even if lowest score is first (unsorted), max rerankScore 0.8 prevents abstention
      expect(
        shouldAbstain([
          { rerankScore: 0.1, cosineSimilarity: 0.1 },
          { rerankScore: 0.8, cosineSimilarity: 0.2 },
        ])
      ).toBe(false);
      // High bi-encoder cosine similarity must NOT rescue a low cross-encoder score (false-friend protection)
      expect(
        shouldAbstain([{ rerankScore: 0.15, cosineSimilarity: 0.85 }])
      ).toBe(true);
      // Exact reranker threshold boundary (0.20) does NOT abstain; 0.199 abstains
      expect(
        shouldAbstain([{ rerankScore: 0.2, cosineSimilarity: 0.0 }])
      ).toBe(false);
      expect(
        shouldAbstain([{ rerankScore: 0.199, cosineSimilarity: 0.9 }])
      ).toBe(true);
    });

    it('rerankChunks short-circuits [], forwards truncated passages, and rejects Infinity scores', async () => {
      expect(await rerankChunks('query', [])).toEqual([]);
      expect(mockFitPassageToRerankerLimit).not.toHaveBeenCalled();
      expect(mockRunRerank).not.toHaveBeenCalled();

      mockFitPassageToRerankerLimit.mockResolvedValueOnce('truncated passage');
      mockRunRerank.mockResolvedValueOnce([0.77]);
      const ranked = await rerankChunks('query', [{ content: 'very long passage' }]);
      expect(mockRunRerank).toHaveBeenCalledWith('query', ['truncated passage']);
      expect(ranked[0]?.rerankScore).toBe(0.77);

      mockFitPassageToRerankerLimit.mockResolvedValueOnce('p');
      mockRunRerank.mockResolvedValueOnce([Number.POSITIVE_INFINITY]);
      await expect(rerankChunks('query', [{ content: 'p' }])).rejects.toThrow(
        'Invalid reranker score at index 0'
      );
    });
  });

  describe('llm.ts', () => {
    it('generateCompletion uses api-key in local mode and returns text', async () => {
      mockCreateCompletion.mockResolvedValue({
        choices: [{ message: { content: 'Answer [1]' } }],
      });

      const out = await generateCompletion([
        { role: 'user', content: 'Hello' },
      ]);

      expect(out).toBe('Answer [1]');
      expect(mockOpenAIConstructor).toHaveBeenCalledWith(
        expect.objectContaining({
          baseURL: 'http://127.0.0.1:11434/v1',
          apiKey: 'ollama',
        })
      );
    });

    it('streamCompletion uses GCP IAM OIDC token and disables Qwen3 thinking mode', async () => {
      mockEnv.LLM_AUTH_MODE = 'gcp-iam';
      mockEnv.LLM_BASE_URL = 'https://chatdocs-vllm-abc.a.run.app/v1';
      mockEnv.LLM_MODEL = 'Qwen/Qwen3-8B';

      mockGetIdTokenClient.mockResolvedValue({
        getRequestHeaders: async () =>
          new Headers({ Authorization: 'Bearer oidc-jwt-token' }),
      });

      mockCreateCompletion.mockResolvedValue(
        (async function* () {
          yield { choices: [{ delta: { content: 'Hello ' } }] };
          yield { choices: [{ delta: { content: 'world' } }] };
        })()
      );

      const parts: string[] = [];
      for await (const delta of streamCompletion([
        { role: 'user', content: 'Hi' },
      ])) {
        parts.push(delta);
      }

      expect(parts).toEqual(['Hello ', 'world']);
      expect(mockGetIdTokenClient).toHaveBeenCalledWith(
        'https://chatdocs-vllm-abc.a.run.app'
      );
      expect(mockOpenAIConstructor).toHaveBeenCalledWith(
        expect.objectContaining({
          baseURL: 'https://chatdocs-vllm-abc.a.run.app/v1',
          apiKey: 'oidc-jwt-token',
        })
      );
      expect(mockCreateCompletion).toHaveBeenCalledWith(
        expect.objectContaining({
          model: 'Qwen/Qwen3-8B',
          stream: true,
          extra_body: { chat_template_kwargs: { enable_thinking: false } },
        }),
        expect.any(Object)
      );
    });

    it('uses reasoning_effort=none and omits extra_body for local Ollama qwen3 models', async () => {
      mockEnv.LLM_AUTH_MODE = 'api-key';
      mockEnv.LLM_BASE_URL = 'http://127.0.0.1:11434/v1';
      mockEnv.LLM_MODEL = 'qwen3:4b';

      mockCreateCompletion.mockResolvedValueOnce({
        choices: [{ message: { content: 'Direct answer [1]' } }],
      });
      const out = await generateCompletion([
        { role: 'user', content: 'Question?' },
      ]);
      expect(out).toBe('Direct answer [1]');

      const genPayload = mockCreateCompletion.mock.calls[0]?.[0] as Record<
        string,
        unknown
      >;
      expect(genPayload.model).toBe('qwen3:4b');
      expect(genPayload.reasoning_effort).toBe('none');
      expect(genPayload.extra_body).toBeUndefined();

      mockCreateCompletion.mockResolvedValueOnce(
        (async function* () {
          yield { choices: [{ delta: { content: 'Streamed' } }] };
        })()
      );
      const parts: string[] = [];
      for await (const delta of streamCompletion([
        { role: 'user', content: 'Stream?' },
      ])) {
        parts.push(delta);
      }
      expect(parts).toEqual(['Streamed']);

      const streamPayload = mockCreateCompletion.mock.calls[1]?.[0] as Record<
        string,
        unknown
      >;
      expect(streamPayload.model).toBe('qwen3:4b');
      expect(streamPayload.stream).toBe(true);
      expect(streamPayload.reasoning_effort).toBe('none');
      expect(streamPayload.extra_body).toBeUndefined();
    });

    it('forwards custom LlmCallOptions (timeoutMs, maxRetries, jsonMode, signal), omits Qwen extra_body for non-Qwen models, and skips empty stream deltas', async () => {
      mockEnv.LLM_MODEL = 'llama3.2:3b';
      const controller = new AbortController();
      mockCreateCompletion.mockResolvedValueOnce({
        choices: [{ message: { content: '{"ok":true}' } }],
      });

      const jsonOut = await generateCompletion(
        [{ role: 'user', content: 'JSON?' }],
        {
          maxTokens: 250,
          temperature: 0.1,
          timeoutMs: 30_000,
          maxRetries: 0,
          jsonMode: true,
          signal: controller.signal,
        }
      );

      expect(jsonOut).toBe('{"ok":true}');
      expect(mockOpenAIConstructor).toHaveBeenCalledWith(
        expect.objectContaining({
          timeout: 30_000,
          maxRetries: 0,
        })
      );
      const createPayload = mockCreateCompletion.mock.calls[0]?.[0] as Record<
        string,
        unknown
      >;
      expect(createPayload.response_format).toEqual({ type: 'json_object' });
      expect(createPayload.max_tokens).toBe(250);
      expect(createPayload.temperature).toBe(0.1);
      expect(createPayload.extra_body).toBeUndefined();
      expect(mockCreateCompletion.mock.calls[0]?.[1]).toEqual({
        signal: controller.signal,
      });

      // Stream filters out empty / null delta chunks
      mockCreateCompletion.mockResolvedValueOnce(
        (async function* () {
          yield { choices: [{ delta: { content: '' } }] };
          yield { choices: [{ delta: { content: null } }] };
          yield { choices: [{ delta: { content: 'clean' } }] };
        })()
      );
      const streamed: string[] = [];
      for await (const part of streamCompletion([
        { role: 'user', content: 'hi' },
      ])) {
        streamed.push(part);
      }
      expect(streamed).toEqual(['clean']);
    });

    it('throws when gcp-iam auth fails to return a Bearer OIDC token', async () => {
      mockEnv.LLM_AUTH_MODE = 'gcp-iam';
      mockEnv.LLM_BASE_URL = 'https://chatdocs-vllm-abc.a.run.app/v1';
      mockGetIdTokenClient.mockResolvedValueOnce({
        getRequestHeaders: async () => new Headers(),
      });

      await expect(
        generateCompletion([{ role: 'user', content: 'Hi' }])
      ).rejects.toThrow(
        'Failed to obtain GCP IAM OIDC token for Cloud Run vLLM'
      );
    });
  });
});
