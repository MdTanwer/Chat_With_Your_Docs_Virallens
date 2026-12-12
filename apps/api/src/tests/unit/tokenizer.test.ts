import { beforeEach, describe, expect, it, vi } from 'vitest';

const { mockEnv, mockHfEnv, mockFromPretrained } = vi.hoisted(() => ({
  mockEnv: {
    EMBEDDING_MODEL: 'Xenova/bge-base-en-v1.5',
    RERANKER_MODEL: 'Xenova/bge-reranker-base',
    RERANKER_MAX_TOKENS: 512,
    HF_CACHE_DIR: '/tmp/hf-cache' as string | undefined,
  },
  mockHfEnv: {
    cacheDir: undefined as string | undefined,
  },
  mockFromPretrained: vi.fn(),
}));

vi.mock('../../config/env.ts', () => ({ env: mockEnv }));
vi.mock('@huggingface/transformers', () => ({
  AutoTokenizer: {
    from_pretrained: mockFromPretrained,
  },
  env: mockHfEnv,
}));

function createFakeTokenizer() {
  return {
    encode: vi.fn((text: string) =>
      text ? text.trim().split(/\s+/).map((_, idx) => idx + 1) : []
    ),
    decode: vi.fn((ids: number[]) => ids.map((id) => `t${id}`).join(' ')),
  };
}

describe('services/tokenizer unit tests', () => {
  beforeEach(() => {
    vi.resetModules();
    vi.restoreAllMocks();
    vi.resetAllMocks();
    mockHfEnv.cacheDir = undefined;
    mockEnv.HF_CACHE_DIR = '/tmp/hf-cache';
    mockEnv.RERANKER_MAX_TOKENS = 512;
  });

  it('countBgeTokens returns 0 for empty or whitespace-only text without loading tokenizer', async () => {
    const { countBgeTokens } = await import('../../services/tokenizer.ts');

    expect(await countBgeTokens('')).toBe(0);
    expect(await countBgeTokens('   \n\t  ')).toBe(0);
    expect(mockFromPretrained).not.toHaveBeenCalled();
  });

  it('countBgeTokens configures HF_CACHE_DIR, caches tokenizer singleton, and disables special tokens', async () => {
    const fakeTokenizer = createFakeTokenizer();
    mockFromPretrained.mockResolvedValue(fakeTokenizer);

    const { countBgeTokens } = await import('../../services/tokenizer.ts');

    expect(await countBgeTokens('hello world token')).toBe(3);
    expect(await countBgeTokens('second call')).toBe(2);

    expect(mockHfEnv.cacheDir).toBe('/tmp/hf-cache');
    expect(mockFromPretrained).toHaveBeenCalledTimes(1);
    expect(mockFromPretrained).toHaveBeenCalledWith('Xenova/bge-base-en-v1.5');
    expect(fakeTokenizer.encode).toHaveBeenCalledWith('hello world token', {
      add_special_tokens: false,
    });
  });

  it('resets cached tokenizer promise on load failure so retries succeed', async () => {
    const fakeTokenizer = createFakeTokenizer();
    mockFromPretrained
      .mockRejectedValueOnce(new Error('transient download failure'))
      .mockResolvedValueOnce(fakeTokenizer);

    const { getBgeTokenizer, getRerankerTokenizer } = await import(
      '../../services/tokenizer.ts'
    );

    await expect(getBgeTokenizer()).rejects.toThrow(
      'transient download failure'
    );
    await expect(getBgeTokenizer()).resolves.toBe(fakeTokenizer);
    expect(mockFromPretrained).toHaveBeenCalledTimes(2);

    mockFromPretrained.mockRejectedValueOnce(new Error('reranker fail'));
    await expect(getRerankerTokenizer()).rejects.toThrow('reranker fail');
    mockFromPretrained.mockResolvedValueOnce(fakeTokenizer);
    await expect(getRerankerTokenizer()).resolves.toBe(fakeTokenizer);
  });

  it('fitPassageToRerankerLimit returns passage untouched at exact 512 boundary (including 3 special tokens)', async () => {
    const fakeTokenizer = createFakeTokenizer();
    mockFromPretrained.mockResolvedValue(fakeTokenizer);

    const { fitPassageToRerankerLimit } = await import(
      '../../services/tokenizer.ts'
    );

    const query = Array.from({ length: 9 }, (_, i) => `q${i}`).join(' ');
    // 512 - 9 query - 3 special tokens = 500 allowed passage tokens
    const exactPassage = Array.from({ length: 500 }, (_, i) => `p${i}`).join(' ');

    const result = await fitPassageToRerankerLimit(query, exactPassage);
    expect(result).toBe(exactPassage);
    expect(fakeTokenizer.decode).not.toHaveBeenCalled();
  });

  it('fitPassageToRerankerLimit truncates excess passage tokens and throws if query exceeds limit', async () => {
    const fakeTokenizer = createFakeTokenizer();
    mockFromPretrained.mockResolvedValue(fakeTokenizer);

    const { fitPassageToRerankerLimit } = await import(
      '../../services/tokenizer.ts'
    );

    const query = Array.from({ length: 9 }, (_, i) => `q${i}`).join(' ');
    // 9 query + 501 passage + 3 special = 513 (> 512), so truncates to 500 tokens
    const overPassage = Array.from({ length: 501 }, (_, i) => `p${i}`).join(' ');

    const truncated = await fitPassageToRerankerLimit(query, overPassage);
    expect(fakeTokenizer.decode).toHaveBeenCalledTimes(1);
    const decodedIds = fakeTokenizer.decode.mock.calls[0]?.[0] as number[];
    expect(decodedIds).toHaveLength(500);
    expect(fakeTokenizer.decode).toHaveBeenCalledWith(decodedIds, {
      skip_special_tokens: true,
    });
    expect(truncated.split(' ')).toHaveLength(500);

    // 509 query + 3 special tokens = 512 -> availableForPassage === 0 -> throws
    const giantQuery = Array.from({ length: 509 }, (_, i) => `q${i}`).join(' ');
    await expect(fitPassageToRerankerLimit(giantQuery, 'text')).rejects.toThrow(
      'Query exceeds reranker token limit (509 tokens >= 512)'
    );
  });
});
