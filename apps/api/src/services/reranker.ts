import type {
  RerankableChunk,
  RerankedChunk,
  RerankOptions,
} from '@repo/shared';
import { env } from '../config/env.ts';
import { runRerank } from './onnx-pool.ts';
import { fitPassageToRerankerLimit } from './tokenizer.ts';

export type { RerankableChunk, RerankedChunk, RerankOptions };

/**
 * Scores up to `maxCandidates` (query, chunk) pairs with Xenova/bge-reranker-base:
 * - Enforces the 512-token combined sequence limit via the reranker tokenizer
 * - Validates score count and finiteness (no NaN/Infinity or silent zero fallbacks)
 * - Returns candidates sorted descending by `rerankScore`
 */
export async function rerankChunks<T extends RerankableChunk>(
  query: string,
  chunks: T[],
  options: RerankOptions = {}
): Promise<Array<RerankedChunk<T>>> {
  if (chunks.length === 0) return [];

  const limit = Math.max(1, options.maxCandidates ?? env.RERANK_MAX_CANDIDATES);
  const candidates = chunks.slice(0, limit);

  const boundedPassages = await Promise.all(
    candidates.map((c) => fitPassageToRerankerLimit(query, c.content))
  );

  const scores = await runRerank(query, boundedPassages);

  if (scores.length !== candidates.length) {
    throw new Error(
      `Reranker score count mismatch: expected ${candidates.length}, got ${scores.length}`
    );
  }

  for (let i = 0; i < scores.length; i += 1) {
    if (!Number.isFinite(scores[i])) {
      throw new Error(
        `Invalid reranker score at index ${i}: ${String(scores[i])}`
      );
    }
  }

  return candidates
    .map((chunk, idx) => ({
      ...chunk,
      rerankScore: scores[idx] as number,
    }))
    .sort((a, b) => b.rerankScore - a.rerankScore);
}

/**
 * Calibrated abstention gate (order-independent): abstains when no chunks exist
 * or when the highest cross-encoder reranker score falls below `RERANK_ABSTENTION_THRESHOLD`.
 * Bi-encoder cosine fallback thresholding is handled separately when the reranker is disabled/unavailable.
 */
export function shouldAbstain(
  chunks: Array<{ rerankScore: number; cosineSimilarity?: number }>
): boolean {
  if (chunks.length === 0) return true;
  const maxRerank = Math.max(...chunks.map((c) => c.rerankScore));
  return maxRerank < env.RERANK_ABSTENTION_THRESHOLD;
}
