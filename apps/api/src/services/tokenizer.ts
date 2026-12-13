import { AutoTokenizer, env as hfEnv } from '@huggingface/transformers';
import { env } from '../config/env.ts';

type TokenizerInstance = Awaited<ReturnType<typeof AutoTokenizer.from_pretrained>>;

let bgeTokenizerPromise: Promise<TokenizerInstance> | undefined;
let rerankerTokenizerPromise: Promise<TokenizerInstance> | undefined;
let nliTokenizerPromise: Promise<TokenizerInstance> | undefined;

function loadTokenizer(modelId: string): Promise<TokenizerInstance> {
  if (env.HF_CACHE_DIR) {
    hfEnv.cacheDir = env.HF_CACHE_DIR;
  }
  return AutoTokenizer.from_pretrained(modelId);
}

/** Lazily loads and caches the Hugging Face BGE tokenizer (Xenova/bge-base-en-v1.5). */
export function getBgeTokenizer(): Promise<TokenizerInstance> {
  if (!bgeTokenizerPromise) {
    bgeTokenizerPromise = loadTokenizer(env.EMBEDDING_MODEL).catch((err) => {
      bgeTokenizerPromise = undefined;
      throw err;
    });
  }
  return bgeTokenizerPromise;
}

/** Lazily loads and caches the cross-encoder reranker tokenizer (Xenova/bge-reranker-base). */
export function getRerankerTokenizer(): Promise<TokenizerInstance> {
  if (!rerankerTokenizerPromise) {
    rerankerTokenizerPromise = loadTokenizer(env.RERANKER_MODEL).catch(
      (err) => {
        rerankerTokenizerPromise = undefined;
        throw err;
      }
    );
  }
  return rerankerTokenizerPromise;
}

/** Lazily loads and caches the NLI cross-encoder tokenizer (Xenova/nli-deberta-v3-small). */
export function getNliTokenizer(): Promise<TokenizerInstance> {
  if (!nliTokenizerPromise) {
    nliTokenizerPromise = loadTokenizer(env.NLI_MODEL_ID).catch((err) => {
      nliTokenizerPromise = undefined;
      throw err;
    });
  }
  return nliTokenizerPromise;
}

/** Counts exact WordPiece tokens using the configured BGE embedding tokenizer. */
export async function countBgeTokens(text: string): Promise<number> {
  const trimmed = text.trim();
  if (!trimmed) return 0;
  const tokenizer = await getBgeTokenizer();
  return tokenizer.encode(trimmed, { add_special_tokens: false }).length;
}

const RERANKER_SPECIAL_TOKENS = 3; // [CLS] query [SEP] passage [SEP]

/**
 * Ensures (query + passage + 3 special tokens) fits within the reranker's
 * 512-token sequence limit by truncating excess passage tokens if needed.
 */
export async function fitPassageToRerankerLimit(
  query: string,
  passage: string,
  maxTokens = env.RERANKER_MAX_TOKENS
): Promise<string> {
  const tokenizer = await getRerankerTokenizer();
  const queryTokenIds = tokenizer.encode(query, { add_special_tokens: false });
  const availableForPassage =
    maxTokens - queryTokenIds.length - RERANKER_SPECIAL_TOKENS;

  if (availableForPassage <= 0) {
    throw new Error(
      `Query exceeds reranker token limit (${queryTokenIds.length} tokens >= ${maxTokens})`
    );
  }

  const passageTokenIds = tokenizer.encode(passage, {
    add_special_tokens: false,
  });
  if (passageTokenIds.length <= availableForPassage) {
    return passage;
  }

  return tokenizer.decode(passageTokenIds.slice(0, availableForPassage), {
    skip_special_tokens: true,
  });
}

const NLI_MAX_TOKENS = 512;
const NLI_SPECIAL_TOKENS = 3; // [CLS] premise [SEP] hypothesis [SEP]

/**
 * Fits an NLI premise strictly within the DeBERTa 512-token limit alongside
 * the hypothesis and special tokens so evidence is never silently truncated.
 */
export async function fitPremiseToNliLimit(
  premise: string,
  hypothesis: string,
  maxTokens = NLI_MAX_TOKENS
): Promise<string> {
  const tokenizer = await getNliTokenizer();
  const hypothesisIds = tokenizer.encode(hypothesis, {
    add_special_tokens: false,
  });
  const availableForPremise =
    maxTokens - hypothesisIds.length - NLI_SPECIAL_TOKENS;

  if (availableForPremise <= 0) {
    return '';
  }

  const premiseIds = tokenizer.encode(premise, { add_special_tokens: false });
  if (premiseIds.length <= availableForPremise) {
    return premise;
  }

  return tokenizer.decode(premiseIds.slice(0, availableForPremise), {
    skip_special_tokens: true,
  });
}
