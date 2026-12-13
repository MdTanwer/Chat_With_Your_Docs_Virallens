// V2 (Deferred): Cloud Run L4 (vLLM) GCP IAM OIDC auth is not used in V1; should be used in V2.
// import { GoogleAuth } from 'google-auth-library';
import OpenAI from 'openai';
import type { ChatCompletionMessageParam } from 'openai/resources/chat/completions';
import type { LlmCallOptions } from '@repo/shared';
import { env } from '../config/env.ts';

export type { LlmCallOptions };

// V2 (Deferred): Should be used in V2 when calling private IAM-authenticated Cloud Run L4 (vLLM).
// const googleAuth = new GoogleAuth();

async function getAuthApiKey(): Promise<string> {
  // V2 (Deferred): Cloud Run L4 (vLLM) OIDC token exchange — not used in V1; should be used in V2.
  // if (env.LLM_AUTH_MODE === 'gcp-iam') {
  //   const targetAudience = new URL(env.LLM_BASE_URL).origin;
  //   const client = await googleAuth.getIdTokenClient(targetAudience);
  //   const headers = await client.getRequestHeaders(targetAudience);
  //   const authHeader =
  //     headers.get('Authorization') ?? headers.get('authorization');
  //   if (!authHeader?.startsWith('Bearer ')) {
  //     throw new Error('Failed to obtain GCP IAM OIDC token for Cloud Run vLLM');
  //   }
  //   return authHeader.slice('Bearer '.length);
  // }

  return env.LLM_API_KEY || 'local-dev-token';
}

async function createClient(options: LlmCallOptions = {}): Promise<OpenAI> {
  const apiKey = await getAuthApiKey();
  return new OpenAI({
    baseURL: env.LLM_BASE_URL,
    apiKey,
    timeout: options.timeoutMs ?? env.LLM_TIMEOUT_MS,
    maxRetries: options.maxRetries ?? 2,
  });
}

function buildQwen3Params(): {
  reasoning_effort?: 'none';
  // extra_body?: Record<string, unknown>; // V2 (Deferred): vLLM chat_template_kwargs
} {
  if (!env.LLM_MODEL.toLowerCase().includes('qwen3')) {
    return {};
  }
  // V2 (Deferred): Cloud Run L4 (vLLM) uses extra_body.chat_template_kwargs; should be used in V2.
  // if (env.LLM_AUTH_MODE === 'gcp-iam') {
  //   return { extra_body: { chat_template_kwargs: { enable_thinking: false } } };
  // }
  return { reasoning_effort: 'none' };
}

/** Non-streaming completion (used for auto-summary, topics, and starter questions). */
export async function generateCompletion(
  messages: ChatCompletionMessageParam[],
  options: LlmCallOptions = {}
): Promise<string> {
  const client = await createClient(options);
  const qwen3Params = buildQwen3Params();

  const completion = await client.chat.completions.create(
    {
      model: env.LLM_MODEL,
      messages,
      max_tokens: options.maxTokens ?? env.LLM_MAX_TOKENS,
      temperature: options.temperature ?? 0.2,
      ...(options.jsonMode ? { response_format: { type: 'json_object' } } : {}),
      ...qwen3Params,
    } as OpenAI.Chat.Completions.ChatCompletionCreateParamsNonStreaming,
    { signal: options.signal }
  );

  return completion.choices[0]?.message?.content ?? '';
}

/** Streaming completion yielding text deltas for 3-phase SSE responses. */
export async function* streamCompletion(
  messages: ChatCompletionMessageParam[],
  options: LlmCallOptions = {}
): AsyncGenerator<string> {
  const client = await createClient(options);
  const qwen3Params = buildQwen3Params();

  const stream = await client.chat.completions.create(
    {
      model: env.LLM_MODEL,
      messages,
      max_tokens: options.maxTokens ?? env.LLM_MAX_TOKENS,
      temperature: options.temperature ?? 0.2,
      stream: true,
      ...qwen3Params,
    } as OpenAI.Chat.Completions.ChatCompletionCreateParamsStreaming,
    { signal: options.signal }
  );

  for await (const chunk of stream) {
    const delta = chunk.choices[0]?.delta?.content;
    if (typeof delta === 'string' && delta.length > 0) {
      yield delta;
    }
  }
}
