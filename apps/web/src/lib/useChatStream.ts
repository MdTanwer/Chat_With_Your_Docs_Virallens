'use client';

import { useCallback, useRef, useState } from 'react';
import type {
  ChatMessage,
  ChatStreamEventPayload,
  SendMessageOptions,
} from '@repo/shared';

export type { SendMessageOptions };

/**
 * 3-Phase SSE streaming chat hook for POST /api/conversations/:id/chat.
 * Handles token/block deltas, citations, verification warnings, and abstention states.
 */
export function useChatStream() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const clearError = useCallback(() => {
    setError(null);
  }, []);

  const stopStreaming = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setStreaming(false);
  }, []);

  const sendMessage = useCallback(
    async ({
      conversationId,
      question,
      documentIds,
      onDone,
      onUnauthorized,
    }: SendMessageOptions) => {
      const trimmed = question.trim();
      if (!trimmed || streaming) return;

      setError(null);
      setStreaming(true);

      const userMsgId = `local-user-${Date.now()}`;
      const assistantMsgId = `local-assistant-${Date.now()}`;
      const nowIso = new Date().toISOString();

      const userMessage: ChatMessage = {
        id: userMsgId,
        conversationId,
        role: 'user',
        content: trimmed,
        abstained: false,
        sourceDeleted: false,
        unverified: false,
        citations: [],
        createdAt: nowIso,
      };

      const placeholderAssistant: ChatMessage = {
        id: assistantMsgId,
        conversationId,
        role: 'assistant',
        content: '',
        abstained: false,
        sourceDeleted: false,
        unverified: false,
        citations: [],
        createdAt: nowIso,
      };

      setMessages((prev) => [...prev, userMessage, placeholderAssistant]);

      const controller = new AbortController();
      abortRef.current = controller;

      const updateAssistant = (updater: (msg: ChatMessage) => ChatMessage) => {
        setMessages((prev) =>
          prev.map((m) => (m.id === assistantMsgId ? updater(m) : m))
        );
      };

      let receivedAssistantOutput = false;
      let donePayload: ChatStreamEventPayload | undefined;

      try {
        const res = await fetch(
          `/api/conversations/${encodeURIComponent(conversationId)}/chat`,
          {
            method: 'POST',
            credentials: 'include',
            headers: {
              'Content-Type': 'application/json',
              Accept: 'text/event-stream',
            },
            body: JSON.stringify({
              question: trimmed,
              ...(documentIds && documentIds.length > 0
                ? { documentIds }
                : {}),
            }),
            signal: controller.signal,
          }
        );

        if (!res.ok) {
          if (res.status === 401) {
            onUnauthorized?.();
          }
          let errMsg = `Request failed with status ${res.status}`;
          try {
            const body = (await res.json()) as { error?: string };
            if (body?.error) errMsg = body.error;
          } catch {
            // ignore non-JSON error body
          }
          throw new Error(errMsg);
        }

        if (!res.body) {
          throw new Error('Streaming response body is unavailable');
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        const processEventBlock = (rawBlock: string) => {
          const lines = rawBlock.split(/\r?\n/);
          let eventName = 'message';
          const dataLines: string[] = [];

          for (const line of lines) {
            if (line.startsWith('event:')) {
              eventName = line.slice(6).trim();
            } else if (line.startsWith('data:')) {
              dataLines.push(line.slice(5).trimStart());
            }
          }

          if (dataLines.length === 0) return;
          const rawData = dataLines.join('\n');
          if (rawData === '[DONE]') return;

          let parsed: ChatStreamEventPayload;
          try {
            parsed = JSON.parse(rawData) as ChatStreamEventPayload;
          } catch {
            if (rawData.length > 0) {
              receivedAssistantOutput = true;
            }
            updateAssistant((msg) => ({
              ...msg,
              content: msg.content + rawData,
            }));
            return;
          }

          const kind = parsed.type ?? eventName;
          if (kind === 'error') {
            throw new Error(parsed.error ?? parsed.message ?? 'Streaming error');
          }

          if (kind === 'citations' && Array.isArray(parsed.citations)) {
            updateAssistant((msg) => ({
              ...msg,
              citations: parsed.citations ?? [],
            }));
            return;
          }

          if (kind === 'abstained') {
            receivedAssistantOutput = true;
            updateAssistant((msg) => ({
              ...msg,
              abstained: true,
              content: parsed.content ?? parsed.message ?? msg.content,
              citations: Array.isArray(parsed.citations) ? parsed.citations : [],
              verificationReason:
                typeof parsed.verificationReason === 'string'
                  ? parsed.verificationReason
                  : msg.verificationReason,
              decisionTrace:
                parsed.decisionTrace !== undefined
                  ? parsed.decisionTrace
                  : msg.decisionTrace,
            }));
            return;
          }

          if (kind === 'done') {
            donePayload = parsed;
          }

          if (
            (typeof parsed.delta === 'string' && parsed.delta.length > 0) ||
            (typeof parsed.content === 'string' && parsed.content.length > 0)
          ) {
            receivedAssistantOutput = true;
          }

          updateAssistant((msg) => ({
            ...msg,
            content:
              typeof parsed.delta === 'string'
                ? msg.content + parsed.delta
                : typeof parsed.content === 'string'
                  ? parsed.content
                  : msg.content,
            citations: Array.isArray(parsed.citations)
              ? parsed.citations
              : msg.citations,
            abstained:
              typeof parsed.abstained === 'boolean'
                ? parsed.abstained
                : msg.abstained,
            sourceDeleted:
              typeof parsed.sourceDeleted === 'boolean'
                ? parsed.sourceDeleted
                : msg.sourceDeleted,
            unverified:
              typeof parsed.unverified === 'boolean'
                ? parsed.unverified
                : msg.unverified,
            contradictsSource:
              typeof parsed.contradictsSource === 'boolean'
                ? parsed.contradictsSource
                : msg.contradictsSource,
            verificationReason:
              typeof parsed.verificationReason === 'string'
                ? parsed.verificationReason
                : kind === 'done' &&
                    parsed.unverified === false &&
                    parsed.contradictsSource === false
                  ? undefined
                  : msg.verificationReason,
            isAutoSummary:
              typeof parsed.isAutoSummary === 'boolean'
                ? parsed.isAutoSummary
                : msg.isAutoSummary,
            decisionTrace:
              parsed.sourceDeleted === true
                ? null
                : parsed.decisionTrace !== undefined
                  ? parsed.decisionTrace
                  : msg.decisionTrace,
          }));
        };

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });

          const blocks = buffer.split(/\r?\n\r?\n/);
          buffer = blocks.pop() ?? '';
          for (const block of blocks) {
            if (block.trim()) processEventBlock(block);
          }
        }

        if (buffer.trim()) {
          processEventBlock(buffer);
        }

        onDone?.(donePayload);
      } catch (err) {
        if ((err as Error).name === 'AbortError') {
          if (!receivedAssistantOutput) {
            setMessages((prev) =>
              prev.filter((m) => m.id !== userMsgId && m.id !== assistantMsgId)
            );
          } else {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId
                  ? {
                      ...m,
                      unverified: true,
                      verificationReason:
                        m.verificationReason ??
                        'Generation stopped before completion',
                    }
                  : m
              )
            );
          }
          return;
        }
        const message =
          err instanceof Error ? err.message : 'Failed to stream response';
        setError(message);
        if (!receivedAssistantOutput) {
          setMessages((prev) =>
            prev.filter((m) => m.id !== userMsgId && m.id !== assistantMsgId)
          );
        } else {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantMsgId
                ? {
                    ...m,
                    unverified: true,
                    verificationReason:
                      m.verificationReason ??
                      'Response was interrupted before completion',
                  }
                : m
            )
          );
        }
      } finally {
        abortRef.current = null;
        setStreaming(false);
      }
    },
    [streaming]
  );

  return {
    messages,
    setMessages,
    streaming,
    error,
    clearError,
    sendMessage,
    stopStreaming,
  };
}
