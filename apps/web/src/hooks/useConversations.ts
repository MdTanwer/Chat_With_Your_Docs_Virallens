'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import type { ConversationSummary, UseConversationsOptions } from '@repo/shared';
import { api } from '@/lib/api';
import { getErrorMessage } from '@/lib/errors';
import { useChatStream } from '@/lib/useChatStream';

export type { UseConversationsOptions };

/** Manages conversation list, active thread switching with stale-load guards, CRUD, and SSE chat. */
export function useConversations({
  enabled,
  onError,
  onClearError,
  onClearCitation,
  onStreamDone,
  onUnauthorized,
}: UseConversationsOptions) {
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(
    null
  );
  const [messagesLoading, setMessagesLoading] = useState(false);
  const [creatingConversation, setCreatingConversation] = useState(false);
  const [deletingConversation, setDeletingConversation] = useState(false);
  const loadMessagesSeqRef = useRef(0);

  const callbacksRef = useRef({
    onError,
    onClearError,
    onClearCitation,
    onStreamDone,
    onUnauthorized,
  });
  callbacksRef.current = {
    onError,
    onClearError,
    onClearCitation,
    onStreamDone,
    onUnauthorized,
  };

  const {
    messages,
    setMessages,
    streaming,
    error: streamError,
    clearError: clearStreamError,
    sendMessage,
    stopStreaming,
  } = useChatStream();

  const refreshConversations = useCallback(async () => {
    try {
      const data = await api.conversations.list();
      setConversations(data.conversations);
    } catch {
      // handled gracefully; existing list remains
    }
  }, []);

  const loadConversationMessages = useCallback(
    async (convId: string) => {
      if (!convId) {
        setMessages([]);
        setMessagesLoading(false);
        return;
      }

      const seq = ++loadMessagesSeqRef.current;
      setMessagesLoading(true);
      try {
        const res = await api.conversations.messages(convId);
        if (loadMessagesSeqRef.current !== seq) return;
        setMessages(res.messages);
      } catch (err) {
        if (loadMessagesSeqRef.current !== seq) return;
        setMessages([]);
        callbacksRef.current.onError(
          getErrorMessage(err, 'Failed to load conversation messages.')
        );
      } finally {
        if (loadMessagesSeqRef.current === seq) {
          setMessagesLoading(false);
        }
      }
    },
    [setMessages]
  );

  useEffect(() => {
    if (!enabled) return;
    let active = true;
    async function loadInitial() {
      try {
        const convsRes = await api.conversations.list();
        if (!active) return;
        setConversations(convsRes.conversations);
        const firstConv = convsRes.conversations[0];
        if (firstConv) {
          setActiveConversationId(firstConv.id);
          await loadConversationMessages(firstConv.id);
        }
      } catch {
        // handled gracefully; empty conversations list remains
      }
    }
    void loadInitial();
    return () => {
      active = false;
    };
  }, [enabled, loadConversationMessages]);

  const reloadActiveMessages = useCallback(async () => {
    if (activeConversationId) {
      await loadConversationMessages(activeConversationId);
    }
  }, [activeConversationId, loadConversationMessages]);

  const selectConversation = useCallback(
    async (convId: string) => {
      if (!convId || convId === activeConversationId) return;
      callbacksRef.current.onClearError();
      clearStreamError();
      stopStreaming();
      callbacksRef.current.onClearCitation();
      setActiveConversationId(convId);
      await loadConversationMessages(convId);
    },
    [
      activeConversationId,
      clearStreamError,
      loadConversationMessages,
      stopStreaming,
    ]
  );

  const createConversation = useCallback(async () => {
    if (creatingConversation) return;
    callbacksRef.current.onClearError();
    clearStreamError();
    stopStreaming();
    callbacksRef.current.onClearCitation();
    setCreatingConversation(true);
    try {
      const { conversation } = await api.conversations.create();
      loadMessagesSeqRef.current += 1;
      setMessagesLoading(false);
      setConversations((prev) => [conversation, ...prev]);
      setActiveConversationId(conversation.id);
      setMessages([]);
    } catch (err) {
      callbacksRef.current.onError(
        getErrorMessage(err, 'Failed to create conversation.')
      );
    } finally {
      setCreatingConversation(false);
    }
  }, [clearStreamError, creatingConversation, setMessages, stopStreaming]);

  const deleteConversation = useCallback(
    async (convId: string) => {
      if (!convId || deletingConversation) return;
      callbacksRef.current.onClearError();
      clearStreamError();
      stopStreaming();
      callbacksRef.current.onClearCitation();
      setDeletingConversation(true);
      try {
        await api.conversations.remove(convId);
        const remaining = conversations.filter((c) => c.id !== convId);
        const next = remaining[0] ?? null;
        setConversations(remaining);
        setActiveConversationId(next?.id ?? null);
        if (next) {
          await loadConversationMessages(next.id);
        } else {
          loadMessagesSeqRef.current += 1;
          setMessagesLoading(false);
          setMessages([]);
        }
      } catch (err) {
        callbacksRef.current.onError(
          getErrorMessage(err, 'Failed to delete conversation.')
        );
        throw err;
      } finally {
        setDeletingConversation(false);
      }
    },
    [
      clearStreamError,
      conversations,
      deletingConversation,
      loadConversationMessages,
      setMessages,
      stopStreaming,
    ]
  );

  const sendQuestion = useCallback(
    async (question: string, documentIds: string[]) => {
      callbacksRef.current.onClearError();
      clearStreamError();
      let convId = activeConversationId;
      if (!convId) {
        try {
          const { conversation } = await api.conversations.create(
            question.trim().slice(0, 60)
          );
          setConversations((prev) => [conversation, ...prev]);
          setActiveConversationId(conversation.id);
          convId = conversation.id;
        } catch (err) {
          callbacksRef.current.onError(
            getErrorMessage(err, 'Failed to start conversation.')
          );
          return;
        }
      }

      await sendMessage({
        conversationId: convId,
        question,
        documentIds,
        onDone: (payload) => {
          void refreshConversations();
          callbacksRef.current.onStreamDone?.(payload);
        },
        onUnauthorized: () => {
          callbacksRef.current.onUnauthorized?.();
        },
      });
    },
    [
      activeConversationId,
      clearStreamError,
      refreshConversations,
      sendMessage,
    ]
  );

  return {
    conversations,
    activeConversationId,
    messages,
    messagesLoading,
    creatingConversation,
    deletingConversation,
    streaming,
    streamError,
    clearStreamError,
    refreshConversations,
    reloadActiveMessages,
    selectConversation,
    createConversation,
    deleteConversation,
    sendQuestion,
    stopStreaming,
  };
}
