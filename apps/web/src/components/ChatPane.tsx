'use client';

import {
  useEffect,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
} from 'react';
import { MAX_QUESTION_CHARS, type ChatPaneProps } from '@repo/shared';
import {
  ArrowRightIcon,
  ChatBubbleIcon,
  CheckIcon,
  ChevronDownIcon,
  CopyIcon,
  PlusIcon,
  SendIcon,
  SparklesIcon,
  StopIcon,
  TrashIcon,
} from '@/components/icons';
import { DecisionTracePanel } from '@/components/DecisionTracePanel';
import { SafeMarkdown } from '@/components/SafeMarkdown';
import { Badge } from '@/components/ui/Badge';
import { Button } from '@/components/ui/Button';
import { Modal } from '@/components/ui/Modal';

export type { ChatPaneProps };

const FALLBACK_STARTER_QUESTIONS = [
  'Summarize the key points across my documents',
  'What are the most important facts, dates, or figures?',
  'List the main takeaways and any action items',
];

/** SSE streaming chat pane with inline citation chips, verification pills, and floating composer. */
export function ChatPane({
  conversations,
  activeConversationId,
  messages,
  readyDocuments,
  selectedDocIds,
  streaming,
  streamError,
  loadingMessages = false,
  creatingConversation = false,
  deletingConversation = false,
  messagesToday,
  messagesDailyLimit,
  onSelectConversation,
  onNewConversation,
  onDeleteConversation,
  onSendQuestion,
  onStopStreaming,
  onInspectCitation,
  onClearStreamError,
}: ChatPaneProps) {
  const [question, setQuestion] = useState('');
  const [copiedMsgId, setCopiedMsgId] = useState<string | null>(null);
  const [confirmDeleteOpen, setConfirmDeleteOpen] = useState(false);
  const [deletingLocal, setDeletingLocal] = useState(false);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const isDeleting = deletingConversation || deletingLocal;

  const hasReadyDocs = readyDocuments.length > 0;
  const atMessageQuota = messagesToday >= messagesDailyLimit;
  const scopedReadyDocs =
    selectedDocIds.length > 0
      ? readyDocuments.filter((d) => selectedDocIds.includes(d.id))
      : readyDocuments;
  const scopedStarterQuestions = scopedReadyDocs
    .flatMap((d) => d.suggestedQuestions)
    .slice(0, 3);
  const allDocStarterQuestions =
    scopedStarterQuestions.length > 0
      ? scopedStarterQuestions
      : readyDocuments.flatMap((d) => d.suggestedQuestions).slice(0, 3);
  const starterQuestions =
    allDocStarterQuestions.length > 0
      ? allDocStarterQuestions
      : FALLBACK_STARTER_QUESTIONS;

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, streaming]);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, [question]);

  async function handleCopyAnswer(msgId: string, content: string) {
    try {
      await navigator.clipboard.writeText(content);
      setCopiedMsgId(msgId);
      setTimeout(() => {
        setCopiedMsgId((curr) => (curr === msgId ? null : curr));
      }, 2000);
    } catch {
      // Clipboard API unavailable in non-secure contexts
    }
  }

  async function handleConfirmDeleteConversation() {
    if (!activeConversationId) return;
    setDeletingLocal(true);
    try {
      await onDeleteConversation(activeConversationId);
      setConfirmDeleteOpen(false);
    } catch {
      // Error surfaced by workspace banner
    } finally {
      setDeletingLocal(false);
    }
  }

  async function submitQuestion() {
    const trimmed = question.trim();
    if (!trimmed || streaming || !hasReadyDocs || atMessageQuota) return;
    setQuestion('');
    await onSendQuestion(trimmed);
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void submitQuestion();
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      void submitQuestion();
    }
  }

  return (
    <section className="flex min-h-0 flex-1 flex-col bg-[#F8FAFC]">
      <div className="flex min-h-12 flex-wrap items-center justify-between gap-3 border-b border-slate-200/80 bg-white px-4 py-2 sm:px-6">
        <div className="flex flex-wrap items-center gap-2">
          <div className="relative flex items-center">
            <ChatBubbleIcon className="pointer-events-none absolute left-2.5 h-3.5 w-3.5 text-slate-400" />
            <select
              aria-label="Active conversation"
              value={activeConversationId ?? ''}
              disabled={
                streaming ||
                conversations.length === 0 ||
                loadingMessages ||
                isDeleting
              }
              onChange={(e) => onSelectConversation(e.target.value)}
              className="h-8 max-w-52 appearance-none rounded-lg border border-slate-200 bg-slate-50/70 pr-7 pl-8 text-xs font-medium text-slate-800 transition hover:border-slate-300 focus:border-[#5046E5] focus:bg-white focus:outline-none disabled:cursor-not-allowed disabled:opacity-60"
            >
              {conversations.length === 0 ? (
                <option value="">New Chat</option>
              ) : (
                conversations.map((conv) => (
                  <option key={conv.id} value={conv.id}>
                    {conv.title}
                  </option>
                ))
              )}
            </select>
            <ChevronDownIcon className="pointer-events-none absolute right-2 h-3.5 w-3.5 text-slate-400" />
          </div>

          <Button
            type="button"
            variant="secondary"
            size="sm"
            loading={creatingConversation}
            disabled={streaming || isDeleting}
            onClick={() => void onNewConversation()}
            className="h-8 px-2.5"
          >
            {!creatingConversation && <PlusIcon className="h-3.5 w-3.5" />}
            <span>New chat</span>
          </Button>

          {activeConversationId && (
            <Button
              type="button"
              variant="ghost"
              size="sm"
              disabled={streaming || creatingConversation || isDeleting}
              onClick={() => setConfirmDeleteOpen(true)}
              className="h-8 px-2.5 text-slate-500 hover:bg-rose-50 hover:text-rose-600"
            >
              <TrashIcon className="h-3.5 w-3.5" />
              <span>Delete chat</span>
            </Button>
          )}
        </div>

        <div className="flex items-center gap-2 text-[11px]">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 font-medium ring-1 ring-inset ${
              selectedDocIds.length > 0
                ? 'bg-indigo-50 text-[#5046E5] ring-indigo-200'
                : 'bg-slate-100 text-slate-600 ring-slate-200'
            }`}
          >
            <span
              aria-hidden="true"
              className={`h-1.5 w-1.5 rounded-full ${
                selectedDocIds.length > 0
                  ? 'bg-[#5046E5]'
                  : hasReadyDocs
                    ? 'bg-emerald-500'
                    : 'bg-slate-400'
              }`}
            />
            {selectedDocIds.length > 0
              ? `Scoped to ${selectedDocIds.length} doc(s)`
              : `Searching all ${readyDocuments.length} ready doc(s)`}
          </span>
          <span className="rounded-full bg-slate-100 px-2.5 py-0.5 font-medium text-slate-600 tabular-nums ring-1 ring-slate-200 ring-inset">
            {messagesToday} / {messagesDailyLimit} msgs
          </span>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto px-4 py-6 sm:px-6">
        {loadingMessages ? (
          <div
            className="mx-auto max-w-3xl space-y-5"
            aria-label="Loading messages"
          >
            <div className="flex justify-end">
              <div className="h-11 w-56 animate-pulse rounded-2xl rounded-br-sm bg-indigo-100/80" />
            </div>
            <div className="flex items-start gap-3">
              <div className="h-7 w-7 shrink-0 animate-pulse rounded-lg bg-indigo-100" />
              <div className="flex-1 space-y-2.5 rounded-2xl rounded-tl-sm border border-slate-200/80 bg-white p-4">
                <div className="h-3 w-3/4 animate-pulse rounded bg-slate-200" />
                <div className="h-3 w-1/2 animate-pulse rounded bg-slate-200/80" />
              </div>
            </div>
          </div>
        ) : messages.length === 0 ? (
          <div className="mx-auto flex min-h-full max-w-2xl flex-col items-center justify-center py-8 text-center">
            <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-2xl bg-gradient-to-br from-indigo-50 to-indigo-100/80 text-[#5046E5] ring-1 ring-indigo-200/70">
              <SparklesIcon className="h-6 w-6" />
            </div>
            <h3 className="text-lg font-semibold tracking-tight text-slate-900">
              Ask grounded questions about your PDFs
            </h3>
            <p className="mt-1.5 max-w-md text-xs leading-5 text-slate-500">
              {hasReadyDocs
                ? 'Every answer includes verified inline [n] citations linked to exact pages and passages from your documents.'
                : 'Upload a PDF in the sidebar and wait for processing to finish before starting a conversation.'}
            </p>
            {hasReadyDocs && (
              <div className="mt-6 grid w-full gap-2.5 text-left">
                {starterQuestions.map((q) => (
                  <button
                    key={q}
                    type="button"
                    disabled={streaming || atMessageQuota}
                    onClick={() => void onSendQuestion(q)}
                    className="group flex items-center justify-between gap-3 rounded-xl border border-slate-200/90 bg-white px-4 py-3 text-xs font-medium text-slate-700 shadow-2xs transition hover:border-indigo-300 hover:bg-indigo-50/35 hover:text-slate-900 disabled:opacity-50"
                  >
                    <span>{q}</span>
                    <ArrowRightIcon className="h-3.5 w-3.5 shrink-0 text-slate-400 transition group-hover:translate-x-0.5 group-hover:text-[#5046E5]" />
                  </button>
                ))}
              </div>
            )}
          </div>
        ) : (
          <div className="mx-auto max-w-3xl space-y-5">
            {messages.map((msg) =>
              msg.role === 'user' ? (
                <div key={msg.id} className="flex justify-end">
                  <div className="max-w-[85%] rounded-2xl rounded-br-sm bg-gradient-to-br from-[#5046E5] to-[#4338CA] px-4 py-3 text-sm text-white shadow-xs">
                    <p className="whitespace-pre-wrap leading-6">{msg.content}</p>
                  </div>
                </div>
              ) : (
                <div key={msg.id} className="flex items-start gap-3">
                  <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-indigo-50 text-[#5046E5] ring-1 ring-indigo-200/70">
                    <SparklesIcon className="h-3.5 w-3.5" />
                  </div>
                  <div className="min-w-0 flex-1 rounded-2xl rounded-tl-sm border border-slate-200/85 bg-white px-4 py-3.5 text-sm text-slate-800 shadow-xs">
                    <div className="space-y-3">
                      {(msg.isAutoSummary ||
                        msg.contradictsSource ||
                        msg.unverified ||
                        msg.abstained ||
                        msg.sourceDeleted) && (
                        <div className="flex flex-wrap items-center gap-1.5">
                          {msg.isAutoSummary && (
                            <Badge tone="indigo">
                              Auto-generated document summary
                            </Badge>
                          )}
                          {msg.contradictsSource && (
                            <span title={msg.verificationReason ?? undefined}>
                              <Badge tone="danger">⚠ contradicts source</Badge>
                            </span>
                          )}
                          {msg.unverified && !msg.contradictsSource && (
                            <span title={msg.verificationReason ?? undefined}>
                              <Badge tone="warning">⚠ unverified</Badge>
                            </span>
                          )}
                          {msg.abstained && (
                            <Badge tone="warning">Insufficient evidence</Badge>
                          )}
                          {msg.sourceDeleted && (
                            <Badge tone="neutral">Source deleted</Badge>
                          )}
                          {msg.verificationReason &&
                            (msg.unverified || msg.contradictsSource) && (
                              <span className="text-[11px] text-slate-500">
                                {msg.verificationReason}
                              </span>
                            )}
                        </div>
                      )}

                      {msg.content ? (
                        <SafeMarkdown
                          content={msg.content}
                          onSelectCitation={(index) => {
                            const found = msg.citations.find(
                              (c) => c.index === index
                            );
                            if (found) onInspectCitation(found);
                          }}
                        />
                      ) : (
                        <div className="flex items-center gap-2 py-1 text-xs text-slate-500">
                          <span className="flex gap-1" aria-hidden="true">
                            <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-[#5046E5] [animation-delay:-0.2s]" />
                            <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-[#5046E5] [animation-delay:-0.1s]" />
                            <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-[#5046E5]" />
                          </span>
                          <span>Searching documents & verifying citations…</span>
                        </div>
                      )}

                      {(msg.citations.length > 0 ||
                        (Boolean(msg.content) && !msg.sourceDeleted)) && (
                        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2.5">
                          <div className="flex flex-wrap items-center gap-1.5">
                            {msg.citations.length > 0 && (
                              <span className="mr-0.5 text-[10px] font-semibold tracking-wider text-slate-400 uppercase">
                                Sources
                              </span>
                            )}
                            {msg.citations.map((cit) => (
                              <button
                                key={cit.index}
                                type="button"
                                onClick={() => onInspectCitation(cit)}
                                className="inline-flex items-center gap-1 rounded-md border border-slate-200/80 bg-slate-50 px-2 py-0.5 text-[11px] font-medium text-slate-700 transition hover:border-indigo-200 hover:bg-indigo-50 hover:text-indigo-700"
                              >
                                <span className="font-semibold text-[#5046E5]">
                                  [{cit.index}]
                                </span>
                                <span className="max-w-36 truncate">
                                  {cit.sourceDeleted
                                    ? 'Deleted document'
                                    : cit.documentTitle}
                                </span>
                                {cit.pageNumber !== null && (
                                  <span className="text-slate-400">
                                    p.{cit.pageNumber}
                                  </span>
                                )}
                              </button>
                            ))}
                          </div>

                          {msg.content && !msg.sourceDeleted && (
                            <button
                              type="button"
                              onClick={() =>
                                void handleCopyAnswer(msg.id, msg.content)
                              }
                              aria-label="Copy answer"
                              className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-medium text-slate-400 transition hover:bg-slate-100 hover:text-slate-700"
                            >
                              {copiedMsgId === msg.id ? (
                                <>
                                  <CheckIcon className="h-3 w-3 text-emerald-600" />
                                  <span className="text-emerald-600">Copied</span>
                                </>
                              ) : (
                                <>
                                  <CopyIcon className="h-3 w-3" />
                                  <span>Copy</span>
                                </>
                              )}
                            </button>
                          )}
                        </div>
                      )}

                      {msg.decisionTrace && !msg.sourceDeleted && (
                        <DecisionTracePanel
                          trace={msg.decisionTrace}
                          citations={msg.citations}
                          onInspectCitation={onInspectCitation}
                        />
                      )}
                    </div>
                  </div>
                </div>
              )
            )}
            <div ref={bottomRef} />
          </div>
        )}
      </div>

      <div className="bg-gradient-to-t from-[#F8FAFC] via-[#F8FAFC] to-transparent px-4 pt-2 pb-4 sm:px-6">
        {streamError && (
          <div
            role="alert"
            className="mx-auto mb-2.5 flex max-w-3xl items-center justify-between gap-3 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2 text-xs font-medium text-rose-700"
          >
            <span>{streamError}</span>
            {onClearStreamError && (
              <button
                type="button"
                onClick={onClearStreamError}
                className="shrink-0 font-semibold text-rose-800 hover:underline"
              >
                Dismiss
              </button>
            )}
          </div>
        )}

        <form
          onSubmit={handleSubmit}
          className="mx-auto max-w-3xl rounded-2xl border border-slate-200/90 bg-white p-2 shadow-sm transition focus-within:border-[#5046E5] focus-within:ring-4 focus-within:ring-[#5046E5]/10"
        >
          <textarea
            ref={textareaRef}
            rows={1}
            maxLength={MAX_QUESTION_CHARS}
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={!hasReadyDocs || atMessageQuota}
            placeholder={
              !hasReadyDocs
                ? 'Upload a PDF to start chatting…'
                : atMessageQuota
                  ? 'Daily message limit reached.'
                  : 'Ask a question about your documents…'
            }
            className="max-h-40 w-full resize-none bg-transparent px-2.5 py-1.5 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none disabled:cursor-not-allowed disabled:opacity-60"
          />
          <div className="mt-1 flex items-center justify-between gap-2 px-2 pb-0.5">
            <span className="text-[11px] text-slate-400">
              Enter to send · Shift+Enter for new line
            </span>
            <div className="flex items-center gap-2">
              {question.length > 1500 && (
                <span className="text-[11px] text-slate-400 tabular-nums">
                  {question.length}/{MAX_QUESTION_CHARS}
                </span>
              )}
              {streaming ? (
                <Button
                  type="button"
                  variant="danger"
                  size="sm"
                  onClick={onStopStreaming}
                >
                  <StopIcon className="h-3.5 w-3.5" />
                  <span>Stop</span>
                </Button>
              ) : (
                <Button
                  type="submit"
                  variant="primary"
                  size="sm"
                  disabled={!question.trim() || !hasReadyDocs || atMessageQuota}
                >
                  <span>Send</span>
                  <SendIcon className="h-3.5 w-3.5" />
                </Button>
              )}
            </div>
          </div>
        </form>
      </div>

      <Modal
        open={confirmDeleteOpen}
        title="Delete conversation"
        onClose={isDeleting ? () => {} : () => setConfirmDeleteOpen(false)}
      >
        <p className="text-sm leading-6 text-slate-600">
          This conversation and all of its messages and citation history will be
          permanently deleted. Your uploaded PDFs will not be affected.
        </p>
        <div className="mt-5 flex justify-end gap-2">
          <Button
            type="button"
            variant="secondary"
            size="sm"
            disabled={isDeleting}
            onClick={() => setConfirmDeleteOpen(false)}
          >
            Cancel
          </Button>
          <Button
            type="button"
            variant="danger"
            size="sm"
            loading={isDeleting}
            onClick={() => void handleConfirmDeleteConversation()}
          >
            Delete conversation
          </Button>
        </div>
      </Modal>
    </section>
  );
}
