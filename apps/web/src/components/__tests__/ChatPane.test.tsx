import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type {
  ChatMessage,
  ConversationSummary,
  DocumentSummaryItem,
} from '@repo/shared';
import { ChatPane } from '../ChatPane';

const conversations: ConversationSummary[] = [
  {
    id: 'conv-1',
    title: 'Q4 Review',
    createdAt: '2026-01-01T00:00:00.000Z',
    updatedAt: '2026-01-02T00:00:00.000Z',
  },
  {
    id: 'conv-2',
    title: 'Contract Terms',
    createdAt: '2026-01-01T00:00:00.000Z',
    updatedAt: '2026-01-01T00:00:00.000Z',
  },
];

const readyDoc: DocumentSummaryItem = {
  id: 'doc-1',
  title: 'Annual Report',
  activeVersionId: 'ver-1',
  versionNumber: 1,
  originalFilename: 'annual-report.pdf',
  fileSizeBytes: 1024,
  pageCount: 4,
  status: 'ready',
  processingProgress: 100,
  processingStage: null,
  errorMessage: null,
  summary: 'Summary text.',
  topics: ['Finance'],
  suggestedQuestions: ['What was total Q4 revenue?'],
  createdAt: '2026-01-01T00:00:00.000Z',
  updatedAt: '2026-01-01T00:00:00.000Z',
};

describe('ChatPane', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    Element.prototype.scrollIntoView = vi.fn();
  });

  afterEach(() => {
    cleanup();
  });

  it('switches conversations, creates new chats, and confirms before deleting a conversation', async () => {
    const onSelectConversation = vi.fn();
    const onNewConversation = vi.fn().mockResolvedValue(undefined);
    const onDeleteConversation = vi.fn().mockResolvedValue(undefined);

    render(
      <ChatPane
        conversations={conversations}
        activeConversationId="conv-1"
        messages={[]}
        readyDocuments={[readyDoc]}
        selectedDocIds={[]}
        streaming={false}
        streamError={null}
        messagesToday={2}
        messagesDailyLimit={100}
        onSelectConversation={onSelectConversation}
        onNewConversation={onNewConversation}
        onDeleteConversation={onDeleteConversation}
        onSendQuestion={vi.fn()}
        onStopStreaming={vi.fn()}
        onInspectCitation={vi.fn()}
      />
    );

    fireEvent.change(screen.getByLabelText('Active conversation'), {
      target: { value: 'conv-2' },
    });
    expect(onSelectConversation).toHaveBeenCalledWith('conv-2');

    fireEvent.click(screen.getByRole('button', { name: 'New chat' }));
    await waitFor(() => {
      expect(onNewConversation).toHaveBeenCalledTimes(1);
    });

    fireEvent.click(screen.getByRole('button', { name: 'Delete chat' }));
    expect(onDeleteConversation).not.toHaveBeenCalled();
    expect(
      screen.getByText(/This conversation and all of its messages/i)
    ).toBeTruthy();

    fireEvent.click(
      screen.getByRole('button', { name: 'Delete conversation' })
    );
    await waitFor(() => {
      expect(onDeleteConversation).toHaveBeenCalledWith('conv-1');
    });
  });

  it('renders message skeleton when loadingMessages is true instead of empty state', () => {
    render(
      <ChatPane
        conversations={conversations}
        activeConversationId="conv-1"
        messages={[]}
        readyDocuments={[readyDoc]}
        selectedDocIds={[]}
        streaming={false}
        streamError={null}
        loadingMessages={true}
        messagesToday={0}
        messagesDailyLimit={100}
        onSelectConversation={vi.fn()}
        onNewConversation={vi.fn()}
        onDeleteConversation={vi.fn()}
        onSendQuestion={vi.fn()}
        onStopStreaming={vi.fn()}
        onInspectCitation={vi.fn()}
      />
    );

    expect(screen.getByLabelText('Loading messages')).toBeTruthy();
    expect(
      screen.queryByText('Ask grounded questions about your PDFs')
    ).toBeNull();
  });

  it('shows starter questions (or fallback prompts) and sends on click', async () => {
    const onSendQuestion = vi.fn().mockResolvedValue(undefined);
    const docWithoutQuestions: DocumentSummaryItem = {
      ...readyDoc,
      suggestedQuestions: [],
    };

    render(
      <ChatPane
        conversations={[]}
        activeConversationId={null}
        messages={[]}
        readyDocuments={[docWithoutQuestions]}
        selectedDocIds={[]}
        streaming={false}
        streamError={null}
        messagesToday={0}
        messagesDailyLimit={100}
        onSelectConversation={vi.fn()}
        onNewConversation={vi.fn()}
        onDeleteConversation={vi.fn()}
        onSendQuestion={onSendQuestion}
        onStopStreaming={vi.fn()}
        onInspectCitation={vi.fn()}
      />
    );

    const promptBtn = screen.getByRole('button', {
      name: 'Summarize the key points across my documents',
    });
    fireEvent.click(promptBtn);
    await waitFor(() => {
      expect(onSendQuestion).toHaveBeenCalledWith(
        'Summarize the key points across my documents'
      );
    });
  });

  it('renders verification badges, clickable citation chips, and Stop control while streaming', () => {
    const onInspectCitation = vi.fn();
    const onStopStreaming = vi.fn();

    const citation = {
      index: 1,
      documentId: 'doc-1',
      documentTitle: 'Annual Report',
      versionId: 'ver-1',
      pageNumber: 3,
      sectionPath: 'Revenue',
      excerpt: 'Q4 revenue was $42M.',
      injectionFlagged: false,
      sourceDeleted: false,
    };

    const messages: ChatMessage[] = [
      {
        id: 'm1',
        conversationId: 'conv-1',
        role: 'user',
        content: 'What was revenue?',
        abstained: false,
        sourceDeleted: false,
        unverified: false,
        citations: [],
        createdAt: '2026-01-01T00:00:00.000Z',
      },
      {
        id: 'm2',
        conversationId: 'conv-1',
        role: 'assistant',
        content: 'Revenue was $42M [1].',
        abstained: false,
        sourceDeleted: false,
        unverified: true,
        contradictsSource: false,
        verificationReason: 'Check unit precision',
        isAutoSummary: false,
        citations: [citation],
        createdAt: '2026-01-01T00:00:01.000Z',
      },
    ];

    render(
      <ChatPane
        conversations={conversations}
        activeConversationId="conv-1"
        messages={messages}
        readyDocuments={[readyDoc]}
        selectedDocIds={[]}
        streaming={true}
        streamError={null}
        messagesToday={1}
        messagesDailyLimit={100}
        onSelectConversation={vi.fn()}
        onNewConversation={vi.fn()}
        onDeleteConversation={vi.fn()}
        onSendQuestion={vi.fn()}
        onStopStreaming={onStopStreaming}
        onInspectCitation={onInspectCitation}
      />
    );

    expect(screen.getByText('⚠ unverified')).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: /Annual Report/i }));
    expect(onInspectCitation).toHaveBeenCalledWith(citation);

    fireEvent.click(screen.getByRole('button', { name: 'Stop' }));
    expect(onStopStreaming).toHaveBeenCalledTimes(1);
  });

  it('uses scoped starter questions, hides Copy on deleted sources, shows verification reason, and dismisses stream error', () => {
    const onClearStreamError = vi.fn();
    const secondDoc: DocumentSummaryItem = {
      ...readyDoc,
      id: 'doc-2',
      title: 'Security Policy',
      suggestedQuestions: ['How is SSO configured?'],
    };

    const { rerender } = render(
      <ChatPane
        conversations={conversations}
        activeConversationId="conv-1"
        messages={[]}
        readyDocuments={[readyDoc, secondDoc]}
        selectedDocIds={['doc-2']}
        streaming={false}
        streamError="Too many requests"
        messagesToday={1}
        messagesDailyLimit={100}
        onSelectConversation={vi.fn()}
        onNewConversation={vi.fn()}
        onDeleteConversation={vi.fn()}
        onSendQuestion={vi.fn()}
        onStopStreaming={vi.fn()}
        onInspectCitation={vi.fn()}
        onClearStreamError={onClearStreamError}
      />
    );

    expect(
      screen.getByRole('button', { name: 'How is SSO configured?' })
    ).toBeTruthy();
    expect(
      screen.queryByRole('button', { name: 'What was total Q4 revenue?' })
    ).toBeNull();

    fireEvent.click(screen.getByRole('button', { name: 'Dismiss' }));
    expect(onClearStreamError).toHaveBeenCalledTimes(1);

    const messages: ChatMessage[] = [
      {
        id: 'm-del',
        conversationId: 'conv-1',
        role: 'assistant',
        content: 'Source deleted.',
        abstained: false,
        sourceDeleted: true,
        unverified: false,
        citations: [],
        createdAt: '2026-01-01T00:00:00.000Z',
      },
      {
        id: 'm-warn',
        conversationId: 'conv-1',
        role: 'assistant',
        content: 'Unverified numeric claim [1].',
        abstained: false,
        sourceDeleted: false,
        unverified: true,
        contradictsSource: false,
        verificationReason: 'Numeric precision differs from source',
        citations: [],
        createdAt: '2026-01-01T00:00:01.000Z',
      },
    ];

    rerender(
      <ChatPane
        conversations={conversations}
        activeConversationId="conv-1"
        messages={messages}
        readyDocuments={[readyDoc, secondDoc]}
        selectedDocIds={['doc-2']}
        streaming={false}
        streamError={null}
        messagesToday={1}
        messagesDailyLimit={100}
        onSelectConversation={vi.fn()}
        onNewConversation={vi.fn()}
        onDeleteConversation={vi.fn()}
        onSendQuestion={vi.fn()}
        onStopStreaming={vi.fn()}
        onInspectCitation={vi.fn()}
      />
    );

    expect(screen.getByText('Source deleted')).toBeTruthy();
    expect(
      screen.getByText('Numeric precision differs from source')
    ).toBeTruthy();
    expect(screen.getAllByRole('button', { name: 'Copy answer' })).toHaveLength(
      1
    );
  });
});
