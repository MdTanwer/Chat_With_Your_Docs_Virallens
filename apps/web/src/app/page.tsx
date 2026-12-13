'use client';

import { useCallback, useRef, useState } from 'react';
import type { CitationItem, DocumentSummaryItem } from '@repo/shared';
import { ChatPane } from '@/components/ChatPane';
import { DocumentList } from '@/components/DocumentList';
import { SourceInspector } from '@/components/SourceInspector';
import { UploadModal } from '@/components/UploadModal';
import { WorkspaceHeader } from '@/components/WorkspaceHeader';
import { WorkspaceLoading } from '@/components/WorkspaceLoading';
import { useConversations } from '@/hooks/useConversations';
import { useDocuments } from '@/hooks/useDocuments';
import { useWorkspaceSession } from '@/hooks/useWorkspaceSession';

export default function WorkspacePage() {
  const [workspaceError, setWorkspaceError] = useState<string | null>(null);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [versionTargetDoc, setVersionTargetDoc] =
    useState<DocumentSummaryItem | null>(null);
  const [inspectedCitation, setInspectedCitation] =
    useState<CitationItem | null>(null);

  const clearError = useCallback(() => setWorkspaceError(null), []);
  const clearCitation = useCallback(() => setInspectedCitation(null), []);

  const {
    session,
    authLoading,
    loggingOut,
    refreshQuotas,
    logout,
    handleUnauthorized,
  } = useWorkspaceSession();
  const isReady = Boolean(session && !authLoading);

  const refreshDocumentsRef = useRef<() => Promise<void>>(async () => {});

  const {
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
  } = useConversations({
    enabled: isReady,
    onError: setWorkspaceError,
    onClearError: clearError,
    onClearCitation: clearCitation,
    onUnauthorized: handleUnauthorized,
    onStreamDone: (payload) => {
      void refreshQuotas();
      if (payload?.sourceDeleted) {
        void refreshDocumentsRef.current();
      }
    },
  });

  const {
    documents,
    docsLoading,
    readyDocuments,
    selectedDocIds,
    setSelectedDocIds,
    refreshDocuments,
    toggleSelect,
    retryDocument,
    deleteDocument,
  } = useDocuments({
    enabled: isReady,
    onError: setWorkspaceError,
    onClearError: clearError,
    onAfterDelete: async () => {
      await Promise.all([
        refreshQuotas(),
        refreshConversations(),
        reloadActiveMessages(),
      ]);
    },
  });
  refreshDocumentsRef.current = refreshDocuments;

  const activeSelectedDocIds = selectedDocIds.filter((id) =>
    readyDocuments.some((d) => d.id === id)
  );

  if (authLoading || !session) {
    return <WorkspaceLoading />;
  }

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-[#F8FAFC]">
      <WorkspaceHeader
        userEmail={session.user.email}
        loggingOut={loggingOut}
        error={workspaceError}
        onLogout={logout}
        onDismissError={clearError}
      />

      <main className="flex min-h-0 flex-1 flex-col lg:flex-row">
        <DocumentList
          documents={documents}
          selectedDocIds={selectedDocIds}
          docsUsed={session.quotas.docsUsed}
          docsLimit={session.quotas.docsLimit}
          loading={docsLoading}
          onToggleSelect={toggleSelect}
          onSetSelectedDocIds={setSelectedDocIds}
          onOpenUpload={() => {
            setVersionTargetDoc(null);
            setUploadOpen(true);
          }}
          onUploadVersion={(doc) => {
            setVersionTargetDoc(doc);
            setUploadOpen(true);
          }}
          onRetry={retryDocument}
          onDelete={deleteDocument}
          onSelectStarterQuestion={(q, docId) => {
            setSelectedDocIds([docId]);
            void sendQuestion(q, [docId]);
          }}
        />

        <ChatPane
          conversations={conversations}
          activeConversationId={activeConversationId}
          messages={messages}
          readyDocuments={readyDocuments}
          selectedDocIds={activeSelectedDocIds}
          streaming={streaming}
          streamError={streamError}
          loadingMessages={messagesLoading}
          creatingConversation={creatingConversation}
          deletingConversation={deletingConversation}
          messagesToday={session.quotas.messagesToday}
          messagesDailyLimit={session.quotas.messagesDailyLimit}
          onSelectConversation={(id) => void selectConversation(id)}
          onNewConversation={createConversation}
          onDeleteConversation={deleteConversation}
          onSendQuestion={(q) => sendQuestion(q, activeSelectedDocIds)}
          onStopStreaming={stopStreaming}
          onInspectCitation={setInspectedCitation}
          onClearStreamError={clearStreamError}
        />
      </main>

      <UploadModal
        open={uploadOpen}
        existingDocuments={documents}
        targetDocument={versionTargetDoc}
        onClose={() => setUploadOpen(false)}
        onUploaded={() => {
          void Promise.all([refreshDocuments(), refreshQuotas()]);
        }}
      />

      <SourceInspector
        citation={inspectedCitation}
        onClose={clearCitation}
      />
    </div>
  );
}
