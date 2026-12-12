'use client';

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { DocumentSummaryItem, UseDocumentsOptions } from '@repo/shared';
import { api } from '@/lib/api';
import { getErrorMessage } from '@/lib/errors';

export type { UseDocumentsOptions };

/** Manages document listing, pending ingestion polling, selection scope, retry, and delete actions. */
export function useDocuments({
  enabled,
  onError,
  onClearError,
  onAfterDelete,
}: UseDocumentsOptions) {
  const [documents, setDocuments] = useState<DocumentSummaryItem[]>([]);
  const [docsLoading, setDocsLoading] = useState(true);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);

  const callbacksRef = useRef({ onError, onClearError, onAfterDelete });
  callbacksRef.current = { onError, onClearError, onAfterDelete };

  const refreshDocuments = useCallback(async () => {
    try {
      const data = await api.documents.list();
      setDocuments(data.documents);
    } catch {
      // handled gracefully; existing list remains
    } finally {
      setDocsLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!enabled) return;
    let active = true;
    async function loadInitial() {
      try {
        const data = await api.documents.list();
        if (active) {
          setDocuments(data.documents);
        }
      } catch {
        // handled gracefully; empty list remains
      } finally {
        if (active) {
          setDocsLoading(false);
        }
      }
    }
    void loadInitial();
    return () => {
      active = false;
    };
  }, [enabled]);

  const hasPendingDocs = useMemo(
    () =>
      documents.some(
        (d) => d.status === 'uploading' || d.status === 'processing'
      ),
    [documents]
  );

  useEffect(() => {
    if (!enabled || !hasPendingDocs) return;
    const timer = setInterval(() => {
      void refreshDocuments();
    }, 1500);
    return () => clearInterval(timer);
  }, [enabled, hasPendingDocs, refreshDocuments]);

  const readyDocuments = useMemo(
    () => documents.filter((d) => d.status === 'ready'),
    [documents]
  );

  const toggleSelect = useCallback((docId: string) => {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId]
    );
  }, []);

  const retryDocument = useCallback(
    async (docId: string) => {
      callbacksRef.current.onClearError();
      try {
        await api.documents.retry(docId);
        await refreshDocuments();
      } catch (err) {
        callbacksRef.current.onError(
          getErrorMessage(err, 'Failed to retry document processing.')
        );
        throw err;
      }
    },
    [refreshDocuments]
  );

  const deleteDocument = useCallback(
    async (docId: string) => {
      callbacksRef.current.onClearError();
      try {
        await api.documents.remove(docId);
        setSelectedDocIds((prev) => prev.filter((id) => id !== docId));
        await Promise.all([
          refreshDocuments(),
          callbacksRef.current.onAfterDelete?.() ?? Promise.resolve(),
        ]);
      } catch (err) {
        callbacksRef.current.onError(
          getErrorMessage(err, 'Failed to delete document.')
        );
        throw err;
      }
    },
    [refreshDocuments]
  );

  return {
    documents,
    docsLoading,
    readyDocuments,
    selectedDocIds,
    setSelectedDocIds,
    refreshDocuments,
    toggleSelect,
    retryDocument,
    deleteDocument,
  };
}
