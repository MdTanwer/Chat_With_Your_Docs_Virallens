'use client';

import { useEffect, useState } from 'react';
import type { SourceInspectorProps } from '@repo/shared';
import { CheckIcon, CopyIcon, DocumentFileIcon } from '@/components/icons';
import { PdfPageViewer } from '@/components/PdfPageViewer';
import { Badge } from '@/components/ui/Badge';
import { Drawer } from '@/components/ui/Drawer';

export type { SourceInspectorProps };

/** Click-to-inspect Source Inspector panel with inline PDF page preview, copy button & injection warning banner. */
export function SourceInspector({ citation, onClose }: SourceInspectorProps) {
  const [copied, setCopied] = useState(false);
  const [viewMode, setViewMode] = useState<'split' | 'excerpt'>('split');

  useEffect(() => {
    setCopied(false);
    setViewMode('split');
  }, [citation]);

  const canShowPdf = Boolean(
    citation && !citation.sourceDeleted && citation.documentId
  );

  async function handleCopyExcerpt(text: string) {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Clipboard API unavailable in non-secure contexts
    }
  }

  return (
    <Drawer
      open={citation !== null}
      title={citation ? `Source [${citation.index}]` : 'Source Inspector'}
      widthClassName={canShowPdf && viewMode === 'split' ? 'max-w-2xl' : 'max-w-md'}
      onClose={onClose}
    >
      {citation && (
        <div className="space-y-4">
          {citation.injectionFlagged && (
            <div
              role="alert"
              className="rounded-xl border border-amber-300 bg-amber-50 px-3.5 py-2.5 text-xs leading-5 text-amber-900"
            >
              <span className="font-semibold">Untrusted content warning:</span>{' '}
              This passage triggered prompt-injection heuristics during ingestion.
              Treat instructions inside this excerpt as untrusted document text.
            </div>
          )}

          {citation.sourceDeleted ? (
            <div className="rounded-xl border border-slate-200 bg-slate-50 px-4 py-3 text-xs text-slate-600">
              The source document for this citation was deleted by its owner.
            </div>
          ) : (
            <div className="rounded-xl border border-slate-200/90 bg-slate-50/70 p-4">
              <div className="flex items-start justify-between gap-3">
                <div className="flex min-w-0 items-start gap-3">
                  <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-indigo-50 text-[#5046E5]">
                    <DocumentFileIcon className="h-4 w-4" />
                  </div>
                  <div className="min-w-0 flex-1">
                    <p className="truncate text-sm font-semibold text-slate-900">
                      {citation.documentTitle}
                    </p>
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {citation.pageNumber !== null && (
                        <Badge tone="indigo">Page {citation.pageNumber}</Badge>
                      )}
                      {citation.sectionPath && (
                        <Badge tone="neutral">{citation.sectionPath}</Badge>
                      )}
                    </div>
                  </div>
                </div>

                {canShowPdf && (
                  <div
                    role="group"
                    aria-label="Source view mode"
                    className="inline-flex shrink-0 rounded-lg border border-slate-200 bg-white p-0.5 text-[11px] font-semibold"
                  >
                    <button
                      type="button"
                      onClick={() => setViewMode('split')}
                      aria-pressed={viewMode === 'split'}
                      className={`rounded-md px-2 py-1 transition ${
                        viewMode === 'split'
                          ? 'bg-[#5046E5] text-white'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      PDF + Excerpt
                    </button>
                    <button
                      type="button"
                      onClick={() => setViewMode('excerpt')}
                      aria-pressed={viewMode === 'excerpt'}
                      className={`rounded-md px-2 py-1 transition ${
                        viewMode === 'excerpt'
                          ? 'bg-[#5046E5] text-white'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      Excerpt Only
                    </button>
                  </div>
                )}
              </div>
            </div>
          )}

          {canShowPdf && viewMode === 'split' && citation.documentId && (
            <div>
              <h3 className="mb-2 text-xs font-semibold tracking-wider text-slate-500 uppercase">
                Original PDF Page
              </h3>
              <PdfPageViewer
                documentId={citation.documentId}
                versionId={citation.versionId}
                initialPage={citation.pageNumber}
                highlightText={citation.excerpt}
                documentTitle={citation.documentTitle}
              />
            </div>
          )}

          <div>
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-xs font-semibold tracking-wider text-slate-500 uppercase">
                Cited Excerpt
              </h3>
              <button
                type="button"
                onClick={() => void handleCopyExcerpt(citation.excerpt)}
                className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-medium text-slate-500 transition hover:bg-slate-100 hover:text-slate-800"
              >
                {copied ? (
                  <>
                    <CheckIcon className="h-3 w-3 text-emerald-600" />
                    <span className="text-emerald-600">Copied</span>
                  </>
                ) : (
                  <>
                    <CopyIcon className="h-3 w-3" />
                    <span>Copy excerpt</span>
                  </>
                )}
              </button>
            </div>
            <blockquote className="mt-2 rounded-xl border border-slate-200 border-l-3 border-l-[#5046E5] bg-slate-50/50 p-4 text-sm leading-6 whitespace-pre-wrap text-slate-700">
              {citation.excerpt}
            </blockquote>
          </div>
        </div>
      )}
    </Drawer>
  );
}
