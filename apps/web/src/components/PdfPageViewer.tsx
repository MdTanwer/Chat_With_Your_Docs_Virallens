'use client';

import { useEffect, useMemo, useRef, useState } from 'react';
import type { PdfPageViewerProps } from '@repo/shared';
import { api } from '@/lib/api';

export interface HighlightBox {
  leftPct: number;
  topPct: number;
  widthPct: number;
  heightPct: number;
}

export interface PdfTextItemLike {
  str: string;
  transform: number[];
  width: number;
  height: number;
}

export interface PdfViewportLike {
  width: number;
  height: number;
  transform: number[];
}

const HIGHLIGHT_STOPWORDS = new Set([
  'the',
  'and',
  'for',
  'with',
  'from',
  'that',
  'this',
  'were',
  'was',
  'are',
  'have',
  'has',
  'not',
  'into',
  'your',
  'within',
  'about',
]);

function normalizeTextTokens(raw: string): string[] {
  return raw
    .toLowerCase()
    .replace(/\[[^\]]*\]/g, ' ')
    .replace(/[^a-z0-9.$%]+/g, ' ')
    .trim()
    .split(/\s+/)
    .filter((tok) => tok.length >= 3 && !HIGHLIGHT_STOPWORDS.has(tok));
}

/**
 * Computes percentage-positioned highlight boxes for PDF text items matching
 * significant tokens/numbers from the cited excerpt.
 */
export function computeHighlightBoxes(
  textItems: PdfTextItemLike[],
  viewport: PdfViewportLike,
  utilTransform: (m1: number[], m2: number[]) => number[],
  highlightText?: string | null
): HighlightBox[] {
  if (!highlightText || viewport.width <= 0 || viewport.height <= 0) {
    return [];
  }

  const targetTokens = new Set(normalizeTextTokens(highlightText));
  if (targetTokens.size === 0) {
    return [];
  }

  const normalizedFull = highlightText.toLowerCase().replace(/\s+/g, ' ');
  const boxes: HighlightBox[] = [];

  for (const item of textItems) {
    const rawStr = item.str?.trim();
    if (!rawStr || !Array.isArray(item.transform) || item.transform.length < 6) {
      continue;
    }

    const itemLower = rawStr.toLowerCase();
    const itemTokens = normalizeTextTokens(rawStr);
    const hasTokenOverlap = itemTokens.some((tok) => targetTokens.has(tok));
    const hasPhraseMatch =
      rawStr.length >= 6 && normalizedFull.includes(itemLower);

    if (!hasTokenOverlap && !hasPhraseMatch) {
      continue;
    }

    const tx = utilTransform(viewport.transform, item.transform);
    const scaleX = Math.hypot(tx[0] ?? 0, tx[1] ?? 0);
    const scaleY = Math.hypot(tx[2] ?? 0, tx[3] ?? 0);
    const boxHeight = Math.max(scaleY, (item.height || 10) * (viewport.transform[0] || 1));
    const boxWidth = Math.max(
      item.width ? item.width * Math.abs(viewport.transform[0] || 1) : scaleX * rawStr.length * 0.55,
      8
    );

    const leftPx = tx[4] ?? 0;
    const topPx = (tx[5] ?? 0) - boxHeight;

    const leftPct = Math.max(0, Math.min(100, (leftPx / viewport.width) * 100));
    const topPct = Math.max(0, Math.min(100, (topPx / viewport.height) * 100));
    const widthPct = Math.max(
      0.5,
      Math.min(100 - leftPct, (boxWidth / viewport.width) * 100)
    );
    const heightPct = Math.max(
      0.8,
      Math.min(100 - topPct, (boxHeight / viewport.height) * 100)
    );

    boxes.push({ leftPct, topPct, widthPct, heightPct });
    if (boxes.length >= 40) {
      break;
    }
  }

  return boxes;
}

type PdfDocumentHandle = {
  numPages: number;
  getPage: (pageNum: number) => Promise<{
    getViewport: (opts: { scale: number }) => PdfViewportLike;
    getTextContent: () => Promise<{ items: unknown[] }>;
    render: (params: {
      canvasContext: CanvasRenderingContext2D;
      canvas: HTMLCanvasElement;
      viewport: PdfViewportLike;
      transform?: number[];
    }) => { promise: Promise<void>; cancel: () => void };
  }>;
  destroy: () => Promise<void>;
};

const MIN_SCALE = 0.75;
const MAX_SCALE = 2.0;
const SCALE_STEP = 0.25;

/**
 * Self-hosted PDF.js canvas page viewer with excerpt highlight overlay,
 * version banner, page navigation, zoom, and same-origin Blob open button.
 */
export function PdfPageViewer({
  documentId,
  versionId,
  initialPage,
  highlightText,
  documentTitle,
}: PdfPageViewerProps) {
  const targetPage = Math.max(1, initialPage ?? 1);
  const [pdfDoc, setPdfDoc] = useState<PdfDocumentHandle | null>(null);
  const [numPages, setNumPages] = useState<number>(0);
  const [currentPage, setCurrentPage] = useState<number>(targetPage);
  const [scale, setScale] = useState<number>(1.0);
  const [loading, setLoading] = useState<boolean>(true);
  const [rendering, setRendering] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [blobUrl, setBlobUrl] = useState<string | null>(null);
  const [versionInfo, setVersionInfo] = useState<{
    versionNumber: string | null;
    isActive: boolean;
  } | null>(null);
  const [highlights, setHighlights] = useState<HighlightBox[]>([]);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const utilTransformRef = useRef<((m1: number[], m2: number[]) => number[]) | null>(
    null
  );

  useEffect(() => {
    setCurrentPage(targetPage);
  }, [targetPage, documentId, versionId]);

  useEffect(() => {
    let active = true;
    const controller = new AbortController();
    let loadedDoc: PdfDocumentHandle | null = null;
    let objectUrl: string | null = null;

    async function loadPdf() {
      setLoading(true);
      setError(null);
      setPdfDoc(null);
      setHighlights([]);
      setVersionInfo(null);

      try {
        const res = await fetch(api.documents.fileUrl(documentId, versionId), {
          credentials: 'include',
          signal: controller.signal,
        });

        if (!res.ok) {
          throw new Error(
            res.status === 404
              ? 'Original PDF file is unavailable or was deleted.'
              : `Unable to load PDF preview (status ${res.status}).`
          );
        }

        const versionHeader = res.headers.get('x-document-version');
        const activeHeader = res.headers.get('x-document-version-active');
        if (active && versionHeader) {
          setVersionInfo({
            versionNumber: versionHeader,
            isActive: activeHeader !== 'false',
          });
        }

        const arrayBuffer = await res.arrayBuffer();
        if (!active) return;

        if (typeof URL.createObjectURL === 'function') {
          objectUrl = URL.createObjectURL(
            new Blob([arrayBuffer], { type: 'application/pdf' })
          );
          setBlobUrl(objectUrl);
        }

        const pdfjs = await import('pdfjs-dist');
        pdfjs.GlobalWorkerOptions.workerSrc = '/pdf.worker.min.mjs';
        utilTransformRef.current = pdfjs.Util.transform as (
          m1: number[],
          m2: number[]
        ) => number[];

        const loadingTask = pdfjs.getDocument({
          data: new Uint8Array(arrayBuffer),
        });
        const doc = (await loadingTask.promise) as unknown as PdfDocumentHandle;

        if (!active) {
          await Promise.resolve(doc.destroy?.()).catch(() => undefined);
          return;
        }

        loadedDoc = doc;
        setPdfDoc(doc);
        setNumPages(doc.numPages);
        setCurrentPage(Math.min(Math.max(1, targetPage), Math.max(1, doc.numPages)));
      } catch (err) {
        if (!active || (err as Error).name === 'AbortError') return;
        setError(
          err instanceof Error
            ? err.message
            : 'Original PDF file is unavailable or was deleted.'
        );
      } finally {
        if (active) {
          setLoading(false);
        }
      }
    }

    void loadPdf();

    return () => {
      active = false;
      controller.abort();
      if (loadedDoc) {
        void Promise.resolve(loadedDoc.destroy?.()).catch(() => undefined);
      }
      if (objectUrl && typeof URL.revokeObjectURL === 'function') {
        URL.revokeObjectURL(objectUrl);
      }
      setBlobUrl(null);
    };
  }, [documentId, versionId, targetPage]);

  useEffect(() => {
    if (!pdfDoc) return;
    let active = true;
    let renderTask: { promise: Promise<void>; cancel: () => void } | null = null;

    async function renderPage() {
      const canvas = canvasRef.current;
      if (!canvas || !pdfDoc) return;

      setRendering(true);
      setHighlights([]);
      try {
        const page = await pdfDoc.getPage(currentPage);
        if (!active) return;

        const viewport = page.getViewport({ scale });
        const dpr = typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1;

        canvas.width = Math.max(1, Math.floor(viewport.width * dpr));
        canvas.height = Math.max(1, Math.floor(viewport.height * dpr));
        canvas.style.width = `${Math.floor(viewport.width)}px`;
        canvas.style.height = `${Math.floor(viewport.height)}px`;

        const ctx = canvas.getContext('2d');
        if (!ctx) return;

        renderTask = page.render({
          canvasContext: ctx,
          canvas,
          viewport,
          transform: dpr !== 1 ? [dpr, 0, 0, dpr, 0, 0] : undefined,
        });
        await renderTask.promise;
        if (!active) return;

        const shouldHighlight =
          Boolean(highlightText) && (initialPage == null || currentPage === targetPage);
        if (shouldHighlight && utilTransformRef.current) {
          const textContent = await page.getTextContent();
          if (!active) return;
          const items = (textContent.items ?? []) as PdfTextItemLike[];
          setHighlights(
            computeHighlightBoxes(
              items,
              viewport,
              utilTransformRef.current,
              highlightText
            )
          );
        }
      } catch (err) {
        if (!active) return;
        const name = (err as Error)?.name;
        if (name === 'RenderingCancelledException') return;
        setError('Failed to render PDF page.');
      } finally {
        if (active) {
          setRendering(false);
        }
      }
    }

    void renderPage();

    return () => {
      active = false;
      renderTask?.cancel();
    };
  }, [pdfDoc, currentPage, scale, highlightText, initialPage, targetPage]);

  const zoomPercent = useMemo(() => Math.round(scale * 100), [scale]);

  return (
    <div className="overflow-hidden rounded-xl border border-slate-200/90 bg-slate-50/70">
      {versionInfo && !versionInfo.isActive && (
        <div
          role="status"
          className="border-b border-amber-200 bg-amber-50 px-3 py-2 text-xs font-medium text-amber-900"
        >
          Viewing cited v{versionInfo.versionNumber} — a newer version is now
          active
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200/80 bg-white px-3 py-2">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            disabled={loading || currentPage <= 1}
            onClick={() => setCurrentPage((p) => Math.max(1, p - 1))}
            aria-label="Previous page"
            className="rounded-md border border-slate-200 px-2 py-1 text-xs font-medium text-slate-700 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-40"
          >
            Prev
          </button>
          <span className="px-1.5 text-xs font-medium text-slate-600 tabular-nums">
            {numPages > 0 ? `Page ${currentPage} / ${numPages}` : 'Loading…'}
          </span>
          <button
            type="button"
            disabled={loading || numPages === 0 || currentPage >= numPages}
            onClick={() => setCurrentPage((p) => Math.min(numPages, p + 1))}
            aria-label="Next page"
            className="rounded-md border border-slate-200 px-2 py-1 text-xs font-medium text-slate-700 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-40"
          >
            Next
          </button>
          {initialPage != null && numPages > 0 && currentPage !== targetPage && (
            <button
              type="button"
              onClick={() => setCurrentPage(Math.min(targetPage, numPages))}
              className="ml-1 rounded-md bg-indigo-50 px-2 py-1 text-[11px] font-semibold text-[#5046E5] transition hover:bg-indigo-100"
            >
              Jump to p.{targetPage}
            </button>
          )}
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            disabled={loading || scale <= MIN_SCALE}
            onClick={() =>
              setScale((s) => Math.max(MIN_SCALE, Number((s - SCALE_STEP).toFixed(2))))
            }
            aria-label="Zoom out"
            className="rounded-md border border-slate-200 px-2 py-1 text-xs font-semibold text-slate-700 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-40"
          >
            -
          </button>
          <span className="w-11 text-center text-xs font-medium text-slate-600 tabular-nums">
            {zoomPercent}%
          </span>
          <button
            type="button"
            disabled={loading || scale >= MAX_SCALE}
            onClick={() =>
              setScale((s) => Math.min(MAX_SCALE, Number((s + SCALE_STEP).toFixed(2))))
            }
            aria-label="Zoom in"
            className="rounded-md border border-slate-200 px-2 py-1 text-xs font-semibold text-slate-700 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-40"
          >
            +
          </button>
          {blobUrl && (
            <button
              type="button"
              onClick={() =>
                window.open(blobUrl, '_blank', 'noopener,noreferrer')
              }
              className="ml-1 rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] font-semibold text-slate-700 transition hover:bg-slate-100"
            >
              Open PDF
            </button>
          )}
        </div>
      </div>

      <div className="max-h-[28rem] overflow-auto p-3">
        {error ? (
          <div
            role="alert"
            className="rounded-lg border border-slate-200 bg-white px-4 py-6 text-center text-xs text-slate-600"
          >
            {error}
          </div>
        ) : (
          <div className="relative mx-auto w-fit overflow-hidden rounded-lg border border-slate-200 bg-white shadow-xs">
            {(loading || rendering) && (
              <div className="absolute inset-0 z-10 flex items-center justify-center bg-white/70 text-xs font-medium text-slate-500">
                Rendering PDF page…
              </div>
            )}
            <canvas
              ref={canvasRef}
              aria-label={`PDF page ${currentPage} of ${documentTitle}`}
              className="block max-w-full"
            />
            {highlights.length > 0 && (
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-0"
              >
                {highlights.map((box, idx) => (
                  <div
                    key={idx}
                    data-testid="pdf-highlight-box"
                    style={{
                      left: `${box.leftPct}%`,
                      top: `${box.topPct}%`,
                      width: `${box.widthPct}%`,
                      height: `${box.heightPct}%`,
                    }}
                    className="absolute rounded-[2px] bg-amber-300/40 ring-1 ring-amber-400/60"
                  />
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
