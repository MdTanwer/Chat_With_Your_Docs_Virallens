import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { computeHighlightBoxes, PdfPageViewer } from '../PdfPageViewer';

const {
  mockGetDocument,
  mockGetPage,
  mockRender,
  mockGetTextContent,
  mockDestroy,
  mockWorkerOptions,
} = vi.hoisted(() => ({
  mockGetDocument: vi.fn(),
  mockGetPage: vi.fn(),
  mockRender: vi.fn(),
  mockGetTextContent: vi.fn(),
  mockDestroy: vi.fn().mockResolvedValue(undefined),
  mockWorkerOptions: { workerSrc: '' },
}));

vi.mock('pdfjs-dist', () => ({
  GlobalWorkerOptions: mockWorkerOptions,
  Util: {
    transform: (m1: number[], m2: number[]) => [
      m1[0] * m2[0],
      0,
      0,
      m1[3] * m2[3],
      (m1[4] ?? 0) + (m2[4] ?? 0),
      (m1[5] ?? 0) + (m2[5] ?? 0),
    ],
  },
  getDocument: mockGetDocument,
}));

describe('PdfPageViewer', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockWorkerOptions.workerSrc = '';
    mockDestroy.mockResolvedValue(undefined);

    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(
      {} as CanvasRenderingContext2D
    );
    URL.createObjectURL = vi.fn(() => 'blob:mock-pdf');
    URL.revokeObjectURL = vi.fn();

    mockRender.mockReturnValue({
      promise: Promise.resolve(),
      cancel: vi.fn(),
    });
    mockGetTextContent.mockResolvedValue({
      items: [
        {
          str: 'Revenue rose to $42M in Q4.',
          transform: [1, 0, 0, 12, 40, 120],
          width: 180,
          height: 12,
        },
        {
          str: 'Unrelated footer text',
          transform: [1, 0, 0, 10, 40, 580],
          width: 120,
          height: 10,
        },
      ],
    });
    mockGetPage.mockImplementation(async () => ({
      getViewport: ({ scale }: { scale: number }) => ({
        width: 600 * scale,
        height: 800 * scale,
        transform: [scale, 0, 0, scale, 0, 0],
      }),
      getTextContent: mockGetTextContent,
      render: mockRender,
    }));
    mockGetDocument.mockReturnValue({
      promise: Promise.resolve({
        numPages: 5,
        getPage: mockGetPage,
        destroy: mockDestroy,
      }),
    });
  });

  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('fetches authenticated PDF file, sets self-hosted worker, renders cited page, and highlights matching text', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(new Uint8Array([37, 80, 68, 70]), {
        status: 200,
        headers: {
          'Content-Type': 'application/pdf',
          'x-document-version': '2',
          'x-document-version-active': 'true',
        },
      })
    );
    vi.stubGlobal('fetch', fetchMock);

    render(
      <PdfPageViewer
        documentId="doc-1"
        versionId="ver-2"
        initialPage={3}
        highlightText="Revenue rose to $42M in Q4."
        documentTitle="Annual Report"
      />
    );

    await waitFor(() => {
      expect(screen.getByText('Page 3 / 5')).toBeTruthy();
    });

    expect(fetchMock).toHaveBeenCalledWith(
      '/api/documents/doc-1/file?versionId=ver-2',
      expect.objectContaining({ credentials: 'include' })
    );
    expect(mockWorkerOptions.workerSrc).toBe('/pdf.worker.min.mjs');
    expect(mockGetPage).toHaveBeenCalledWith(3);

    await waitFor(() => {
      expect(screen.getAllByTestId('pdf-highlight-box')).toHaveLength(1);
    });

    // Navigate away and verify Jump to p.3 button appears and returns to page 3
    fireEvent.click(screen.getByRole('button', { name: 'Next page' }));
    await waitFor(() => {
      expect(screen.getByText('Page 4 / 5')).toBeTruthy();
    });
    expect(screen.queryByTestId('pdf-highlight-box')).toBeNull();

    fireEvent.click(screen.getByRole('button', { name: 'Jump to p.3' }));
    await waitFor(() => {
      expect(screen.getByText('Page 3 / 5')).toBeTruthy();
    });

    // Zoom control
    fireEvent.click(screen.getByRole('button', { name: 'Zoom in' }));
    expect(screen.getByText('125%')).toBeTruthy();
  });

  it('shows superseded version banner when x-document-version-active is false', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(new Uint8Array([37, 80, 68, 70]), {
          status: 200,
          headers: {
            'Content-Type': 'application/pdf',
            'x-document-version': '1',
            'x-document-version-active': 'false',
          },
        })
      )
    );

    render(
      <PdfPageViewer
        documentId="doc-1"
        versionId="ver-1"
        initialPage={1}
        documentTitle="Annual Report"
      />
    );

    await waitFor(() => {
      expect(screen.getByRole('status').textContent).toContain(
        'Viewing cited v1 — a newer version is now active'
      );
    });
  });

  it('renders clean unavailable message when backend returns 404', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(new Response(null, { status: 404 }))
    );

    render(
      <PdfPageViewer
        documentId="doc-1"
        versionId="ver-1"
        initialPage={2}
        documentTitle="Deleted PDF"
      />
    );

    await waitFor(() => {
      expect(screen.getByRole('alert').textContent).toContain(
        'Original PDF file is unavailable or was deleted.'
      );
    });
  });

  it('computes percentage highlight boxes accurately', () => {
    const boxes = computeHighlightBoxes(
      [
        {
          str: 'Enterprise uptime is 99.9%',
          transform: [1, 0, 0, 12, 60, 120],
          width: 150,
          height: 12,
        },
        {
          str: 'Copyright notice',
          transform: [1, 0, 0, 10, 60, 700],
          width: 100,
          height: 10,
        },
      ],
      { width: 600, height: 800, transform: [1, 0, 0, 1, 0, 0] },
      (m1, m2) => [
        m1[0] * m2[0],
        0,
        0,
        m1[3] * m2[3],
        (m1[4] ?? 0) + (m2[4] ?? 0),
        (m1[5] ?? 0) + (m2[5] ?? 0),
      ],
      'The Enterprise uptime guarantee is 99.9%.'
    );

    expect(boxes).toHaveLength(1);
    expect(boxes[0]?.leftPct).toBeCloseTo(10, 1);
    expect(boxes[0]?.widthPct).toBeCloseTo(25, 1);
  });
});
