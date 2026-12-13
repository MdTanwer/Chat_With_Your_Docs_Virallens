import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { CitationItem, DecisionTrace } from '@repo/shared';
import { DecisionTracePanel } from '../DecisionTracePanel';

const sampleCitation: CitationItem = {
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

describe('DecisionTracePanel', () => {
  afterEach(() => {
    cleanup();
  });

  it('starts collapsed on verified answers and expands on click to show retrieval and verification details', () => {
    const trace: DecisionTrace = {
      outcome: 'answered',
      rewrittenQuery: 'What was Q4 2025 total revenue?',
      scopeDocCount: 2,
      chunksRetrieved: 5,
      chunksCited: 1,
      rerankerUsed: true,
      topRelevanceScore: 0.91,
      verification: {
        status: 'verified',
        nliEnabled: true,
        flaggedClaims: [],
      },
    };

    render(
      <DecisionTracePanel
        trace={trace}
        citations={[sampleCitation]}
        onInspectCitation={vi.fn()}
      />
    );

    const toggle = screen.getByRole('button', { name: /Why this answer\?/i });
    expect(toggle.getAttribute('aria-expanded')).toBe('false');
    expect(screen.getByText('Verified')).toBeTruthy();
    expect(screen.queryByText(/Top rerank match/i)).toBeNull();

    fireEvent.click(toggle);
    expect(toggle.getAttribute('aria-expanded')).toBe('true');
    expect(screen.getByText(/2 docs in scope/i)).toBeTruthy();
    expect(screen.getByText(/5 passages retrieved/i)).toBeTruthy();
    expect(screen.getByText(/Top rerank match: 91%/i)).toBeTruthy();
    expect(
      screen.getByText(/What was Q4 2025 total revenue\?/i)
    ).toBeTruthy();
    expect(
      screen.getByText(
        /Passed numeric\/date\/unit checks and NLI source entailment verification/i
      )
    ).toBeTruthy();
  });

  it('auto-expands on abstained answers and displays abstentionReason', () => {
    const trace: DecisionTrace = {
      outcome: 'abstained',
      scopeDocCount: 1,
      chunksRetrieved: 0,
      chunksCited: 0,
      rerankerUsed: true,
      topRelevanceScore: 0.18,
      abstentionReason: 'Retrieved passages did not meet confidence thresholds.',
      verification: {
        status: 'skipped',
        nliEnabled: false,
        flaggedClaims: [],
      },
    };

    render(
      <DecisionTracePanel
        trace={trace}
        citations={[]}
        onInspectCitation={vi.fn()}
      />
    );

    const toggle = screen.getByRole('button', { name: /Why did I abstain\?/i });
    expect(toggle.getAttribute('aria-expanded')).toBe('true');
    expect(
      screen.getByText(
        /Retrieved passages did not meet confidence thresholds\./i
      )
    ).toBeTruthy();
    expect(screen.getByText(/Top rerank match: 18%/i)).toBeTruthy();
  });

  it('auto-expands on contradictions/flagged claims and triggers citation inspection on click', () => {
    const onInspectCitation = vi.fn();
    const trace: DecisionTrace = {
      outcome: 'answered',
      scopeDocCount: 1,
      chunksRetrieved: 3,
      chunksCited: 1,
      rerankerUsed: false,
      topRelevanceScore: 0.78,
      verification: {
        status: 'contradicts_source',
        nliEnabled: true,
        flaggedClaims: [
          {
            excerpt: 'Q4 revenue fell to $12M [1].',
            severity: 'contradiction',
            reason: 'Numeric mismatch: $12M is not in source',
            citedIndices: [1],
          },
        ],
      },
    };

    render(
      <DecisionTracePanel
        trace={trace}
        citations={[sampleCitation]}
        onInspectCitation={onInspectCitation}
      />
    );

    const toggle = screen.getByRole('button', { name: /Why was this flagged\?/i });
    expect(toggle.getAttribute('aria-expanded')).toBe('true');
    expect(screen.getAllByText('Contradiction')).toHaveLength(2);
    expect(
      screen.getByText('Numeric mismatch: $12M is not in source')
    ).toBeTruthy();
    expect(screen.getByText(/Q4 revenue fell to \$12M \[1\]\./i)).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: '[1]' }));
    expect(onInspectCitation).toHaveBeenCalledWith(sampleCitation);
  });
});
