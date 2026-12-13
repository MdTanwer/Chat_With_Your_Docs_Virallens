'use client';

import { useState } from 'react';
import type { DecisionTracePanelProps } from '@repo/shared';
import { ChevronDownIcon } from '@/components/icons';
import { Badge } from '@/components/ui/Badge';

function getOutcomeBadge(trace: DecisionTracePanelProps['trace']): {
  label: string;
  tone: 'success' | 'warning' | 'danger' | 'indigo' | 'neutral';
  toggleTitle: string;
} {
  if (trace.outcome === 'abstained' || trace.outcome === 'no_ready_documents') {
    return {
      label: 'Abstained',
      tone: 'warning',
      toggleTitle: 'Why did I abstain?',
    };
  }
  if (trace.outcome === 'auto_summary') {
    return {
      label: 'Auto-summary',
      tone: 'indigo',
      toggleTitle: 'Why this answer?',
    };
  }
  if (trace.outcome === 'clarification') {
    return {
      label: 'Clarification',
      tone: 'neutral',
      toggleTitle: 'Why this answer?',
    };
  }
  if (trace.verification.status === 'contradicts_source') {
    return {
      label: 'Contradiction',
      tone: 'danger',
      toggleTitle: 'Why was this flagged?',
    };
  }
  if (
    trace.verification.status === 'unverified' ||
    trace.verification.status === 'nli_unavailable' ||
    trace.verification.flaggedClaims.length > 0
  ) {
    return {
      label: 'Needs review',
      tone: 'warning',
      toggleTitle: 'Why was this flagged?',
    };
  }
  return {
    label: 'Verified',
    tone: 'success',
    toggleTitle: 'Why this answer?',
  };
}

function clampPercent(score: number): number {
  return Math.round(Math.max(0, Math.min(1, score)) * 100);
}

/**
 * Collapsible decision & verification transparency drawer inside assistant messages.
 * Explains retrieval scope, query rewriting, abstention causes, and flagged claims.
 */
export function DecisionTracePanel({
  trace,
  citations,
  defaultExpanded,
  onInspectCitation,
}: DecisionTracePanelProps) {
  const shouldAutoExpand =
    trace.outcome === 'abstained' ||
    trace.verification.status === 'contradicts_source' ||
    trace.verification.status === 'unverified' ||
    trace.verification.status === 'nli_unavailable' ||
    trace.verification.flaggedClaims.length > 0;

  const [expanded, setExpanded] = useState<boolean>(
    defaultExpanded ?? shouldAutoExpand
  );

  const badge = getOutcomeBadge(trace);

  return (
    <div className="rounded-xl border border-slate-200/80 bg-slate-50/60 text-xs text-slate-600">
      <button
        type="button"
        aria-expanded={expanded}
        onClick={() => setExpanded((prev) => !prev)}
        className="flex w-full items-center justify-between gap-2 px-3 py-2 text-left transition hover:bg-slate-100/70"
      >
        <div className="flex items-center gap-2">
          <span className="font-semibold text-slate-700">
            {badge.toggleTitle}
          </span>
          <Badge tone={badge.tone}>{badge.label}</Badge>
        </div>
        <ChevronDownIcon
          className={`h-3.5 w-3.5 text-slate-400 transition-transform ${
            expanded ? 'rotate-180' : ''
          }`}
        />
      </button>

      {expanded && (
        <div className="space-y-2.5 border-t border-slate-200/70 px-3 py-2.5 leading-5">
          {trace.abstentionReason && (
            <div className="rounded-lg border border-amber-200 bg-amber-50/70 px-2.5 py-2 text-amber-900">
              <span className="font-semibold">Decision reason:</span>{' '}
              {trace.abstentionReason}
            </div>
          )}

          {trace.outcome === 'auto_summary' && (
            <p>
              Generated from your document&apos;s ingestion summary across 1
              selected document instead of passage search.
            </p>
          )}

          {trace.outcome === 'clarification' && (
            <p>
              Detected a broad summary request with {trace.scopeDocCount}{' '}
              documents in scope. Select one document in the sidebar to summarize
              it directly.
            </p>
          )}

          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-slate-500">
            <span>
              {trace.scopeDocCount} doc{trace.scopeDocCount === 1 ? '' : 's'} in
              scope
            </span>
            {trace.outcome !== 'auto_summary' &&
              trace.outcome !== 'clarification' && (
                <>
                  <span>
                    {trace.chunksRetrieved} passage
                    {trace.chunksRetrieved === 1 ? '' : 's'} retrieved
                  </span>
                  <span>{trace.chunksCited} cited</span>
                </>
              )}
            {typeof trace.topRelevanceScore === 'number' && (
              <span>
                {trace.rerankerUsed ? 'Top rerank match' : 'Top semantic match'}
                : {clampPercent(trace.topRelevanceScore)}%
              </span>
            )}
          </div>

          {trace.rewrittenQuery && (
            <p className="text-[11px] text-slate-500">
              <span className="font-semibold text-slate-600">Searched as:</span>{' '}
              &ldquo;{trace.rewrittenQuery}&rdquo;
            </p>
          )}

          {trace.outcome === 'answered' && (
            <div className="space-y-2">
              {trace.verification.status === 'verified' && (
                <p className="text-[11px] text-emerald-700">
                  Passed numeric/date/unit checks and NLI source entailment
                  verification.
                </p>
              )}

              {trace.verification.status === 'nli_unavailable' && (
                <p className="text-[11px] text-amber-800">
                  Passed deterministic checks, but semantic NLI verification was
                  unavailable (marked unverified fail-closed).
                </p>
              )}

              {trace.verification.flaggedClaims.length > 0 && (
                <div className="space-y-1.5">
                  <p className="text-[11px] font-semibold tracking-wide text-slate-500 uppercase">
                    Flagged claims
                  </p>
                  <ul className="space-y-1.5">
                    {trace.verification.flaggedClaims.map((claim, idx) => (
                      <li
                        key={idx}
                        className="rounded-lg border border-slate-200/80 bg-white px-2.5 py-2"
                      >
                        <div className="flex flex-wrap items-center gap-1.5">
                          <Badge
                            tone={
                              claim.severity === 'contradiction'
                                ? 'danger'
                                : 'warning'
                            }
                          >
                            {claim.severity === 'contradiction'
                              ? 'Contradiction'
                              : 'Unverified'}
                          </Badge>
                          <span className="text-[11px] font-medium text-slate-700">
                            {claim.reason}
                          </span>
                          {claim.citedIndices.map((citIdx) => {
                            const matched = citations.find(
                              (c) => c.index === citIdx
                            );
                            if (!matched) return null;
                            return (
                              <button
                                key={citIdx}
                                type="button"
                                onClick={() => onInspectCitation(matched)}
                                className="rounded bg-indigo-50 px-1.5 py-0.5 text-[10px] font-semibold text-[#5046E5] transition hover:bg-indigo-100"
                              >
                                [{citIdx}]
                              </button>
                            );
                          })}
                        </div>
                        {claim.excerpt && (
                          <p className="mt-1 text-[11px] text-slate-500">
                            &ldquo;{claim.excerpt}&rdquo;
                          </p>
                        )}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
