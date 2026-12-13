import type {
  CitationItem,
  CitationVerification,
  ConversationTurn,
  FlaggedClaimDetail,
  NumericFact,
  RagTurnResult,
  RankedContextChunk,
  UnitVerificationResult,
  VerificationStatus,
} from '@repo/shared';
import { env } from '../config/env.ts';
import { logger } from '../config/logger.ts';
import {
  ABSTENTION_RESPONSE,
  buildGroundedRagMessages,
} from '../prompts/rag.ts';
import { streamCompletion } from './llm.ts';
import { runNli } from './onnx-pool.ts';
import { fitPremiseToNliLimit } from './tokenizer.ts';

const TABLE_SEPARATOR_REGEX = /^\|(?:\s*:?-{3,}:?\s*\|)+\s*$/;
const TABLE_ROW_REGEX = /^\|.*\|\s*$/;
const HEADING_REGEX = /^#{1,6}\s+/;
const LIST_ITEM_REGEX = /^\s*(?:[-*+]|\d+\.)\s+/;
const FENCE_REGEX = /^(`{3,}|~{3,})/;
const CITATION_REGEX = /\[(\d+)\]/g;
const MALFORMED_CITATION_REGEX =
  /\[(?:sources?\s*#?\s*\d+(?:\s*[,&-]\s*\d+)*|\d+(?:\s*,\s*\d+)+|\d+\s*-\s*\d+)\]/gi;
const FULL_ABSTENTION_REGEX =
  /^I\s+(?:do\s+not|don't)\s+have\s+enough\s+(?:information|evidence)[^.!?\n]*[.!?]?$/i;
const ABBREVIATION_END_REGEX =
  /(?:^|[\s(])(?:dr|mr|mrs|ms|prof|inc|ltd|vs|no|fig|e\.g|i\.e|e|i)$/i;
const MAX_FLAGGED_CLAIMS = 5;
const MAX_FLAGGED_EXCERPT_CHARS = 180;

const MULTIPLIER_MAP: Record<string, number> = {
  k: 1_000,
  thousand: 1_000,
  m: 1_000_000,
  million: 1_000_000,
  b: 1_000_000_000,
  billion: 1_000_000_000,
};

const CURRENCY_MAP: Record<string, string> = {
  $: 'USD',
  usd: 'USD',
  dollar: 'USD',
  dollars: 'USD',
  '€': 'EUR',
  eur: 'EUR',
  euro: 'EUR',
  euros: 'EUR',
  '£': 'GBP',
  gbp: 'GBP',
  pound: 'GBP',
  pounds: 'GBP',
  '₹': 'INR',
  inr: 'INR',
  rupee: 'INR',
  rupees: 'INR',
};

const UNIT_MAP: Record<string, string> = {
  km: 'km',
  mile: 'mile',
  miles: 'mile',
  mi: 'mile',
  kg: 'kg',
  lb: 'lb',
  lbs: 'lb',
  '°c': 'celsius',
  '°f': 'fahrenheit',
  ms: 'ms',
  sec: 'second',
  secs: 'second',
  second: 'second',
  seconds: 'second',
  min: 'minute',
  mins: 'minute',
  minute: 'minute',
  minutes: 'minute',
  hr: 'hour',
  hrs: 'hour',
  hour: 'hour',
  hours: 'hour',
  day: 'day',
  days: 'day',
  week: 'week',
  weeks: 'week',
  month: 'month',
  months: 'month',
  year: 'year',
  years: 'year',
  mb: 'mb',
  gb: 'gb',
  tb: 'tb',
};

const NEGATION_TRIGGERS = [
  'not',
  'no',
  'never',
  'none',
  'neither',
  'nor',
  'without',
  'unless',
  'except',
  'ineligible',
  'prohibited',
  'forbidden',
  'banned',
  'cannot',
  "can't",
  "won't",
  "don't",
  "doesn't",
  "didn't",
  "isn't",
  "aren't",
  'must not',
  'shall not',
  'may not',
];

const STOPWORDS = new Set([
  'a', 'an', 'and', 'are', 'as', 'at', 'be', 'been', 'being', 'by', 'for',
  'from', 'had', 'has', 'have', 'he', 'her', 'his', 'in', 'into', 'is', 'it',
  'its', 'of', 'on', 'or', 'our', 'she', 'that', 'the', 'their', 'them',
  'there', 'these', 'they', 'this', 'those', 'to', 'was', 'were', 'which',
  'who', 'will', 'with', 'would', 'you', 'your',
]);

export interface EmittedBlock {
  text: string;
  inCodeBlock: boolean;
}

/**
 * Buffers streaming LLM deltas into verifiable logical units (prose sentences
 * with trailing citations attached, table rows, list items, headings, and fenced code).
 */
export class BlockBuffer {
  private buffer = '';
  private inCodeFence = false;
  private fenceChar = '';
  private fenceLength = 0;

  pushBlocks(delta: string): EmittedBlock[] {
    if (!delta) return [];
    this.buffer += delta;
    return this.drain(false);
  }

  flushBlocks(): EmittedBlock[] {
    const units = this.drain(true);
    if (this.buffer.length > 0) {
      units.push({ text: this.buffer, inCodeBlock: this.inCodeFence });
      this.buffer = '';
    }
    this.inCodeFence = false;
    this.fenceChar = '';
    this.fenceLength = 0;
    return units;
  }

  push(delta: string): string[] {
    return this.pushBlocks(delta).map((b) => b.text);
  }

  flush(): string[] {
    return this.flushBlocks().map((b) => b.text);
  }

  private drain(isEnd: boolean): EmittedBlock[] {
    const emitted: EmittedBlock[] = [];

    while (this.buffer.length > 0) {
      const consumed = this.tryConsumeNextUnit(isEnd);
      if (consumed === null) {
        break;
      }
      if (consumed.text.length > 0) {
        emitted.push(consumed);
      }
    }

    return emitted;
  }

  private isLineBasedStart(trimmedStart: string): boolean {
    if (this.inCodeFence) return true;
    return (
      trimmedStart.startsWith('|') ||
      HEADING_REGEX.test(trimmedStart) ||
      LIST_ITEM_REGEX.test(this.buffer) ||
      FENCE_REGEX.test(trimmedStart)
    );
  }

  private tryConsumeNextUnit(isEnd: boolean): EmittedBlock | null {
    const leadingNewlineMatch = this.buffer.match(/^[ \t]*\n/);
    if (leadingNewlineMatch) {
      const chunk = leadingNewlineMatch[0];
      const wasInCode = this.inCodeFence;
      this.buffer = this.buffer.slice(chunk.length);
      return { text: chunk, inCodeBlock: wasInCode };
    }

    const trimmedStart = this.buffer.trimStart();

    if (this.isLineBasedStart(trimmedStart)) {
      const nlIndex = this.buffer.indexOf('\n');
      if (nlIndex === -1) {
        if (!isEnd) return null;
        const rest = this.buffer;
        const lineInCode =
          this.inCodeFence || FENCE_REGEX.test(rest.trimStart());
        this.buffer = '';
        this.updateFenceState(rest);
        return { text: rest, inCodeBlock: lineInCode };
      }

      const line = this.buffer.slice(0, nlIndex + 1);
      const lineInCode =
        this.inCodeFence || FENCE_REGEX.test(line.trimStart());
      this.buffer = this.buffer.slice(nlIndex + 1);
      this.updateFenceState(line);
      return { text: line, inCodeBlock: lineInCode };
    }

    const sentenceEndIdx = this.findProseSplitIndex(isEnd);
    if (sentenceEndIdx !== null) {
      const unit = this.buffer.slice(0, sentenceEndIdx);
      this.buffer = this.buffer.slice(sentenceEndIdx);
      return { text: unit, inCodeBlock: false };
    }

    const nlIdx = this.buffer.indexOf('\n');
    if (nlIdx !== -1) {
      const afterNl = this.buffer.slice(nlIdx + 1);
      if (
        isEnd ||
        afterNl.startsWith('\n') ||
        this.looksLikeBlockLine(afterNl)
      ) {
        const unit = this.buffer.slice(0, nlIdx + 1);
        this.buffer = this.buffer.slice(nlIdx + 1);
        return { text: unit, inCodeBlock: false };
      }
    }

    if (isEnd) {
      const rest = this.buffer;
      this.buffer = '';
      return { text: rest, inCodeBlock: false };
    }

    return null;
  }

  private updateFenceState(line: string): void {
    const trimmed = line.trim();
    const match = trimmed.match(FENCE_REGEX);
    if (!match?.[1]) return;

    const marker = match[1];
    const ch = marker[0] ?? '`';
    if (!this.inCodeFence) {
      this.inCodeFence = true;
      this.fenceChar = ch;
      this.fenceLength = marker.length;
    } else if (
      ch === this.fenceChar &&
      marker.length >= this.fenceLength &&
      new RegExp(`^\\${ch}{${this.fenceLength},}\\s*$`).test(trimmed)
    ) {
      this.inCodeFence = false;
      this.fenceChar = '';
      this.fenceLength = 0;
    }
  }

  private looksLikeBlockLine(text: string): boolean {
    const trimmed = text.trimStart();
    return (
      trimmed.startsWith('|') ||
      HEADING_REGEX.test(trimmed) ||
      LIST_ITEM_REGEX.test(text) ||
      FENCE_REGEX.test(trimmed)
    );
  }

  private findProseSplitIndex(isEnd: boolean): number | null {
    const text = this.buffer;
    for (let i = 0; i < text.length; i += 1) {
      const ch = text[i];
      if (ch !== '.' && ch !== '!' && ch !== '?') continue;

      const prev = text[i - 1] ?? '';
      const next = text[i + 1] ?? '';
      if (ch === '.' && /\d/.test(prev) && /\d/.test(next)) continue;
      if (ch === '.' && (prev === '.' || next === '.')) continue;
      if (ch === '.' && ABBREVIATION_END_REGEX.test(text.slice(0, i))) continue;

      let cursor = i + 1;
      while (cursor < text.length && /["')*]/.test(text[cursor] ?? '')) {
        cursor += 1;
      }

      const tail = text.slice(cursor);
      if (tail.length === 0) {
        if (!isEnd) return null;
        return cursor;
      }
      if (!/^[\s\[]/.test(tail)) continue;

      const markerMatch = tail.match(/^((?:[ \t]*(?:\[\d+\]))+)/);
      const afterMarkersIdx = cursor + (markerMatch?.[1]?.length ?? 0);
      const afterMarkers = text.slice(afterMarkersIdx);

      if (
        !isEnd &&
        /^[ \t]*(?:\[(?:\d+(?:\])?)?)?$/.test(afterMarkers)
      ) {
        return null;
      }

      const sepMatch = afterMarkers.match(/^(?:\r?\n|[ \t]+)/);
      return afterMarkersIdx + (sepMatch?.[0]?.length ?? 0);
    }

    return null;
  }
}

/**
 * Parses inline `[n]` citations, strips out-of-range markers (`< 1` or `> maxIndex`),
 * and reports malformed citation patterns such as `[Source 1]` or `[1, 2]`.
 */
export function extractAndSanitizeCitations(
  text: string,
  maxIndex: number
): {
  sanitizedText: string;
  validIndices: number[];
  invalidIndices: number[];
  malformedCitations: string[];
} {
  const validSet = new Set<number>();
  const invalidSet = new Set<number>();
  const malformedCitations: string[] = [];

  for (const m of text.matchAll(MALFORMED_CITATION_REGEX)) {
    if (m[0]) malformedCitations.push(m[0]);
  }

  const sanitized = text
    .replace(CITATION_REGEX, (full, rawNum: string) => {
      const idx = Number.parseInt(rawNum, 10);
      if (Number.isInteger(idx) && idx >= 1 && idx <= maxIndex) {
        validSet.add(idx);
        return full;
      }
      invalidSet.add(idx);
      return '';
    })
    .replace(/[ \t]{2,}/g, (match, offset: number, fullStr: string) => {
      const before = fullStr.slice(0, offset);
      return before.endsWith('\n') || offset === 0 ? match : ' ';
    });

  return {
    sanitizedText: sanitized,
    validIndices: [...validSet].sort((a, b) => a - b),
    invalidIndices: [...invalidSet].sort((a, b) => a - b),
    malformedCitations,
  };
}

/**
 * Extracts structured numeric facts (value, sign, currency, unit, percentage, ISO date)
 * after stripping `[n]` markers and leading ordered-list numbers.
 */
export function extractNumericFacts(text: string): NumericFact[] {
  const withoutCitations = text
    .replace(CITATION_REGEX, ' ')
    .replace(/^\s*\d+\.\s+/, '');

  const facts: NumericFact[] = [];
  const consumedRanges: Array<[number, number]> = [];
  const isConsumed = (start: number) =>
    consumedRanges.some(([s, e]) => start >= s && start < e);

  // 1. ISO dates (YYYY-MM-DD) kept as a single date fact rather than 3 integers.
  for (const match of withoutCitations.matchAll(/\b\d{4}-\d{2}-\d{2}\b/g)) {
    const start = match.index ?? 0;
    consumedRanges.push([start, start + match[0].length]);
    facts.push({
      value: Number.NaN,
      sign: 1,
      rawDate: match[0],
    });
  }

  // 2. General signed numbers with optional currency symbol/code, scale, percentage, or unit.
  const factRegex =
    /(?:^|(?<=[\s(\[:,]))(-)?\s*([$€£₹])?\s*(\d[\d,]*(?:\.\d+)?)\s*(k|thousand|m|million|b|billion)?(?:\s*(%)|\s*(usd|eur|gbp|inr|dollars?|euros?|pounds?|rupees?|km|miles?|mi|kg|lbs?|°[cf]|ms|secs?|seconds?|mins?|minutes?|hrs?|hours?|days?|weeks?|months?|years?|gb|mb|tb)\b)?/gi;

  for (const match of withoutCitations.matchAll(factRegex)) {
    const rawNum = match[3];
    if (!rawNum) continue;
    const matchStart = match.index ?? 0;
    const matchEnd = matchStart + match[0].length;
    if (isConsumed(matchStart)) continue;
    consumedRanges.push([matchStart, matchEnd]);

    const parsedNum = Number.parseFloat(rawNum.replaceAll(',', ''));
    if (!Number.isFinite(parsedNum)) continue;

    const sign: 1 | -1 = match[1] === '-' && parsedNum !== 0 ? -1 : 1;
    const scaleKey = match[4]?.toLowerCase();
    const factor = scaleKey ? MULTIPLIER_MAP[scaleKey] ?? 1 : 1;
    const value = Math.round(parsedNum * factor * 1000) / 1000;

    const prefixCurr = match[2] ? CURRENCY_MAP[match[2]] : undefined;
    const suffixToken = match[6]?.toLowerCase();
    const suffixCurr = suffixToken ? CURRENCY_MAP[suffixToken] : undefined;
    const unit = suffixToken && !suffixCurr ? UNIT_MAP[suffixToken] : undefined;
    const percentage = match[5] === '%' || undefined;
    const currency = prefixCurr ?? suffixCurr;

    facts.push({
      value,
      sign,
      ...(currency ? { currency } : {}),
      ...(unit ? { unit } : {}),
      ...(percentage ? { percentage } : {}),
    });
  }

  return facts;
}

/** Compatibility helper returning canonical string keys for numeric/date facts. */
export function extractNormalizedNumbers(text: string): string[] {
  const keys = new Set<string>();
  for (const fact of extractNumericFacts(text)) {
    if (fact.rawDate) {
      keys.add(fact.rawDate);
    } else {
      const signed = fact.sign === -1 ? -fact.value : fact.value;
      keys.add(String(signed));
    }
  }
  return [...keys];
}

function numericFactMatchesSource(
  hypo: NumericFact,
  sourceFacts: NumericFact[]
): boolean {
  if (hypo.rawDate) {
    return sourceFacts.some((s) => s.rawDate === hypo.rawDate);
  }

  return sourceFacts.some((src) => {
    if (src.rawDate) return false;
    if (src.value !== hypo.value || src.sign !== hypo.sign) return false;
    if (hypo.currency && src.currency !== hypo.currency) return false;
    if (hypo.percentage && !src.percentage) return false;
    if (!hypo.percentage && src.percentage && hypo.currency) return false;
    if (hypo.unit && src.unit !== hypo.unit) return false;
    return true;
  });
}

function formatNumericFactLabel(fact: NumericFact): string {
  if (fact.rawDate) return fact.rawDate;
  const val = `${fact.sign === -1 ? '-' : ''}${fact.value}`;
  if (fact.currency) return `${val} ${fact.currency}`;
  if (fact.percentage) return `${val}%`;
  if (fact.unit) return `${val} ${fact.unit}`;
  return val;
}

function tokenizeContentWords(text: string): string[] {
  return text
    .toLowerCase()
    .replace(CITATION_REGEX, ' ')
    .replace(/[^a-z0-9\s-]/g, ' ')
    .split(/\s+/)
    .filter((w) => w.length >= 3 && !STOPWORDS.has(w));
}

function hasNegationCue(text: string): boolean {
  const lower = ` ${text.toLowerCase().replace(CITATION_REGEX, ' ')} `;
  for (const trigger of NEGATION_TRIGGERS) {
    const escaped = trigger.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    if (new RegExp(`(?:^|[^a-z])${escaped}(?:$|[^a-z])`).test(lower)) {
      return true;
    }
  }
  return /\bnon-[a-z]+\b/i.test(lower);
}

/**
 * Secondary warning heuristic comparing negation triggers across unit & evidence.
 * Used as a fallback warning only; NLI cross-encoding decides semantic contradictions.
 */
export function hasPolarityMismatch(
  unitText: string,
  evidenceText: string
): boolean {
  const unitNeg = hasNegationCue(unitText);
  const evidenceNeg = hasNegationCue(evidenceText);
  if (unitNeg === evidenceNeg) {
    return false;
  }

  const unitWords = new Set(tokenizeContentWords(unitText));
  const evidenceWords = new Set(tokenizeContentWords(evidenceText));
  let overlap = 0;
  for (const w of unitWords) {
    if (evidenceWords.has(w)) overlap += 1;
  }
  return overlap >= 2;
}

export function isFullAbstentionText(text: string): boolean {
  const trimmed = text.trim();
  if (!trimmed) return false;
  return (
    trimmed === ABSTENTION_RESPONSE || FULL_ABSTENTION_REGEX.test(trimmed)
  );
}

function isNonClaimUnit(
  text: string,
  options: { isTableHeader?: boolean; inCodeBlock?: boolean } = {}
): boolean {
  if (options.inCodeBlock) return true;
  const trimmed = text.trim();
  if (!trimmed) return true;
  if (options.isTableHeader) return true;
  if (TABLE_SEPARATOR_REGEX.test(trimmed)) return true;
  if (FENCE_REGEX.test(trimmed)) return true;
  if (isFullAbstentionText(trimmed)) return true;

  if (HEADING_REGEX.test(trimmed)) {
    // Only exempt non-factual headings; headings stating numeric claims must still be cited.
    return extractNumericFacts(trimmed).length === 0;
  }

  const facts = extractNumericFacts(trimmed);
  if (
    trimmed.endsWith(':') &&
    trimmed.split(/\s+/).length <= 14 &&
    facts.length === 0
  ) {
    return true;
  }

  return false;
}

function splitProseIntoSentences(joined: string): string[] {
  const spans: string[] = [];
  let start = 0;

  for (let i = 0; i < joined.length; i += 1) {
    const ch = joined[i];
    if (ch !== '.' && ch !== '!' && ch !== '?') continue;

    const prev = joined[i - 1] ?? '';
    const next = joined[i + 1] ?? '';
    if (ch === '.' && /\d/.test(prev) && /\d/.test(next)) continue;
    if (ch === '.' && (prev === '.' || next === '.')) continue;
    if (ch === '.' && ABBREVIATION_END_REGEX.test(joined.slice(start, i))) {
      continue;
    }

    let cursor = i + 1;
    while (cursor < joined.length && /["')]/.test(joined[cursor] ?? '')) {
      cursor += 1;
    }
    const citationMatch = joined
      .slice(cursor)
      .match(/^((?:\[\d+\])+)/);
    if (citationMatch?.[1]) {
      cursor += citationMatch[1].length;
    }

    if (cursor >= joined.length || /\s/.test(joined[cursor] ?? '')) {
      const sentence = joined.slice(start, cursor).trim();
      if (sentence) spans.push(sentence);
      while (cursor < joined.length && /\s/.test(joined[cursor] ?? '')) {
        cursor += 1;
      }
      start = cursor;
      i = cursor - 1;
    }
  }

  const tail = joined.slice(start).trim();
  if (tail) spans.push(tail);
  return spans;
}

function extractCandidateSpans(rawContent: string): string[] {
  const lines = rawContent.split(/\r?\n/);
  const spans: string[] = [];
  let currentHeader: string | null = null;
  const proseBuffer: string[] = [];

  const flushProse = () => {
    const joined = proseBuffer.join(' ').trim();
    proseBuffer.length = 0;
    if (!joined) return;
    spans.push(...splitProseIntoSentences(joined));
  };

  for (let i = 0; i < lines.length; i += 1) {
    const line = (lines[i] ?? '').trim();
    if (!line) {
      flushProse();
      currentHeader = null;
      continue;
    }

    if (TABLE_ROW_REGEX.test(line)) {
      flushProse();
      const nextLine = (lines[i + 1] ?? '').trim();
      if (TABLE_SEPARATOR_REGEX.test(nextLine)) {
        currentHeader = line;
        i += 1;
        continue;
      }
      if (!TABLE_SEPARATOR_REGEX.test(line)) {
        spans.push(currentHeader ? `${currentHeader}\n${line}` : line);
      }
      continue;
    }

    currentHeader = null;
    if (LIST_ITEM_REGEX.test(line)) {
      flushProse();
      spans.push(line);
      continue;
    }

    proseBuffer.push(line);
  }

  flushProse();
  return spans;
}

/**
 * Selects the top 2–3 relevant evidence sentences or table rows from `citedChunks`.
 * Returns `''` if zero spans meet the minimum relevance threshold (`score > 0`).
 */
export function selectBestEvidenceWindow(
  hypothesis: string,
  citedChunks: RankedContextChunk[],
  maxChars = 1200
): string {
  const hypoWords = new Set(tokenizeContentWords(hypothesis));
  const hypoNums = new Set(extractNormalizedNumbers(hypothesis));

  const scored: Array<{ text: string; score: number; order: number }> = [];
  let order = 0;

  for (const chunk of citedChunks) {
    const spans = extractCandidateSpans(chunk.rawContent);
    for (const span of spans) {
      const spanWords = tokenizeContentWords(span);
      const spanNums = extractNormalizedNumbers(span);
      let score = 0;

      for (const word of spanWords) {
        if (hypoWords.has(word)) score += 2;
      }
      for (const num of spanNums) {
        if (hypoNums.has(num)) score += 5;
      }

      if (score > 0) {
        scored.push({ text: span, score, order: order++ });
      }
    }
  }

  if (scored.length === 0) {
    return '';
  }

  const topSelected = [...scored]
    .sort((a, b) => b.score - a.score || a.order - b.order)
    .slice(0, 3)
    .sort((a, b) => a.order - b.order);

  let combined = '';
  for (const item of topSelected) {
    const next = combined ? `${combined}\n${item.text}` : item.text;
    if (next.length > maxChars && combined.length > 0) {
      break;
    }
    combined = next.slice(0, maxChars);
  }
  return combined;
}

function cleanHypothesis(unitText: string): string {
  return unitText
    .replace(CITATION_REGEX, '')
    .replace(/^\s*(?:[-*+]|\d+\.)\s+/, '')
    .replace(/\|/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

async function fitPremiseWithFallback(
  premise: string,
  hypothesis: string
): Promise<string> {
  if (!premise) return '';
  try {
    return await fitPremiseToNliLimit(premise, hypothesis);
  } catch (err) {
    logger.warn({ err }, 'NLI tokenizer unavailable; clipping premise length');
    return premise.slice(0, 1000);
  }
}

/**
 * Runs 2-layer citation verification on one logical unit:
 * - Code blocks and non-factual headings/separators are skipped.
 * - Layer 1 checks citation index bounds, malformed citations, missing citations,
 *   structured NumericFact matching (value, sign, currency, unit, %, date), and relevance.
 * - Layer 2 verifies each cited chunk separately via ONNX NLI within the 512-token budget,
 *   retaining only citations that actually support the claim and failing closed if NLI is unavailable.
 */
export async function verifyLogicalUnit(
  unitText: string,
  chunks: RankedContextChunk[],
  options: {
    skipNli?: boolean;
    isTableHeader?: boolean;
    inCodeBlock?: boolean;
  } = {}
): Promise<UnitVerificationResult> {
  const { sanitizedText, validIndices, invalidIndices, malformedCitations } =
    extractAndSanitizeCitations(unitText, chunks.length);

  if (
    isNonClaimUnit(sanitizedText, {
      isTableHeader: options.isTableHeader,
      inCodeBlock: options.inCodeBlock,
    })
  ) {
    return {
      text: sanitizedText,
      citedIndices: validIndices,
      unverified: invalidIndices.length > 0 || malformedCitations.length > 0,
      contradictsSource: false,
      reason:
        malformedCitations.length > 0
          ? `Malformed citation format: ${malformedCitations[0]}`
          : invalidIndices.length > 0
            ? `Removed out-of-range citation(s): [${invalidIndices.join(', ')}]`
            : null,
      verificationStatus:
        invalidIndices.length > 0 || malformedCitations.length > 0
          ? 'unverified'
          : 'skipped',
    };
  }

  const layer1Reasons: string[] = [];
  if (malformedCitations.length > 0) {
    layer1Reasons.push(`Malformed citation format: ${malformedCitations[0]}`);
  }
  if (invalidIndices.length > 0) {
    layer1Reasons.push(
      `Out-of-range citation(s) removed: [${invalidIndices.join(', ')}]`
    );
  }

  if (validIndices.length === 0) {
    return {
      text: sanitizedText,
      citedIndices: [],
      unverified: true,
      contradictsSource: false,
      reason:
        layer1Reasons[0] ?? 'Missing inline citation for factual or numeric claim',
      verificationStatus: 'unverified',
    };
  }

  const citedPairs = validIndices
    .map((idx) => ({ idx, chunk: chunks[idx - 1] }))
    .filter(
      (entry): entry is { idx: number; chunk: RankedContextChunk } =>
        Boolean(entry.chunk)
    );

  const unitFacts = extractNumericFacts(sanitizedText);
  const hypothesis = cleanHypothesis(sanitizedText);

  if (options.skipNli) {
    if (unitFacts.length > 0) {
      const combinedSourceFacts = citedPairs.flatMap((p) =>
        extractNumericFacts(p.chunk.rawContent)
      );
      const missingFact = unitFacts.find(
        (f) => !numericFactMatchesSource(f, combinedSourceFacts)
      );
      if (missingFact) {
        layer1Reasons.push(
          `Numeric value or unit [${formatNumericFactLabel(missingFact)}] not found in cited source`
        );
      }
    }

    const combinedWindow = selectBestEvidenceWindow(
      hypothesis,
      citedPairs.map((p) => p.chunk)
    );
    if (!combinedWindow) {
      layer1Reasons.push('No relevant evidence found in cited source(s)');
    } else if (hasPolarityMismatch(hypothesis, combinedWindow)) {
      layer1Reasons.push('Negation or qualifier mismatch with cited source');
    }

    return {
      text: sanitizedText,
      citedIndices: validIndices,
      unverified: layer1Reasons.length > 0,
      contradictsSource: false,
      reason: layer1Reasons[0] ?? null,
      verificationStatus: layer1Reasons.length > 0 ? 'unverified' : 'skipped',
    };
  }

  // Per-citation evidence windowing & numeric verification
  const preparedCitations = await Promise.all(
    citedPairs.map(async ({ idx, chunk }) => {
      const rawWindow = selectBestEvidenceWindow(hypothesis, [chunk]);
      const fittedPremise = await fitPremiseWithFallback(rawWindow, hypothesis);
      const chunkFacts = extractNumericFacts(chunk.rawContent);
      const missingFact = unitFacts.find(
        (f) => !numericFactMatchesSource(f, chunkFacts)
      );
      return {
        idx,
        fittedPremise,
        missingFact,
      };
    })
  );

  const nliTargets = preparedCitations.filter(
    (entry) => entry.fittedPremise.length > 0 && hypothesis.length > 0
  );

  if (nliTargets.length === 0) {
    return {
      text: sanitizedText,
      citedIndices: [],
      unverified: true,
      contradictsSource: false,
      reason:
        layer1Reasons[0] ?? 'No relevant evidence found in cited source(s)',
      verificationStatus: 'unverified',
      citationVerifications: preparedCitations.map((p) => ({
        index: p.idx,
        entailment: 0,
        contradiction: 0,
        supported: false,
      })),
    };
  }

  let nliScoresList: Awaited<ReturnType<typeof runNli>>;
  try {
    nliScoresList = await runNli(
      nliTargets.map((t) => ({ premise: t.fittedPremise, hypothesis }))
    );
    if (
      nliScoresList.length !== nliTargets.length ||
      nliScoresList.some(
        (s) =>
          !s ||
          !Number.isFinite(s.entailment) ||
          !Number.isFinite(s.contradiction)
      )
    ) {
      throw new Error('Incomplete or non-finite NLI scores returned');
    }
  } catch (err) {
    logger.warn({ err }, 'NLI verification unavailable; failing closed');
    return {
      text: sanitizedText,
      citedIndices: validIndices,
      unverified: true,
      contradictsSource: false,
      reason: 'Semantic verification unavailable (NLI failed)',
      verificationStatus: 'nli_unavailable',
    };
  }

  const scoreByIdx = new Map<
    number,
    { entailment: number; contradiction: number }
  >();
  nliTargets.forEach((target, pos) => {
    const s = nliScoresList[pos];
    if (s) {
      scoreByIdx.set(target.idx, {
        entailment: s.entailment,
        contradiction: s.contradiction,
      });
    }
  });

  const citationVerifications: CitationVerification[] = [];
  const supportedIndices: number[] = [];
  let contradictionReason: string | null = null;
  let numericMismatchReason: string | null = null;

  for (const entry of preparedCitations) {
    const scores = scoreByIdx.get(entry.idx) ?? {
      entailment: 0,
      contradiction: 0,
    };

    const contradicts = scores.contradiction >= env.NLI_CONTRADICTION_THRESHOLD;
    if (contradicts && !contradictionReason) {
      contradictionReason = `Statement contradicts cited source [${entry.idx}] (contradiction=${scores.contradiction.toFixed(2)})`;
    }

    if (entry.missingFact && !numericMismatchReason) {
      numericMismatchReason = `Numeric value or unit [${formatNumericFactLabel(entry.missingFact)}] not found in cited source [${entry.idx}]`;
    }

    const supported =
      !contradicts &&
      scores.entailment >= env.NLI_ENTAILMENT_THRESHOLD &&
      !entry.missingFact;

    citationVerifications.push({
      index: entry.idx,
      entailment: scores.entailment,
      contradiction: scores.contradiction,
      supported,
    });

    if (supported) {
      supportedIndices.push(entry.idx);
    }
  }

  if (contradictionReason) {
    return {
      text: sanitizedText,
      citedIndices: supportedIndices,
      unverified: true,
      contradictsSource: true,
      reason: contradictionReason,
      verificationStatus: 'contradicts_source',
      citationVerifications,
    };
  }

  if (supportedIndices.length === 0 || layer1Reasons.length > 0) {
    const maxEntailment = Math.max(
      0,
      ...citationVerifications.map((c) => c.entailment)
    );
    const reason =
      layer1Reasons[0] ??
      numericMismatchReason ??
      (maxEntailment < env.NLI_ENTAILMENT_THRESHOLD
        ? `Low source entailment score (${maxEntailment.toFixed(2)} < ${env.NLI_ENTAILMENT_THRESHOLD})`
        : 'Cited source did not substantiate the claim');

    return {
      text: sanitizedText,
      citedIndices: supportedIndices,
      unverified: true,
      contradictsSource: false,
      reason,
      verificationStatus: 'unverified',
      citationVerifications,
    };
  }

  return {
    text: sanitizedText,
    citedIndices: supportedIndices,
    unverified: false,
    contradictsSource: false,
    reason: null,
    verificationStatus: 'verified',
    citationVerifications,
  };
}

/**
 * Builds click-to-inspect `CitationItem[]` records mapped 1:1 to chunk indices `[1..N]`.
 * - `citedIndices === undefined`: returns all chunks.
 * - `citedIndices` is an array (including `[]`): returns only the requested indices.
 */
export function buildCitationsFromChunks(
  chunks: RankedContextChunk[],
  citedIndices?: number[]
): CitationItem[] {
  const filterSet = citedIndices !== undefined ? new Set(citedIndices) : null;

  const citations: CitationItem[] = [];
  for (let i = 0; i < chunks.length; i += 1) {
    const index = i + 1;
    if (filterSet && !filterSet.has(index)) continue;
    const chunk = chunks[i];
    if (!chunk) continue;
    citations.push({
      index,
      documentId: chunk.documentId,
      documentTitle: chunk.documentTitle,
      versionId: chunk.versionId,
      pageNumber: chunk.pageNumber,
      sectionPath: chunk.sectionPath,
      excerpt: chunk.rawContent.slice(0, 500),
      injectionFlagged: chunk.injectionFlagged,
      sourceDeleted: false,
    });
  }
  return citations;
}

/**
 * Streams a grounded RAG answer through `BlockBuffer` and 2-layer citation verification,
 * emitting verified logical units to `onUnit` and returning the aggregated turn payload.
 */
export async function streamVerifiedRagAnswer(params: {
  question: string;
  chunks: RankedContextChunk[];
  history?: ConversationTurn[];
  signal?: AbortSignal;
  skipNli?: boolean;
  onUnit?: (unit: UnitVerificationResult) => void | Promise<void>;
}): Promise<RagTurnResult> {
  const messages = buildGroundedRagMessages(
    params.question,
    params.chunks,
    params.history ?? []
  );

  const splitter = new BlockBuffer();
  let fullContent = '';
  const citedSet = new Set<number>();
  let anyUnverified = false;
  let anyContradiction = false;
  let nliUnavailable = false;
  let contradictionReason: string | null = null;
  let firstUnverifiedReason: string | null = null;
  const flaggedClaims: FlaggedClaimDetail[] = [];
  let pendingTableHeader = false;
  let tableHeaderConsumed = false;

  const processBlock = async (block: EmittedBlock) => {
    const trimmed = block.text.trim();
    let isTableHeader = false;

    if (
      !block.inCodeBlock &&
      TABLE_ROW_REGEX.test(trimmed) &&
      !TABLE_SEPARATOR_REGEX.test(trimmed)
    ) {
      if (!tableHeaderConsumed && !pendingTableHeader) {
        isTableHeader = true;
        pendingTableHeader = true;
      }
    } else if (!block.inCodeBlock && TABLE_SEPARATOR_REGEX.test(trimmed)) {
      pendingTableHeader = false;
      tableHeaderConsumed = true;
    } else {
      // Blank lines or any non-table content ends the current table header context.
      pendingTableHeader = false;
      tableHeaderConsumed = false;
    }

    const verified = await verifyLogicalUnit(block.text, params.chunks, {
      skipNli: params.skipNli,
      isTableHeader,
      inCodeBlock: block.inCodeBlock,
    });

    fullContent += verified.text;
    for (const idx of verified.citedIndices) {
      citedSet.add(idx);
    }
    if (verified.verificationStatus === 'nli_unavailable') {
      nliUnavailable = true;
    }
    if (verified.unverified) {
      anyUnverified = true;
      if (!firstUnverifiedReason && verified.reason) {
        firstUnverifiedReason = verified.reason;
      }
    }
    if (verified.contradictsSource) {
      anyContradiction = true;
      if (!contradictionReason && verified.reason) {
        contradictionReason = verified.reason;
      }
    }
    if (
      (verified.unverified || verified.contradictsSource) &&
      flaggedClaims.length < MAX_FLAGGED_CLAIMS
    ) {
      flaggedClaims.push({
        excerpt: verified.text
          .replace(/\s+/g, ' ')
          .trim()
          .slice(0, MAX_FLAGGED_EXCERPT_CHARS),
        severity: verified.contradictsSource ? 'contradiction' : 'unverified',
        reason:
          verified.reason ??
          (verified.contradictsSource
            ? 'Claim contradicts cited source'
            : 'Claim could not be verified'),
        citedIndices: verified.citedIndices,
      });
    }

    await params.onUnit?.(verified);
  };

  for await (const delta of streamCompletion(messages, {
    signal: params.signal,
  })) {
    const blocks = splitter.pushBlocks(delta);
    for (const block of blocks) {
      await processBlock(block);
    }
  }

  for (const tail of splitter.flushBlocks()) {
    await processBlock(tail);
  }

  const trimmedFinal = fullContent.trim();
  const abstained = isFullAbstentionText(trimmedFinal);

  const citedIndices = [...citedSet].sort((a, b) => a - b);
  const citations = abstained
    ? []
    : buildCitationsFromChunks(params.chunks, citedIndices);
  const citedDocumentIds = [
    ...new Set(
      citations
        .map((c) => c.documentId)
        .filter((id): id is string => typeof id === 'string')
    ),
  ];

  const verificationStatus: VerificationStatus = abstained
    ? 'skipped'
    : anyContradiction
      ? 'contradicts_source'
      : nliUnavailable
        ? 'nli_unavailable'
        : anyUnverified
          ? 'unverified'
          : params.skipNli
            ? 'skipped'
            : 'verified';

  return {
    content: trimmedFinal,
    citations,
    citedDocumentIds,
    abstained,
    unverified: abstained ? false : anyUnverified,
    contradictsSource: abstained ? false : anyContradiction,
    verificationReason: abstained
      ? null
      : contradictionReason ?? firstUnverifiedReason,
    isAutoSummary: false,
    verificationStatus,
    flaggedClaims: abstained ? [] : flaggedClaims,
  };
}
