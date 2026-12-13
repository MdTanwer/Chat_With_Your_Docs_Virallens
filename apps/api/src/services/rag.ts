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
  /^(?:I\s+(?:do\s+not|don't)\s+have\s+enough\s+(?:information|evidence)[^.!?\n]*|I\s+(?:could\s+not|couldn't)\s+find\s+any\s+(?:mention|information|evidence|discussion|reference|details)\s+(?:of|about|for|on)\s+(?:[^.!?\n]|\.(?!\s))+?\s+in\s+(?:your|the)\s+(?:uploaded\s+)?(?:documents?|files?|sources?))[.!?]?$/i;
const ABBREVIATION_END_REGEX =
  /(?:^|[\s(])(?:dr|mr|mrs|ms|prof|inc|ltd|vs|no|fig|e\.g|i\.e|e|i)$/i;
const MAX_FLAGGED_CLAIMS = 5;
const MAX_FLAGGED_EXCERPT_CHARS = 180;
const MISSING_CITATION_REASON =
  'Missing inline citation for factual or numeric claim';
const CONDITIONAL_EXCEPTION_REGEX =
  /\b(?:unless|except(?:\s+(?:when|if|for|on|in))?|provided\s+that|exempt(?:\s+from)?)\b/i;
const EXCEPTION_CUE_REGEX =
  /\b(?:exception|exceptions|exempt|unless|except|allow(?:s|ed)?|permissible|permitted|waiv(?:e|ed)|not\s+(?:be\s+)?rejected|not\s+apply|because|due\s+to|since)\b/i;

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
    const bodySpans = extractCandidateSpans(chunk.rawContent);
    const bodyScored: Array<{ text: string; score: number; order: number }> = [];

    for (const span of bodySpans) {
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
        bodyScored.push({ text: span, score, order: order++ });
      }
    }

    const headerParts: string[] = [];
    if (chunk.documentTitle?.trim()) {
      headerParts.push(`Document: ${chunk.documentTitle.trim()}`);
    }
    if (chunk.sectionPath?.trim()) {
      headerParts.push(`Section: ${chunk.sectionPath.trim()}`);
    }
    const headerText = headerParts.join(' | ');
    let headerScore = 0;
    if (headerText) {
      const bodyTextLower = bodyScored.map((b) => b.text).join(' ').toLowerCase();
      for (const word of tokenizeContentWords(headerText)) {
        if (hypoWords.has(word) && !bodyTextLower.includes(word)) headerScore += 2;
      }
      for (const num of extractNormalizedNumbers(headerText)) {
        if (hypoNums.has(num) && !bodyTextLower.includes(num)) headerScore += 5;
      }
    }

    if (bodyScored.length === 0 && headerScore > 0) {
      scored.push({ text: headerText, score: headerScore, order: order++ });
    } else if (bodyScored.length > 0 && headerScore >= 2) {
      scored.push({ text: headerText, score: headerScore, order: order++ });
    }
    scored.push(...bodyScored);
  }

  if (scored.length === 0) {
    return '';
  }

  const topScore = Math.max(...scored.map((s) => s.score));
  const minAcceptedScore =
    topScore >= 8 ? Math.max(4, Math.floor(topScore * 0.5)) : topScore >= 6 ? 4 : 1;
  const filtered = scored.filter((s) => s.score >= minAcceptedScore);

  const topSelected = [...filtered]
    .sort((a, b) => b.score - a.score || a.order - b.order)
    .slice(0, topScore >= 8 ? 2 : 3)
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

function extractExplanationSubClauses(hypothesis: string): string[] {
  const candidates = new Set<string>();
  const splitParts = hypothesis.split(
    /(?:,\s*(?:as|because|since|if|when|provided\s+that|given\s+that)\s+|\s+(?:because|since|if|when|provided\s+that)\s+)/i
  );
  for (const part of splitParts.slice(1)) {
    const trimmed = part.trim();
    if (trimmed.length >= 12) {
      candidates.add(trimmed);
    }
  }

  const predicatePatterns = [
    /\b(?:allow(?:s|ed)?\s+(?:an?\s+)?exceptions?|exempt(?:s|ed)?\s+from|exceptions?\s+(?:for|when|if|apply))\b[\s\S]*/i,
    /\b(?:because|due\s+to)\s+[^,;]+/i,
  ];
  for (const pattern of predicatePatterns) {
    const match = hypothesis.match(pattern);
    if (match?.[0] && match[0].trim().length >= 12) {
      candidates.add(match[0].trim());
    }
  }

  const strippedLead = hypothesis.replace(/^(?:yes|no)\s*,\s*/i, '').trim();
  if (strippedLead && strippedLead !== hypothesis && strippedLead.length >= 12) {
    candidates.add(strippedLead);
  }

  return [...candidates];
}

function tokenizeAlphaWords(text: string): string[] {
  return text
    .toLowerCase()
    .replace(CITATION_REGEX, ' ')
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter((w) => w.length >= 3 && !STOPWORDS.has(w));
}

/**
 * Resolves neutral NLI scores on scenario-application sentences (e.g., "No, you cannot fly
 * business class on a 6-hour domestic flight..., because business-class is prohibited except > 8h")
 * by verifying the policy-grounding sub-clause when the sentence introduces question-specific terms.
 */
async function resolveScenarioNeutralWithPolicyClause(
  fittedPremise: string,
  hypothesis: string,
  chunkFacts: NumericFact[],
  questionWords: Set<string>,
  questionFacts: NumericFact[]
): Promise<{ entailment: number; contradiction: number } | null> {
  if (questionWords.size === 0 && questionFacts.length === 0) return null;

  const premiseWords = new Set(tokenizeAlphaWords(fittedPremise));
  const hypoWords = tokenizeAlphaWords(hypothesis);
  const hasQuestionSpecificTerm =
    hypoWords.some((w) => questionWords.has(w) && !premiseWords.has(w)) ||
    extractNumericFacts(hypothesis).some(
      (f) =>
        !numericFactMatchesSource(f, chunkFacts) &&
        numericFactMatchesSource(f, questionFacts)
    );
  if (!hasQuestionSpecificTerm) return null;

  const clauses = hypothesis
    .split(/(?:,\s*(?:because|as|since|and|whereas|while)\s+|\s+(?:because|since)\s+)/i)
    .map((c) => c.trim())
    .filter((c) => c.length >= 16 && c !== hypothesis);

  const groundingClauses = clauses.filter((clause) => {
    const clauseFacts = extractNumericFacts(clause);
    if (clauseFacts.some((f) => !numericFactMatchesSource(f, chunkFacts))) {
      return false;
    }
    const cWords = tokenizeAlphaWords(clause);
    let overlap = 0;
    for (const w of cWords) {
      if (premiseWords.has(w)) overlap += 1;
    }
    return overlap >= 2;
  });

  if (groundingClauses.length === 0) return null;

  try {
    const subScores = await runNli(
      groundingClauses.map((clause) => ({ premise: fittedPremise, hypothesis: clause }))
    );
    const passing = subScores.find(
      (s) =>
        s &&
        Number.isFinite(s.entailment) &&
        Number.isFinite(s.contradiction) &&
        s.entailment >= env.NLI_ENTAILMENT_THRESHOLD &&
        s.contradiction < env.NLI_CONTRADICTION_THRESHOLD
    );
    if (!passing) return null;
    return {
      entailment: passing.entailment,
      contradiction: passing.contradiction,
    };
  } catch {
    return null;
  }
}

/**
 * Resolves false-positive NLI contradictions on conditional-exception rules ("unless"/"except")
 * when the premise states an exception tail and the hypothesis's explanatory clause is entailed.
 */
async function resolveConditionalExceptionContradiction(
  fittedPremise: string,
  hypothesis: string
): Promise<{ entailment: number; contradiction: number } | null> {
  const excMatch = fittedPremise.match(CONDITIONAL_EXCEPTION_REGEX);
  if (!excMatch || excMatch.index === undefined) return null;
  if (!EXCEPTION_CUE_REGEX.test(hypothesis)) return null;

  const afterMarker = fittedPremise.slice(excMatch.index);
  const sentenceEnd = afterMarker.search(/[.!?](?:\s|$)/);
  const exceptionTail =
    sentenceEnd === -1 ? afterMarker : afterMarker.slice(0, sentenceEnd + 1);

  const tailWords = new Set(tokenizeContentWords(exceptionTail));
  const hypoWords = tokenizeContentWords(hypothesis);
  let overlap = 0;
  for (const w of hypoWords) {
    if (tailWords.has(w)) overlap += 1;
  }
  if (overlap < 2) return null;

  const subClauses = extractExplanationSubClauses(hypothesis).filter((clause) => {
    const cWords = tokenizeContentWords(clause);
    let cOverlap = 0;
    for (const w of cWords) {
      if (tailWords.has(w)) cOverlap += 1;
    }
    return cOverlap >= 2;
  });
  if (subClauses.length === 0) return null;

  const exceptionBody = exceptionTail
    .replace(CONDITIONAL_EXCEPTION_REGEX, '')
    .replace(/^[\s,:-]+/, '')
    .trim();

  try {
    const nliPairs = subClauses.flatMap((clause) => {
      const pairs = [{ premise: fittedPremise, hypothesis: clause }];
      if (exceptionBody && exceptionBody !== fittedPremise) {
        pairs.push({ premise: exceptionBody, hypothesis: clause });
      }
      return pairs;
    });
    const subScores = await runNli(nliPairs);
    const passing = subScores.find(
      (s) =>
        s &&
        Number.isFinite(s.entailment) &&
        Number.isFinite(s.contradiction) &&
        s.entailment >= env.NLI_ENTAILMENT_THRESHOLD &&
        s.contradiction < env.NLI_CONTRADICTION_THRESHOLD
    );
    if (!passing) return null;
    return {
      entailment: passing.entailment,
      contradiction: passing.contradiction,
    };
  } catch {
    return null;
  }
}

function cleanHypothesis(unitText: string): string {
  return unitText
    .replace(CITATION_REGEX, '')
    .replace(/^\s*(?:[-*+]|\d+\.)\s+/, '')
    .replace(/\|/g, ' ')
    .replace(/\s+([.,!?;:])/g, '$1')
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
 * Splits a multi-clause sentence with prose-separated citation groups (e.g.,
 * "Policy A caps meals at $60 [1], whereas Policy B caps meals at $72 [2].")
 * into atomic citation-scoped clauses so each chunk is verified only against its own claim.
 * Clustered citations like "Fact [1][2]." are left unsplit.
 */
function splitCitationScopedClauses(text: string): string[] | null {
  const groupRegex = /(?:\[\d+\])+/g;
  const groups: Array<{ start: number; end: number }> = [];
  for (const match of text.matchAll(groupRegex)) {
    if (match.index !== undefined) {
      groups.push({ start: match.index, end: match.index + match[0].length });
    }
  }
  if (groups.length < 2) return null;

  // Verify at least one pair of citation groups is separated by meaningful prose (>= 8 non-space chars).
  let hasProseBetween = false;
  for (let i = 0; i < groups.length - 1; i += 1) {
    const gap = text.slice(groups[i]!.end, groups[i + 1]!.start).replace(/\s+/g, '');
    if (gap.length >= 8) {
      hasProseBetween = true;
      break;
    }
  }
  if (!hasProseBetween) return null;

  const clauses: string[] = [];
  let cursor = 0;
  for (let i = 0; i < groups.length; i += 1) {
    const grp = groups[i]!;
    let rawClause = text.slice(cursor, grp.end).trim();
    if (i > 0) {
      rawClause = rawClause
        .replace(/^[,;:\s]+/, '')
        .replace(/^(?:whereas|while|however|although|and|but)\b[,:\s]*/i, '')
        .trim();
    }
    if (rawClause.length > 0) {
      clauses.push(rawClause);
    }
    cursor = grp.end;
  }

  return clauses.length >= 2 ? clauses : null;
}

/**
 * Runs 2-layer citation verification on one logical unit:
 * - Splits prose-separated multi-citation clauses into atomic sub-claims when present.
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
    question?: string;
  } = {}
): Promise<UnitVerificationResult> {
  if (!options.inCodeBlock && !options.isTableHeader) {
    const {
      sanitizedText: preSanitized,
      invalidIndices,
      malformedCitations,
    } = extractAndSanitizeCitations(unitText, chunks.length);
    const clauses =
      invalidIndices.length === 0 && malformedCitations.length === 0
        ? splitCitationScopedClauses(preSanitized)
        : null;
    if (clauses) {
      const clauseResults = await Promise.all(
        clauses.map((clause) => verifySingleLogicalUnit(clause, chunks, options))
      );
      if (clauseResults.some((r) => r.verificationStatus === 'nli_unavailable')) {
        const failed = clauseResults.find(
          (r) => r.verificationStatus === 'nli_unavailable'
        )!;
        return {
          ...failed,
          text: preSanitized,
        };
      }

      const supportedSet = new Set<number>();
      const verifByIdx = new Map<number, CitationVerification>();
      for (const r of clauseResults) {
        for (const idx of r.citedIndices) supportedSet.add(idx);
        for (const cv of r.citationVerifications ?? []) {
          const prev = verifByIdx.get(cv.index);
          if (!prev || (!prev.supported && cv.supported)) {
            verifByIdx.set(cv.index, cv);
          }
        }
      }

      const contra = clauseResults.find((r) => r.contradictsSource);
      const unverif = clauseResults.find((r) => r.unverified);
      const citedIndices = [...supportedSet].sort((a, b) => a - b);
      const citationVerifications = [...verifByIdx.values()].sort(
        (a, b) => a.index - b.index
      );

      if (contra) {
        return {
          text: preSanitized,
          citedIndices,
          unverified: true,
          contradictsSource: true,
          reason: contra.reason,
          verificationStatus: 'contradicts_source',
          citationVerifications,
        };
      }
      if (unverif) {
        return {
          text: preSanitized,
          citedIndices,
          unverified: true,
          contradictsSource: false,
          reason: unverif.reason,
          verificationStatus: 'unverified',
          citationVerifications,
        };
      }
      return {
        text: preSanitized,
        citedIndices,
        unverified: false,
        contradictsSource: false,
        reason: null,
        verificationStatus: 'verified',
        citationVerifications,
      };
    }
  }

  return verifySingleLogicalUnit(unitText, chunks, options);
}

async function verifySingleLogicalUnit(
  unitText: string,
  chunks: RankedContextChunk[],
  options: {
    skipNli?: boolean;
    isTableHeader?: boolean;
    inCodeBlock?: boolean;
    question?: string;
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
      reason: layer1Reasons[0] ?? MISSING_CITATION_REASON,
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

  const questionFacts = options.question
    ? extractNumericFacts(options.question)
    : [];
  const questionWords = options.question
    ? new Set(tokenizeAlphaWords(options.question))
    : new Set<string>();

  // Per-citation evidence windowing & numeric verification
  const preparedCitations = await Promise.all(
    citedPairs.map(async ({ idx, chunk }) => {
      const rawWindow = selectBestEvidenceWindow(hypothesis, [chunk]);
      const fittedPremise = await fitPremiseWithFallback(rawWindow, hypothesis);
      const chunkFacts = extractNumericFacts(
        [chunk.documentTitle, chunk.sectionPath, chunk.rawContent]
          .filter(Boolean)
          .join(' ')
      );
      const missingFacts = unitFacts.filter(
        (f) => !numericFactMatchesSource(f, chunkFacts)
      );
      const ungroundedMissingFact = missingFacts.find(
        (f) => !numericFactMatchesSource(f, questionFacts)
      );
      const questionEchoMissingFact = ungroundedMissingFact
        ? undefined
        : missingFacts[0];
      return {
        idx,
        fittedPremise,
        chunkFacts,
        missingFact: ungroundedMissingFact,
        questionEchoMissingFact,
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

  // Disambiguate conditional-exception ("unless"/"except") answers where small NLI models
  // flag "will not be X because Y" as contradicting "automatically X unless Y",
  // and verify policy-grounding sub-clauses when scenario sentences score neutral.
  for (const target of nliTargets) {
    const scores = scoreByIdx.get(target.idx);
    if (!scores) continue;
    if (scores.contradiction >= env.NLI_CONTRADICTION_THRESHOLD) {
      const resolved = await resolveConditionalExceptionContradiction(
        target.fittedPremise,
        hypothesis
      );
      if (resolved) {
        scoreByIdx.set(target.idx, resolved);
      }
      continue;
    }
    if (
      scores.entailment < env.NLI_ENTAILMENT_THRESHOLD &&
      options.question
    ) {
      const resolvedScenario = await resolveScenarioNeutralWithPolicyClause(
        target.fittedPremise,
        hypothesis,
        target.chunkFacts,
        questionWords,
        questionFacts
      );
      if (resolvedScenario) {
        scoreByIdx.set(target.idx, resolvedScenario);
      }
    }
  }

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

    const entails =
      !contradicts && scores.entailment >= env.NLI_ENTAILMENT_THRESHOLD;
    const effectiveMissingFact =
      entry.missingFact ??
      (entails ? undefined : entry.questionEchoMissingFact);

    if (effectiveMissingFact && !numericMismatchReason) {
      numericMismatchReason = `Numeric value or unit [${formatNumericFactLabel(effectiveMissingFact)}] not found in cited source [${entry.idx}]`;
    }

    const supported = entails && !effectiveMissingFact;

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
  let pendingTableHeader = false;
  let tableHeaderConsumed = false;
  let currentParagraphId = 0;
  const processedUnits: Array<{
    block: EmittedBlock;
    result: UnitVerificationResult;
    paragraphId: number;
  }> = [];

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

    const isProseUnit =
      !block.inCodeBlock &&
      trimmed.length > 0 &&
      !TABLE_ROW_REGEX.test(trimmed) &&
      !TABLE_SEPARATOR_REGEX.test(trimmed) &&
      !HEADING_REGEX.test(trimmed) &&
      !LIST_ITEM_REGEX.test(block.text) &&
      !FENCE_REGEX.test(trimmed);

    if (!isProseUnit) {
      currentParagraphId += 1;
    }
    const unitParagraphId = currentParagraphId;
    if (!isProseUnit) {
      currentParagraphId += 1;
    }

    const verified = await verifyLogicalUnit(block.text, params.chunks, {
      skipNli: params.skipNli,
      isTableHeader,
      inCodeBlock: block.inCodeBlock,
      question: params.question,
    });

    fullContent += verified.text;
    processedUnits.push({ block, result: verified, paragraphId: unitParagraphId });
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

  // Reconcile uncited prose sentences against verified citations in the same paragraph
  // (common when smaller LLMs place [1] at the end of a multi-sentence paragraph).
  if (!abstained) {
    const paragraphCitedMap = new Map<number, Set<number>>();
    for (const entry of processedUnits) {
      if (
        !entry.result.unverified &&
        !entry.result.contradictsSource &&
        entry.result.citedIndices.length > 0
      ) {
        let set = paragraphCitedMap.get(entry.paragraphId);
        if (!set) {
          set = new Set<number>();
          paragraphCitedMap.set(entry.paragraphId, set);
        }
        for (const idx of entry.result.citedIndices) {
          set.add(idx);
        }
      }
    }

    for (const entry of processedUnits) {
      if (
        !entry.result.unverified ||
        entry.result.contradictsSource ||
        entry.result.reason !== MISSING_CITATION_REASON
      ) {
        continue;
      }
      const paraIndices = paragraphCitedMap.get(entry.paragraphId);
      if (!paraIndices || paraIndices.size === 0) continue;

      const markerSuffix = [...paraIndices]
        .sort((a, b) => a - b)
        .map((idx) => `[${idx}]`)
        .join('');
      const reverified = await verifyLogicalUnit(
        `${entry.block.text.trimEnd()} ${markerSuffix}`,
        params.chunks,
        {
          skipNli: params.skipNli,
          inCodeBlock: entry.block.inCodeBlock,
          question: params.question,
        }
      );

      if (!reverified.unverified && !reverified.contradictsSource) {
        entry.result = {
          ...reverified,
          text: entry.result.text,
        };
      }
    }
  }

  const citedSet = new Set<number>();
  let anyUnverified = false;
  let anyContradiction = false;
  let nliUnavailable = false;
  let contradictionReason: string | null = null;
  let firstUnverifiedReason: string | null = null;
  const flaggedClaims: FlaggedClaimDetail[] = [];

  for (const { result: verified } of processedUnits) {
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
  }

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
