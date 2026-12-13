import crypto from 'node:crypto';
import type {
  ChunkBlockType,
  ChunkDocumentOptions,
  DocumentChunk,
  ParsedPage,
  RawSegment,
  TokenCounter,
} from '@repo/shared';
import { countBgeTokens } from './tokenizer.ts';

export type {
  ChunkBlockType,
  ChunkDocumentOptions,
  DocumentChunk,
  ParsedPage,
};

// 400–450 token target leaves headroom under BGE's 512-token limit (for metadata prefix)
// while keeping chunks compact for local Ollama V1 (and Cloud Run vLLM in V2).
const DEFAULT_PROSE_TARGET_TOKENS = 425;
const DEFAULT_PROSE_OVERLAP_TOKENS = 60;
const DEFAULT_TABLE_MAX_TOKENS = 200;

function sha256(text: string): string {
  return crypto.createHash('sha256').update(text).digest('hex');
}

function isTableRow(line: string): boolean {
  const trimmed = line.trim();
  return trimmed.startsWith('|') && trimmed.endsWith('|');
}

function isTableSeparator(line: string): boolean {
  return /^\|(?:\s*:?-{3,}:?\s*\|)+$/.test(line.trim());
}

function isFenceStart(line: string): string | null {
  const match = line.trim().match(/^(`{3,}|~{3,})/);
  return match?.[1] ?? null;
}

function isListStart(line: string): boolean {
  return /^\s*(?:[-*+]|\d+\.)\s+/.test(line);
}

function buildContextualContent(
  documentTitle: string,
  sectionPath: string | null,
  pageNumber: number,
  rawContent: string
): string {
  const sectionLabel = sectionPath ?? 'Root';
  return `[Document: ${documentTitle} | Section: ${sectionLabel} | Page: ${pageNumber}]\n${rawContent}`;
}

function updateHeadingStack(
  stack: string[],
  level: number,
  headingText: string
): string[] {
  const next = stack.slice(0, Math.max(0, level - 1));
  next[level - 1] = headingText.trim();
  return next.filter(Boolean);
}

function extractPageSegments(
  markdown: string,
  headingStack: string[]
): { segments: RawSegment[]; headingStack: string[] } {
  const lines = markdown.split(/\r?\n/);
  const segments: RawSegment[] = [];
  let stack = [...headingStack];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i] ?? '';
    const trimmed = line.trim();

    if (!trimmed) {
      i += 1;
      continue;
    }

    // 1. Fenced code blocks (preserved verbatim, never parsed as headings/lists/tables)
    const fence = isFenceStart(line);
    if (fence) {
      const codeLines = [line];
      const fenceChar = fence[0] ?? '`';
      i += 1;
      while (i < lines.length) {
        const curr = lines[i] ?? '';
        codeLines.push(curr);
        i += 1;
        if (new RegExp(`^${fenceChar}{${fence.length},}\\s*$`).test(curr.trim())) {
          break;
        }
      }
      segments.push({
        blockType: 'text',
        sectionPath: stack.length > 0 ? stack.join(' > ') : null,
        content: codeLines.join('\n'),
        isCodeBlock: true,
      });
      continue;
    }

    // 2. Headings H1–H6
    const headingMatch = trimmed.match(/^(#{1,6})\s+(.+)$/);
    if (headingMatch) {
      const level = headingMatch[1]?.length ?? 1;
      const text = headingMatch[2] ?? '';
      stack = updateHeadingStack(stack, level, text);
      i += 1;
      continue;
    }

    // 3. Markdown tables
    if (
      isTableRow(line) &&
      i + 1 < lines.length &&
      isTableSeparator(lines[i + 1] ?? '')
    ) {
      const tableLines = [line.trim(), (lines[i + 1] ?? '').trim()];
      i += 2;
      while (i < lines.length && isTableRow(lines[i] ?? '')) {
        tableLines.push((lines[i] ?? '').trim());
        i += 1;
      }
      segments.push({
        blockType: 'table',
        sectionPath: stack.length > 0 ? stack.join(' > ') : null,
        content: tableLines.join('\n'),
      });
      continue;
    }

    // 4. Lists (including indented continuation lines)
    if (isListStart(line)) {
      const listLines: string[] = [];
      while (i < lines.length) {
        const curr = lines[i] ?? '';
        if (isListStart(curr)) {
          listLines.push(curr.trimEnd());
          i += 1;
          continue;
        }
        // Keep indented wrapped continuation lines attached to the list item
        if (/^\s{2,}\S/.test(curr) && !isFenceStart(curr)) {
          listLines.push(curr.trimEnd());
          i += 1;
          continue;
        }
        break;
      }
      segments.push({
        blockType: 'list',
        sectionPath: stack.length > 0 ? stack.join(' > ') : null,
        content: listLines.join('\n'),
      });
      continue;
    }

    // 5. Prose paragraphs
    const paraLines: string[] = [];
    while (i < lines.length) {
      const curr = lines[i] ?? '';
      const currTrim = curr.trim();
      if (
        !currTrim ||
        isFenceStart(curr) ||
        /^(#{1,6})\s+/.test(currTrim) ||
        isListStart(curr) ||
        (isTableRow(curr) &&
          i + 1 < lines.length &&
          isTableSeparator(lines[i + 1] ?? ''))
      ) {
        break;
      }
      paraLines.push(currTrim);
      i += 1;
    }

    if (paraLines.length > 0) {
      segments.push({
        blockType: 'text',
        sectionPath: stack.length > 0 ? stack.join(' > ') : null,
        content: paraLines.join(' '),
      });
    }
  }

  return { segments, headingStack: stack };
}

async function splitTableByRows(
  tableMarkdown: string,
  maxTokens: number,
  countTokens: TokenCounter
): Promise<string[]> {
  if ((await countTokens(tableMarkdown)) <= maxTokens) {
    return [tableMarkdown];
  }

  const lines = tableMarkdown.split('\n');
  const header = lines[0] ?? '';
  const separator = lines[1] ?? '';
  const dataRows = lines.slice(2);
  const headerBlock = `${header}\n${separator}`;

  if (dataRows.length === 0) {
    return [headerBlock];
  }

  const chunks: string[] = [];
  let currentRows: string[] = [];

  for (const row of dataRows) {
    const candidate = `${headerBlock}\n${[...currentRows, row].join('\n')}`;
    if (currentRows.length > 0 && (await countTokens(candidate)) > maxTokens) {
      chunks.push(`${headerBlock}\n${currentRows.join('\n')}`);
      currentRows = [row];
    } else {
      currentRows.push(row);
    }
  }

  if (currentRows.length > 0) {
    chunks.push(`${headerBlock}\n${currentRows.join('\n')}`);
  }

  return chunks;
}

async function splitCodeBlockByLines(
  codeMarkdown: string,
  maxTokens: number,
  countTokens: TokenCounter
): Promise<string[]> {
  if ((await countTokens(codeMarkdown)) <= maxTokens) {
    return [codeMarkdown];
  }

  const lines = codeMarkdown.split('\n');
  const openFence = lines[0] ?? '```';
  const lastLine = lines[lines.length - 1] ?? '```';
  const hasClosingFence = /^(`{3,}|~{3,})\s*$/.test(lastLine.trim());
  const closeFence = hasClosingFence ? lastLine : openFence.replace(/[^`~].*$/, '');
  const bodyLines = lines.slice(1, hasClosingFence ? -1 : undefined);

  const chunks: string[] = [];
  let currentLines: string[] = [];

  for (const line of bodyLines) {
    const candidate = [openFence, ...currentLines, line, closeFence].join('\n');
    if (currentLines.length > 0 && (await countTokens(candidate)) > maxTokens) {
      chunks.push([openFence, ...currentLines, closeFence].join('\n'));
      currentLines = [line];
    } else {
      currentLines.push(line);
    }
  }

  if (currentLines.length > 0) {
    chunks.push([openFence, ...currentLines, closeFence].join('\n'));
  }

  return chunks;
}

async function splitListByItems(
  listMarkdown: string,
  maxTokens: number,
  countTokens: TokenCounter
): Promise<string[]> {
  if ((await countTokens(listMarkdown)) <= maxTokens) {
    return [listMarkdown];
  }

  const lines = listMarkdown.split('\n');
  const items: string[] = [];
  for (const line of lines) {
    if (isListStart(line) || items.length === 0) {
      items.push(line);
    } else {
      items[items.length - 1] = `${items[items.length - 1]}\n${line}`;
    }
  }

  const chunks: string[] = [];
  let currentItems: string[] = [];

  for (const item of items) {
    const candidate = [...currentItems, item].join('\n');
    if (currentItems.length > 0 && (await countTokens(candidate)) > maxTokens) {
      chunks.push(currentItems.join('\n'));
      currentItems = [item];
    } else {
      currentItems.push(item);
    }
  }

  if (currentItems.length > 0) {
    chunks.push(currentItems.join('\n'));
  }

  return chunks;
}

async function splitLargeProseUnit(
  text: string,
  maxTokens: number,
  countTokens: TokenCounter
): Promise<string[]> {
  if ((await countTokens(text)) <= maxTokens) {
    return [text];
  }

  const sentences = text.split(/(?<=[.!?])\s+/);
  const pieces: string[] = [];
  let current = '';

  for (const sentence of sentences) {
    const candidate = current ? `${current} ${sentence}` : sentence;
    if (current && (await countTokens(candidate)) > maxTokens) {
      pieces.push(current);
      current = sentence;
    } else {
      current = candidate;
    }
  }
  if (current) {
    pieces.push(current);
  }
  return pieces;
}

async function getOverlapSuffix(
  text: string,
  overlapBudget: number,
  countTokens: TokenCounter
): Promise<string> {
  if (overlapBudget <= 0) return '';
  const words = text.trim().split(/\s+/);
  const selected: string[] = [];

  for (let i = words.length - 1; i >= 0; i -= 1) {
    const word = words[i];
    if (!word) continue;
    const candidate = [word, ...selected].join(' ');
    if ((await countTokens(candidate)) > overlapBudget) {
      break;
    }
    selected.unshift(word);
  }

  return selected.join(' ');
}

/**
 * Table- and code-aware hierarchical chunker using exact Hugging Face BGE token counts:
 * - Preserves page numbers and heading breadcrumbs (`H1 > ... > H6`)
 * - Keeps tables intact <= 450 tokens; splits larger tables with repeated headers
 * - Preserves fenced code blocks verbatim and splits lists on item boundaries
 * - Caps prose + overlap strictly at `proseTargetTokens` (default 425, within 400–450)
 */
export async function chunkDocumentPages(
  documentTitle: string,
  pages: ParsedPage[],
  options: ChunkDocumentOptions = {}
): Promise<DocumentChunk[]> {
  const proseTarget = options.proseTargetTokens ?? DEFAULT_PROSE_TARGET_TOKENS;
  const proseOverlap = options.proseOverlapTokens ?? DEFAULT_PROSE_OVERLAP_TOKENS;
  const tableMax = options.tableMaxTokens ?? DEFAULT_TABLE_MAX_TOKENS;
  const countTokens: TokenCounter = options.countTokens ?? countBgeTokens;

  const chunks: DocumentChunk[] = [];
  let headingStack: string[] = [];
  let chunkIndex = 0;

  const pushChunk = async (
    pageNumber: number,
    sectionPath: string | null,
    blockType: ChunkBlockType,
    rawContent: string
  ) => {
    const trimmed = rawContent.trim();
    if (!trimmed) return;
    chunks.push({
      chunkIndex: chunkIndex++,
      pageNumber,
      sectionPath,
      blockType,
      rawContent: trimmed,
      contextualContent: buildContextualContent(
        documentTitle,
        sectionPath,
        pageNumber,
        trimmed
      ),
      tokenCount: await countTokens(trimmed),
      contentHash: sha256(trimmed),
    });
  };

  for (const page of pages) {
    const extracted = extractPageSegments(page.markdown, headingStack);
    headingStack = extracted.headingStack;

    let proseBuffer = '';
    let proseSection: string | null = null;
    let proseBlockType: ChunkBlockType = 'text';

    const flushProse = async () => {
      if (!proseBuffer.trim()) return;
      await pushChunk(page.pageNumber, proseSection, proseBlockType, proseBuffer);
      proseBuffer = '';
    };

    for (const seg of extracted.segments) {
      if (seg.blockType === 'table') {
        await flushProse();
        const tableParts = await splitTableByRows(
          seg.content,
          tableMax,
          countTokens
        );
        for (const part of tableParts) {
          await pushChunk(page.pageNumber, seg.sectionPath, 'table', part);
        }
        continue;
      }

      if (seg.isCodeBlock) {
        await flushProse();
        const codeParts = await splitCodeBlockByLines(
          seg.content,
          proseTarget,
          countTokens
        );
        for (const part of codeParts) {
          await pushChunk(page.pageNumber, seg.sectionPath, 'text', part);
        }
        continue;
      }

      const units =
        seg.blockType === 'list'
          ? await splitListByItems(seg.content, proseTarget, countTokens)
          : await splitLargeProseUnit(seg.content, proseTarget, countTokens);

      for (const unit of units) {
        const candidate = proseBuffer ? `${proseBuffer}\n\n${unit}` : unit;
        if (
          proseBuffer &&
          (seg.sectionPath !== proseSection ||
            (await countTokens(candidate)) > proseTarget)
        ) {
          const prev = proseBuffer;
          const sameSection = seg.sectionPath === proseSection;
          await flushProse();

          let overlap = '';
          if (sameSection) {
            const unitTokens = await countTokens(unit);
            const remainingBudget = Math.max(
              0,
              Math.min(proseOverlap, proseTarget - unitTokens - 1)
            );
            overlap = await getOverlapSuffix(prev, remainingBudget, countTokens);
          }

          proseBuffer = overlap ? `${overlap}\n\n${unit}` : unit;
          proseSection = seg.sectionPath;
          proseBlockType = seg.blockType;
        } else {
          proseBuffer = candidate;
          proseSection = seg.sectionPath;
          proseBlockType = seg.blockType;
        }
      }
    }

    await flushProse();
  }

  return chunks;
}
