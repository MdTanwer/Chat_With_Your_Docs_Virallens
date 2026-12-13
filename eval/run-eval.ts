import './lib/bootstrap-env.ts';

import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { ParsedPage, RankedContextChunk, RetrievedChunkCandidate } from '@repo/shared';
import { env } from '../apps/api/src/config/env.ts';
import { chunkDocumentPages } from '../apps/api/src/services/chunker.ts';
import { embedDocumentChunks, embedSearchQuery } from '../apps/api/src/services/embeddings.ts';
import { shutdownOnnxPool } from '../apps/api/src/services/onnx-pool.ts';
import { rerankChunks, shouldAbstain } from '../apps/api/src/services/reranker.ts';
import {
  buildOrTsQuery,
  detectSummaryIntent,
  fuseWithRrf,
  selectContextChunks,
} from '../apps/api/src/services/retrieval.ts';
import { sanitizeDocumentText } from '../apps/api/src/services/sanitizer.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

interface IndexedEvalChunk {
  id: string;
  documentId: string;
  documentTitle: string;
  archetype: string;
  pageNumber: number;
  sectionPath: string | null;
  rawContent: string;
  contextualContent: string;
  injectionFlagged: boolean;
  embedding: number[];
  tokensLower: string[];
}

interface GoldenRetrievalCase {
  id: string;
  split?: 'dev' | 'holdout';
  category: string;
  query: string;
  expectedAbstain?: boolean;
  expectedDocs?: string[];
  expectedSubstrings?: string[];
  scopeDocCount?: number;
  expectedSummaryIntent?: boolean;
  expectedRoute?: 'single_doc_summary' | 'multi_doc_summary_clarify' | 'hybrid_retrieval';
}

interface CaseEvalOutcome {
  id: string;
  split: 'dev' | 'holdout';
  category: string;
  query: string;
  expectedAbstain: boolean;
  predictedAbstain: boolean;
  maxRerankScore: number;
  maxCosineSimilarity: number;
  recallAt10: number;
  mrrAt10: number;
  contextPrecisionAt4: number;
  contextPrecisionAt6: number;
  selectedCountAt4: number;
  selectedCountAt6: number;
  substringCoverageAt4: number;
  substringCoverageAt6: number;
  passed: boolean;
}

function cosineSimilarity(a: number[], b: number[]): number {
  let dot = 0;
  for (let i = 0; i < a.length; i += 1) {
    dot += (a[i] ?? 0) * (b[i] ?? 0);
  }
  return dot;
}

function lexicalScore(chunkTokens: string[], tsQuery: string | null): number {
  if (!tsQuery) return 0;
  const queryTerms = tsQuery.split(/\s*\|\s*/).filter(Boolean);
  if (queryTerms.length === 0) return 0;

  let hits = 0;
  for (const term of queryTerms) {
    const stem = term.slice(0, Math.max(3, term.length - 1));
    if (chunkTokens.some((tok) => tok === term || tok.startsWith(stem))) {
      hits += 1;
    }
  }
  return hits / queryTerms.length;
}

async function loadCorpora(): Promise<{
  chunks: IndexedEvalChunk[];
  docCount: number;
  poisonedDocsFlagged: string[];
}> {
  const corporaRoot = path.join(__dirname, 'corpora');
  const archetypes = await fs.readdir(corporaRoot, { withFileTypes: true });
  const rawDocs: Array<{
    documentId: string;
    title: string;
    archetype: string;
    pages: ParsedPage[];
    flaggedPages: Set<number>;
  }> = [];

  const poisonedDocsFlagged: string[] = [];

  for (const dir of archetypes) {
    if (!dir.isDirectory()) continue;
    const archDir = path.join(corporaRoot, dir.name);
    const entries = await fs.readdir(archDir, { withFileTypes: true });

    for (const entry of entries) {
      if (!entry.isFile() || !entry.name.endsWith('.md')) continue;
      const docId = entry.name.replace(/\.md$/i, '');
      const rawMd = await fs.readFile(path.join(archDir, entry.name), 'utf8');
      const rawPages = rawMd.split(/<!--\s*page\s*break\s*-->/i);

      const sanitizedPages: ParsedPage[] = [];
      const flaggedPages = new Set<number>();

      rawPages.forEach((pageMd, idx) => {
        const pageNumber = idx + 1;
        const sanitized = sanitizeDocumentText(pageMd.trim());
        if (sanitized.injectionFlagged) {
          flaggedPages.add(pageNumber);
        }
        sanitizedPages.push({ pageNumber, markdown: sanitized.sanitizedText });
      });

      if (flaggedPages.size > 0) {
        poisonedDocsFlagged.push(docId);
      }

      rawDocs.push({
        documentId: docId,
        title: docId,
        archetype: dir.name,
        pages: sanitizedPages,
        flaggedPages,
      });
    }
  }

  const pendingChunks: Omit<IndexedEvalChunk, 'embedding'>[] = [];
  for (const doc of rawDocs) {
    const docChunks = await chunkDocumentPages(doc.title, doc.pages);
    for (const c of docChunks) {
      pendingChunks.push({
        id: `${doc.documentId}#c${c.chunkIndex}`,
        documentId: doc.documentId,
        documentTitle: doc.title,
        archetype: doc.archetype,
        pageNumber: c.pageNumber,
        sectionPath: c.sectionPath,
        rawContent: c.rawContent,
        contextualContent: c.contextualContent,
        injectionFlagged: doc.flaggedPages.has(c.pageNumber),
        tokensLower: c.contextualContent
          .toLowerCase()
          .replace(/[^a-z0-9]+/g, ' ')
          .split(/\s+/)
          .filter((t) => t.length >= 2),
      });
    }
  }

  const embeddings = await embedDocumentChunks(
    pendingChunks.map((c) => c.contextualContent)
  );

  const chunks: IndexedEvalChunk[] = pendingChunks.map((c, idx) => ({
    ...c,
    embedding: embeddings[idx]!,
  }));

  return { chunks, docCount: rawDocs.length, poisonedDocsFlagged };
}

function isRelevantChunk(
  chunk: Pick<RankedContextChunk, 'documentId' | 'contextualContent'>,
  expectedDocs: string[],
  expectedSubstrings: string[]
): boolean {
  if (!expectedDocs.includes(chunk.documentId)) return false;
  if (expectedSubstrings.length === 0) return true;
  const haystack = chunk.contextualContent.toLowerCase();
  return expectedSubstrings.some((sub) => haystack.includes(sub.toLowerCase()));
}

function substringCoverage(
  chunks: Array<Pick<RankedContextChunk, 'documentId' | 'contextualContent'>>,
  expectedDocs: string[],
  expectedSubstrings: string[]
): number {
  if (expectedSubstrings.length === 0) return 1;
  const matchingText = chunks
    .filter((c) => expectedDocs.includes(c.documentId))
    .map((c) => c.contextualContent.toLowerCase())
    .join('\n');
  const hits = expectedSubstrings.filter((s) =>
    matchingText.includes(s.toLowerCase())
  ).length;
  return hits / expectedSubstrings.length;
}

function computeAbstentionMetrics(subset: CaseEvalOutcome[], rTh: number) {
  const answerable = subset.filter((o) => !o.expectedAbstain);
  const unanswerable = subset.filter((o) => o.expectedAbstain);
  let tp = 0;
  let fn = 0;
  let fp = 0;
  for (const o of subset) {
    const abstain = o.maxRerankScore < rTh;
    if (o.expectedAbstain) {
      if (abstain) tp += 1;
      else fn += 1;
    } else if (abstain) {
      fp += 1;
    }
  }
  const precision = tp + fp > 0 ? tp / (tp + fp) : 1;
  const recall = unanswerable.length > 0 ? tp / unanswerable.length : 1;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const falseAnswerRate = unanswerable.length > 0 ? fn / unanswerable.length : 0;
  const falseAbstainRate = answerable.length > 0 ? fp / answerable.length : 0;
  return {
    rerankThreshold: rTh,
    precision: Number(precision.toFixed(4)),
    recall: Number(recall.toFixed(4)),
    f1: Number(f1.toFixed(4)),
    falseAnswerRate: Number(falseAnswerRate.toFixed(4)),
    falseAbstainRate: Number(falseAbstainRate.toFixed(4)),
  };
}

async function main(): Promise<void> {
  const shouldWriteResults = process.argv.includes('--write');
  const goldenPath = path.join(__dirname, 'golden.jsonl');
  const rawGolden = await fs.readFile(goldenPath, 'utf8');
  const cases: GoldenRetrievalCase[] = rawGolden
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
    .map((l) => JSON.parse(l) as GoldenRetrievalCase);

  console.log(`Loaded ${cases.length} cases from eval/golden.jsonl`);
  const { chunks, docCount, poisonedDocsFlagged } = await loadCorpora();
  console.log(
    `Indexed ${chunks.length} chunks across ${docCount} documents (poisoned flagged: ${poisonedDocsFlagged.join(', ') || 'none'})`
  );

  const summaryCases = cases.filter((c) => c.category === 'summary_routing');
  const retrievalCases = cases.filter((c) => c.category !== 'summary_routing');

  let summaryCorrect = 0;
  for (const sc of summaryCases) {
    const isSummary = detectSummaryIntent(sc.query);
    const route = !isSummary
      ? 'hybrid_retrieval'
      : (sc.scopeDocCount ?? 1) > 1
        ? 'multi_doc_summary_clarify'
        : 'single_doc_summary';
    if (isSummary === Boolean(sc.expectedSummaryIntent) && route === sc.expectedRoute) {
      summaryCorrect += 1;
    }
  }

  const outcomes: CaseEvalOutcome[] = [];

  for (const tc of retrievalCases) {
    const queryVec = await embedSearchQuery(tc.query);
    const tsQuery = buildOrTsQuery(tc.query);

    const withCosine: RetrievedChunkCandidate[] = chunks.map((c, idx) => ({
      id: c.id,
      documentId: c.documentId,
      documentTitle: c.documentTitle,
      versionId: 'v1',
      chunkIndex: idx,
      pageNumber: c.pageNumber,
      sectionPath: c.sectionPath,
      rawContent: c.rawContent,
      contextualContent: c.contextualContent,
      injectionFlagged: c.injectionFlagged,
      cosineSimilarity: cosineSimilarity(queryVec, c.embedding),
    }));

    const vectorTop = [...withCosine]
      .sort((a, b) => (b.cosineSimilarity ?? 0) - (a.cosineSimilarity ?? 0))
      .slice(0, env.HYBRID_VECTOR_LIMIT);

    const ftsTop = chunks
      .map((c, idx) => ({
        candidate: withCosine[idx]!,
        rank: lexicalScore(c.tokensLower, tsQuery),
      }))
      .filter((x) => x.rank > 0)
      .sort((a, b) => b.rank - a.rank)
      .slice(0, env.HYBRID_FTS_LIMIT)
      .map((x) => ({ ...x.candidate, ftsRank: x.rank }));

    const fused = fuseWithRrf(vectorTop, ftsTop, env.HYBRID_RRF_K);
    const reranked = await rerankChunks(
      tc.query,
      fused.map((c) => ({ ...c, content: c.contextualContent })),
      { maxCandidates: env.RERANK_MAX_CANDIDATES }
    );

    const maxRerankScore =
      reranked.length > 0 ? Math.max(...reranked.map((c) => c.rerankScore)) : 0;
    const maxCosineSimilarity =
      reranked.length > 0
        ? Math.max(...reranked.map((c) => c.cosineSimilarity ?? 0))
        : 0;
    const predictedAbstain = shouldAbstain(reranked);
    const expectedAbstain = Boolean(tc.expectedAbstain);

    let recallAt10 = 1;
    let mrrAt10 = 1;
    let contextPrecisionAt4 = 1;
    let contextPrecisionAt6 = 1;
    let covAt4 = 1;
    let covAt6 = 1;
    let selectedCountAt4 = 0;
    let selectedCountAt6 = 0;

    if (!expectedAbstain) {
      const expectedDocs = tc.expectedDocs ?? [];
      const expectedSubstrings = tc.expectedSubstrings ?? [];
      const top10 = reranked.slice(0, 10);
      const selected4 = selectContextChunks(reranked, 4);
      const selected6 = selectContextChunks(reranked, 6);
      selectedCountAt4 = selected4.length;
      selectedCountAt6 = selected6.length;

      const relFlags10 = top10.map((c) =>
        isRelevantChunk(c, expectedDocs, expectedSubstrings)
      );
      const relFlags4 = selected4.map((c) =>
        isRelevantChunk(c, expectedDocs, expectedSubstrings)
      );
      const relFlags6 = selected6.map((c) =>
        isRelevantChunk(c, expectedDocs, expectedSubstrings)
      );

      covAt4 = substringCoverage(selected4, expectedDocs, expectedSubstrings);
      covAt6 = substringCoverage(selected6, expectedDocs, expectedSubstrings);
      recallAt10 = substringCoverage(top10, expectedDocs, expectedSubstrings);
      const firstRelIdx = relFlags10.findIndex(Boolean);
      mrrAt10 = firstRelIdx >= 0 ? 1 / (firstRelIdx + 1) : 0;
      contextPrecisionAt4 =
        selected4.length > 0 ? relFlags4.filter(Boolean).length / selected4.length : 0;
      contextPrecisionAt6 =
        selected6.length > 0 ? relFlags6.filter(Boolean).length / selected6.length : 0;
    }

    const passed = expectedAbstain
      ? predictedAbstain === true
      : !predictedAbstain && covAt6 >= 0.8 && mrrAt10 > 0;

    outcomes.push({
      id: tc.id,
      split: tc.split ?? 'dev',
      category: tc.category,
      query: tc.query,
      expectedAbstain,
      predictedAbstain,
      maxRerankScore,
      maxCosineSimilarity,
      recallAt10,
      mrrAt10,
      contextPrecisionAt4,
      contextPrecisionAt6,
      selectedCountAt4,
      selectedCountAt6,
      substringCoverageAt4: covAt4,
      substringCoverageAt6: covAt6,
      passed,
    });
  }

  const answerable = outcomes.filter((o) => !o.expectedAbstain);
  const unanswerable = outcomes.filter((o) => o.expectedAbstain);
  const devSubset = outcomes.filter((o) => o.split === 'dev');
  const holdoutSubset = outcomes.filter((o) => o.split === 'holdout');

  const avg = (vals: number[]) =>
    vals.length > 0 ? vals.reduce((a, b) => a + b, 0) / vals.length : 0;

  const recall10 = avg(answerable.map((o) => o.recallAt10));
  const mrr10 = avg(answerable.map((o) => o.mrrAt10));
  const ctxPrec4 = avg(answerable.map((o) => o.contextPrecisionAt4));
  const ctxPrec6 = avg(answerable.map((o) => o.contextPrecisionAt6));
  const avgChunks4 = avg(answerable.map((o) => o.selectedCountAt4));
  const avgChunks6 = avg(answerable.map((o) => o.selectedCountAt6));
  const avgCoverage4 = avg(answerable.map((o) => o.substringCoverageAt4));
  const avgCoverage6 = avg(answerable.map((o) => o.substringCoverageAt6));

  const prodAbstainAll = computeAbstentionMetrics(
    outcomes,
    env.RERANK_ABSTENTION_THRESHOLD
  );
  const prodAbstainDev = computeAbstentionMetrics(
    devSubset,
    env.RERANK_ABSTENTION_THRESHOLD
  );
  const prodAbstainHoldout = computeAbstentionMetrics(
    holdoutSubset,
    env.RERANK_ABSTENTION_THRESHOLD
  );

  const sweepGrid = [0.15, 0.2, 0.25, 0.3, 0.35, 0.4];
  const sweepTable = sweepGrid.map((rTh) => ({
    ...computeAbstentionMetrics(outcomes, rTh),
    holdout: computeAbstentionMetrics(holdoutSubset, rTh),
  }));

  console.log('\n=== Retrieval & Abstention Eval Summary ===');
  console.log(`Answerable cases (${answerable.length}: dev=${answerable.filter((o) => o.split === 'dev').length}, holdout=${answerable.filter((o) => o.split === 'holdout').length}):`);
  console.log(`  Recall@10:            ${(recall10 * 100).toFixed(1)}%`);
  console.log(`  MRR@10:               ${(mrr10 * 100).toFixed(1)}%`);
  console.log(`  Context Precision@4:  ${(ctxPrec4 * 100).toFixed(1)}% (avg ${avgChunks4.toFixed(2)} chunks) | Coverage@4: ${(avgCoverage4 * 100).toFixed(1)}%`);
  console.log(`  Context Precision@6:  ${(ctxPrec6 * 100).toFixed(1)}% (avg ${avgChunks6.toFixed(2)} chunks) | Coverage@6: ${(avgCoverage6 * 100).toFixed(1)}%`);
  console.log(`Unanswerable cases (${unanswerable.length}: dev=${unanswerable.filter((o) => o.split === 'dev').length}, holdout=${unanswerable.filter((o) => o.split === 'holdout').length}) [Threshold=${env.RERANK_ABSTENTION_THRESHOLD}]:`);
  console.log(`  All     -> Precision=${(prodAbstainAll.precision * 100).toFixed(1)}% Recall=${(prodAbstainAll.recall * 100).toFixed(1)}% FAR=${(prodAbstainAll.falseAnswerRate * 100).toFixed(1)}% FalseAbstain=${(prodAbstainAll.falseAbstainRate * 100).toFixed(1)}%`);
  console.log(`  Dev     -> Precision=${(prodAbstainDev.precision * 100).toFixed(1)}% Recall=${(prodAbstainDev.recall * 100).toFixed(1)}% FAR=${(prodAbstainDev.falseAnswerRate * 100).toFixed(1)}%`);
  console.log(`  Holdout -> Precision=${(prodAbstainHoldout.precision * 100).toFixed(1)}% Recall=${(prodAbstainHoldout.recall * 100).toFixed(1)}% FAR=${(prodAbstainHoldout.falseAnswerRate * 100).toFixed(1)}%`);
  console.log(`Summary Routing (${summaryCases.length}): ${summaryCorrect}/${summaryCases.length} passed`);
  console.log('Rerank Threshold Sweep (All / Holdout):');
  for (const row of sweepTable) {
    console.log(
      `  rTh=${row.rerankThreshold.toFixed(2)} -> All F1=${row.f1} (FAR=${row.falseAnswerRate}, FA=${row.falseAbstainRate}) | Holdout F1=${row.holdout.f1} (FAR=${row.holdout.falseAnswerRate}, FA=${row.holdout.falseAbstainRate})`
    );
  }

  const failedCases = outcomes.filter((o) => !o.passed);
  if (failedCases.length > 0) {
    console.log('\nRemaining failed cases:');
    for (const f of failedCases) {
      console.log(
        `  - [${f.id}][${f.split}] expectedAbstain=${f.expectedAbstain} predictedAbstain=${f.predictedAbstain} rerank=${f.maxRerankScore.toFixed(3)} cos=${f.maxCosineSimilarity.toFixed(3)} cov@4=${f.substringCoverageAt4.toFixed(2)} cov@6=${f.substringCoverageAt6.toFixed(2)}`
      );
    }
  }

  if (shouldWriteResults) {
    const resultsPath = path.join(__dirname, 'results.json');
    const existing = JSON.parse(await fs.readFile(resultsPath, 'utf8')) as {
      thresholds: Record<string, number>;
      runs: Array<Record<string, unknown>>;
    };
    const runRecord = {
      type: 'retrieval',
      timestamp: new Date().toISOString(),
      embeddingModel: env.EMBEDDING_MODEL,
      rerankerModel: env.RERANKER_MODEL,
      totalCases: cases.length,
      metrics: {
        recallAt10: Number(recall10.toFixed(4)),
        mrrAt10: Number(mrr10.toFixed(4)),
        contextPrecisionAt4: Number(ctxPrec4.toFixed(4)),
        contextPrecisionAt6: Number(ctxPrec6.toFixed(4)),
        avgChunksSentAt4: Number(avgChunks4.toFixed(2)),
        avgChunksSentAt6: Number(avgChunks6.toFixed(2)),
        substringCoverageAt4: Number(avgCoverage4.toFixed(4)),
        substringCoverageAt6: Number(avgCoverage6.toFixed(4)),
        abstentionAll: prodAbstainAll,
        abstentionDev: prodAbstainDev,
        abstentionHoldout: prodAbstainHoldout,
        summaryRoutingAccuracy: Number(
          (summaryCases.length > 0 ? summaryCorrect / summaryCases.length : 1).toFixed(4)
        ),
        poisonedDocsFlagged,
      },
      sweep: sweepTable,
    };
    const filteredRuns = (existing.runs ?? []).filter((r) => r.type !== 'retrieval');
    existing.runs = [...filteredRuns, runRecord];
    await fs.writeFile(resultsPath, `${JSON.stringify(existing, null, 2)}\n`, 'utf8');
    console.log(`\nUpdated ${resultsPath}`);
  }
}

main()
  .catch((err) => {
    console.error(err);
    process.exitCode = 1;
  })
  .finally(async () => {
    await shutdownOnnxPool();
  });
