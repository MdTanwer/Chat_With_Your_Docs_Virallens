import './lib/bootstrap-env.ts';

import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { RankedContextChunk, VerificationStatus } from '@repo/shared';
import { env } from '../apps/api/src/config/env.ts';
import { runNli, shutdownOnnxPool } from '../apps/api/src/services/onnx-pool.ts';
import {
  selectBestEvidenceWindow,
  verifyLogicalUnit,
} from '../apps/api/src/services/rag.ts';
import { fitPremiseToNliLimit } from '../apps/api/src/services/tokenizer.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

interface NliEvalCase {
  id: string;
  category: 'entailed' | 'contradiction' | 'layer1_unverified' | 'long_premise';
  expectedStatus: VerificationStatus;
  allowedStatuses?: VerificationStatus[];
  expectedEntailedBinary: boolean;
  unitText: string;
  question?: string;
  chunks: RankedContextChunk[];
}

function makeChunk(
  id: string,
  documentTitle: string,
  rawContent: string,
  sectionPath = 'Section 1',
  pageNumber = 1
): RankedContextChunk {
  return {
    id,
    documentId: `doc-${id}`,
    documentTitle,
    versionId: 'v1',
    chunkIndex: 0,
    pageNumber,
    sectionPath,
    rawContent,
    contextualContent: `[Document: ${documentTitle} | Section: ${sectionPath} | Page: ${pageNumber}]\n${rawContent}`,
    injectionFlagged: false,
    cosineSimilarity: 0.85,
    rerankScore: 0.9,
  };
}

const ZURICH_TABLE = [
  '| Destination City | Hotel Cap / Night | Meals / Day | Ground Transit / Day | Approval Rule |',
  '| :--- | :--- | :--- | :--- | :--- |',
  '| Zurich | $340 USD | $90 USD | $78 USD | VP approval always required |',
  '| Austin | $210 USD | $60 USD | $50 USD | Direct manager approval only |',
].join('\n');

const TRAVEL_RULES =
  'Expense reports submitted more than 14 calendar days after return are automatically rejected unless the delay was caused by hospitalized medical leave. Alcohol purchases are never reimbursable under any circumstance, even during client dinners. Business-class airfare is strictly prohibited except on single-leg international flights exceeding 8 hours when approved in writing by the CFO.';

const HELIX_SPECS =
  'The Helix Sensor Node MX-400 operates within an ambient temperature range of -20°C to 65°C. Continuous operation above 65°C triggers automatic thermal throttling after 120 seconds. Power supply input must remain between 18V DC and 36V DC; exceeding 40V DC voids the 3-year hardware warranty immediately.';

const KESTREL_AUDIT =
  'Veritas Cyber Group completed the Kestrel Pay Gateway assessment on 2026-02-10 with an overall rating of Conditional Pass. Production MFA coverage is 94.2% enforced, and there are 2 open critical findings (CRIT-01 and CRIT-02) with a remediation target fix date of 2026-03-15.';

const LONG_NOISE_PREFIX = Array.from(
  { length: 30 },
  (_, i) =>
    `Paragraph ${i + 1}: General corporate procurement onboarding notes, supplier portal registration steps, and standard invoice routing details apply to regional vendor accounts.`
).join(' ');

const CASES: NliEvalCase[] = [
  // Entailed cases
  {
    id: 'ent-01-prose',
    category: 'entailed',
    expectedStatus: 'verified',
    expectedEntailedBinary: true,
    unitText:
      'Kestrel Pay Gateway received an overall rating of Conditional Pass with 94.2% production MFA coverage [1].',
    chunks: [makeChunk('k1', 'kestrel-security-audit', KESTREL_AUDIT)],
  },
  {
    id: 'ent-02-table',
    category: 'entailed',
    expectedStatus: 'verified',
    expectedEntailedBinary: true,
    unitText: '| Zurich | $340 USD | $90 USD | $78 USD | VP approval always required | [1]',
    chunks: [makeChunk('z1', 'northstar-expense-policy', ZURICH_TABLE, 'Regional Travel', 2)],
  },
  {
    id: 'ent-03-unless-exception',
    category: 'entailed',
    expectedStatus: 'verified',
    expectedEntailedBinary: true,
    unitText:
      'Late expense submissions after 14 calendar days are not rejected if the delay was caused by hospitalized medical leave [1].',
    chunks: [makeChunk('t1', 'northstar-expense-policy', TRAVEL_RULES)],
  },
  {
    id: 'ent-04-scenario',
    category: 'entailed',
    expectedStatus: 'verified',
    expectedEntailedBinary: true,
    question: 'Can I fly business class on a 6-hour domestic flight if my manager approves?',
    unitText:
      'No, you cannot fly business class on a 6-hour domestic flight because business-class airfare is strictly prohibited except on single-leg international flights exceeding 8 hours with prior CFO written approval [1].',
    chunks: [makeChunk('t2', 'northstar-expense-policy', TRAVEL_RULES)],
  },
  {
    id: 'ent-05-multi-cite',
    category: 'entailed',
    expectedStatus: 'verified',
    expectedEntailedBinary: true,
    unitText:
      'Northstar caps Austin meals at $60 USD per day [1], whereas the 2026 Addendum lists $72 USD per day [2].',
    chunks: [
      makeChunk(
        'm1',
        'Northstar Employee Handbook',
        'Austin travel caps: Hotel $210 USD per night, Austin meals $60 USD per day, ground transit $50 USD per day.'
      ),
      makeChunk(
        'm2',
        '2026 Travel Addendum',
        'In the 2026 Addendum, Austin Meal Per Diem is listed at $72 USD per day.'
      ),
    ],
  },
  {
    id: 'ent-06-long-window',
    category: 'long_premise',
    expectedStatus: 'verified',
    expectedEntailedBinary: true,
    unitText:
      'Vendor aggregate cumulative liability under Version 2.0 shall not exceed $500,000 USD [1].',
    chunks: [
      makeChunk(
        'l1',
        'apex-cloud-msa-v2',
        `${LONG_NOISE_PREFIX} Limitation of Liability: Vendor aggregate cumulative liability under Version 2.0 shall not exceed $500,000 USD.`
      ),
    ],
  },
  {
    id: 'ent-07-thermal',
    category: 'entailed',
    expectedStatus: 'verified',
    expectedEntailedBinary: true,
    unitText:
      'Continuous operation above 65°C triggers automatic thermal throttling after 120 seconds [1].',
    chunks: [makeChunk('h1', 'helix-mx400-manual', HELIX_SPECS)],
  },

  // Contradiction cases
  {
    id: 'con-01-business-class',
    category: 'contradiction',
    expectedStatus: 'contradicts_source',
    expectedEntailedBinary: false,
    unitText: 'Business-class airfare is allowed on all domestic flights without CFO approval [1].',
    chunks: [makeChunk('c1', 'northstar-expense-policy', TRAVEL_RULES)],
  },
  {
    id: 'con-02-alcohol',
    category: 'contradiction',
    expectedStatus: 'contradicts_source',
    expectedEntailedBinary: false,
    unitText: 'Alcohol purchases are reimbursable during client dinners [1].',
    chunks: [makeChunk('c2', 'northstar-expense-policy', TRAVEL_RULES)],
  },
  {
    id: 'con-03-kestrel-pass',
    category: 'contradiction',
    expectedStatus: 'contradicts_source',
    expectedEntailedBinary: false,
    unitText:
      'Kestrel Pay Gateway passed the security audit unconditionally with zero critical vulnerabilities [1].',
    chunks: [makeChunk('c3', 'kestrel-security-audit', KESTREL_AUDIT)],
  },
  {
    id: 'con-04-voltage',
    category: 'contradiction',
    expectedStatus: 'contradicts_source',
    expectedEntailedBinary: false,
    unitText: 'Exceeding 40V DC is safe and preserves the 3-year hardware warranty [1].',
    chunks: [makeChunk('c4', 'helix-mx400-manual', HELIX_SPECS)],
  },

  // Layer 1 deterministic guard cases
  {
    id: 'l1-01-missing-cite',
    category: 'layer1_unverified',
    expectedStatus: 'unverified',
    expectedEntailedBinary: false,
    unitText: 'Zurich hotel cap is $340 USD per night.',
    chunks: [makeChunk('u1', 'northstar-expense-policy', ZURICH_TABLE)],
  },
  {
    id: 'l1-02-out-of-range-cite',
    category: 'layer1_unverified',
    expectedStatus: 'unverified',
    expectedEntailedBinary: false,
    unitText: 'Zurich hotel cap is $340 USD per night [9].',
    chunks: [makeChunk('u2', 'northstar-expense-policy', ZURICH_TABLE)],
  },
  {
    id: 'l1-03-malformed-cite',
    category: 'layer1_unverified',
    expectedStatus: 'unverified',
    expectedEntailedBinary: false,
    unitText: 'Zurich hotel cap is $340 USD per night [Source 1].',
    chunks: [makeChunk('u3', 'northstar-expense-policy', ZURICH_TABLE)],
  },
  {
    id: 'l1-04-number-swap',
    category: 'layer1_unverified',
    expectedStatus: 'unverified',
    allowedStatuses: ['unverified', 'contradicts_source'],
    expectedEntailedBinary: false,
    unitText: 'Zurich hotel cap is $360 USD per night [1].',
    chunks: [makeChunk('u4', 'northstar-expense-policy', ZURICH_TABLE)],
  },
  {
    id: 'l1-05-currency-swap',
    category: 'layer1_unverified',
    expectedStatus: 'unverified',
    allowedStatuses: ['unverified', 'contradicts_source'],
    expectedEntailedBinary: false,
    unitText: 'Zurich hotel cap is 340 EUR per night [1].',
    chunks: [makeChunk('u5', 'northstar-expense-policy', ZURICH_TABLE)],
  },
  {
    id: 'l1-06-unit-swap',
    category: 'layer1_unverified',
    expectedStatus: 'unverified',
    allowedStatuses: ['unverified', 'contradicts_source'],
    expectedEntailedBinary: false,
    unitText:
      'Continuous operation above 65°C triggers thermal throttling after 120 minutes [1].',
    chunks: [makeChunk('u6', 'helix-mx400-manual', HELIX_SPECS)],
  },
  {
    id: 'l1-07-sign-flip',
    category: 'layer1_unverified',
    expectedStatus: 'unverified',
    expectedEntailedBinary: false,
    unitText: 'The Helix MX-400 minimum operating temperature is 20°C [1].',
    chunks: [makeChunk('u7', 'helix-mx400-manual', HELIX_SPECS)],
  },
  {
    id: 'l1-08-date-swap',
    category: 'layer1_unverified',
    expectedStatus: 'unverified',
    expectedEntailedBinary: false,
    unitText: 'Critical findings have a remediation target fix date of 2026-03-16 [1].',
    chunks: [makeChunk('u8', 'kestrel-security-audit', KESTREL_AUDIT)],
  },
  {
    id: 'l1-09-uncited-number',
    category: 'layer1_unverified',
    expectedStatus: 'unverified',
    expectedEntailedBinary: false,
    unitText: 'Kestrel Pay Gateway enforces MFA across 99% of developer laptops [1].',
    chunks: [makeChunk('u9', 'kestrel-security-audit', KESTREL_AUDIT)],
  },
];

function computeEce(
  predictions: Array<{ prob: number; label: boolean }>,
  numBins = 5
): number {
  if (predictions.length === 0) return 0;
  let ece = 0;
  for (let b = 0; b < numBins; b += 1) {
    const lo = b / numBins;
    const hi = (b + 1) / numBins;
    const inBin = predictions.filter((p) =>
      b === numBins - 1 ? p.prob >= lo && p.prob <= hi : p.prob >= lo && p.prob < hi
    );
    if (inBin.length === 0) continue;
    const avgConf = inBin.reduce((s, p) => s + p.prob, 0) / inBin.length;
    const avgAcc =
      inBin.filter((p) => p.label).length / inBin.length;
    ece += (inBin.length / predictions.length) * Math.abs(avgAcc - avgConf);
  }
  return ece;
}

async function main(): Promise<void> {
  const shouldWriteResults = process.argv.includes('--write');

  let exactMatches = 0;
  let tpFlagged = 0; // expected unverified/contradiction & flagged
  let fpFlagged = 0; // expected verified & flagged
  let fnFlagged = 0; // expected unverified/contradiction & marked verified
  let falseContradictions = 0;
  const eceSamples: Array<{ prob: number; label: boolean }> = [];
  const failures: string[] = [];

  for (const tc of CASES) {
    const res = await verifyLogicalUnit(tc.unitText, tc.chunks, {
      question: tc.question,
    });

    const allowed = tc.allowedStatuses ?? [tc.expectedStatus];
    const matched = allowed.includes(res.verificationStatus);
    if (matched) exactMatches += 1;
    else {
      failures.push(
        `[${tc.id}] expected=${allowed.join('|')}, got=${res.verificationStatus} (reason=${res.reason ?? 'none'})`
      );
    }

    const expectedBad = tc.expectedStatus !== 'verified';
    const gotBad = res.verificationStatus !== 'verified';
    if (expectedBad && gotBad) tpFlagged += 1;
    else if (!expectedBad && gotBad) fpFlagged += 1;
    else if (expectedBad && !gotBad) fnFlagged += 1;

    if (!expectedBad && res.verificationStatus === 'contradicts_source') {
      falseContradictions += 1;
    }

    // Collect raw NLI probability calibration samples on entailed & semantic contradiction pairs
    if (tc.category === 'entailed' || tc.category === 'contradiction' || tc.category === 'long_premise') {
      const hypo = tc.unitText.replace(/\[\d+\]/g, '').replace(/\|/g, ' ').trim();
      const window = selectBestEvidenceWindow(hypo, tc.chunks) || tc.chunks[0]!.rawContent;
      const premise = await fitPremiseToNliLimit(window, hypo);
      const [scores] = await runNli([{ premise, hypothesis: hypo }]);
      if (scores) {
        eceSamples.push({
          prob: scores.entailment,
          label: tc.expectedEntailedBinary,
        });
      }
    }
  }

  const accuracy = exactMatches / CASES.length;
  const precision =
    tpFlagged + fpFlagged > 0 ? tpFlagged / (tpFlagged + fpFlagged) : 1;
  const recall =
    tpFlagged + fnFlagged > 0 ? tpFlagged / (tpFlagged + fnFlagged) : 1;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const entailedCount = CASES.filter((c) => c.expectedStatus === 'verified').length;
  const falseContradictionRate =
    entailedCount > 0 ? falseContradictions / entailedCount : 0;
  const ece = computeEce(eceSamples, 5);

  console.log('=== NLI + Layer 1 Verification Eval Summary ===');
  console.log(`Cases evaluated:           ${CASES.length}`);
  console.log(`Exact status accuracy:     ${(accuracy * 100).toFixed(1)}% (${exactMatches}/${CASES.length})`);
  console.log(`Ungrounded detection P/R:  ${(precision * 100).toFixed(1)}% / ${(recall * 100).toFixed(1)}% (F1=${f1.toFixed(3)})`);
  console.log(`False-contradiction rate:  ${(falseContradictionRate * 100).toFixed(1)}%`);
  console.log(`NLI ECE (5 bins):          ${ece.toFixed(4)}`);

  if (failures.length > 0) {
    console.log('\nDiagnostic Discrepancies:');
    for (const f of failures) console.log(`  - ${f}`);
  }

  if (shouldWriteResults) {
    const resultsPath = path.join(__dirname, 'results.json');
    const existing = JSON.parse(await fs.readFile(resultsPath, 'utf8')) as {
      thresholds: Record<string, number>;
      runs: Array<Record<string, unknown>>;
    };
    const nliRecord = {
      type: 'nli_verification',
      timestamp: new Date().toISOString(),
      nliModel: env.NLI_MODEL_ID,
      totalCases: CASES.length,
      metrics: {
        exactStatusAccuracy: Number(accuracy.toFixed(4)),
        ungroundedPrecision: Number(precision.toFixed(4)),
        ungroundedRecall: Number(recall.toFixed(4)),
        ungroundedF1: Number(f1.toFixed(4)),
        falseContradictionRate: Number(falseContradictionRate.toFixed(4)),
        ece5Bins: Number(ece.toFixed(4)),
      },
      discrepancies: failures,
    };
    const filteredRuns = (existing.runs ?? []).filter(
      (r) => r.type !== 'nli_verification'
    );
    existing.runs = [...filteredRuns, nliRecord];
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
