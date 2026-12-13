import crypto from 'node:crypto';
import { Pool } from 'pg';
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';

const { mockRunEmbed, mockRunRerank, mockFitPassage } = vi.hoisted(() => ({
  mockRunEmbed: vi.fn(),
  mockRunRerank: vi.fn(),
  mockFitPassage: vi.fn(async (_q: string, passage: string) => passage),
}));

vi.mock('../../services/onnx-pool.ts', () => ({
  runEmbed: mockRunEmbed,
  runRerank: mockRunRerank,
  runNli: vi.fn(),
  initOnnxPool: vi.fn(),
  closeOnnxPool: vi.fn(),
}));

vi.mock('../../services/tokenizer.ts', () => ({
  fitPassageToRerankerLimit: mockFitPassage,
  countBgeTokens: vi.fn((text: string) => text.split(/\s+/).length),
}));

import { env } from '../../config/env.ts';
import { runMigrations } from '../../db/migrate.ts';
import { closePools } from '../../db/pool.ts';
import { withTenantDb } from '../../db/tenant.ts';
import {
  activateVersionWithChunks,
  createDocumentWithVersion,
  createNewDocumentVersion,
  softDeleteDocumentAndMaskCitations,
} from '../../repositories/document.ts';
import { insertUser } from '../../repositories/user.ts';
import { retrieveContext } from '../../services/retrieval.ts';

function basisVec(slot: number, dims = env.EMBEDDING_DIMENSIONS): number[] {
  const vec = new Array<number>(dims).fill(0);
  vec[slot % dims] = 1;
  return vec;
}

function cosineVec(
  targetSlot: number,
  orthoSlot: number,
  cosine: number,
  dims = env.EMBEDDING_DIMENSIONS
): number[] {
  const vec = new Array<number>(dims).fill(0);
  vec[targetSlot % dims] = cosine;
  vec[orthoSlot % dims] = Math.sqrt(Math.max(0, 1 - cosine * cosine));
  return vec;
}

function makeChunk(index: number, title: string, text: string) {
  return {
    chunkIndex: index,
    pageNumber: 1,
    sectionPath: 'Policy',
    blockType: 'text' as const,
    rawContent: text,
    contextualContent: `[Document: ${title} | Section: Policy | Page: 1]\n${text}`,
    tokenCount: text.split(/\s+/).length,
    contentHash: crypto.createHash('sha256').update(text).digest('hex'),
  };
}

describe('Hybrid search, RLS isolation, abstention & summary routing integration', () => {
  const suffix = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
  const emailA = `abstention-a-${suffix}@example.com`;
  const emailB = `abstention-b-${suffix}@example.com`;

  let userAId = '';
  let userBId = '';
  let docA1Id = '';
  let docA2Id = '';
  let docA2VersionId = '';
  let docA3DeletedId = '';
  let docB1Id = '';
  let docB1VersionId = '';

  beforeAll(async () => {
    await runMigrations();

    mockRunEmbed.mockImplementation(async (texts: string[]) =>
      texts.map((text) => {
        const lower = text.toLowerCase();
        if (lower.includes('__boundary_below__')) return cosineVec(0, 2, 0.44);
        if (lower.includes('__boundary_rerank_exact__')) return cosineVec(0, 2, 0.2);
        if (lower.includes('__boundary_cosine_above__')) return cosineVec(0, 2, 0.451);
        if (lower.includes('__boundary_cosine_below__')) return cosineVec(0, 2, 0.449);
        if (lower.includes('__disagree_low_rerank_high_cosine__')) {
          return cosineVec(0, 2, 0.85);
        }
        if (lower.includes('__disagree_high_rerank_low_cosine__')) {
          return cosineVec(0, 2, 0.1);
        }
        if (lower.includes('refund')) return basisVec(0);
        if (lower.includes('encryption') || lower.includes('aes')) {
          return basisVec(1);
        }
        return basisVec(5);
      })
    );

    mockRunRerank.mockImplementation(
      async (query: string, passages: string[]) => {
        const q = query.toLowerCase();
        return passages.map((passage) => {
          const p = passage.toLowerCase();
          if (q.includes('__boundary_below__')) {
            return p.includes('30 calendar days') ? 0.19 : 0.05;
          }
          if (q.includes('__boundary_rerank_exact__')) {
            return p.includes('30 calendar days') ? 0.2 : 0.05;
          }
          if (q.includes('__boundary_cosine_above__')) {
            return p.includes('30 calendar days') ? 0.2 : 0.05;
          }
          if (q.includes('__boundary_cosine_below__')) {
            return p.includes('30 calendar days') ? 0.2 : 0.05;
          }
          if (q.includes('__disagree_low_rerank_high_cosine__')) {
            return p.includes('30 calendar days') ? 0.15 : 0.05;
          }
          if (q.includes('__disagree_high_rerank_low_cosine__')) {
            return p.includes('30 calendar days') ? 0.85 : 0.05;
          }
          if (q.includes('mars') || q.includes('unrelated')) return 0.08;
          if (q.includes('refund') && p.includes('30 calendar days')) {
            return 0.92;
          }
          if (q.includes('encryption') && p.includes('aes-256')) {
            return 0.88;
          }
          return 0.15;
        });
      }
    );

    const adminPool = new Pool({
      connectionString: env.MIGRATION_DATABASE_URL ?? env.DATABASE_URL,
    });
    try {
      const client = await adminPool.connect();
      try {
        const userA = await insertUser(emailA, '$argon2id$dummy', client);
        const userB = await insertUser(emailB, '$argon2id$dummy', client);
        if (!userA || !userB) throw new Error('Failed to create test users');
        userAId = userA.id;
        userBId = userB.id;
      } finally {
        client.release();
      }
    } finally {
      await adminPool.end();
    }

    // User A Doc 1: v1 superseded by v2, plus topics explicitly NULL to verify null-topics normalization
    const a1v1 = await createDocumentWithVersion({
      userId: userAId,
      title: 'Refund Policy',
      originalFilename: 'refund-policy.pdf',
      mimeType: 'application/pdf',
      fileSizeBytes: 120,
      contentHash: 'a1-v1-hash',
      storageKey: `${userAId}/a1/v1.pdf`,
      embeddingModel: env.EMBEDDING_MODEL,
      pageCount: 1,
    });
    docA1Id = a1v1.document.id;
    await activateVersionWithChunks({
      userId: userAId,
      documentId: docA1Id,
      versionId: a1v1.versionId,
      chunks: [makeChunk(0, 'Refund Policy', 'Legacy 90-day refund window.')],
      embeddings: [basisVec(0)],
      injectionFlaggedByChunk: [false],
      summary: 'Old v1 refund terms.',
      topics: ['Legacy'],
      suggestedQuestions: [],
    });

    const a1v2 = await createNewDocumentVersion({
      userId: userAId,
      documentId: docA1Id,
      originalFilename: 'refund-policy.pdf',
      mimeType: 'application/pdf',
      fileSizeBytes: 140,
      contentHash: 'a1-v2-hash',
      storageKey: `${userAId}/a1/v2.pdf`,
      embeddingModel: env.EMBEDDING_MODEL,
      pageCount: 1,
    });
    await activateVersionWithChunks({
      userId: userAId,
      documentId: docA1Id,
      versionId: a1v2.versionId,
      chunks: [
        makeChunk(
          0,
          'Refund Policy',
          'Updated refund window is 30 calendar days.'
        ),
      ],
      embeddings: [basisVec(0)],
      injectionFlaggedByChunk: [false],
      summary: 'Refund terms v2 summary.',
      topics: [],
      suggestedQuestions: ['What is the refund window?'],
    });
    await withTenantDb(userAId, async (client) => {
      await client.query(
        `UPDATE document_versions SET topics = NULL WHERE id = $1 AND user_id = $2`,
        [a1v2.versionId, userAId]
      );
    });

    // User A Doc 2: active v1 on Security / AES-256
    const a2v1 = await createDocumentWithVersion({
      userId: userAId,
      title: 'Security Manual',
      originalFilename: 'security.pdf',
      mimeType: 'application/pdf',
      fileSizeBytes: 200,
      contentHash: 'a2-v1-hash',
      storageKey: `${userAId}/a2/v1.pdf`,
      embeddingModel: env.EMBEDDING_MODEL,
      pageCount: 1,
    });
    docA2Id = a2v1.document.id;
    docA2VersionId = a2v1.versionId;
    await activateVersionWithChunks({
      userId: userAId,
      documentId: docA2Id,
      versionId: a2v1.versionId,
      chunks: [
        makeChunk(
          0,
          'Security Manual',
          'All customer records use AES-256 encryption.'
        ),
      ],
      embeddings: [basisVec(1)],
      injectionFlaggedByChunk: [true],
      summary: 'Covers SOC2 and encryption.',
      topics: ['Security'],
      suggestedQuestions: [],
    });

    // User A Doc 3: active v1 then soft-deleted (must never appear in retrieval or summaries)
    const a3v1 = await createDocumentWithVersion({
      userId: userAId,
      title: 'Deleted Draft',
      originalFilename: 'deleted-draft.pdf',
      mimeType: 'application/pdf',
      fileSizeBytes: 100,
      contentHash: 'a3-v1-hash',
      storageKey: `${userAId}/a3/v1.pdf`,
      embeddingModel: env.EMBEDDING_MODEL,
      pageCount: 1,
    });
    docA3DeletedId = a3v1.document.id;
    await activateVersionWithChunks({
      userId: userAId,
      documentId: docA3DeletedId,
      versionId: a3v1.versionId,
      chunks: [
        makeChunk(
          0,
          'Deleted Draft',
          'Secret refund window draft is 15 calendar days.'
        ),
      ],
      embeddings: [basisVec(0)],
      injectionFlaggedByChunk: [false],
      summary: 'Deleted summary',
      topics: ['Deleted'],
      suggestedQuestions: [],
    });
    await softDeleteDocumentAndMaskCitations(userAId, docA3DeletedId);

    // User B Doc 1: same refund text & embedding slot as User A Doc 1 (tests RLS isolation)
    const b1v1 = await createDocumentWithVersion({
      userId: userBId,
      title: 'Tenant B Secret',
      originalFilename: 'tenant-b.pdf',
      mimeType: 'application/pdf',
      fileSizeBytes: 150,
      contentHash: 'b1-v1-hash',
      storageKey: `${userBId}/b1/v1.pdf`,
      embeddingModel: env.EMBEDDING_MODEL,
      pageCount: 1,
    });
    docB1Id = b1v1.document.id;
    docB1VersionId = b1v1.versionId;
    await activateVersionWithChunks({
      userId: userBId,
      documentId: docB1Id,
      versionId: b1v1.versionId,
      chunks: [
        makeChunk(
          0,
          'Tenant B Secret',
          'Updated refund window is 30 calendar days for Tenant B.'
        ),
      ],
      embeddings: [basisVec(0)],
      injectionFlaggedByChunk: [false],
      summary: 'Tenant B secret summary.',
      topics: ['Secret'],
      suggestedQuestions: [],
    });
  });

  afterAll(async () => {
    const ids = [userAId, userBId].filter(Boolean);
    if (ids.length > 0) {
      const adminPool = new Pool({
        connectionString: env.MIGRATION_DATABASE_URL ?? env.DATABASE_URL,
      });
      try {
        await adminPool.query('DELETE FROM users WHERE id = ANY($1::uuid[])', [
          ids,
        ]);
      } finally {
        await adminPool.end();
      }
    }
    await closePools();
  });

  it('enforces RLS tenant isolation, active version integrity, soft-delete exclusion, and documentIds scoping', async () => {
    const res = await retrieveContext({
      userId: userAId,
      query: 'What is the refund window?',
    });

    expect(res.kind).toBe('context');
    if (res.kind === 'context') {
      expect(res.rerankerUsed).toBe(true);
      expect(res.chunks.length).toBeGreaterThanOrEqual(1);
      expect(res.chunks[0]?.documentId).toBe(docA1Id);
      expect(res.chunks[0]?.rawContent).toContain('30 calendar days');
      const allContents = res.chunks.map((c) => c.rawContent).join('\n');
      expect(allContents).not.toContain('Legacy 90-day');
      expect(allContents).not.toContain('Tenant B');
      expect(allContents).not.toContain('Secret refund window');
      expect(
        res.chunks.every((c) => c.documentId === docA1Id || c.documentId === docA2Id)
      ).toBe(true);
    }

    // Scoping to docA2 excludes docA1 (cosine=0 vs docA2 slot 1, rerank=0.15 < 0.35 -> abstains)
    const scopedOther = await retrieveContext({
      userId: userAId,
      query: 'What is the refund window?',
      documentIds: [docA2Id],
    });
    expect(scopedOther.kind).toBe('abstain');

    // User A scoping to User B's document ID yields no_ready_documents
    const crossTenant = await retrieveContext({
      userId: userAId,
      query: 'What is the refund window?',
      documentIds: [docB1Id],
    });
    expect(crossTenant).toEqual({ kind: 'no_ready_documents' });

    // Empty documentIds behaves identically to all-documents scope; duplicate IDs are deduplicated;
    // mixed owned + unowned IDs returns only User A's owned document.
    const emptyScope = await retrieveContext({
      userId: userAId,
      query: 'What is the refund window?',
      documentIds: [],
    });
    expect(emptyScope.kind).toBe('context');

    const dedupedAndMixed = await retrieveContext({
      userId: userAId,
      query: 'What is the refund window?',
      documentIds: [docA1Id, docA1Id, docB1Id],
    });
    expect(dedupedAndMixed.kind).toBe('context');
    if (dedupedAndMixed.kind === 'context') {
      expect(dedupedAndMixed.chunks).toHaveLength(1);
      expect(dedupedAndMixed.chunks[0]?.documentId).toBe(docA1Id);
    }
  });

  it('normalizes NULL topics to [] and enforces single/multi-doc summary routing with ownership boundaries', async () => {
    const singleNullTopics = await retrieveContext({
      userId: userAId,
      query: 'Summarize this document',
      documentIds: [docA1Id],
    });
    expect(singleNullTopics).toEqual({
      kind: 'single_doc_summary',
      document: {
        id: docA1Id,
        title: 'Refund Policy',
        activeVersionId: expect.any(String),
        summary: 'Refund terms v2 summary.',
        topics: [],
      },
    });

    const singleSec = await retrieveContext({
      userId: userAId,
      query: 'What is this document about?',
      documentIds: [docA2Id],
    });
    expect(singleSec).toEqual({
      kind: 'single_doc_summary',
      document: {
        id: docA2Id,
        title: 'Security Manual',
        activeVersionId: expect.any(String),
        summary: 'Covers SOC2 and encryption.',
        topics: ['Security'],
      },
    });

    const multiDoc = await retrieveContext({
      userId: userAId,
      query: 'Summarize my documents',
    });
    expect(multiDoc.kind).toBe('multi_doc_summary_clarify');
    if (multiDoc.kind === 'multi_doc_summary_clarify') {
      const titles = multiDoc.documents.map((d) => d.title).sort();
      expect(titles).toEqual(['Refund Policy', 'Security Manual']);
    }

    const crossTenantSummary = await retrieveContext({
      userId: userAId,
      query: 'Summarize this document',
      documentIds: [docB1Id],
    });
    expect(crossTenantSummary).toEqual({ kind: 'no_ready_documents' });
  });

  it('abstains cleanly on irrelevant queries and succeeds on relevant queries for both reranker and cosine fallback paths', async () => {
    const rerankAbstain = await retrieveContext({
      userId: userAId,
      query: 'What is the unrelated mars rover telemetry speed?',
      useReranker: true,
    });
    expect(rerankAbstain.kind).toBe('abstain');
    if (rerankAbstain.kind === 'abstain') {
      expect(rerankAbstain.maxRerankScore).toBeLessThan(
        env.RERANK_ABSTENTION_THRESHOLD
      );
      expect(rerankAbstain.maxCosineSimilarity).toBeLessThan(
        env.COSINE_ABSTENTION_THRESHOLD
      );
    }

    const cosineAbstain = await retrieveContext({
      userId: userAId,
      query: 'What is the unrelated mars rover telemetry speed?',
      useReranker: false,
    });
    expect(cosineAbstain.kind).toBe('abstain');
    if (cosineAbstain.kind === 'abstain') {
      expect(cosineAbstain.maxCosineSimilarity).toBeLessThan(
        env.COSINE_ABSTENTION_THRESHOLD
      );
    }

    const rerankHit = await retrieveContext({
      userId: userAId,
      query: 'Which encryption standard protects customer records?',
      useReranker: true,
    });
    expect(rerankHit.kind).toBe('context');
    if (rerankHit.kind === 'context') {
      expect(rerankHit.rerankerUsed).toBe(true);
      expect(rerankHit.chunks[0]?.documentId).toBe(docA2Id);
      expect(rerankHit.chunks[0]?.injectionFlagged).toBe(true);
    }

    const cosineHit = await retrieveContext({
      userId: userAId,
      query: 'Which encryption standard protects customer records?',
      useReranker: false,
    });
    expect(cosineHit.kind).toBe('context');
    if (cosineHit.kind === 'context') {
      expect(cosineHit.rerankerUsed).toBe(false);
      expect(cosineHit.chunks[0]?.documentId).toBe(docA2Id);
      expect(cosineHit.maxCosineSimilarity).toBeGreaterThanOrEqual(
        env.COSINE_ABSTENTION_THRESHOLD
      );
    }
  });

  it('enforces exact abstention threshold boundaries and handles reranker vs cosine disagreements', async () => {
    // 0.19 rerank (<0.20) -> abstains
    const belowBoth = await retrieveContext({
      userId: userAId,
      query: '__boundary_below__',
      documentIds: [docA1Id],
      useReranker: true,
    });
    expect(belowBoth.kind).toBe('abstain');

    // Exact 0.20 rerank threshold passes even with low 0.2 cosine
    const rerankExact = await retrieveContext({
      userId: userAId,
      query: '__boundary_rerank_exact__',
      documentIds: [docA1Id],
      useReranker: true,
    });
    expect(rerankExact.kind).toBe('context');
    if (rerankExact.kind === 'context') {
      expect(rerankExact.maxRerankScore).toBe(0.2);
    }

    // Cosine just below 0.45 (0.449) with low rerank (0.2) abstains; just above (0.451) passes
    const cosBelow = await retrieveContext({
      userId: userAId,
      query: '__boundary_cosine_below__',
      documentIds: [docA1Id],
      useReranker: false,
    });
    expect(cosBelow.kind).toBe('abstain');

    const cosAbove = await retrieveContext({
      userId: userAId,
      query: '__boundary_cosine_above__',
      documentIds: [docA1Id],
      useReranker: false,
    });
    expect(cosAbove.kind).toBe('context');

    // Disagreement 1: low rerank (0.15 < 0.35) + high cosine (0.85 >= 0.45) -> reranker abstains (false-friend protection), cosine fallback passes
    const lowRerankHighCos = await retrieveContext({
      userId: userAId,
      query: '__disagree_low_rerank_high_cosine__',
      documentIds: [docA1Id],
      useReranker: true,
    });
    expect(lowRerankHighCos.kind).toBe('abstain');

    // Disagreement 2: high rerank (0.85 >= 0.35) + low cosine (0.1 < 0.45) -> passes reranker, abstains cosine fallback
    const highRerankPath = await retrieveContext({
      userId: userAId,
      query: '__disagree_high_rerank_low_cosine__',
      documentIds: [docA1Id],
      useReranker: true,
    });
    expect(highRerankPath.kind).toBe('context');

    const lowCosineFallback = await retrieveContext({
      userId: userAId,
      query: '__disagree_high_rerank_low_cosine__',
      documentIds: [docA1Id],
      useReranker: false,
    });
    expect(lowCosineFallback.kind).toBe('abstain');
  });

  it('rejects cross-document active_version_id corruption and recovers cleanly after failed transactions', async () => {
    // fk_documents_active_version (DEFERRABLE INITIALLY DEFERRED) rejects cross-document active version on COMMIT
    await expect(
      withTenantDb(userAId, async (client) => {
        await client.query(
          `UPDATE documents SET active_version_id = $1 WHERE id = $2 AND user_id = $3`,
          [docA2VersionId, docA1Id, userAId]
        );
      })
    ).rejects.toThrow();

    // Also rejects pointing to another tenant's version
    await expect(
      withTenantDb(userAId, async (client) => {
        await client.query(
          `UPDATE documents SET active_version_id = $1 WHERE id = $2 AND user_id = $3`,
          [docB1VersionId, docA1Id, userAId]
        );
      })
    ).rejects.toThrow();

    // Forced SQL failure inside withTenantDb rolls back and releases the connection cleanly
    await expect(
      withTenantDb(userAId, async (client) => {
        await client.query('SELECT * FROM non_existent_table_xyz');
      })
    ).rejects.toThrow();

    // Subsequent retrieval works with zero pool/transaction corruption
    const afterRollback = await retrieveContext({
      userId: userAId,
      query: 'What is the refund window?',
    });
    expect(afterRollback.kind).toBe('context');
  });

  it('handles 20 concurrent interleaved multi-tenant calls across pool reuse without cross-tenant leakage', async () => {
    const tasks = Array.from({ length: 20 }, (_, i) => {
      if (i % 3 === 0) {
        return retrieveContext({
          userId: userAId,
          query: 'What is the refund window?',
        }).then((outcome) => ({ tenant: 'A' as const, kind: 'context' as const, outcome }));
      }
      if (i % 3 === 1) {
        return retrieveContext({
          userId: userBId,
          query: 'What is the refund window?',
        }).then((outcome) => ({ tenant: 'B' as const, kind: 'context' as const, outcome }));
      }
      return retrieveContext({
        userId: userBId,
        query: 'Summarize this document',
      }).then((outcome) => ({ tenant: 'B' as const, kind: 'summary' as const, outcome }));
    });

    const results = await Promise.all(tasks);
    for (const item of results) {
      if (item.tenant === 'A') {
        expect(item.outcome.kind).toBe('context');
        if (item.outcome.kind === 'context') {
          expect(item.outcome.chunks[0]?.documentId).toBe(docA1Id);
          expect(item.outcome.chunks.some((c) => c.documentId === docB1Id)).toBe(false);
        }
      } else if (item.kind === 'context') {
        expect(item.outcome.kind).toBe('context');
        if (item.outcome.kind === 'context') {
          expect(item.outcome.chunks).toHaveLength(1);
          expect(item.outcome.chunks[0]?.documentId).toBe(docB1Id);
          expect(item.outcome.chunks[0]?.rawContent).toContain('Tenant B');
        }
      } else {
        expect(item.outcome).toEqual({
          kind: 'single_doc_summary',
          document: {
            id: docB1Id,
            title: 'Tenant B Secret',
            activeVersionId: expect.any(String),
            summary: 'Tenant B secret summary.',
            topics: ['Secret'],
          },
        });
      }
    }
  });
});
