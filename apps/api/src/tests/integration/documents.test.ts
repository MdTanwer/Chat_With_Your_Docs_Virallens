import { Pool } from 'pg';
import { PDFDocument } from 'pdf-lib';
import request from 'supertest';
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';

const { mockEnqueueIngestionJob, mockEnqueuePurgeJob } = vi.hoisted(() => ({
  mockEnqueueIngestionJob: vi.fn().mockResolvedValue('job-ingest'),
  mockEnqueuePurgeJob: vi.fn().mockResolvedValue('job-purge'),
}));

vi.mock('../../workers/boss.ts', () => ({
  QUEUE_INGEST_DOCUMENT: 'ingest-document',
  QUEUE_PURGE_DOCUMENT: 'purge-document',
  QUEUE_SWEEP_DELETED_DOCUMENTS: 'sweep-deleted-documents',
  getBoss: vi.fn(),
  enqueueIngestionJob: mockEnqueueIngestionJob,
  enqueuePurgeJob: mockEnqueuePurgeJob,
  stopBoss: vi.fn(),
}));

import { createApp } from '../../app.ts';
import { env } from '../../config/env.ts';
import { runMigrations } from '../../db/migrate.ts';
import { closePools } from '../../db/pool.ts';
import { withTenantDb } from '../../db/tenant.ts';
import {
  activateVersionWithChunks,
  markVersionFailed,
} from '../../repositories/document.ts';
import { deleteDocumentStorageDir, readPdfFromStorage } from '../../utils/storage.ts';

const app = createApp();
const ALLOWED_ORIGIN = env.allowedOrigins[0] ?? 'http://localhost:3000';

async function createPdfBuffer(pageCount: number): Promise<Buffer> {
  const doc = await PDFDocument.create();
  for (let i = 0; i < pageCount; i += 1) {
    doc.addPage();
  }
  return Buffer.from(await doc.save());
}

describe('/api/documents integration', () => {
  const suffix = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
  const emailA = `docs-a-${suffix}@example.com`;
  const emailB = `docs-b-${suffix}@example.com`;
  const emailQuota = `docs-q-${suffix}@example.com`;
  const password = 'Password123!';

  let userAId = '';
  let userBId = '';
  let userQuotaId = '';
  let cookiesA: string[] = [];
  let cookiesB: string[] = [];
  let cookiesQuota: string[] = [];
  const uploadedDocIds: Array<{ userId: string; documentId: string }> = [];

  async function cleanup() {
    for (const entry of uploadedDocIds.splice(0, uploadedDocIds.length)) {
      await deleteDocumentStorageDir(entry.userId, entry.documentId).catch(
        () => undefined
      );
    }

    const emails = [emailA, emailB, emailQuota];
    const adminPool = new Pool({
      connectionString: env.MIGRATION_DATABASE_URL ?? env.DATABASE_URL,
    });
    try {
      await adminPool.query('DELETE FROM users WHERE email = ANY($1::text[])', [
        emails,
      ]);
    } finally {
      await adminPool.end();
    }
  }

  beforeAll(async () => {
    try {
      await runMigrations();

      const signupA = await request(app)
        .post('/api/auth/signup')
        .set('Origin', ALLOWED_ORIGIN)
        .send({ email: emailA, password });
      expect(signupA.status).toBe(201);
      userAId = signupA.body.user.id;
      cookiesA = signupA.headers['set-cookie'] as unknown as string[];

      const signupB = await request(app)
        .post('/api/auth/signup')
        .set('Origin', ALLOWED_ORIGIN)
        .send({ email: emailB, password });
      expect(signupB.status).toBe(201);
      userBId = signupB.body.user.id;
      cookiesB = signupB.headers['set-cookie'] as unknown as string[];

      const signupQ = await request(app)
        .post('/api/auth/signup')
        .set('Origin', ALLOWED_ORIGIN)
        .send({ email: emailQuota, password });
      expect(signupQ.status).toBe(201);
      userQuotaId = signupQ.body.user.id;
      cookiesQuota = signupQ.headers['set-cookie'] as unknown as string[];
    } catch (err) {
      await cleanup().catch(() => undefined);
      await closePools().catch(() => undefined);
      throw err;
    }
  });

  beforeEach(() => {
    mockEnqueueIngestionJob.mockClear();
    mockEnqueueIngestionJob.mockResolvedValue('job-ingest');
    mockEnqueuePurgeJob.mockClear();
    mockEnqueuePurgeJob.mockResolvedValue('job-purge');
  });

  afterAll(async () => {
    await cleanup();
    await closePools();
  });

  it('rejects unauthenticated requests and missing Origin (CSRF)', async () => {
    const unauth = await request(app).get('/api/documents');
    expect(unauth.status).toBe(401);
    expect(unauth.body.code).toBe('AUTH_REQUIRED');

    const csrfFail = await request(app)
      .post('/api/documents/upload')
      .set('Cookie', cookiesA);
    expect(csrfFail.status).toBe(403);
    expect(csrfFail.body.code).toBe('CSRF_ORIGIN_INVALID');
  });

  it('validates missing file, non-PDF, oversized (>20MB), and >100 page PDFs', async () => {
    const noFile = await request(app)
      .post('/api/documents/upload')
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesA);
    expect(noFile.status).toBe(400);
    expect(noFile.body.code).toBe('FILE_REQUIRED');

    const nonPdf = await request(app)
      .post('/api/documents/upload')
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesA)
      .attach('file', Buffer.from('plain text'), {
        filename: 'notes.txt',
        contentType: 'text/plain',
      });
    expect(nonPdf.status).toBe(400);
    expect(nonPdf.body.code).toBe('INVALID_PDF');

    const oversizedBuf = Buffer.alloc(env.MAX_FILE_SIZE_MB * 1024 * 1024 + 1);
    oversizedBuf.write('%PDF-1.4', 0, 'ascii');
    const tooLarge = await request(app)
      .post('/api/documents/upload')
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesA)
      .attach('file', oversizedBuf, {
        filename: 'huge.pdf',
        contentType: 'application/pdf',
      });
    expect(tooLarge.status).toBe(413);
    expect(tooLarge.body.code).toBe('PAYLOAD_TOO_LARGE');

    const tooManyPagesBuf = await createPdfBuffer(env.MAX_PAGES_PER_FILE + 1);
    const tooManyPages = await request(app)
      .post('/api/documents/upload')
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesA)
      .attach('file', tooManyPagesBuf, {
        filename: 'long.pdf',
        contentType: 'application/pdf',
      });
    expect(tooManyPages.status).toBe(400);
    expect(tooManyPages.body.code).toBe('PDF_TOO_MANY_PAGES');
  });

  it('keeps duplicate filenames as separate documents', async () => {
    const pdfBuf = await createPdfBuffer(1);

    const first = await request(app)
      .post('/api/documents/upload')
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesA)
      .attach('file', pdfBuf, {
        filename: 'duplicate-name.pdf',
        contentType: 'application/pdf',
      });
    expect(first.status).toBe(201);
    uploadedDocIds.push({ userId: userAId, documentId: first.body.document.id });

    const second = await request(app)
      .post('/api/documents/upload')
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesA)
      .attach('file', pdfBuf, {
        filename: 'duplicate-name.pdf',
        contentType: 'application/pdf',
      });
    expect(second.status).toBe(201);
    uploadedDocIds.push({ userId: userAId, documentId: second.body.document.id });

    expect(first.body.document.id).not.toBe(second.body.document.id);
    expect(first.body.document.versionNumber).toBe(1);
    expect(second.body.document.versionNumber).toBe(1);
  });

  it('uploads PDF, handles concurrent version uploads, enforces tenant isolation, retries, and double-delete', async () => {
    const pdfV1 = await createPdfBuffer(2);

    const uploadRes = await request(app)
      .post('/api/documents/upload')
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesA)
      .attach('file', pdfV1, {
        filename: '../../Q4-Report.pdf',
        contentType: 'application/pdf',
      });

    expect(uploadRes.status).toBe(201);
    const doc = uploadRes.body.document;
    expect(doc.title).toBe('Q4-Report');
    expect(doc.originalFilename).toBe('Q4-Report.pdf');
    expect(doc.status).toBe('processing');
    expect(doc.versionNumber).toBe(1);
    expect(doc.pageCount).toBe(2);

    const docId: string = doc.id;
    uploadedDocIds.push({ userId: userAId, documentId: docId });

    expect(mockEnqueueIngestionJob).toHaveBeenCalledTimes(1);
    const job1Payload = mockEnqueueIngestionJob.mock.calls[0]?.[0] as {
      userId: string;
      documentId: string;
      versionId: string;
      storageKey: string;
      pageCount: number;
      title: string;
      originalFilename: string;
    };
    expect(job1Payload).toEqual({
      userId: userAId,
      documentId: docId,
      versionId: expect.any(String),
      storageKey: expect.stringContaining(`${userAId}/${docId}/`),
      pageCount: 2,
      title: 'Q4-Report',
      originalFilename: 'Q4-Report.pdf',
    });

    const storedBytes = await readPdfFromStorage(job1Payload.storageKey);
    expect(storedBytes.equals(pdfV1)).toBe(true);

    // List and detail for User A
    const listA = await request(app)
      .get('/api/documents')
      .set('Cookie', cookiesA);
    expect(listA.status).toBe(200);
    expect(listA.body.documents.some((d: { id: string }) => d.id === docId)).toBe(
      true
    );

    const detailA = await request(app)
      .get(`/api/documents/${docId}`)
      .set('Cookie', cookiesA);
    expect(detailA.status).toBe(200);
    expect(detailA.body.versions).toHaveLength(1);

    // Cross-tenant RLS isolation for User B (get, upload version, retry, delete)
    const listB = await request(app)
      .get('/api/documents')
      .set('Cookie', cookiesB);
    expect(listB.status).toBe(200);
    expect(listB.body.documents).toHaveLength(0);

    const getB = await request(app)
      .get(`/api/documents/${docId}`)
      .set('Cookie', cookiesB);
    expect(getB.status).toBe(404);
    expect(getB.body.code).toBe('DOCUMENT_NOT_FOUND');

    const versionB = await request(app)
      .post(`/api/documents/${docId}/versions`)
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesB)
      .attach('file', pdfV1, {
        filename: 'hijack.pdf',
        contentType: 'application/pdf',
      });
    expect(versionB.status).toBe(404);
    expect(versionB.body.code).toBe('DOCUMENT_NOT_FOUND');

    const retryB = await request(app)
      .post(`/api/documents/${docId}/retry`)
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesB);
    expect(retryB.status).toBe(404);
    expect(retryB.body.code).toBe('RETRY_NOT_AVAILABLE');

    const deleteB = await request(app)
      .delete(`/api/documents/${docId}`)
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesB);
    expect(deleteB.status).toBe(404);
    expect(deleteB.body.code).toBe('DOCUMENT_NOT_FOUND');

    // Concurrent version uploads (two simultaneous POST /:id/versions must yield distinct 2 & 3)
    const pdfConcurrent = await createPdfBuffer(3);
    const [verRes1, verRes2] = await Promise.all([
      request(app)
        .post(`/api/documents/${docId}/versions`)
        .set('Origin', ALLOWED_ORIGIN)
        .set('Cookie', cookiesA)
        .attach('file', pdfConcurrent, {
          filename: 'Q4-Report-c1.pdf',
          contentType: 'application/pdf',
        }),
      request(app)
        .post(`/api/documents/${docId}/versions`)
        .set('Origin', ALLOWED_ORIGIN)
        .set('Cookie', cookiesA)
        .attach('file', pdfConcurrent, {
          filename: 'Q4-Report-c2.pdf',
          contentType: 'application/pdf',
        }),
    ]);

    expect(verRes1.status).toBe(201);
    expect(verRes2.status).toBe(201);
    const createdNums = [
      verRes1.body.document.versionNumber,
      verRes2.body.document.versionNumber,
    ].sort((a: number, b: number) => a - b);
    expect(createdNums).toEqual([2, 3]);

    const detailAfterConcurrent = await request(app)
      .get(`/api/documents/${docId}`)
      .set('Cookie', cookiesA);
    expect(detailAfterConcurrent.status).toBe(200);
    expect(
      detailAfterConcurrent.body.versions.map(
        (v: { versionNumber: number }) => v.versionNumber
      )
    ).toEqual([3, 2, 1]);

    const latestVersionId: string = detailAfterConcurrent.body.versions[0].id;

    // Retry while processing returns 404 RETRY_NOT_AVAILABLE
    const retryProcessing = await request(app)
      .post(`/api/documents/${docId}/retry`)
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesA);
    expect(retryProcessing.status).toBe(404);
    expect(retryProcessing.body.code).toBe('RETRY_NOT_AVAILABLE');

    // Mark v3 failed, then retry succeeds
    await markVersionFailed(userAId, latestVersionId, 'Docling timeout');
    const retryRes = await request(app)
      .post(`/api/documents/${docId}/retry`)
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesA);
    expect(retryRes.status).toBe(200);
    expect(retryRes.body.document.status).toBe('processing');

    // Soft-delete as User A; second delete and post-delete retry both return 404
    const delRes1 = await request(app)
      .delete(`/api/documents/${docId}`)
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesA);
    expect(delRes1.status).toBe(204);
    expect(mockEnqueuePurgeJob).toHaveBeenCalledWith({
      userId: userAId,
      documentId: docId,
    });

    const delRes2 = await request(app)
      .delete(`/api/documents/${docId}`)
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesA);
    expect(delRes2.status).toBe(404);
    expect(delRes2.body.code).toBe('DOCUMENT_NOT_FOUND');

    const retryAfterDelete = await request(app)
      .post(`/api/documents/${docId}/retry`)
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesA);
    expect(retryAfterDelete.status).toBe(404);
    expect(retryAfterDelete.body.code).toBe('RETRY_NOT_AVAILABLE');
  });

  it('marks version failed when queue enqueue fails so document is recoverable via retry', async () => {
    const pdfBuf = await createPdfBuffer(1);
    mockEnqueueIngestionJob.mockRejectedValueOnce(new Error('Queue unavailable'));

    const uploadFailRes = await request(app)
      .post('/api/documents/upload')
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesA)
      .attach('file', pdfBuf, {
        filename: 'enqueue-fail.pdf',
        contentType: 'application/pdf',
      });
    expect(uploadFailRes.status).toBe(500);

    const listRes = await request(app)
      .get('/api/documents')
      .set('Cookie', cookiesA);
    const failedDoc = listRes.body.documents.find(
      (d: { originalFilename: string }) => d.originalFilename === 'enqueue-fail.pdf'
    );
    expect(failedDoc).toBeDefined();
    expect(failedDoc.status).toBe('failed');
    uploadedDocIds.push({ userId: userAId, documentId: failedDoc.id });

    // Recover via retry once queue is back
    const retryRes = await request(app)
      .post(`/api/documents/${failedDoc.id}/retry`)
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesA);
    expect(retryRes.status).toBe(200);
    expect(retryRes.body.document.status).toBe('processing');
  });

  it('enforces MAX_DOCS_PER_USER quota (429 DOC_QUOTA_EXCEEDED)', async () => {
    let seededDocId = '';
    await withTenantDb(userQuotaId, async (client) => {
      for (let i = 0; i < env.MAX_DOCS_PER_USER; i += 1) {
        const res = await client.query<{ id: string }>(
          `INSERT INTO documents (user_id, title) VALUES ($1, $2) RETURNING id`,
          [userQuotaId, `Seed Doc ${i + 1}`]
        );
        if (i === 0 && res.rows[0]) {
          seededDocId = res.rows[0].id;
        }
      }
    });

    const pdfBuf = await createPdfBuffer(1);
    const quotaRes = await request(app)
      .post('/api/documents/upload')
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesQuota)
      .attach('file', pdfBuf, {
        filename: 'over-quota.pdf',
        contentType: 'application/pdf',
      });

    expect(quotaRes.status).toBe(429);
    expect(quotaRes.body.code).toBe('DOC_QUOTA_EXCEEDED');

    // Users already at MAX_DOCS_PER_USER must still be able to upload a new version
    // to an existing document and activate it without hitting DOC_QUOTA_EXCEEDED.
    const versionRes = await request(app)
      .post(`/api/documents/${seededDocId}/versions`)
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesQuota)
      .attach('file', pdfBuf, {
        filename: 'seed-doc-v1.pdf',
        contentType: 'application/pdf',
      });

    uploadedDocIds.push({ userId: userQuotaId, documentId: seededDocId });
    expect(versionRes.status).toBe(201);

    const enqueueCalls = mockEnqueueIngestionJob.mock.calls;
    const latestPayload = enqueueCalls[enqueueCalls.length - 1]?.[0] as
      | { versionId: string }
      | undefined;
    expect(latestPayload?.versionId).toBeDefined();

    const cutover = await activateVersionWithChunks({
      userId: userQuotaId,
      documentId: seededDocId,
      versionId: latestPayload!.versionId,
      chunks: [
        {
          chunkIndex: 0,
          contentHash: 'quota-regression-hash',
          pageNumber: 1,
          sectionPath: 'Intro',
          blockType: 'text',
          rawContent: 'Quota regression test chunk.',
          contextualContent: '[Document: Seed Doc 1 | Section: Intro | Page: 1]\nQuota regression test chunk.',
          tokenCount: 6,
        },
      ],
      embeddings: [new Array(env.EMBEDDING_DIMENSIONS).fill(0.01)],
      injectionFlaggedByChunk: [false],
      summary: 'Quota test summary',
      topics: ['quota'],
      suggestedQuestions: ['Does activation succeed at quota?'],
    });
    expect(cutover).toEqual({ activated: true });
  });

  it('streams PDF bytes via GET /api/documents/:id/file with tenant, version, and delete isolation', async () => {
    const parseBinary: Parameters<request.Test['parse']>[0] = (
      stream,
      callback
    ) => {
      const chunks: Buffer[] = [];
      stream.on('data', (chunk: Buffer | string) => {
        chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
      });
      stream.on('end', () => callback(null, Buffer.concat(chunks)));
      stream.on('error', (err: Error) => callback(err, Buffer.alloc(0)));
    };

    const v1Buf = await createPdfBuffer(1);
    const v2Buf = await createPdfBuffer(2);

    const upV1 = await request(app)
      .post('/api/documents/upload')
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesA)
      .attach('file', v1Buf, {
        filename: 'contract-file-test.pdf',
        contentType: 'application/pdf',
      });
    expect(upV1.status).toBe(201);
    const docId = upV1.body.document.id as string;
    uploadedDocIds.push({ userId: userAId, documentId: docId });

    const detailV1 = await request(app)
      .get(`/api/documents/${docId}`)
      .set('Cookie', cookiesA);
    expect(detailV1.status).toBe(200);
    const v1Id = detailV1.body.versions[0].id as string;

    // 1. Unauthenticated access -> 401
    const unauthRes = await request(app).get(`/api/documents/${docId}/file`);
    expect(unauthRes.status).toBe(401);

    // 2. Invalid IDs -> 400
    const badDocId = await request(app)
      .get('/api/documents/not-a-uuid/file')
      .set('Cookie', cookiesA);
    expect(badDocId.status).toBe(400);

    const badVerId = await request(app)
      .get(`/api/documents/${docId}/file?versionId=not-a-uuid`)
      .set('Cookie', cookiesA);
    expect(badVerId.status).toBe(400);

    // 3. Owner downloads v1 PDF with private/no-store headers and exact bytes
    const fileV1Res = await request(app)
      .get(`/api/documents/${docId}/file`)
      .set('Cookie', cookiesA)
      .buffer(true)
      .parse(parseBinary);
    expect(fileV1Res.status).toBe(200);
    expect(fileV1Res.headers['content-type']).toContain('application/pdf');
    expect(fileV1Res.headers['cache-control']).toBe('private, no-store');
    expect(fileV1Res.headers['x-content-type-options']).toBe('nosniff');
    expect(fileV1Res.headers['x-document-version']).toBe('1');
    expect(Buffer.compare(fileV1Res.body as Buffer, v1Buf)).toBe(0);

    // 4. Upload v2 and verify ?versionId=v1Id still fetches exact v1 bytes while default returns v2
    const upV2 = await request(app)
      .post(`/api/documents/${docId}/versions`)
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesA)
      .attach('file', v2Buf, {
        filename: 'contract-file-test-v2.pdf',
        contentType: 'application/pdf',
      });
    expect(upV2.status).toBe(201);

    const defaultLatestRes = await request(app)
      .get(`/api/documents/${docId}/file`)
      .set('Cookie', cookiesA)
      .buffer(true)
      .parse(parseBinary);
    expect(defaultLatestRes.status).toBe(200);
    expect(defaultLatestRes.headers['x-document-version']).toBe('2');
    expect(Buffer.compare(defaultLatestRes.body as Buffer, v2Buf)).toBe(0);

    const specificV1Res = await request(app)
      .get(`/api/documents/${docId}/file?versionId=${v1Id}`)
      .set('Cookie', cookiesA)
      .buffer(true)
      .parse(parseBinary);
    expect(specificV1Res.status).toBe(200);
    expect(specificV1Res.headers['x-document-version']).toBe('1');
    expect(Buffer.compare(specificV1Res.body as Buffer, v1Buf)).toBe(0);

    // 5. Cross-tenant user B -> 404
    const crossTenantRes = await request(app)
      .get(`/api/documents/${docId}/file`)
      .set('Cookie', cookiesB);
    expect(crossTenantRes.status).toBe(404);

    // 6. Soft-delete immediately blocks file access -> 404
    const delRes = await request(app)
      .delete(`/api/documents/${docId}`)
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesA);
    expect(delRes.status).toBe(204);

    const afterDeleteRes = await request(app)
      .get(`/api/documents/${docId}/file`)
      .set('Cookie', cookiesA);
    expect(afterDeleteRes.status).toBe(404);
  });
});
