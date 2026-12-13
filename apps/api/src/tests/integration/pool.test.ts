import crypto from 'node:crypto';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { Pool } from 'pg';
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';

const { mockStreamCompletion, mockGenerateCompletion, mockRunEmbed, mockRunRerank, mockRunNli } =
  vi.hoisted(() => {
    // Enforce constrained DB pool and allow 25 concurrent streams across 2 users before imports evaluate env.ts
    process.env.DB_POOL_MAX = '5';
    process.env.MAX_CONCURRENT_STREAMS_PER_USER = '20';
    process.env.CHAT_RATE_LIMIT_MAX = '100';

    return {
      mockStreamCompletion: vi.fn(),
      mockGenerateCompletion: vi.fn(),
      mockRunEmbed: vi.fn(),
      mockRunRerank: vi.fn(),
      mockRunNli: vi.fn(),
    };
  });

vi.mock('../../services/llm.ts', () => ({
  generateCompletion: mockGenerateCompletion,
  streamCompletion: mockStreamCompletion,
}));

vi.mock('../../services/onnx-pool.ts', () => ({
  runEmbed: mockRunEmbed,
  runRerank: mockRunRerank,
  runNli: mockRunNli,
  shutdownOnnxPool: vi.fn(),
}));

vi.mock('../../services/tokenizer.ts', () => ({
  fitPassageToRerankerLimit: vi.fn(async (_q: string, p: string) => p),
  fitPremiseToNliLimit: vi.fn(async (p: string) => p),
  countBgeTokens: vi.fn((text: string) => text.split(/\s+/).length),
}));

import { createApp } from '../../app.ts';
import { env } from '../../config/env.ts';
import { runMigrations } from '../../db/migrate.ts';
import { appPool, closePools } from '../../db/pool.ts';
import {
  activateVersionWithChunks,
  createDocumentWithVersion,
} from '../../repositories/document.ts';

function basisVec(slot = 0, dims = env.EMBEDDING_DIMENSIONS): number[] {
  const vec = new Array<number>(dims).fill(0);
  vec[slot % dims] = 1;
  return vec;
}

describe('pg pool isolation under concurrent slow SSE chat streams', () => {
  const suffix = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
  const emailA = `pool-a-${suffix}@example.com`;
  const emailB = `pool-b-${suffix}@example.com`;
  const password = 'Password123!';
  const allowedOrigin = env.allowedOrigins[0] ?? 'http://localhost:3000';

  let server: http.Server;
  let baseUrl = '';
  let userAId = '';
  let userBId = '';
  let cookieA = '';
  let cookieB = '';
  let convAId = '';
  let convBId = '';

  async function cleanup() {
    const adminPool = new Pool({
      connectionString: env.MIGRATION_DATABASE_URL ?? env.DATABASE_URL,
    });
    try {
      await adminPool.query('DELETE FROM users WHERE email = ANY($1::text[])', [
        [emailA, emailB],
      ]);
    } finally {
      await adminPool.end();
    }
  }

  async function seedUser(email: string, title: string, text: string) {
    const signupRes = await fetch(`${baseUrl}/api/auth/signup`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: allowedOrigin,
      },
      body: JSON.stringify({ email, password }),
    });
    expect(signupRes.status).toBe(201);
    const body = (await signupRes.json()) as { user: { id: string } };
    const setCookie = signupRes.headers.get('set-cookie') ?? '';
    const cookie = setCookie.split(';')[0] ?? '';

    const created = await createDocumentWithVersion({
      userId: body.user.id,
      title,
      originalFilename: `${title}.pdf`,
      mimeType: 'application/pdf',
      fileSizeBytes: 1024,
      contentHash: crypto.createHash('sha256').update(text).digest('hex'),
      storageKey: `${body.user.id}/doc/${title}.pdf`,
      embeddingModel: env.EMBEDDING_MODEL,
      pageCount: 1,
    });

    await activateVersionWithChunks({
      userId: body.user.id,
      documentId: created.document.id,
      versionId: created.versionId,
      chunks: [
        {
          chunkIndex: 0,
          contentHash: crypto.createHash('sha256').update(text).digest('hex'),
          pageNumber: 1,
          sectionPath: 'Policy',
          blockType: 'text',
          rawContent: text,
          contextualContent: `[Document: ${title} | Section: Policy | Page: 1]\n${text}`,
          tokenCount: text.split(/\s+/).length,
        },
      ],
      embeddings: [basisVec(0)],
      injectionFlaggedByChunk: [false],
      summary: `${title} summary`,
      topics: ['Policy'],
      suggestedQuestions: ['What is the refund window?'],
    });

    const convRes = await fetch(`${baseUrl}/api/conversations`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: allowedOrigin,
        Cookie: cookie,
      },
      body: JSON.stringify({ title: `${title} chat` }),
    });
    expect(convRes.status).toBe(201);
    const convBody = (await convRes.json()) as { conversation: { id: string } };

    return { userId: body.user.id, cookie, convId: convBody.conversation.id };
  }

  beforeAll(async () => {
    try {
      await runMigrations();
      const app = createApp();
      server = app.listen(0, '127.0.0.1');
      await new Promise<void>((resolve) => server.once('listening', resolve));
      const addr = server.address() as AddressInfo;
      baseUrl = `http://127.0.0.1:${addr.port}`;

      const a = await seedUser(
        emailA,
        'Policy A',
        'Standard refunds are processed within 30 days of purchase.'
      );
      const b = await seedUser(
        emailB,
        'Policy B',
        'Standard refunds are processed within 30 days of purchase.'
      );
      userAId = a.userId;
      cookieA = a.cookie;
      convAId = a.convId;
      userBId = b.userId;
      cookieB = b.cookie;
      convBId = b.convId;
    } catch (err) {
      await cleanup().catch(() => undefined);
      throw err;
    }
  });

  afterAll(async () => {
    try {
      await new Promise<void>((resolve) =>
        server ? server.close(() => resolve()) : resolve()
      );
    } finally {
      try {
        await cleanup();
      } finally {
        await closePools();
      }
    }
  });

  it('holds 0 DB connections during 25 concurrent slow SSE streams on a max=5 pool', async () => {
    expect(env.DB_POOL_MAX).toBe(5);
    expect(appPool.options.max).toBe(5);

    mockRunEmbed.mockResolvedValue([basisVec(0)]);
    mockRunRerank.mockImplementation((_q: string, passages: string[]) =>
      Promise.resolve(passages.map(() => 0.92))
    );
    mockRunNli.mockImplementation((pairs: Array<{ premise: string; hypothesis: string }>) =>
      Promise.resolve(
        pairs.map(() => ({ entailment: 0.93, contradiction: 0.01, neutral: 0.06 }))
      )
    );

    const totalStreams = 25;
    let enteredPhase2 = 0;
    let allEnteredResolve: (() => void) | undefined;
    const allEnteredPromise = new Promise<void>((resolve) => {
      allEnteredResolve = resolve;
    });
    let releasePhase2Resolve: (() => void) | undefined;
    const releasePhase2Promise = new Promise<void>((resolve) => {
      releasePhase2Resolve = resolve;
    });

    mockStreamCompletion.mockImplementation(async function* () {
      enteredPhase2 += 1;
      if (enteredPhase2 === totalStreams) {
        allEnteredResolve?.();
      }
      yield 'Standard refunds are processed within 30 days. [1]';
      await releasePhase2Promise;
    });

    const streamRequests = Array.from({ length: totalStreams }, (_, i) => {
      const useUserA = i < 13;
      const convId = useUserA ? convAId : convBId;
      const cookie = useUserA ? cookieA : cookieB;
      return fetch(`${baseUrl}/api/conversations/${convId}/chat`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Origin: allowedOrigin,
          Cookie: cookie,
        },
        body: JSON.stringify({
          question: `What is the refund window for request ${i + 1}?`,
        }),
      }).then(async (res) => ({
        status: res.status,
        body: await res.text(),
      }));
    });

    try {
      await Promise.race([
        allEnteredPromise,
        new Promise<never>((_resolve, reject) =>
          setTimeout(
            () => reject(new Error(`Only ${enteredPhase2}/${totalStreams} streams reached Phase 2`)),
            15_000
          )
        ),
      ]);

      // All 25 streams are actively stalled in Phase 2 right now on a max=5 pool!
      expect(appPool.totalCount).toBeLessThanOrEqual(5);
      expect(appPool.totalCount - appPool.idleCount).toBe(0);
      expect(appPool.waitingCount).toBe(0);

      // Concurrent DB-backed API queries must succeed immediately without pool starvation
      const listRes = await fetch(`${baseUrl}/api/conversations`, {
        headers: { Cookie: cookieA },
      });
      expect(listRes.status).toBe(200);
    } finally {
      releasePhase2Resolve?.();
    }

    const results = await Promise.race([
      Promise.all(streamRequests),
      new Promise<never>((_resolve, reject) =>
        setTimeout(
          () => reject(new Error('Timed out waiting for all 25 SSE streams to finish')),
          15_000
        )
      ),
    ]);
    for (const res of results) {
      expect(res.status).toBe(200);
      expect(res.body).toContain('event: done');
      expect(res.body).toContain('"status":"completed"');
      expect(res.body).toContain('data: [DONE]');
    }

    const adminPool = new Pool({
      connectionString: env.MIGRATION_DATABASE_URL ?? env.DATABASE_URL,
    });
    try {
      const msgCount = await adminPool.query<{ cnt: number }>(
        `SELECT COUNT(*)::int AS cnt
         FROM messages
         WHERE user_id = ANY($1::uuid[]) AND role = 'assistant'`,
        [[userAId, userBId]]
      );
      expect(msgCount.rows[0]?.cnt).toBe(totalStreams);
    } finally {
      await adminPool.end();
    }
  });
});
