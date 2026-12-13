import { Pool } from 'pg';
import request from 'supertest';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { createApp } from '../../app.ts';
import { env } from '../../config/env.ts';
import { runMigrations } from '../../db/migrate.ts';
import { closePools } from '../../db/pool.ts';
import { withTenantDb } from '../../db/tenant.ts';
import {
  getRecentActiveConversationTurns,
  incrementDailyMessageUsage,
  insertConversationMessage,
  touchConversation,
} from '../../repositories/conversation.ts';

const app = createApp();
const ALLOWED_ORIGIN = env.allowedOrigins[0] ?? 'http://localhost:3000';

describe('/api/conversations integration', () => {
  const suffix = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
  const emailA = `conv-a-${suffix}@example.com`;
  const emailB = `conv-b-${suffix}@example.com`;
  const password = 'Password123!';

  let userAId = '';
  let cookiesA: string[] = [];
  let cookiesB: string[] = [];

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
      cookiesB = signupB.headers['set-cookie'] as unknown as string[];
    } catch (err) {
      await cleanup().catch(() => undefined);
      await closePools().catch(() => undefined);
      throw err;
    }
  });

  afterAll(async () => {
    await cleanup();
    await closePools();
  });

  it('rejects unauthenticated requests (401) and CSRF-missing/null Origin writes (403)', async () => {
    const unauth = await request(app).get('/api/conversations');
    expect(unauth.status).toBe(401);

    const noOrigin = await request(app)
      .post('/api/conversations')
      .set('Cookie', cookiesA)
      .send({ title: 'Blocked' });
    expect(noOrigin.status).toBe(403);

    const nullOrigin = await request(app)
      .delete('/api/conversations/11111111-1111-4111-8111-111111111111')
      .set('Origin', 'null')
      .set('Cookie', cookiesA);
    expect(nullOrigin.status).toBe(403);
  });

  it('handles CRUD lifecycle, message persistence with verification fields, tenant isolation, and cascade delete', async () => {
    // 1. Validate bad title (>120 chars) and bad UUID
    const badTitle = await request(app)
      .post('/api/conversations')
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesA)
      .send({ title: 'x'.repeat(121) });
    expect(badTitle.status).toBe(400);

    const badUuid = await request(app)
      .get('/api/conversations/not-a-uuid/messages')
      .set('Cookie', cookiesA);
    expect(badUuid.status).toBe(400);

    // 2. Create default and custom conversations
    const create1 = await request(app)
      .post('/api/conversations')
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesA)
      .send({});
    expect(create1.status).toBe(201);
    expect(create1.body.conversation.title).toBe('New Chat');
    const conv1Id = create1.body.conversation.id as string;

    const create2 = await request(app)
      .post('/api/conversations')
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesA)
      .send({ title: 'Financial Review' });
    expect(create2.status).toBe(201);
    expect(create2.body.conversation.title).toBe('Financial Review');
    const conv2Id = create2.body.conversation.id as string;

    // 3. Empty conversation returns 200 []
    const emptyMsgs = await request(app)
      .get(`/api/conversations/${conv1Id}/messages`)
      .set('Cookie', cookiesA);
    expect(emptyMsgs.status).toBe(200);
    expect(emptyMsgs.body.messages).toEqual([]);

    // 4. Persist messages + touchConversation auto-title and bump updated_at
    await withTenantDb(userAId, async (client) => {
      await insertConversationMessage(client, {
        conversationId: conv1Id,
        userId: userAId,
        role: 'user',
        content: 'What were Q4 revenues?',
      });
      await insertConversationMessage(client, {
        conversationId: conv1Id,
        userId: userAId,
        role: 'assistant',
        content: 'Q4 revenue was $42M [1].',
        unverified: true,
        contradictsSource: false,
        verificationReason: 'Missing currency unit confirmation',
        isAutoSummary: false,
        citations: [
          {
            index: 1,
            documentId: null,
            documentTitle: 'Report.pdf',
            versionId: null,
            pageNumber: 3,
            sectionPath: 'Revenue',
            excerpt: 'Q4 revenue totaled $42M.',
            injectionFlagged: false,
            sourceDeleted: false,
          },
        ],
      });
      await touchConversation(client, userAId, conv1Id, 'What were Q4 revenues?');
    });

    // Listing reflects updated ordering (conv1 touched after conv2) and auto-title
    const listA = await request(app)
      .get('/api/conversations')
      .set('Cookie', cookiesA);
    expect(listA.status).toBe(200);
    expect(listA.body.conversations).toHaveLength(2);
    expect(listA.body.conversations[0].id).toBe(conv1Id);
    expect(listA.body.conversations[0].title).toBe('What were Q4 revenues?');
    expect(listA.body.conversations[1].id).toBe(conv2Id);

    // Messages endpoint returns ordered messages with all verification fields
    const msgsRes = await request(app)
      .get(`/api/conversations/${conv1Id}/messages`)
      .set('Cookie', cookiesA);
    expect(msgsRes.status).toBe(200);
    expect(msgsRes.body.messages).toHaveLength(2);
    expect(msgsRes.body.messages[0]).toMatchObject({
      role: 'user',
      content: 'What were Q4 revenues?',
    });
    expect(msgsRes.body.messages[1]).toMatchObject({
      role: 'assistant',
      content: 'Q4 revenue was $42M [1].',
      unverified: true,
      contradictsSource: false,
      verificationReason: 'Missing currency unit confirmation',
      isAutoSummary: false,
    });
    expect(msgsRes.body.messages[1].citations).toHaveLength(1);
    expect(msgsRes.body.messages[1].citations[0].pageNumber).toBe(3);

    // 5. Tenant isolation: User B cannot list, read messages, or delete User A's conversations
    const listB = await request(app)
      .get('/api/conversations')
      .set('Cookie', cookiesB);
    expect(listB.status).toBe(200);
    expect(listB.body.conversations).toEqual([]);

    const readB = await request(app)
      .get(`/api/conversations/${conv1Id}/messages`)
      .set('Cookie', cookiesB);
    expect(readB.status).toBe(404);
    expect(readB.body.code).toBe('CONVERSATION_NOT_FOUND');

    const deleteB = await request(app)
      .delete(`/api/conversations/${conv1Id}`)
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesB);
    expect(deleteB.status).toBe(404);
    expect(deleteB.body.code).toBe('CONVERSATION_NOT_FOUND');

    // 6. User A deletes conv1 -> 204, messages cascaded, repeat get/delete -> 404
    const delA = await request(app)
      .delete(`/api/conversations/${conv1Id}`)
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesA);
    expect(delA.status).toBe(204);

    const adminPool = new Pool({
      connectionString: env.MIGRATION_DATABASE_URL ?? env.DATABASE_URL,
    });
    try {
      const msgCount = await adminPool.query<{ cnt: number }>(
        'SELECT COUNT(*)::int AS cnt FROM messages WHERE conversation_id = $1',
        [conv1Id]
      );
      expect(msgCount.rows[0]?.cnt).toBe(0);
    } finally {
      await adminPool.end();
    }

    const readAfterDelete = await request(app)
      .get(`/api/conversations/${conv1Id}/messages`)
      .set('Cookie', cookiesA);
    expect(readAfterDelete.status).toBe(404);

    const repeatDelete = await request(app)
      .delete(`/api/conversations/${conv1Id}`)
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesA);
    expect(repeatDelete.status).toBe(404);
  });

  it('filters source_deleted turns from active history and increments daily_usage safely', async () => {
    const createRes = await request(app)
      .post('/api/conversations')
      .set('Origin', ALLOWED_ORIGIN)
      .set('Cookie', cookiesA)
      .send({});
    expect(createRes.status).toBe(201);
    const convId = createRes.body.conversation.id as string;

    const history = await withTenantDb(userAId, async (client) => {
      await insertConversationMessage(client, {
        conversationId: convId,
        userId: userAId,
        role: 'user',
        content: 'First live question',
      });
      await insertConversationMessage(client, {
        conversationId: convId,
        userId: userAId,
        role: 'assistant',
        content: '[Answer removed because a source document was deleted]',
        sourceDeleted: true,
      });
      await insertConversationMessage(client, {
        conversationId: convId,
        userId: userAId,
        role: 'assistant',
        content: "I don't have enough information in your uploaded documents to answer this.",
        abstained: true,
      });
      await insertConversationMessage(client, {
        conversationId: convId,
        userId: userAId,
        role: 'assistant',
        content: 'Second live answer',
      });

      return getRecentActiveConversationTurns(client, userAId, convId, 6);
    });

    expect(history).toEqual([
      { role: 'user', content: 'First live question' },
      { role: 'assistant', content: 'Second live answer' },
    ]);

    const usageCounts = await withTenantDb(userAId, async (client) => {
      const first = await incrementDailyMessageUsage(client, userAId);
      const second = await incrementDailyMessageUsage(client, userAId);
      return [first, second];
    });
    expect(usageCounts[1]).toBe(usageCounts[0]! + 1);
  });
});
