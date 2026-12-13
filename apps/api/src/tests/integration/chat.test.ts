import crypto from 'node:crypto';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { Pool } from 'pg';
import type { ChatMessage, ChatStreamEventPayload } from '@repo/shared';
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';

const {
  mockStreamCompletion,
  mockGenerateCompletion,
  mockRunEmbed,
  mockRunRerank,
  mockRunNli,
} = vi.hoisted(() => ({
  mockStreamCompletion: vi.fn(),
  mockGenerateCompletion: vi.fn(),
  mockRunEmbed: vi.fn(),
  mockRunRerank: vi.fn(),
  mockRunNli: vi.fn(),
}));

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

vi.mock('../../workers/boss.ts', () => ({
  QUEUE_INGEST_DOCUMENT: 'ingest-document',
  QUEUE_PURGE_DOCUMENT: 'purge-document',
  QUEUE_SWEEP_DELETED_DOCUMENTS: 'sweep-deleted-documents',
  getBoss: vi.fn(),
  enqueueIngestionJob: vi.fn().mockResolvedValue('job-ingest'),
  enqueuePurgeJob: vi.fn().mockResolvedValue('job-purge'),
  stopBoss: vi.fn(),
}));

import { createApp } from '../../app.ts';
import { env } from '../../config/env.ts';
import { runMigrations } from '../../db/migrate.ts';
import { closePools } from '../../db/pool.ts';
import { withTenantDb } from '../../db/tenant.ts';
import { insertConversationMessage } from '../../repositories/conversation.ts';
import {
  activateVersionWithChunks,
  createDocumentWithVersion,
} from '../../repositories/document.ts';

function basisVec(slot = 0, dims = env.EMBEDDING_DIMENSIONS): number[] {
  const vec = new Array<number>(dims).fill(0);
  vec[slot % dims] = 1;
  return vec;
}

interface ParsedSseEvent {
  event: string;
  data: ChatStreamEventPayload | '[DONE]' | string;
}

function parseSseEvents(raw: string): ParsedSseEvent[] {
  const events: ParsedSseEvent[] = [];
  for (const block of raw.split(/\r?\n\r?\n/)) {
    if (!block.trim()) continue;
    let eventName = 'message';
    const dataLines: string[] = [];
    for (const line of block.split(/\r?\n/)) {
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (dataLines.length === 0) continue;
    const rawData = dataLines.join('\n');
    if (rawData === '[DONE]') {
      events.push({ event: eventName, data: '[DONE]' });
      continue;
    }
    try {
      events.push({
        event: eventName,
        data: JSON.parse(rawData) as ChatStreamEventPayload,
      });
    } catch {
      events.push({ event: eventName, data: rawData });
    }
  }
  return events;
}

function withTimeout<T>(promise: Promise<T>, ms: number, label: string): Promise<T> {
  return Promise.race([
    promise,
    new Promise<never>((_resolve, reject) =>
      setTimeout(() => reject(new Error(`Timed out (${ms}ms): ${label}`)), ms)
    ),
  ]);
}

describe('POST /api/conversations/:id/chat end-to-end integration', () => {
  const suffix = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
  const emailA = `chat-a-${suffix}@example.com`;
  const emailB = `chat-b-${suffix}@example.com`;
  const emailQuota = `chat-q-${suffix}@example.com`;
  const password = 'Password123!';
  const allowedOrigin = env.allowedOrigins[0] ?? 'http://localhost:3000';

  let server: http.Server;
  let baseUrl = '';
  let userAId = '';
  let userBId = '';
  let userQuotaId = '';
  let cookieA = '';
  let cookieB = '';
  let cookieQuota = '';

  async function cleanup() {
    const adminPool = new Pool({
      connectionString: env.MIGRATION_DATABASE_URL ?? env.DATABASE_URL,
    });
    try {
      await adminPool.query('DELETE FROM users WHERE email = ANY($1::text[])', [
        [emailA, emailB, emailQuota],
      ]);
    } finally {
      await adminPool.end();
    }
  }

  async function signupUser(email: string) {
    const res = await fetch(`${baseUrl}/api/auth/signup`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: allowedOrigin,
      },
      body: JSON.stringify({ email, password }),
    });
    expect(res.status).toBe(201);
    const body = (await res.json()) as { user: { id: string } };
    const cookie = (res.headers.get('set-cookie') ?? '').split(';')[0] ?? '';
    return { userId: body.user.id, cookie };
  }

  async function createReadyDoc(
    userId: string,
    title: string,
    text: string,
    summary: string | null = null,
    topics: string[] = []
  ) {
    const created = await createDocumentWithVersion({
      userId,
      title,
      originalFilename: `${title}.pdf`,
      mimeType: 'application/pdf',
      fileSizeBytes: 2048,
      contentHash: crypto.createHash('sha256').update(text).digest('hex'),
      storageKey: `${userId}/doc/${crypto.randomUUID()}.pdf`,
      embeddingModel: env.EMBEDDING_MODEL,
      pageCount: 2,
    });

    await activateVersionWithChunks({
      userId,
      documentId: created.document.id,
      versionId: created.versionId,
      chunks: [
        {
          chunkIndex: 0,
          contentHash: crypto.createHash('sha256').update(text).digest('hex'),
          pageNumber: 2,
          sectionPath: 'Terms',
          blockType: 'text',
          rawContent: text,
          contextualContent: `[Document: ${title} | Section: Terms | Page: 2]\n${text}`,
          tokenCount: text.split(/\s+/).length,
        },
      ],
      embeddings: [basisVec(0)],
      injectionFlaggedByChunk: [false],
      summary,
      topics,
      suggestedQuestions: [],
    });

    return created.document.id;
  }

  async function createConv(cookie: string, title?: string): Promise<string> {
    const res = await fetch(`${baseUrl}/api/conversations`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: allowedOrigin,
        Cookie: cookie,
      },
      body: JSON.stringify(title ? { title } : {}),
    });
    expect(res.status).toBe(201);
    const body = (await res.json()) as { conversation: { id: string } };
    return body.conversation.id;
  }

  async function getMessagesToday(cookie: string): Promise<number> {
    const res = await fetch(`${baseUrl}/api/auth/me`, {
      headers: { Cookie: cookie },
    });
    expect(res.status).toBe(200);
    const json = (await res.json()) as { quotas: { messagesToday: number } };
    return json.quotas.messagesToday;
  }

  async function getStoredMessages(cookie: string, convId: string) {
    const res = await fetch(`${baseUrl}/api/conversations/${convId}/messages`, {
      headers: { Cookie: cookie },
    });
    expect(res.status).toBe(200);
    const json = (await res.json()) as {
      messages: ChatMessage[];
    };
    return json.messages;
  }

  beforeAll(async () => {
    try {
      await runMigrations();
      const app = createApp();
      server = app.listen(0, '127.0.0.1');
      await new Promise<void>((resolve) => server.once('listening', resolve));
      const addr = server.address() as AddressInfo;
      baseUrl = `http://127.0.0.1:${addr.port}`;

      const a = await signupUser(emailA);
      const b = await signupUser(emailB);
      const q = await signupUser(emailQuota);
      userAId = a.userId;
      cookieA = a.cookie;
      userBId = b.userId;
      cookieB = b.cookie;
      userQuotaId = q.userId;
      cookieQuota = q.cookie;
    } catch (err) {
      await cleanup().catch(() => undefined);
      throw err;
    }
  });

  beforeEach(() => {
    vi.clearAllMocks();
    mockRunEmbed.mockResolvedValue([basisVec(0)]);
    mockRunRerank.mockImplementation((_q: string, passages: string[]) =>
      Promise.resolve(passages.map(() => 0.92))
    );
    mockRunNli.mockImplementation((pairs: Array<{ premise: string; hypothesis: string }>) =>
      Promise.resolve(
        pairs.map(() => ({ entailment: 0.94, contradiction: 0.01, neutral: 0.05 }))
      )
    );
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

  it('enforces auth, CSRF origin, question bounds, and cross-tenant isolation including documentIds', async () => {
    const convA = await createConv(cookieA);
    const docBId = await createReadyDoc(
      userBId,
      'User B Secret Doc',
      'USER_B_PRIVATE_SECRET_42 compensation plan is confidential.'
    );

    const noAuth = await fetch(`${baseUrl}/api/conversations/${convA}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Origin: allowedOrigin },
      body: JSON.stringify({ question: 'Hello?' }),
    });
    expect(noAuth.status).toBe(401);

    const nullOrigin = await fetch(`${baseUrl}/api/conversations/${convA}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: 'null',
        Cookie: cookieA,
      },
      body: JSON.stringify({ question: 'Hello?' }),
    });
    expect(nullOrigin.status).toBe(403);

    const emptyQ = await fetch(`${baseUrl}/api/conversations/${convA}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: allowedOrigin,
        Cookie: cookieA,
      },
      body: JSON.stringify({ question: '   ' }),
    });
    expect(emptyQ.status).toBe(400);

    const tooLongQ = await fetch(`${baseUrl}/api/conversations/${convA}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: allowedOrigin,
        Cookie: cookieA,
      },
      body: JSON.stringify({ question: 'x'.repeat(2001) }),
    });
    expect(tooLongQ.status).toBe(400);

    // Cross-tenant conversation access
    const crossConv = await fetch(`${baseUrl}/api/conversations/${convA}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: allowedOrigin,
        Cookie: cookieB,
      },
      body: JSON.stringify({ question: 'Hello?' }),
    });
    expect(crossConv.status).toBe(404);

    // User A passing User B's documentId in documentIds must never retrieve User B data
    const usageBefore = await getMessagesToday(cookieA);
    const crossDocRes = await fetch(`${baseUrl}/api/conversations/${convA}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: allowedOrigin,
        Cookie: cookieA,
      },
      body: JSON.stringify({
        question: 'Tell me about USER_B_PRIVATE_SECRET_42',
        documentIds: [docBId],
      }),
    });
    expect(crossDocRes.status).toBe(200);
    const crossRaw = await crossDocRes.text();
    expect(crossRaw).not.toContain('USER_B_PRIVATE_SECRET_42');

    const crossEvents = parseSseEvents(crossRaw);
    expect(crossEvents.some((e) => e.event === 'abstained')).toBe(true);
    const doneEvt = crossEvents.find((e) => e.event === 'done');
    expect((doneEvt?.data as ChatStreamEventPayload)?.citations).toEqual([]);
    expect(mockStreamCompletion).not.toHaveBeenCalled();

    const stored = await getStoredMessages(cookieA, convA);
    expect(stored[stored.length - 1]?.abstained).toBe(true);
    expect(stored[stored.length - 1]?.citations).toEqual([]);
    expect(await getMessagesToday(cookieA)).toBe(usageBefore + 1);
  });

  it('streams grounded citations, handles summary/clarify/abstention, persists exact state & increments usage +1 per turn', async () => {
    const docId1 = await createReadyDoc(
      userAId,
      'Refund Policy',
      'Customers may request a full refund within 30 days of purchase.',
      'Refunds are allowed within 30 days.',
      ['Refunds', 'Eligibility']
    );
    const convId = await createConv(cookieA);
    let expectedUsage = await getMessagesToday(cookieA);

    // 1. Single-document auto-summary route + DB source metadata check
    const summaryRes = await fetch(`${baseUrl}/api/conversations/${convId}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: allowedOrigin,
        Cookie: cookieA,
      },
      body: JSON.stringify({ question: 'Summarize this document' }),
    });
    expect(summaryRes.status).toBe(200);
    const summaryEvents = parseSseEvents(await summaryRes.text());
    const summaryDone = summaryEvents.find((e) => e.event === 'done')
      ?.data as ChatStreamEventPayload;
    expect(summaryDone.status).toBe('completed');
    expect(summaryDone.isAutoSummary).toBe(true);
    expect(summaryDone.citations).toEqual([]);
    expect(mockStreamCompletion).not.toHaveBeenCalled();

    expectedUsage += 1;
    expect(await getMessagesToday(cookieA)).toBe(expectedUsage);

    await withTenantDb(userAId, async (client) => {
      const dbSummary = await client.query<{
        is_auto_summary: boolean;
        cited_document_ids: string[];
        citations: unknown[];
      }>(
        `SELECT is_auto_summary, cited_document_ids, citations
         FROM messages
         WHERE conversation_id = $1 AND user_id = $2 AND role = 'assistant'
         ORDER BY created_at DESC LIMIT 1`,
        [convId, userAId]
      );
      expect(dbSummary.rows[0]?.is_auto_summary).toBe(true);
      expect(dbSummary.rows[0]?.cited_document_ids).toEqual([docId1]);
      expect(dbSummary.rows[0]?.citations).toEqual([]);
    });

    // 2. Grounded RAG SSE turn + persistence + auto-title
    mockStreamCompletion.mockImplementationOnce(async function* () {
      yield 'Customers may request a full refund within 30 days. [1]';
    });

    const ragRes = await fetch(`${baseUrl}/api/conversations/${convId}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: allowedOrigin,
        Cookie: cookieA,
      },
      body: JSON.stringify({ question: 'What is the refund window?' }),
    });
    expect(ragRes.status).toBe(200);
    const ragEvents = parseSseEvents(await ragRes.text());
    const ragDone = ragEvents.find((e) => e.event === 'done')
      ?.data as ChatStreamEventPayload;
    expect(ragDone.status).toBe('completed');
    expect(ragDone.abstained).toBe(false);
    expect(ragDone.unverified).toBe(false);
    expect(ragDone.citations?.[0]?.documentId).toBe(docId1);

    expectedUsage += 1;
    expect(await getMessagesToday(cookieA)).toBe(expectedUsage);

    const afterRagMsgs = await getStoredMessages(cookieA, convId);
    const lastRagMsg = afterRagMsgs[afterRagMsgs.length - 1];
    expect(lastRagMsg?.role).toBe('assistant');
    expect(lastRagMsg?.abstained).toBe(false);
    expect(lastRagMsg?.unverified).toBe(false);
    expect(lastRagMsg?.citations[0]?.documentId).toBe(docId1);
    expect(lastRagMsg?.citations[0]?.pageNumber).toBe(2);

    const convListRes = await fetch(`${baseUrl}/api/conversations`, {
      headers: { Cookie: cookieA },
    });
    const convListJson = (await convListRes.json()) as {
      conversations: Array<{ id: string; title: string }>;
    };
    const updatedConv = convListJson.conversations.find((c) => c.id === convId);
    expect(updatedConv?.title).not.toBe('New Chat');

    // 3. Multi-document summary clarification persistence check
    await createReadyDoc(
      userAId,
      'Security Policy',
      'SSO requires SAML 2.0 across all accounts.',
      'Security standards.'
    );
    const clarifyRes = await fetch(`${baseUrl}/api/conversations/${convId}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: allowedOrigin,
        Cookie: cookieA,
      },
      body: JSON.stringify({ question: 'Summarize my documents' }),
    });
    expect(clarifyRes.status).toBe(200);
    const clarifyEvents = parseSseEvents(await clarifyRes.text());
    const clarifyDone = clarifyEvents.find((e) => e.event === 'done')
      ?.data as ChatStreamEventPayload;
    expect(clarifyDone.isAutoSummary).toBe(false);

    expectedUsage += 1;
    expect(await getMessagesToday(cookieA)).toBe(expectedUsage);

    const afterClarifyMsgs = await getStoredMessages(cookieA, convId);
    const lastClarify = afterClarifyMsgs[afterClarifyMsgs.length - 1];
    expect(lastClarify?.isAutoSummary).toBe(false);
    expect(lastClarify?.abstained).toBe(false);
    expect(lastClarify?.citations).toEqual([]);
    expect(lastClarify?.content).toContain('Refund Policy');
    expect(lastClarify?.content).toContain('Security Policy');

    // 4. Abstention on low reranker & cosine scores + persisted state check
    mockRunEmbed.mockResolvedValueOnce([basisVec(1)]);
    mockRunRerank.mockResolvedValueOnce([0.05, 0.04]);
    const abstainRes = await fetch(`${baseUrl}/api/conversations/${convId}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: allowedOrigin,
        Cookie: cookieA,
      },
      body: JSON.stringify({ question: 'What is the cafeteria menu?' }),
    });
    expect(abstainRes.status).toBe(200);
    const abstainEvents = parseSseEvents(await abstainRes.text());
    expect(abstainEvents.some((e) => e.event === 'abstained')).toBe(true);
    const abstainDone = abstainEvents.find((e) => e.event === 'done')
      ?.data as ChatStreamEventPayload;
    expect(abstainDone.abstained).toBe(true);
    expect(abstainDone.citations).toEqual([]);

    expectedUsage += 1;
    expect(await getMessagesToday(cookieA)).toBe(expectedUsage);

    const afterAbstainMsgs = await getStoredMessages(cookieA, convId);
    const lastAbstain = afterAbstainMsgs[afterAbstainMsgs.length - 1];
    expect(lastAbstain?.abstained).toBe(true);
    expect(lastAbstain?.unverified).toBe(false);
    expect(lastAbstain?.citations).toEqual([]);
    expect(lastAbstain?.decisionTrace).toMatchObject({
      outcome: 'abstained',
      scopeDocCount: 2,
    });
    expect(lastAbstain?.decisionTrace?.abstentionReason).toBeTruthy();
  });

  it('persists and broadcasts NLI contradiction, neutral, and low-entailment verification flags', async () => {
    const docId = await createReadyDoc(
      userAId,
      'NLI Policy',
      'Enterprise refunds are granted within 30 days of purchase.'
    );
    const convId = await createConv(cookieA);

    // 1. NLI Contradiction
    mockStreamCompletion.mockImplementationOnce(async function* () {
      yield 'Enterprise refunds are not allowed within 30 days. [1]';
    });
    mockRunNli.mockResolvedValueOnce([
      { entailment: 0.04, contradiction: 0.89, neutral: 0.07 },
    ]);

    const contraRes = await fetch(`${baseUrl}/api/conversations/${convId}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: allowedOrigin,
        Cookie: cookieA,
      },
      body: JSON.stringify({
        question: 'Are refunds allowed?',
        documentIds: [docId],
      }),
    });
    expect(contraRes.status).toBe(200);
    const contraDone = parseSseEvents(await contraRes.text()).find(
      (e) => e.event === 'done'
    )?.data as ChatStreamEventPayload;
    expect(contraDone.contradictsSource).toBe(true);
    expect(contraDone.unverified).toBe(true);
    expect(contraDone.verificationReason).toContain('contradicts cited source');
    expect(contraDone.decisionTrace).toMatchObject({
      outcome: 'answered',
      scopeDocCount: 1,
      chunksRetrieved: 1,
      chunksCited: 0,
      verification: {
        status: 'contradicts_source',
        nliEnabled: true,
      },
    });
    expect(contraDone.decisionTrace?.verification.flaggedClaims).toHaveLength(1);
    expect(contraDone.decisionTrace?.verification.flaggedClaims[0]?.severity).toBe(
      'contradiction'
    );

    // 2. NLI Neutral / Low entailment
    mockStreamCompletion.mockImplementationOnce(async function* () {
      yield 'Enterprise refunds are handled within 30 days globally. [1]';
    });
    mockRunNli.mockResolvedValueOnce([
      { entailment: 0.21, contradiction: 0.05, neutral: 0.74 },
    ]);

    const neutralRes = await fetch(`${baseUrl}/api/conversations/${convId}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: allowedOrigin,
        Cookie: cookieA,
      },
      body: JSON.stringify({
        question: 'Do refunds apply globally?',
        documentIds: [docId],
      }),
    });
    expect(neutralRes.status).toBe(200);
    const neutralDone = parseSseEvents(await neutralRes.text()).find(
      (e) => e.event === 'done'
    )?.data as ChatStreamEventPayload;
    expect(neutralDone.contradictsSource).toBe(false);
    expect(neutralDone.unverified).toBe(true);
    expect(neutralDone.verificationReason).toContain('Low source entailment');

    const stored = await getStoredMessages(cookieA, convId);
    const assistantMsgs = stored.filter((m) => m.role === 'assistant');
    expect(assistantMsgs[0]?.contradictsSource).toBe(true);
    expect(assistantMsgs[0]?.unverified).toBe(true);
    expect(assistantMsgs[0]?.decisionTrace?.verification.status).toBe(
      'contradicts_source'
    );
    expect(assistantMsgs[1]?.contradictsSource).toBe(false);
    expect(assistantMsgs[1]?.unverified).toBe(true);
    expect(assistantMsgs[1]?.decisionTrace?.verification.status).toBe(
      'unverified'
    );

    // 3. Verified turn followed by post-turn DELETE must scrub decisionTrace and citations
    mockStreamCompletion.mockImplementationOnce(async function* () {
      yield 'Enterprise refunds are granted within 30 days. [1]';
    });
    mockRunNli.mockResolvedValueOnce([
      { entailment: 0.95, contradiction: 0.01, neutral: 0.04 },
    ]);

    const verifiedRes = await fetch(`${baseUrl}/api/conversations/${convId}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: allowedOrigin,
        Cookie: cookieA,
      },
      body: JSON.stringify({
        question: 'When are refunds granted?',
        documentIds: [docId],
      }),
    });
    expect(verifiedRes.status).toBe(200);
    const verifiedDone = parseSseEvents(await verifiedRes.text()).find(
      (e) => e.event === 'done'
    )?.data as ChatStreamEventPayload;
    expect(verifiedDone.decisionTrace).toMatchObject({
      outcome: 'answered',
      chunksCited: 1,
      verification: { status: 'verified', nliEnabled: true },
    });

    const delDocRes = await fetch(`${baseUrl}/api/documents/${docId}`, {
      method: 'DELETE',
      headers: { Origin: allowedOrigin, Cookie: cookieA },
    });
    expect(delDocRes.status).toBe(204);

    const afterPostTurnDelete = await getStoredMessages(cookieA, convId);
    const deletedAssistantMsg = afterPostTurnDelete[afterPostTurnDelete.length - 1];
    expect(deletedAssistantMsg?.sourceDeleted).toBe(true);
    expect(deletedAssistantMsg?.decisionTrace).toBeNull();
    expect(deletedAssistantMsg?.content).toBe(
      '[Answer removed because a source document was deleted]'
    );
    expect(deletedAssistantMsg?.citations[0]?.sourceDeleted).toBe(true);
  });

  it('excludes source_deleted turns from rewrite history, blocks deleted retrieval, and runs mid-stream redaction', async () => {
    const convId = await createConv(cookieA);
    const liveDocId = await createReadyDoc(
      userAId,
      'SLA Policy',
      'Enterprise uptime guarantee is 99.9% per month.'
    );

    await withTenantDb(userAId, async (client) => {
      await insertConversationMessage(client, {
        conversationId: convId,
        userId: userAId,
        role: 'user',
        content: 'What was CONFIDENTIAL_DELETED_SECRET?',
        sourceDeleted: true,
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
        role: 'user',
        content: 'What is the Enterprise uptime SLA?',
      });
      await insertConversationMessage(client, {
        conversationId: convId,
        userId: userAId,
        role: 'assistant',
        content: 'The Enterprise uptime guarantee is 99.9%. [1]',
      });
    });

    mockGenerateCompletion.mockResolvedValueOnce(
      'What happens if Enterprise uptime guarantee drops below 99.9%?'
    );
    mockStreamCompletion.mockImplementationOnce(async function* () {
      yield 'Enterprise uptime guarantee is 99.9% per month. ';
      // Delete the cited document mid-stream before completion/persistence!
      const delRes = await fetch(`${baseUrl}/api/documents/${liveDocId}`, {
        method: 'DELETE',
        headers: { Origin: allowedOrigin, Cookie: cookieA },
      });
      expect(delRes.status).toBe(204);
      yield '[1]';
    });

    const res = await fetch(`${baseUrl}/api/conversations/${convId}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: allowedOrigin,
        Cookie: cookieA,
      },
      body: JSON.stringify({
        question: 'What about it?',
        documentIds: [liveDocId],
      }),
    });
    expect(res.status).toBe(200);
    const sseRaw = await res.text();
    expect(sseRaw).not.toContain('CONFIDENTIAL_DELETED_SECRET');

    // Rewrite prompt must NOT have seen the source_deleted turn
    expect(mockGenerateCompletion).toHaveBeenCalledTimes(1);
    const rewriteUserMsg = String(
      mockGenerateCompletion.mock.calls[0]?.[0]?.[1]?.content ?? ''
    );
    expect(rewriteUserMsg).not.toContain('CONFIDENTIAL_DELETED_SECRET');
    expect(rewriteUserMsg).toContain('What is the Enterprise uptime SLA?');

    // Terminal done event must redact content and scrub citations via correction protocol
    const doneEvent = parseSseEvents(sseRaw).find((e) => e.event === 'done')
      ?.data as ChatStreamEventPayload;
    expect(doneEvent.sourceDeleted).toBe(true);
    expect(doneEvent.content).toBe(
      '[Answer removed because a source document was deleted]'
    );
    expect(doneEvent.citations?.[0]?.sourceDeleted).toBe(true);
    expect(doneEvent.citations?.[0]?.excerpt).toBe('[Source deleted]');

    // Persisted DB row must hold the redacted response, never leaked secret
    const msgsAfter = await getStoredMessages(cookieA, convId);
    const latest = msgsAfter[msgsAfter.length - 1];
    expect(latest?.sourceDeleted).toBe(true);
    expect(latest?.decisionTrace).toBeNull();
    expect(latest?.content).toBe(
      '[Answer removed because a source document was deleted]'
    );
    expect(latest?.citations[0]?.excerpt).toBe('[Source deleted]');

    // Following up against deleted liveDocId must abstain immediately (cannot be retrieved again)
    const afterDeleteRes = await fetch(`${baseUrl}/api/conversations/${convId}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: allowedOrigin,
        Cookie: cookieA,
      },
      body: JSON.stringify({
        question: 'Repeat the SLA uptime guarantee.',
        documentIds: [liveDocId],
      }),
    });
    const afterDeleteEvents = parseSseEvents(await afterDeleteRes.text());
    expect(afterDeleteEvents.some((e) => e.event === 'abstained')).toBe(true);
  });

  it('enforces stream limits, releases slots on completion/disconnect/error, and preserves daily_usage on failures', async () => {
    const qDocId = await createReadyDoc(
      userQuotaId,
      'Quota Doc',
      'Quota test uptime guarantee is 99.9%.'
    );
    const convQ = await createConv(cookieQuota);

    // 1. Concurrent stream limit (max 2) + slot release on completion
    let active = 0;
    let twoStartedResolve: (() => void) | undefined;
    const twoStarted = new Promise<void>((resolve) => {
      twoStartedResolve = resolve;
    });
    let releaseHold: (() => void) | undefined;
    const holdPromise = new Promise<void>((resolve) => {
      releaseHold = resolve;
    });

    mockStreamCompletion.mockImplementation(async function* () {
      active += 1;
      if (active === 2) twoStartedResolve?.();
      yield 'Quota test uptime guarantee is 99.9%. [1]';
      await holdPromise;
    });

    const usageStart = await getMessagesToday(cookieQuota);
    const stream1 = fetch(`${baseUrl}/api/conversations/${convQ}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: allowedOrigin,
        Cookie: cookieQuota,
      },
      body: JSON.stringify({ question: 'Stream 1 uptime?', documentIds: [qDocId] }),
    }).then((r) => r.text());

    const stream2 = fetch(`${baseUrl}/api/conversations/${convQ}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: allowedOrigin,
        Cookie: cookieQuota,
      },
      body: JSON.stringify({ question: 'Stream 2 uptime?', documentIds: [qDocId] }),
    }).then((r) => r.text());

    try {
      await withTimeout(twoStarted, 10_000, '2 concurrent streams to start');

      const third = await fetch(`${baseUrl}/api/conversations/${convQ}/chat`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Origin: allowedOrigin,
          Cookie: cookieQuota,
        },
        body: JSON.stringify({ question: 'Stream 3?', documentIds: [qDocId] }),
      });
      expect(third.status).toBe(429);
      const thirdJson = (await third.json()) as { code: string };
      expect(thirdJson.code).toBe('CONCURRENT_STREAM_LIMIT');
    } finally {
      releaseHold?.();
    }

    await withTimeout(Promise.all([stream1, stream2]), 10_000, '2 streams to complete');
    expect(await getMessagesToday(cookieQuota)).toBe(usageStart + 2);

    // 2. Client disconnect releases slot immediately and does NOT increment daily_usage
    let disconnectEnteredResolve: (() => void) | undefined;
    const disconnectEntered = new Promise<void>((resolve) => {
      disconnectEnteredResolve = resolve;
    });
    let releaseDisconnectWait: (() => void) | undefined;
    const disconnectWait = new Promise<void>((resolve) => {
      releaseDisconnectWait = resolve;
    });
    mockStreamCompletion.mockImplementationOnce(async function* () {
      disconnectEnteredResolve?.();
      yield 'Quota test uptime ';
      await disconnectWait;
    });

    const abortController = new AbortController();
    const abortedFetch = fetch(`${baseUrl}/api/conversations/${convQ}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: allowedOrigin,
        Cookie: cookieQuota,
      },
      body: JSON.stringify({ question: 'Aborted stream?', documentIds: [qDocId] }),
      signal: abortController.signal,
    }).catch((err: unknown) => err);

    try {
      await withTimeout(disconnectEntered, 5_000, 'disconnect test stream to start');
      abortController.abort();
      await abortedFetch;
      await new Promise((r) => setTimeout(r, 80));
    } finally {
      releaseDisconnectWait?.();
    }
    expect(await getMessagesToday(cookieQuota)).toBe(usageStart + 2);

    // 3. Stream error emits status=failed, releases slot immediately, and does NOT increment daily_usage
    mockStreamCompletion.mockImplementationOnce(async function* () {
      yield 'Partial output ';
      throw new Error('Upstream LLM crashed');
    });
    const errorRes = await fetch(`${baseUrl}/api/conversations/${convQ}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: allowedOrigin,
        Cookie: cookieQuota,
      },
      body: JSON.stringify({ question: 'Errored stream?', documentIds: [qDocId] }),
    });
    expect(errorRes.status).toBe(200);
    const errorEvents = parseSseEvents(await errorRes.text());
    const errEvt = errorEvents.find((e) => e.event === 'error')
      ?.data as ChatStreamEventPayload;
    expect(errEvt.status).toBe('failed');
    expect(await getMessagesToday(cookieQuota)).toBe(usageStart + 2);

    // Prove both slots are free after disconnect + error by running a fresh normal request
    mockStreamCompletion.mockImplementationOnce(async function* () {
      yield 'Quota test uptime guarantee is 99.9%. [1]';
    });
    const recoveryRes = await fetch(`${baseUrl}/api/conversations/${convQ}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: allowedOrigin,
        Cookie: cookieQuota,
      },
      body: JSON.stringify({ question: 'Recovery stream?', documentIds: [qDocId] }),
    });
    expect(recoveryRes.status).toBe(200);
    const recoveryEvents = parseSseEvents(await recoveryRes.text());
    expect(recoveryEvents.some((e) => e.event === 'done')).toBe(true);
    expect(await getMessagesToday(cookieQuota)).toBe(usageStart + 3);

    // 4. Max out MAX_MESSAGES_PER_DAY -> 429 MESSAGE_QUOTA_EXCEEDED
    await withTenantDb(userQuotaId, async (client) => {
      await client.query(
        `INSERT INTO daily_usage (user_id, usage_date, message_count)
         VALUES ($1, CURRENT_DATE, $2)
         ON CONFLICT (user_id, usage_date)
         DO UPDATE SET message_count = $2`,
        [userQuotaId, env.MAX_MESSAGES_PER_DAY]
      );
    });

    const overDaily = await fetch(`${baseUrl}/api/conversations/${convQ}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: allowedOrigin,
        Cookie: cookieQuota,
      },
      body: JSON.stringify({ question: 'Over daily limit?' }),
    });
    expect(overDaily.status).toBe(429);
    const overJson = (await overDaily.json()) as { code: string };
    expect(overJson.code).toBe('MESSAGE_QUOTA_EXCEEDED');
  });
});
