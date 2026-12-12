import type { Request, Response } from 'express';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ZodError } from 'zod';

const {
  mockLogger,
  mockListConversations,
  mockCreateConversation,
  mockGetConversationMessages,
  mockDeleteConversation,
} = vi.hoisted(() => ({
  mockLogger: { info: vi.fn(), warn: vi.fn(), error: vi.fn() },
  mockListConversations: vi.fn(),
  mockCreateConversation: vi.fn(),
  mockGetConversationMessages: vi.fn(),
  mockDeleteConversation: vi.fn(),
}));

vi.mock('../../config/logger.ts', () => ({ logger: mockLogger }));
vi.mock('../../repositories/conversation.ts', () => ({
  listConversations: mockListConversations,
  createConversation: mockCreateConversation,
  getConversationMessages: mockGetConversationMessages,
  deleteConversation: mockDeleteConversation,
}));

import {
  createConversationHandler,
  deleteConversationHandler,
  getConversationMessagesHandler,
  listConversationsHandler,
} from '../../controllers/conversations.ts';

function createMockRes() {
  const res = {
    statusCode: 0,
    body: undefined as unknown,
    ended: false,
    status: vi.fn((code: number) => {
      res.statusCode = code;
      return res;
    }),
    json: vi.fn((payload: unknown) => {
      res.body = payload;
      return res;
    }),
    end: vi.fn(() => {
      res.ended = true;
      return res;
    }),
  };
  return res;
}

const VALID_CONV_ID = '11111111-1111-4111-8111-111111111111';
const VALID_USER = { id: 'user-1', email: 'u1@example.com' };

describe('conversations controller unit tests', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.resetAllMocks();
  });

  it('rejects unauthenticated requests with 401 AUTH_REQUIRED across all handlers', async () => {
    const res = createMockRes() as unknown as Response;

    await expect(
      listConversationsHandler({} as Request, res)
    ).rejects.toMatchObject({ statusCode: 401, code: 'AUTH_REQUIRED' });

    await expect(
      createConversationHandler({ body: {} } as Request, res)
    ).rejects.toMatchObject({ statusCode: 401, code: 'AUTH_REQUIRED' });

    await expect(
      getConversationMessagesHandler(
        { params: { id: VALID_CONV_ID } } as unknown as Request,
        res
      )
    ).rejects.toMatchObject({ statusCode: 401, code: 'AUTH_REQUIRED' });

    await expect(
      deleteConversationHandler(
        { params: { id: VALID_CONV_ID } } as unknown as Request,
        res
      )
    ).rejects.toMatchObject({ statusCode: 401, code: 'AUTH_REQUIRED' });
  });

  it('listConversationsHandler returns 200 with user conversations', async () => {
    const conversations = [
      {
        id: VALID_CONV_ID,
        title: 'Q4 Analysis',
        createdAt: '2026-01-01T00:00:00.000Z',
        updatedAt: '2026-01-01T00:00:00.000Z',
      },
    ];
    mockListConversations.mockResolvedValue(conversations);

    const res = createMockRes();
    await listConversationsHandler(
      { user: VALID_USER } as unknown as Request,
      res as unknown as Response
    );

    expect(mockListConversations).toHaveBeenCalledWith('user-1');
    expect(res.statusCode).toBe(200);
    expect(res.body).toEqual({ conversations });
  });

  it('createConversationHandler defaults missing/blank titles to New Chat, strips control chars, validates max length, and writes content-free logs', async () => {
    const createdDefault = {
      id: VALID_CONV_ID,
      title: 'New Chat',
      createdAt: '2026-01-01T00:00:00.000Z',
      updatedAt: '2026-01-01T00:00:00.000Z',
    };
    mockCreateConversation.mockResolvedValueOnce(createdDefault);

    const res1 = createMockRes();
    await createConversationHandler(
      { user: VALID_USER, body: { title: '   \x00  ' } } as unknown as Request,
      res1 as unknown as Response
    );

    expect(mockCreateConversation).toHaveBeenCalledWith('user-1', 'New Chat');
    expect(res1.statusCode).toBe(201);
    expect(res1.body).toEqual({ conversation: createdDefault });
    expect(mockLogger.info).toHaveBeenCalledWith(
      { userId: 'user-1', conversationId: VALID_CONV_ID },
      'Conversation created'
    );

    const createdCustom = { ...createdDefault, title: 'Contract Review' };
    mockCreateConversation.mockResolvedValueOnce(createdCustom);
    const res2 = createMockRes();
    await createConversationHandler(
      {
        user: VALID_USER,
        body: { title: '  \x07Contract Review\n  ' },
      } as unknown as Request,
      res2 as unknown as Response
    );
    expect(mockCreateConversation).toHaveBeenLastCalledWith(
      'user-1',
      'Contract Review'
    );

    await expect(
      createConversationHandler(
        {
          user: VALID_USER,
          body: { title: 'a'.repeat(121) },
        } as unknown as Request,
        createMockRes() as unknown as Response
      )
    ).rejects.toBeInstanceOf(ZodError);
  });

  it('getConversationMessagesHandler validates UUID, throws 404 when missing, and returns messages', async () => {
    await expect(
      getConversationMessagesHandler(
        { user: VALID_USER, params: { id: 'not-a-uuid' } } as unknown as Request,
        createMockRes() as unknown as Response
      )
    ).rejects.toBeInstanceOf(ZodError);

    mockGetConversationMessages.mockResolvedValueOnce(null);
    await expect(
      getConversationMessagesHandler(
        { user: VALID_USER, params: { id: VALID_CONV_ID } } as unknown as Request,
        createMockRes() as unknown as Response
      )
    ).rejects.toMatchObject({
      statusCode: 404,
      code: 'CONVERSATION_NOT_FOUND',
    });

    mockGetConversationMessages.mockResolvedValueOnce([]);
    const res = createMockRes();
    await getConversationMessagesHandler(
      { user: VALID_USER, params: { id: VALID_CONV_ID } } as unknown as Request,
      res as unknown as Response
    );
    expect(res.statusCode).toBe(200);
    expect(res.body).toEqual({ messages: [] });
  });

  it('deleteConversationHandler validates UUID, throws 404 when missing, logs audit event, and returns 204', async () => {
    await expect(
      deleteConversationHandler(
        { user: VALID_USER, params: { id: 'bad-id' } } as unknown as Request,
        createMockRes() as unknown as Response
      )
    ).rejects.toBeInstanceOf(ZodError);

    mockDeleteConversation.mockResolvedValueOnce(false);
    await expect(
      deleteConversationHandler(
        { user: VALID_USER, params: { id: VALID_CONV_ID } } as unknown as Request,
        createMockRes() as unknown as Response
      )
    ).rejects.toMatchObject({
      statusCode: 404,
      code: 'CONVERSATION_NOT_FOUND',
    });

    mockDeleteConversation.mockResolvedValueOnce(true);
    const res = createMockRes();
    await deleteConversationHandler(
      { user: VALID_USER, params: { id: VALID_CONV_ID } } as unknown as Request,
      res as unknown as Response
    );

    expect(mockDeleteConversation).toHaveBeenCalledWith(
      'user-1',
      VALID_CONV_ID
    );
    expect(mockLogger.info).toHaveBeenCalledWith(
      { userId: 'user-1', conversationId: VALID_CONV_ID },
      'Conversation deleted'
    );
    expect(res.statusCode).toBe(204);
    expect(res.ended).toBe(true);
  });
});
