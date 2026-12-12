import type { Request, Response } from 'express';
import { z } from 'zod';
import { CreateConversationSchema } from '@repo/shared';
import { logger } from '../config/logger.ts';
import { AppError } from '../errors/AppError.ts';
import {
  createConversation,
  deleteConversation,
  getConversationMessages,
  listConversations,
} from '../repositories/conversation.ts';

const UuidParamSchema = z.string().uuid('Invalid conversation ID');

function requireUserId(req: Request): string {
  if (!req.user) {
    throw AppError.unauthorized('Authentication required', 'AUTH_REQUIRED');
  }
  return req.user.id;
}

export async function listConversationsHandler(
  req: Request,
  res: Response
): Promise<void> {
  const userId = requireUserId(req);
  const conversations = await listConversations(userId);
  res.status(200).json({ conversations });
}

export async function createConversationHandler(
  req: Request,
  res: Response
): Promise<void> {
  const userId = requireUserId(req);
  const input = CreateConversationSchema.parse(req.body ?? {});
  const conversation = await createConversation(userId, input.title);

  (req.log ?? logger).info(
    { userId, conversationId: conversation.id },
    'Conversation created'
  );
  res.status(201).json({ conversation });
}

export async function getConversationMessagesHandler(
  req: Request,
  res: Response
): Promise<void> {
  const userId = requireUserId(req);
  const conversationId = UuidParamSchema.parse(req.params.id);

  const messages = await getConversationMessages(userId, conversationId);
  if (!messages) {
    throw AppError.notFound(
      'Conversation not found',
      'CONVERSATION_NOT_FOUND'
    );
  }

  res.status(200).json({ messages });
}

export async function deleteConversationHandler(
  req: Request,
  res: Response
): Promise<void> {
  const userId = requireUserId(req);
  const conversationId = UuidParamSchema.parse(req.params.id);

  const deleted = await deleteConversation(userId, conversationId);
  if (!deleted) {
    throw AppError.notFound(
      'Conversation not found',
      'CONVERSATION_NOT_FOUND'
    );
  }

  (req.log ?? logger).info(
    { userId, conversationId },
    'Conversation deleted'
  );
  res.status(204).end();
}
