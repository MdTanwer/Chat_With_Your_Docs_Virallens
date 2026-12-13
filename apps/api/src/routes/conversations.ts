import { Router, type IRouter } from 'express';
import { chatRouter } from './chat.ts';
import {
  createConversationHandler,
  deleteConversationHandler,
  getConversationMessagesHandler,
  listConversationsHandler,
} from '../controllers/conversations.ts';
import { requireAuth } from '../middleware/sessionAuth.ts';

export const conversationsRouter: IRouter = Router();

conversationsRouter.use(requireAuth);

conversationsRouter.get('/', listConversationsHandler);
conversationsRouter.post('/', createConversationHandler);
conversationsRouter.get('/:id/messages', getConversationMessagesHandler);
conversationsRouter.delete('/:id', deleteConversationHandler);
conversationsRouter.use('/:id/chat', chatRouter);
