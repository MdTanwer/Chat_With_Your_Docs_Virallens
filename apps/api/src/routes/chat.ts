import { Router, type IRouter } from 'express';
import { chatHandler } from '../controllers/chat.ts';
import {
  requireDailyMessageQuota,
  requireStreamSlot,
} from '../middleware/quotas.ts';
import { chatRateLimiter } from '../middleware/rateLimit.ts';
import { requireAuth } from '../middleware/sessionAuth.ts';

export const chatRouter: IRouter = Router({ mergeParams: true });

chatRouter.post(
  '/',
  requireAuth,
  chatRateLimiter,
  requireDailyMessageQuota,
  requireStreamSlot,
  chatHandler
);
