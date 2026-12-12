import { Router, type IRouter } from 'express';
import { originCheck } from '../middleware/originCheck.ts';
import { authRouter } from './auth.ts';
import { conversationsRouter } from './conversations.ts';
import { documentsRouter } from './documents.ts';
import { healthRouter } from './health.ts';

export const apiRouter: IRouter = Router();

apiRouter.use(originCheck);
apiRouter.use('/health', healthRouter);
apiRouter.use('/auth', authRouter);
apiRouter.use('/conversations', conversationsRouter);
apiRouter.use('/documents', documentsRouter);
