import { Router, type IRouter } from 'express';
import {
  deleteDocumentHandler,
  getDocumentFileHandler,
  getDocumentHandler,
  listDocumentsHandler,
  retryDocumentHandler,
  uploadDocumentHandler,
  uploadPdfMiddleware,
  uploadVersionHandler,
} from '../controllers/documents.ts';
import { requireDocumentQuota } from '../middleware/quotas.ts';
import { uploadRateLimiter } from '../middleware/rateLimit.ts';
import { requireAuth } from '../middleware/sessionAuth.ts';

export const documentsRouter: IRouter = Router();

documentsRouter.use(requireAuth);

documentsRouter.get('/', listDocumentsHandler);
documentsRouter.post(
  '/upload',
  uploadRateLimiter,
  requireDocumentQuota,
  uploadPdfMiddleware,
  uploadDocumentHandler
);
documentsRouter.post(
  '/:id/versions',
  uploadRateLimiter,
  uploadPdfMiddleware,
  uploadVersionHandler
);
documentsRouter.post('/:id/retry', uploadRateLimiter, retryDocumentHandler);
documentsRouter.get('/:id/file', getDocumentFileHandler);
documentsRouter.get('/:id', getDocumentHandler);
documentsRouter.delete('/:id', deleteDocumentHandler);
