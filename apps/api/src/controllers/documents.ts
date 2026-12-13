import crypto from 'node:crypto';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import type { NextFunction, Request, Response } from 'express';
import multer from 'multer';
import { z } from 'zod';
import { env } from '../config/env.ts';
import { logger } from '../config/logger.ts';
import { AppError } from '../errors/AppError.ts';
import {
  createDocumentWithVersion,
  createNewDocumentVersion,
  getDocumentVersionFileForUser,
  getDocumentWithVersions,
  listActiveDocuments,
  markVersionFailed,
  resetFailedVersionForRetry,
} from '../repositories/document.ts';
import { deleteDocumentForUser } from '../services/deletion.ts';
import { validatePdfBuffer } from '../services/parser.ts';
import {
  deleteStorageFile,
  resolveStorageKey,
  writePdfToStorage,
} from '../utils/storage.ts';
import { enqueueIngestionJob } from '../workers/boss.ts';

const UuidParamSchema = z.string().uuid('Invalid document ID');
const MAX_FILENAME_LENGTH = 255;

const pdfUpload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: env.MAX_FILE_SIZE_MB * 1024 * 1024,
    files: 1,
  },
}).single('file');

export function uploadPdfMiddleware(
  req: Request,
  res: Response,
  next: NextFunction
): void {
  pdfUpload(req, res, (err) => {
    if (err instanceof multer.MulterError) {
      if (err.code === 'LIMIT_FILE_SIZE') {
        next(
          AppError.payloadTooLarge(
            `PDF exceeds the maximum size limit of ${env.MAX_FILE_SIZE_MB} MB.`,
            'PAYLOAD_TOO_LARGE'
          )
        );
        return;
      }
      next(AppError.badRequest(err.message, undefined, 'UPLOAD_ERROR'));
      return;
    }
    if (err) {
      next(err);
      return;
    }
    next();
  });
}

export function sanitizeOriginalFilename(raw: string): string {
  const base = path.posix
    .basename(raw.replace(/\\/g, '/'))
    .replace(/[\x00-\x1F\x7F-\x9F]/g, '')
    .trim()
    .slice(0, MAX_FILENAME_LENGTH);
  return base || 'document.pdf';
}

function deriveTitle(safeFilename: string): string {
  const base = safeFilename.replace(/\.pdf$/i, '').trim();
  return base || 'Untitled Document';
}

function buildInlinePdfDisposition(filename: string): string {
  const cleaned = sanitizeOriginalFilename(filename);
  const withPdfExt = /\.pdf$/i.test(cleaned) ? cleaned : `${cleaned}.pdf`;
  const asciiFallback = withPdfExt.replace(/[^\x20-\x7E]|["\\;]/g, '_');
  const utf8Encoded = encodeURIComponent(withPdfExt);
  return `inline; filename="${asciiFallback}"; filename*=UTF-8''${utf8Encoded}`;
}

export async function listDocumentsHandler(
  req: Request,
  res: Response
): Promise<void> {
  if (!req.user) {
    throw AppError.unauthorized('Authentication required', 'AUTH_REQUIRED');
  }
  const documents = await listActiveDocuments(req.user.id);
  res.status(200).json({ documents });
}

export async function getDocumentHandler(
  req: Request,
  res: Response
): Promise<void> {
  if (!req.user) {
    throw AppError.unauthorized('Authentication required', 'AUTH_REQUIRED');
  }
  const documentId = UuidParamSchema.parse(req.params.id);
  const detail = await getDocumentWithVersions(req.user.id, documentId);
  if (!detail) {
    throw AppError.notFound('Document not found', 'DOCUMENT_NOT_FOUND');
  }
  res.status(200).json(detail);
}

export async function getDocumentFileHandler(
  req: Request,
  res: Response
): Promise<void> {
  if (!req.user) {
    throw AppError.unauthorized('Authentication required', 'AUTH_REQUIRED');
  }

  const documentId = UuidParamSchema.parse(req.params.id);
  let versionId: string | undefined;
  if (req.query.versionId !== undefined) {
    if (typeof req.query.versionId !== 'string') {
      throw AppError.badRequest(
        'Invalid version ID',
        undefined,
        'VALIDATION_ERROR'
      );
    }
    versionId = UuidParamSchema.parse(req.query.versionId);
  }

  const record = await getDocumentVersionFileForUser(
    req.user.id,
    documentId,
    versionId
  );
  if (!record) {
    throw AppError.notFound('Document file not found', 'DOCUMENT_FILE_NOT_FOUND');
  }

  const filePath = resolveStorageKey(record.storageKey);
  let stat: fs.Stats;
  try {
    stat = await fsp.stat(filePath);
    if (!stat.isFile()) {
      throw AppError.notFound(
        'Document file is no longer available',
        'DOCUMENT_FILE_MISSING'
      );
    }
  } catch (err) {
    if (err instanceof AppError) {
      throw err;
    }
    if ((err as NodeJS.ErrnoException).code === 'ENOENT') {
      throw AppError.notFound(
        'Document file is no longer available',
        'DOCUMENT_FILE_MISSING'
      );
    }
    throw err;
  }

  res.status(200);
  res.setHeader('Content-Type', 'application/pdf');
  res.setHeader('Content-Length', String(stat.size));
  res.setHeader(
    'Content-Disposition',
    buildInlinePdfDisposition(record.originalFilename)
  );
  res.setHeader('Cache-Control', 'private, no-store');
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('X-Document-Version', String(record.versionNumber));
  res.setHeader('X-Document-Version-Active', String(record.isActive));

  if (res.writableEnded || res.destroyed) {
    return;
  }

  await new Promise<void>((resolve, reject) => {
    const stream = fs.createReadStream(filePath);
    let settled = false;

    const finish = () => {
      if (settled) return;
      settled = true;
      res.removeListener('close', onClose);
      res.removeListener('finish', finish);
      resolve();
    };

    const onClose = () => {
      if (!settled) {
        stream.destroy();
        finish();
      }
    };

    stream.on('error', (err) => {
      if (settled) return;
      settled = true;
      res.removeListener('close', onClose);
      res.removeListener('finish', finish);
      if (!res.headersSent) {
        reject(err);
      } else {
        if (!res.destroyed) {
          res.destroy(err);
        }
        resolve();
      }
    });

    res.once('close', onClose);
    res.once('finish', finish);
    stream.pipe(res);
  });
}

export async function uploadDocumentHandler(
  req: Request,
  res: Response
): Promise<void> {
  if (!req.user) {
    throw AppError.unauthorized('Authentication required', 'AUTH_REQUIRED');
  }
  const file = req.file;
  if (!file) {
    throw AppError.badRequest('PDF file is required', undefined, 'FILE_REQUIRED');
  }

  const reqLog = req.log ?? logger;
  const userId = req.user.id;
  const safeFilename = sanitizeOriginalFilename(file.originalname);
  const title = deriveTitle(safeFilename);

  const { pageCount } = await validatePdfBuffer(file.buffer);
  const documentId = crypto.randomUUID();
  const versionId = crypto.randomUUID();
  const contentHash = crypto
    .createHash('sha256')
    .update(file.buffer)
    .digest('hex');

  const storageKey = await writePdfToStorage(
    userId,
    documentId,
    versionId,
    file.buffer
  );

  let created: Awaited<ReturnType<typeof createDocumentWithVersion>>;
  try {
    created = await createDocumentWithVersion({
      userId,
      documentId,
      versionId,
      title,
      originalFilename: safeFilename,
      mimeType: 'application/pdf',
      fileSizeBytes: file.size,
      contentHash,
      storageKey,
      embeddingModel: env.EMBEDDING_MODEL,
      pageCount,
    });
  } catch (err) {
    await deleteStorageFile(storageKey).catch((cleanupErr) => {
      reqLog.error(
        { err: cleanupErr, userId, storageKey },
        'Failed to clean up orphaned PDF after DB error'
      );
    });
    throw err;
  }

  try {
    await enqueueIngestionJob({
      userId,
      documentId: created.document.id,
      versionId: created.versionId,
      storageKey,
      pageCount,
      title,
      originalFilename: safeFilename,
    });
  } catch (err) {
    await markVersionFailed(
      userId,
      created.versionId,
      'Failed to enqueue ingestion job. Please retry.'
    ).catch(() => undefined);
    reqLog.error(
      { userId, documentId: created.document.id, versionId: created.versionId },
      'Failed to enqueue ingestion job'
    );
    throw err;
  }

  reqLog.info(
    {
      userId,
      documentId: created.document.id,
      versionId: created.versionId,
      pageCount,
      fileSizeBytes: file.size,
    },
    'Document uploaded'
  );

  res.status(201).json({ document: created.document });
}

export async function uploadVersionHandler(
  req: Request,
  res: Response
): Promise<void> {
  if (!req.user) {
    throw AppError.unauthorized('Authentication required', 'AUTH_REQUIRED');
  }
  const documentId = UuidParamSchema.parse(req.params.id);
  const file = req.file;
  if (!file) {
    throw AppError.badRequest('PDF file is required', undefined, 'FILE_REQUIRED');
  }

  const reqLog = req.log ?? logger;
  const userId = req.user.id;
  const safeFilename = sanitizeOriginalFilename(file.originalname);

  const { pageCount } = await validatePdfBuffer(file.buffer);
  const versionId = crypto.randomUUID();
  const contentHash = crypto
    .createHash('sha256')
    .update(file.buffer)
    .digest('hex');

  const storageKey = await writePdfToStorage(
    userId,
    documentId,
    versionId,
    file.buffer
  );

  let created: Awaited<ReturnType<typeof createNewDocumentVersion>>;
  try {
    created = await createNewDocumentVersion({
      userId,
      documentId,
      versionId,
      originalFilename: safeFilename,
      mimeType: 'application/pdf',
      fileSizeBytes: file.size,
      contentHash,
      storageKey,
      embeddingModel: env.EMBEDDING_MODEL,
      pageCount,
    });
  } catch (err) {
    await deleteStorageFile(storageKey).catch((cleanupErr) => {
      reqLog.error(
        { err: cleanupErr, userId, storageKey },
        'Failed to clean up orphaned PDF after DB error'
      );
    });
    throw err;
  }

  try {
    await enqueueIngestionJob({
      userId,
      documentId: created.document.id,
      versionId: created.versionId,
      storageKey,
      pageCount,
      title: created.document.title,
      originalFilename: safeFilename,
    });
  } catch (err) {
    await markVersionFailed(
      userId,
      created.versionId,
      'Failed to enqueue ingestion job. Please retry.'
    ).catch(() => undefined);
    reqLog.error(
      { userId, documentId: created.document.id, versionId: created.versionId },
      'Failed to enqueue ingestion job'
    );
    throw err;
  }

  reqLog.info(
    {
      userId,
      documentId: created.document.id,
      versionId: created.versionId,
      versionNumber: created.document.versionNumber,
      pageCount,
      fileSizeBytes: file.size,
    },
    'Document version uploaded'
  );

  res.status(201).json({ document: created.document });
}

export async function retryDocumentHandler(
  req: Request,
  res: Response
): Promise<void> {
  if (!req.user) {
    throw AppError.unauthorized('Authentication required', 'AUTH_REQUIRED');
  }
  const reqLog = req.log ?? logger;
  const userId = req.user.id;
  const documentId = UuidParamSchema.parse(req.params.id);

  const retried = await resetFailedVersionForRetry(userId, documentId);
  if (!retried) {
    throw AppError.notFound(
      'No failed document version found to retry',
      'RETRY_NOT_AVAILABLE'
    );
  }

  try {
    await enqueueIngestionJob({
      userId,
      documentId,
      versionId: retried.versionId,
      storageKey: retried.storageKey,
      pageCount: retried.pageCount,
      title: retried.title,
      originalFilename: retried.originalFilename,
    });
  } catch (err) {
    await markVersionFailed(
      userId,
      retried.versionId,
      'Failed to enqueue ingestion job. Please retry.'
    ).catch(() => undefined);
    reqLog.error(
      { userId, documentId, versionId: retried.versionId },
      'Failed to enqueue retry ingestion job'
    );
    throw err;
  }

  reqLog.info(
    { userId, documentId, versionId: retried.versionId },
    'Document ingestion retried'
  );

  const detail = await getDocumentWithVersions(userId, documentId);
  res.status(200).json({ document: detail?.document });
}

export async function deleteDocumentHandler(
  req: Request,
  res: Response
): Promise<void> {
  if (!req.user) {
    throw AppError.unauthorized('Authentication required', 'AUTH_REQUIRED');
  }
  const reqLog = req.log ?? logger;
  const userId = req.user.id;
  const documentId = UuidParamSchema.parse(req.params.id);

  await deleteDocumentForUser(userId, documentId);

  reqLog.info({ userId, documentId }, 'Document soft-deleted');
  res.status(204).end();
}
