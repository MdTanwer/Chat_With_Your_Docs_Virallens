import rateLimit from 'express-rate-limit';
import { env } from '../config/env.ts';
import { AppError } from '../errors/AppError.ts';
import { normalizeEmail } from '../utils/auth.ts';

function normalizeIp(rawIp: string | undefined): string {
  if (!rawIp) return 'unknown';
  return rawIp.startsWith('::ffff:') ? rawIp.slice(7) : rawIp;
}

function createAuthRateLimiter(keyGenerator: (req: Parameters<typeof rateLimit>[0] extends never ? never : import('express').Request) => string) {
  return rateLimit({
    windowMs: env.AUTH_RATE_LIMIT_WINDOW_MS,
    max: env.AUTH_RATE_LIMIT_MAX,
    standardHeaders: 'draft-7',
    legacyHeaders: false,
    skip: () => env.NODE_ENV === 'development', // Temporary: disable auth rate limiting in dev
    keyGenerator,
    handler: (_req, _res, next) => {
      next(
        AppError.tooManyRequests(
          'Too many authentication attempts. Please try again later.',
          'RATE_LIMITED'
        )
      );
    },
  });
}

/** Rate limiter for /api/auth/* keyed by normalized client IP to prevent Argon2 DoS. */
export const authRateLimiter = createAuthRateLimiter((req) => normalizeIp(req.ip));

/** Rate limiter for /api/auth/login and /api/auth/signup keyed by normalized email to prevent IP-rotation brute force. */
export const authEmailRateLimiter = createAuthRateLimiter((req) => {
  const rawEmail = (req.body as { email?: unknown } | undefined)?.email;
  if (typeof rawEmail === 'string' && rawEmail.trim().length > 0) {
    return `email:${normalizeEmail(rawEmail)}`;
  }
  return `ip:${normalizeIp(req.ip)}`;
});

/** Per-user rate limiter for document upload/version/retry endpoints. */
export const uploadRateLimiter = rateLimit({
  windowMs: env.UPLOAD_RATE_LIMIT_WINDOW_MS,
  max: env.UPLOAD_RATE_LIMIT_MAX,
  standardHeaders: 'draft-7',
  legacyHeaders: false,
  keyGenerator: (req) =>
    req.user?.id ? `user:${req.user.id}` : `ip:${normalizeIp(req.ip)}`,
  handler: (_req, _res, next) => {
    next(
      AppError.tooManyRequests(
        'Too many document upload requests. Please try again shortly.',
        'RATE_LIMITED'
      )
    );
  },
});

/** Per-user rate limiter for chat streaming endpoints. */
export const chatRateLimiter = rateLimit({
  windowMs: env.CHAT_RATE_LIMIT_WINDOW_MS,
  max: env.CHAT_RATE_LIMIT_MAX,
  standardHeaders: 'draft-7',
  legacyHeaders: false,
  keyGenerator: (req) =>
    req.user?.id ? `user:${req.user.id}` : `ip:${normalizeIp(req.ip)}`,
  handler: (_req, _res, next) => {
    next(
      AppError.tooManyRequests(
        'Too many chat requests. Please wait a moment and try again.',
        'RATE_LIMITED'
      )
    );
  },
});
