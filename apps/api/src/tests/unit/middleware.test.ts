import express, { type NextFunction, type Request, type Response } from 'express';
import request from 'supertest';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { z } from 'zod';
import { AppError } from '../../errors/AppError.ts';

const { mockEnv, mockLogger, mockFindActiveUserBySessionHash } = vi.hoisted(() => ({
  mockEnv: {
    allowedOriginSet: new Set(['http://localhost:3000']),
    AUTH_RATE_LIMIT_WINDOW_MS: 60_000,
    AUTH_RATE_LIMIT_MAX: 2,
    UPLOAD_RATE_LIMIT_WINDOW_MS: 60_000,
    UPLOAD_RATE_LIMIT_MAX: 2,
    CHAT_RATE_LIMIT_WINDOW_MS: 60_000,
    CHAT_RATE_LIMIT_MAX: 2,
  },
  mockLogger: {
    info: vi.fn(),
    warn: vi.fn(),
    error: vi.fn(),
  },
  mockFindActiveUserBySessionHash: vi.fn(),
}));

vi.mock('../../config/env.ts', () => ({ env: mockEnv }));
vi.mock('../../config/logger.ts', () => ({ logger: mockLogger }));
vi.mock('../../repositories/session.ts', () => ({
  findActiveUserBySessionHash: mockFindActiveUserBySessionHash,
  insertSession: vi.fn(),
  deleteSessionByHash: vi.fn(),
}));

import { errorHandler, notFoundHandler } from '../../middleware/errorHandler.ts';
import { securityHeaders } from '../../middleware/helmet.ts';
import { originCheck } from '../../middleware/originCheck.ts';
import {
  authEmailRateLimiter,
  authRateLimiter,
  chatRateLimiter,
  uploadRateLimiter,
} from '../../middleware/rateLimit.ts';
import { requireAuth, SESSION_COOKIE_NAME } from '../../middleware/sessionAuth.ts';
import { hashSessionToken } from '../../utils/auth.ts';

function createMockRes() {
  const json = vi.fn();
  const status = vi.fn().mockReturnValue({ json });
  return {
    res: { status, headersSent: false } as unknown as Response,
    status,
    json,
  };
}

describe('middleware unit tests', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  describe('errorHandler & notFoundHandler', () => {
    it('notFoundHandler forwards 404 AppError to next', () => {
      const next = vi.fn() as unknown as NextFunction;
      notFoundHandler({} as Request, {} as Response, next);

      expect(next).toHaveBeenCalledWith(
        expect.objectContaining({ statusCode: 404, message: 'Not found' })
      );
    });

    it('delegates to next(err) when headers are already sent', () => {
      const next = vi.fn() as unknown as NextFunction;
      const res = { headersSent: true } as unknown as Response;
      const err = new Error('late failure');

      errorHandler(err, {} as Request, res, next);

      expect(next).toHaveBeenCalledWith(err);
    });

    it('formats AppError (4xx warns, 5xx errors)', () => {
      const { res, status, json } = createMockRes();
      const req = { method: 'POST', path: '/api/test', id: 'req-1' } as unknown as Request;

      errorHandler(
        AppError.badRequest('Bad input', { field: ['required'] }, 'BAD_INPUT'),
        req,
        res,
        vi.fn()
      );

      expect(mockLogger.warn).toHaveBeenCalled();
      expect(status).toHaveBeenCalledWith(400);
      expect(json).toHaveBeenCalledWith({
        error: 'Bad input',
        code: 'BAD_INPUT',
        details: { field: ['required'] },
      });

      const serverErrRes = createMockRes();
      errorHandler(AppError.internal('Boom'), req, serverErrRes.res, vi.fn());
      expect(mockLogger.error).toHaveBeenCalled();
      expect(serverErrRes.status).toHaveBeenCalledWith(500);
    });

    it('formats ZodError into 400 VALIDATION_ERROR', () => {
      const parsed = z.object({ email: z.string().email('Invalid email') }).safeParse({
        email: 'bad',
      });
      if (parsed.success) throw new Error('Expected ZodError');

      const { res, status, json } = createMockRes();
      const req = { method: 'POST', path: '/api/auth/signup' } as unknown as Request;

      errorHandler(parsed.error, req, res, vi.fn());

      expect(status).toHaveBeenCalledWith(400);
      expect(json).toHaveBeenCalledWith({
        error: 'Invalid email',
        code: 'VALIDATION_ERROR',
        details: { email: ['Invalid email'] },
      });
    });

    it('formats entity.too.large as 413 PAYLOAD_TOO_LARGE', () => {
      const { res, status, json } = createMockRes();
      const err = Object.assign(new Error('too large'), { type: 'entity.too.large' });

      errorHandler(err, { method: 'POST', path: '/api/upload' } as Request, res, vi.fn());

      expect(status).toHaveBeenCalledWith(413);
      expect(json).toHaveBeenCalledWith({
        error: 'Request payload too large',
        code: 'PAYLOAD_TOO_LARGE',
      });
    });

    it('formats JSON SyntaxError as 400 INVALID_JSON', () => {
      const { res, status, json } = createMockRes();
      const err = Object.assign(new SyntaxError('Unexpected token'), { body: '{' });

      errorHandler(err, { method: 'POST', path: '/api/chat' } as Request, res, vi.fn());

      expect(status).toHaveBeenCalledWith(400);
      expect(json).toHaveBeenCalledWith({
        error: 'Malformed JSON body',
        code: 'INVALID_JSON',
      });
    });

    it('hides internal/Postgres error details in 500 INTERNAL_ERROR response', () => {
      const { res, status, json } = createMockRes();
      const err = Object.assign(new Error('sensitive SQL details'), { code: '42P01' });

      errorHandler(err, { method: 'GET', path: '/api/docs' } as Request, res, vi.fn());

      expect(mockLogger.error).toHaveBeenCalledWith(
        expect.objectContaining({ statusCode: 500, pgCode: '42P01' }),
        'Unhandled server error'
      );
      expect(status).toHaveBeenCalledWith(500);
      expect(json).toHaveBeenCalledWith({
        error: 'Internal server error',
        code: 'INTERNAL_ERROR',
      });
    });
  });

  describe('helmet (securityHeaders)', () => {
    it('sets strict Content-Security-Policy and nosniff headers', async () => {
      const app = express();
      app.use(securityHeaders);
      app.get('/ping', (_req, res) => res.status(200).send('ok'));

      const res = await request(app).get('/ping');
      const csp = res.headers['content-security-policy'];

      expect(res.status).toBe(200);
      expect(csp).toContain("default-src 'self'");
      expect(csp).toContain("img-src 'self' data:");
      expect(csp).toContain("object-src 'none'");
      expect(csp).toContain("frame-ancestors 'none'");
      expect(csp).toContain("base-uri 'self'");
      expect(res.headers['x-content-type-options']).toBe('nosniff');
    });
  });

  describe('originCheck', () => {
    function makeReq(method: string, headers: Record<string, string> = {}): Request {
      return {
        method,
        get: (name: string) => headers[name.toLowerCase()],
      } as unknown as Request;
    }

    it('allows safe methods (GET/HEAD/OPTIONS) without Origin', () => {
      for (const method of ['GET', 'HEAD', 'OPTIONS']) {
        const next = vi.fn();
        originCheck(makeReq(method), {} as Response, next);
        expect(next).toHaveBeenCalledWith();
      }
    });

    it('allows state-changing methods with matching Origin or Referer', () => {
      const nextOrigin = vi.fn();
      originCheck(
        makeReq('POST', { origin: 'http://localhost:3000' }),
        {} as Response,
        nextOrigin
      );
      expect(nextOrigin).toHaveBeenCalledWith();

      const nextReferer = vi.fn();
      originCheck(
        makeReq('DELETE', { referer: 'http://localhost:3000/docs/123' }),
        {} as Response,
        nextReferer
      );
      expect(nextReferer).toHaveBeenCalledWith();
    });

    it('rejects Origin: null with 403 CSRF_ORIGIN_NULL', () => {
      const next = vi.fn();
      originCheck(makeReq('POST', { origin: 'null' }), {} as Response, next);

      expect(next).toHaveBeenCalledWith(
        expect.objectContaining({ statusCode: 403, code: 'CSRF_ORIGIN_NULL' })
      );
    });

    it('rejects missing, malformed, or disallowed Origin with 403 CSRF_ORIGIN_INVALID', () => {
      const cases: Array<Record<string, string>> = [
        {},
        { origin: 'not-a-url' },
        { origin: 'https://evil.example.com' },
      ];
      for (const headers of cases) {
        const next = vi.fn();
        originCheck(makeReq('PUT', headers), {} as Response, next);
        expect(next).toHaveBeenCalledWith(
          expect.objectContaining({ statusCode: 403, code: 'CSRF_ORIGIN_INVALID' })
        );
      }
    });
  });

  describe('authRateLimiter', () => {
    it('allows requests up to max and forwards 429 RATE_LIMITED once exceeded', async () => {
      const app = express();
      app.set('trust proxy', 1);
      app.post('/auth', authRateLimiter, (_req, res) => res.status(200).json({ ok: true }));
      app.use(errorHandler);

      const first = await request(app).post('/auth').set('X-Forwarded-For', '::ffff:203.0.113.10');
      const second = await request(app).post('/auth').set('X-Forwarded-For', '203.0.113.10');
      const third = await request(app).post('/auth').set('X-Forwarded-For', '203.0.113.10');

      expect(first.status).toBe(200);
      expect(second.status).toBe(200);
      expect(third.status).toBe(429);
      expect(third.body.code).toBe('RATE_LIMITED');
    });

    it('authEmailRateLimiter keys by normalized email across rotating IPs', async () => {
      const app = express();
      app.set('trust proxy', 1);
      app.use(express.json());
      app.post('/login', authEmailRateLimiter, (_req, res) =>
        res.status(200).json({ ok: true })
      );
      app.use(errorHandler);

      const r1 = await request(app)
        .post('/login')
        .set('X-Forwarded-For', '198.51.100.1')
        .send({ email: '  Target@Example.com ' });
      const r2 = await request(app)
        .post('/login')
        .set('X-Forwarded-For', '198.51.100.2')
        .send({ email: 'target@example.com' });
      const r3 = await request(app)
        .post('/login')
        .set('X-Forwarded-For', '198.51.100.3')
        .send({ email: 'TARGET@EXAMPLE.COM' });

      expect(r1.status).toBe(200);
      expect(r2.status).toBe(200);
      expect(r3.status).toBe(429);
      expect(r3.body.code).toBe('RATE_LIMITED');
    });

    it('uploadRateLimiter keys by req.user.id and returns 429 RATE_LIMITED when exceeded', async () => {
      const app = express();
      app.use((req, _res, next) => {
        req.user = {
          id: 'upload-user-1',
          email: 'u1@example.com',
          createdAt: '2026-01-01T00:00:00.000Z',
        };
        next();
      });
      app.post('/upload', uploadRateLimiter, (_req, res) =>
        res.status(200).json({ ok: true })
      );
      app.use(errorHandler);

      const u1 = await request(app).post('/upload');
      const u2 = await request(app).post('/upload');
      const u3 = await request(app).post('/upload');

      expect(u1.status).toBe(200);
      expect(u2.status).toBe(200);
      expect(u3.status).toBe(429);
      expect(u3.body.code).toBe('RATE_LIMITED');
    });

    it('chatRateLimiter keys per user ID, isolates tenants, and returns 429 RATE_LIMITED when exceeded', async () => {
      const app = express();
      app.use((req, _res, next) => {
        const headerUser = req.header('x-test-user') ?? 'chat-user-1';
        req.user = {
          id: headerUser,
          email: `${headerUser}@example.com`,
          createdAt: '2026-01-01T00:00:00.000Z',
        };
        next();
      });
      app.post('/chat', chatRateLimiter, (_req, res) =>
        res.status(200).json({ ok: true })
      );
      app.use(errorHandler);

      const c1 = await request(app).post('/chat').set('x-test-user', 'chat-user-1');
      const c2 = await request(app).post('/chat').set('x-test-user', 'chat-user-1');
      const c3 = await request(app).post('/chat').set('x-test-user', 'chat-user-1');
      const otherUser = await request(app)
        .post('/chat')
        .set('x-test-user', 'chat-user-2');

      expect(c1.status).toBe(200);
      expect(c2.status).toBe(200);
      expect(c3.status).toBe(429);
      expect(c3.body.code).toBe('RATE_LIMITED');
      expect(otherUser.status).toBe(200);
    });
  });

  describe('requireAuth (sessionAuth)', () => {
    it('rejects missing or malformed session cookie with 401 AUTH_REQUIRED', async () => {
      for (const cookies of [undefined, {}, { [SESSION_COOKIE_NAME]: 'short-token' }]) {
        const next = vi.fn();
        await requireAuth({ cookies } as unknown as Request, {} as Response, next);
        expect(next).toHaveBeenCalledWith(
          expect.objectContaining({ statusCode: 401, code: 'AUTH_REQUIRED' })
        );
      }
      expect(mockFindActiveUserBySessionHash).not.toHaveBeenCalled();
    });

    it('rejects unknown/expired session with 401 SESSION_INVALID', async () => {
      const rawToken = 'a'.repeat(64);
      mockFindActiveUserBySessionHash.mockResolvedValue(undefined);
      const next = vi.fn();

      await requireAuth(
        { cookies: { [SESSION_COOKIE_NAME]: rawToken } } as unknown as Request,
        {} as Response,
        next
      );

      expect(mockFindActiveUserBySessionHash).toHaveBeenCalledWith(
        hashSessionToken(rawToken)
      );
      expect(next).toHaveBeenCalledWith(
        expect.objectContaining({ statusCode: 401, code: 'SESSION_INVALID' })
      );
    });

    it('attaches req.user and calls next() for valid active session', async () => {
      const rawToken = 'b'.repeat(64);
      const createdAt = new Date('2026-01-01T00:00:00.000Z');
      mockFindActiveUserBySessionHash.mockResolvedValue({
        id: 'user-1',
        email: 'user@example.com',
        created_at: createdAt,
      });

      const req = { cookies: { [SESSION_COOKIE_NAME]: rawToken } } as unknown as Request;
      const next = vi.fn();

      await requireAuth(req, {} as Response, next);

      expect(req.user).toEqual({
        id: 'user-1',
        email: 'user@example.com',
        createdAt: '2026-01-01T00:00:00.000Z',
      });
      expect(next).toHaveBeenCalledWith();
    });
  });
});
