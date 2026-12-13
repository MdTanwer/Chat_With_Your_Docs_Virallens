import path from 'node:path';
import { fileURLToPath } from 'node:url';
import dotenv from 'dotenv';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRootEnv = path.resolve(__dirname, '../../.env');
dotenv.config({ path: repoRootEnv });

process.env.NODE_ENV ??= 'test';
process.env.LOG_LEVEL ??= 'silent';
process.env.DATABASE_URL ??= 'postgresql://app_user:app_user_secret@127.0.0.1:5432/chatdocs';
process.env.ALLOWED_ORIGIN ??= 'http://localhost:3000';
