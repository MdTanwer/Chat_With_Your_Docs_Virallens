import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const webRoot = path.resolve(__dirname, '..');
const publicDir = path.join(webRoot, 'public');
const targetPath = path.join(publicDir, 'pdf.worker.min.mjs');
const sourcePath = require.resolve('pdfjs-dist/build/pdf.worker.min.mjs');

fs.mkdirSync(publicDir, { recursive: true });
fs.copyFileSync(sourcePath, targetPath);
