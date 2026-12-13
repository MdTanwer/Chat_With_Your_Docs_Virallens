import './lib/bootstrap-env.ts';

import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');
const apiDir = path.join(repoRoot, 'apps', 'api');
const tsxCli = path.join(apiDir, 'node_modules', 'tsx', 'dist', 'cli.mjs');

const passthroughArgs = process.argv.slice(2);

function runTsxEval(label: string, scriptName: string): void {
  console.log(`\n>>> Running ${label}...`);
  const scriptPath = path.join(__dirname, scriptName);
  const res = spawnSync(process.execPath, [tsxCli, scriptPath, ...passthroughArgs], {
    cwd: apiDir,
    stdio: 'inherit',
  });
  if (res.status !== 0) {
    process.exit(res.status ?? 1);
  }
}

async function isLlmReachable(baseUrl: string): Promise<boolean> {
  const modelsUrl = `${baseUrl.replace(/\/+$/, '')}/models`;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 1500);
  try {
    const resp = await fetch(modelsUrl, { signal: controller.signal });
    return resp.ok;
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
  }
}

async function main(): Promise<void> {
  runTsxEval('Retrieval & Abstention Eval (eval/run-eval.ts)', 'run-eval.ts');
  runTsxEval('NLI & Layer 1 Verification Eval (eval/verify-nli-eval.ts)', 'verify-nli-eval.ts');

  const llmBaseUrl = process.env.LLM_BASE_URL ?? 'http://127.0.0.1:11434/v1';
  const llmUp = await isLlmReachable(llmBaseUrl);
  if (!llmUp) {
    console.log(
      `\n>>> Skipping Promptfoo live LLM suite (no LLM endpoint reachable at ${llmBaseUrl}).`
    );
    console.log(
      "    Start Ollama with 'pnpm ai:up && pnpm ai:pull' (or 'pnpm dev') to include Promptfoo."
    );
    return;
  }

  console.log('\n>>> Running End-to-End LLM RAG Evaluation (eval/e2e-llm-eval.ts)...');
  runTsxEval('End-to-End LLM RAG Eval (eval/e2e-llm-eval.ts)', 'e2e-llm-eval.ts');

  const isWin = process.platform === 'win32';
  const npxCmd = isWin ? 'npx.cmd' : 'npx';
  const hasPromptfoo =
    spawnSync(npxCmd, ['--no-install', 'promptfoo', '--version'], {
      cwd: repoRoot,
      stdio: 'ignore',
      shell: isWin,
    }).status === 0;

  if (!hasPromptfoo) {
    console.log(
      '\n>>> Skipping Promptfoo CLI (not pre-installed locally; run "pnpm eval:promptfoo" when online).'
    );
    return;
  }

  console.log('\n>>> Running Promptfoo LLM Regression & Red-Team (eval/promptfoo.yaml)...');
  const pf = spawnSync(npxCmd, ['--no-install', 'promptfoo', 'eval', '-c', 'eval/promptfoo.yaml'], {
    cwd: repoRoot,
    stdio: 'inherit',
    shell: isWin,
  });
  if (pf.status !== 0) {
    process.exit(pf.status ?? 1);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
