import { EventEmitter } from 'node:events';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

class MockWorker extends EventEmitter {
  readonly url: URL;
  readonly options: Record<string, unknown>;
  postMessage = vi.fn();
  terminate = vi.fn().mockResolvedValue(0);

  constructor(url: URL, options: Record<string, unknown>) {
    super();
    this.url = url;
    this.options = options;
    spawnedWorkers.push(this);
  }
}

const { spawnedWorkers, mockEnv, mockLogger } = vi.hoisted(() => ({
  spawnedWorkers: [] as MockWorker[],
  mockEnv: {
    ONNX_POOL_SIZE: 2,
    ONNX_INTRA_OP_THREADS: 2,
    EMBEDDING_MODEL: 'Xenova/bge-base-en-v1.5',
    RERANKER_MODEL: 'Xenova/bge-reranker-base',
    NLI_MODEL_ID: 'Xenova/nli-deberta-v3-small',
    HF_CACHE_DIR: '/tmp/hf-cache',
  },
  mockLogger: { info: vi.fn(), warn: vi.fn(), error: vi.fn() },
}));

vi.mock('node:worker_threads', () => ({
  Worker: MockWorker,
}));
vi.mock('../../config/env.ts', () => ({ env: mockEnv }));
vi.mock('../../config/logger.ts', () => ({ logger: mockLogger }));

describe('services/onnx-pool unit tests', () => {
  beforeEach(() => {
    vi.resetModules();
    spawnedWorkers.length = 0;
    vi.clearAllMocks();
    mockEnv.ONNX_POOL_SIZE = 2;
    mockEnv.ONNX_INTRA_OP_THREADS = 2;
  });

  afterEach(async () => {
    const { shutdownOnnxPool } = await import('../../services/onnx-pool.ts');
    await shutdownOnnxPool().catch(() => undefined);
  });

  it('short-circuits empty arrays without spawning worker threads', async () => {
    const { runEmbed, runNli, runRerank } = await import(
      '../../services/onnx-pool.ts'
    );

    expect(await runEmbed([])).toEqual([]);
    expect(await runRerank('query', [])).toEqual([]);
    expect(await runNli([])).toEqual([]);
    expect(spawnedWorkers).toHaveLength(0);
  });

  it('caps workers at ONNX_POOL_SIZE, passes thread env/workerData, and drains queued tasks', async () => {
    const { runEmbed, runNli, runRerank } = await import(
      '../../services/onnx-pool.ts'
    );

    const p1 = runEmbed(['a']);
    const p2 = runRerank('q', ['b']);
    const p3 = runNli([{ premise: 'p', hypothesis: 'h' }]);

    // Pool size is 2 so 3rd task stays queued until one finishes
    expect(spawnedWorkers).toHaveLength(2);
    const [w1, w2] = spawnedWorkers;
    expect(w1?.options.env).toEqual(
      expect.objectContaining({
        ORT_NUM_THREADS: '2',
        OMP_NUM_THREADS: '2',
        OMP_WAIT_POLICY: 'PASSIVE',
      })
    );
    expect(w1?.options.workerData).toEqual({
      embeddingModel: 'Xenova/bge-base-en-v1.5',
      rerankerModel: 'Xenova/bge-reranker-base',
      nliModel: 'Xenova/nli-deberta-v3-small',
      intraOpThreads: 2,
      cacheDir: '/tmp/hf-cache',
    });

    const msg1 = w1!.postMessage.mock.calls[0]?.[0] as { id: number; task: string };
    const msg2 = w2!.postMessage.mock.calls[0]?.[0] as { id: number; task: string };
    expect(msg1.task).toBe('embed');
    expect(msg2.task).toBe('rerank');

    // Finish task 1 -> slot 1 frees up and dispatches queued task 3
    w1!.emit('message', { id: msg1.id, ok: true, result: [[0.1, 0.2]] });
    expect(await p1).toEqual([[0.1, 0.2]]);
    expect(w1!.postMessage).toHaveBeenCalledTimes(2);

    const msg3 = w1!.postMessage.mock.calls[1]?.[0] as { id: number; task: string };
    expect(msg3.task).toBe('nli');

    w2!.emit('message', { id: msg2.id, ok: true, result: [0.91] });
    w1!.emit('message', {
      id: msg3.id,
      ok: true,
      result: [{ entailment: 0.9, contradiction: 0.05, neutral: 0.05 }],
    });

    expect(await p2).toEqual([0.91]);
    expect(await p3).toEqual([
      { entailment: 0.9, contradiction: 0.05, neutral: 0.05 },
    ]);
  });

  it('rejects failed worker message errors without killing the slot and recovers from worker crash events', async () => {
    mockEnv.ONNX_POOL_SIZE = 1;
    const { runEmbed } = await import('../../services/onnx-pool.ts');

    const failMsgPromise = runEmbed(['bad']);
    const queuedPromise = runEmbed(['good']);

    expect(spawnedWorkers).toHaveLength(1);
    const w1 = spawnedWorkers[0]!;
    const msg1 = w1.postMessage.mock.calls[0]?.[0] as { id: number };
    w1.emit('message', { id: msg1.id, ok: false, error: 'ONNX runtime failure' });

    await expect(failMsgPromise).rejects.toThrow('ONNX runtime failure');
    // Same healthy worker handles the next queued task
    expect(spawnedWorkers).toHaveLength(1);
    const msg2 = w1.postMessage.mock.calls[1]?.[0] as { id: number };
    expect(msg2).toBeDefined();

    // Now simulate a fatal worker thread error while msg2 is in-flight and msg3 is queued
    const afterCrashPromise = runEmbed(['after-crash']);
    w1.emit('error', new Error('Worker thread crashed'));

    await expect(queuedPromise).rejects.toThrow('Worker thread crashed');
    expect(mockLogger.error).toHaveBeenCalled();

    // Dead slot removed and replacement worker spawned to run afterCrashPromise
    expect(spawnedWorkers).toHaveLength(2);
    const w2 = spawnedWorkers[1]!;
    const msg3 = w2.postMessage.mock.calls[0]?.[0] as { id: number };
    w2.emit('message', { id: msg3.id, ok: true, result: [[0.5]] });
    expect(await afterCrashPromise).toEqual([[0.5]]);
  });

  it('shutdownOnnxPool rejects queued tasks, terminates workers, and blocks new work', async () => {
    mockEnv.ONNX_POOL_SIZE = 1;
    const { runEmbed, runRerank, shutdownOnnxPool } = await import(
      '../../services/onnx-pool.ts'
    );

    void runEmbed(['active']).catch(() => undefined);
    const queuedPromise = runRerank('q', ['queued']);
    const [w1] = spawnedWorkers;

    await shutdownOnnxPool();

    await expect(queuedPromise).rejects.toThrow('ONNX worker pool shut down');
    expect(w1?.terminate).toHaveBeenCalledTimes(1);
    await expect(runEmbed(['new'])).rejects.toThrow(
      'ONNX worker pool is shutting down'
    );
  });
});
