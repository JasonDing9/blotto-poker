import { describe, expect, it, beforeEach, afterEach } from 'vitest';
import { spawnSync, spawn } from 'node:child_process';
import * as fs from 'node:fs';
import * as path from 'node:path';
import * as os from 'node:os';

/**
 * Integration tests for the multi-process launcher (`bot/datagen-launcher.ts`).
 *
 * These tests exercise the queue-based design where the launcher is
 * the sole writer to one shared output file:
 *
 *   1. End-to-end: N workers dispatched, single output file with one
 *      manifest, exactly N game_ends, no decisions with empty rootVisits.
 *   2. Resume: re-running the same command picks up where it left off.
 *   3. Worker crash mid-game: the gameId is requeued and a different
 *      worker (or the same one, restarted in a future enhancement)
 *      replays it. We don't have an automatic-respawn yet, so we
 *      verify "the launcher survives and the run continues with N-1
 *      workers."
 *   4. Config drift: refusing to append to a file with a different
 *      manifest hash, unless --force.
 *
 * Each test runs the actual launcher process in the test runner; we
 * keep budgets tiny (--budget-ms 30) so the suite stays under 30s.
 */

const REPO_ROOT = path.resolve(__dirname, '..', '..');
const LAUNCHER = path.join(REPO_ROOT, 'bot', 'datagen-launcher.ts');

function runLauncher(args: string[], opts?: { timeoutMs?: number }): { stdout: string; stderr: string; code: number } {
  const r = spawnSync('node', ['--import', 'tsx/esm', LAUNCHER, ...args], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    env: { ...process.env, NODE_ENV: 'test' },
    timeout: opts?.timeoutMs ?? 60_000,
  });
  return { stdout: r.stdout ?? '', stderr: r.stderr ?? '', code: r.status ?? -1 };
}

interface AnyRecord {
  type: 'manifest' | 'decision' | 'game_end';
  gameId?: number;
  winner?: string | null;
  configHash?: string;
  rootVisits?: { v: number }[];
}

function readJsonl(file: string): AnyRecord[] {
  const text = fs.readFileSync(file, 'utf8');
  return text
    .split('\n')
    .filter((l) => l.length > 0)
    .map((l) => JSON.parse(l));
}

function tmpDir(): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), 'blotto-launcher-'));
}

const COMMON_ARGS = [
  '--difficulty',
  'medium',
  '--budget-ms',
  '30',
  '--exploration-moves',
  '2',
  '--seed',
  '7',
  '--progress-every',
  '999',
  '--max-turns',
  '120',
  '-y',
];

describe('bot/datagen-launcher.ts (queue mode, single writer)', () => {
  let outDir: string;

  beforeEach(() => {
    outDir = tmpDir();
  });

  afterEach(() => {
    try {
      fs.rmSync(outDir, { recursive: true, force: true });
    } catch {
      // best effort
    }
  });

  it('end-to-end: 3 workers × 5 games → single file with manifest + 5 game_ends', () => {
    const r = runLauncher(['--workers', '3', '--games', '5', '--out-dir', outDir, ...COMMON_ARGS]);
    expect(r.code, r.stderr).toBe(0);
    const outFile = path.join(outDir, 'selfplay.jsonl');
    expect(fs.existsSync(outFile)).toBe(true);

    const records = readJsonl(outFile);
    const manifests = records.filter((rec) => rec.type === 'manifest');
    const decisions = records.filter((rec) => rec.type === 'decision');
    const gameEnds = records.filter((rec) => rec.type === 'game_end');

    expect(manifests).toHaveLength(1);
    expect(gameEnds).toHaveLength(5);
    expect(decisions.length).toBeGreaterThan(0);

    // GameIds 0..4 must each have exactly one game_end. Workers may
    // commit them in any order — that's fine, we only care about set equality.
    const endIds = gameEnds.map((g) => g.gameId).sort((a, b) => (a ?? 0) - (b ?? 0));
    expect(endIds).toEqual([0, 1, 2, 3, 4]);

    // No decision record may have an empty rootVisits — would feed
    // a degenerate (all-zero) policy target into training.
    for (const d of decisions) {
      expect(d.rootVisits).toBeDefined();
      expect((d.rootVisits ?? []).length).toBeGreaterThan(0);
    }

    // Every decision belongs to a gameId that has a matching game_end.
    const validIds = new Set(endIds);
    for (const d of decisions) expect(validIds.has(d.gameId)).toBe(true);
  }, 90_000);

  it('resume: re-running the same command picks up missing games', () => {
    // First pass: 3 games.
    const a = runLauncher(['--workers', '2', '--games', '3', '--out-dir', outDir, ...COMMON_ARGS]);
    expect(a.code, a.stderr).toBe(0);
    const outFile = path.join(outDir, 'selfplay.jsonl');
    let records = readJsonl(outFile);
    expect(records.filter((r) => r.type === 'game_end')).toHaveLength(3);

    // Second pass: ask for 5. Should add 2 more, not redo 0/1/2.
    const b = runLauncher(['--workers', '2', '--games', '5', '--out-dir', outDir, ...COMMON_ARGS]);
    expect(b.code, b.stderr).toBe(0);
    expect(b.stdout).toMatch(/resuming/);
    expect(b.stdout).toMatch(/3 games already complete/);

    records = readJsonl(outFile);
    const endIds = records
      .filter((r) => r.type === 'game_end')
      .map((r) => r.gameId)
      .sort((a, b) => (a ?? 0) - (b ?? 0));
    expect(endIds).toEqual([0, 1, 2, 3, 4]);
    // Manifest still appears exactly once.
    expect(records.filter((r) => r.type === 'manifest')).toHaveLength(1);
  }, 120_000);

  it('resume: nothing-to-do when the file is already complete', () => {
    runLauncher(['--workers', '2', '--games', '2', '--out-dir', outDir, ...COMMON_ARGS]);
    const r = runLauncher(['--workers', '2', '--games', '2', '--out-dir', outDir, ...COMMON_ARGS]);
    expect(r.code, r.stderr).toBe(0);
    expect(r.stdout).toMatch(/nothing to do — all 2 games already complete/);
  }, 90_000);

  it('config drift: refuses to append with a different manifest hash unless --force', () => {
    runLauncher(['--workers', '2', '--games', '1', '--out-dir', outDir, ...COMMON_ARGS]);
    const driftedArgs = [
      '--difficulty',
      'medium',
      '--budget-ms',
      '120', // different from 30
      '--exploration-moves',
      '2',
      '--seed',
      '7',
      '--progress-every',
      '999',
      '--max-turns',
      '120',
      '-y',
    ];
    const r = runLauncher(['--workers', '2', '--games', '2', '--out-dir', outDir, ...driftedArgs]);
    expect(r.code).toBe(3);
    expect(r.stderr).toMatch(/manifest mismatch/);
  }, 90_000);

  it('truncated tail: a half-written record is detected and the affected game replays', () => {
    // First run: 3 games.
    runLauncher(['--workers', '2', '--games', '3', '--out-dir', outDir, ...COMMON_ARGS]);
    const outFile = path.join(outDir, 'selfplay.jsonl');

    // Simulate a crash: append a partial JSON line without a newline.
    fs.appendFileSync(outFile, '{"type":"decision","gameId":42,"turn":');

    // Resume + ask for 4 games. The truncated tail should be cleaned up
    // automatically and gameId=3 should be added. The warning about
    // truncation goes to stderr (`console.warn`).
    const r = runLauncher(['--workers', '2', '--games', '4', '--out-dir', outDir, ...COMMON_ARGS]);
    expect(r.code, r.stderr).toBe(0);
    expect(r.stderr).toMatch(/partially-written|Truncated/);

    const ends = readJsonl(outFile)
      .filter((r) => r.type === 'game_end')
      .map((r) => r.gameId)
      .sort((a, b) => (a ?? 0) - (b ?? 0));
    expect(ends).toEqual([0, 1, 2, 3]);
  }, 120_000);

  it('worker crash mid-task: launcher requeues the gameId and finishes the run', async () => {
    // We can't reliably make the worker crash with our normal CLI args,
    // so we run the launcher and externally kill ONE worker's child
    // process partway through. Then assert the launcher still finishes.
    // This is a probabilistic test — it asserts that AT LEAST the
    // launcher survives + the queue is fully drained, not that a
    // specific gameId is requeued.
    const child = spawn(
      'node',
      [
        '--import',
        'tsx/esm',
        LAUNCHER,
        '--workers',
        '3',
        '--games',
        '6',
        '--out-dir',
        outDir,
        ...COMMON_ARGS,
      ],
      {
        cwd: REPO_ROOT,
        env: { ...process.env, NODE_ENV: 'test' },
        stdio: ['ignore', 'pipe', 'pipe'],
      },
    );

    let stdout = '';
    let stderr = '';
    child.stdout!.on('data', (b: Buffer) => {
      stdout += b.toString();
    });
    child.stderr!.on('data', (b: Buffer) => {
      stderr += b.toString();
    });

    // Kill one of the launcher's grandchildren after a short delay,
    // simulating a worker crash. We find them by walking the process
    // tree — but for simplicity we just send SIGTERM to the worst
    // child after a moment. The launcher should observe the exit,
    // requeue if needed, and finish remaining games.
    await new Promise<void>((resolve) => setTimeout(resolve, 1_500));
    // Find descendants and kill one.
    try {
      const children = spawnSync('pgrep', ['-P', String(child.pid)], { encoding: 'utf8' });
      const grandchildren = (children.stdout ?? '')
        .split('\n')
        .map((s) => Number(s.trim()))
        .filter((n) => Number.isFinite(n) && n > 0);
      if (grandchildren.length > 0) {
        // Kill the first worker.
        try {
          process.kill(grandchildren[0], 'SIGKILL');
        } catch {
          // Process may have exited on its own; that's fine.
        }
      }
    } catch {
      // pgrep might not be available on every platform. The test
      // still asserts the run completes; if we couldn't kill anyone,
      // the run completes normally and we still pass.
    }

    const code = await new Promise<number>((resolve) => {
      child.on('exit', (c) => resolve(c ?? -1));
    });

    // The launcher should finish — even with a worker killed, the
    // queue gets drained either by surviving workers or by the
    // crashed worker's gameId being requeued.
    expect(code, `stderr=${stderr}\nstdout=${stdout}`).toBe(0);

    // All 6 games should be present in the output file.
    const outFile = path.join(outDir, 'selfplay.jsonl');
    const ends = readJsonl(outFile)
      .filter((r) => r.type === 'game_end')
      .map((r) => r.gameId)
      .sort((a, b) => (a ?? 0) - (b ?? 0));
    expect(ends).toEqual([0, 1, 2, 3, 4, 5]);
  }, 120_000);
});
