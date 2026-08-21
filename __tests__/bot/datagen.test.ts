import { describe, expect, it, beforeEach, afterEach } from 'vitest';
import { spawnSync } from 'node:child_process';
import * as fs from 'node:fs';
import * as path from 'node:path';
import * as os from 'node:os';

/**
 * Datagen integration tests.
 *
 * Each test runs the actual `bot/datagen.ts` CLI in a child process
 * against a scratch output file, then asserts on the JSONL contents.
 * We exercise three properties that matter for long-running data
 * collection on a developer's machine:
 *
 *   1. Output is well-formed (valid JSONL, manifest first, exactly one
 *      game_end per game).
 *   2. Resume on a half-written file picks up the missing games and
 *      doesn't duplicate completed ones.
 *   3. A truncated tail (simulating a kill mid-flush) is detected and
 *      ignored without crashing the resume.
 *
 * We deliberately use the smallest workable budget (--budget-ms 50,
 * --games 4) so the suite stays under a few seconds.
 */

const REPO_ROOT = path.resolve(__dirname, '..', '..');
const DATAGEN = path.join(REPO_ROOT, 'bot', 'datagen.ts');

/**
 * Spawn datagen via `node --import tsx/esm`. We deliberately avoid
 * `npx tsx ...`: the tsx CLI opens a unix-domain IPC socket in
 * `$TMPDIR` for its watcher, which sandboxed CI runners (and Cursor's
 * sandbox) refuse to bind. The bare `node --import tsx/esm` form skips
 * that machinery and just registers the loader, which is all we need.
 */
function runDatagen(args: string[]): { stdout: string; stderr: string; code: number } {
  const r = spawnSync('node', ['--import', 'tsx/esm', DATAGEN, ...args], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    env: { ...process.env, NODE_ENV: 'test' },
  });
  return { stdout: r.stdout ?? '', stderr: r.stderr ?? '', code: r.status ?? -1 };
}

interface AnyRecord {
  type: 'manifest' | 'decision' | 'game_end';
  gameId?: number;
  winner?: string | null;
  configHash?: string;
}

function readJsonl(file: string): AnyRecord[] {
  const text = fs.readFileSync(file, 'utf8');
  return text
    .split('\n')
    .filter((l) => l.length > 0)
    .map((l) => JSON.parse(l));
}

function tmpFile(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'blotto-datagen-'));
  return path.join(dir, 'selfplay.jsonl');
}

const COMMON_ARGS = [
  '--difficulty',
  'medium',
  '--budget-ms',
  '50',
  '--exploration-moves',
  '2',
  '--seed',
  '42',
  '--progress-every',
  '999',
  '--max-turns',
  '200',
];

describe('bot/datagen.ts', () => {
  let outFile: string;

  beforeEach(() => {
    outFile = tmpFile();
  });

  afterEach(() => {
    try {
      fs.rmSync(path.dirname(outFile), { recursive: true, force: true });
    } catch {
      // best effort
    }
  });

  it('produces well-formed JSONL with one manifest and one game_end per game', () => {
    const r = runDatagen(['--games', '3', '--out', outFile, ...COMMON_ARGS]);
    expect(r.code, r.stderr).toBe(0);
    const records = readJsonl(outFile);
    expect(records.length).toBeGreaterThan(3);
    expect(records[0].type).toBe('manifest');
    const gameEnds = records.filter((r) => r.type === 'game_end');
    expect(gameEnds).toHaveLength(3);
    const gameIds = gameEnds.map((g) => g.gameId).sort((a, b) => (a ?? 0) - (b ?? 0));
    expect(gameIds).toEqual([0, 1, 2]);
    // Every decision should reference a gameId that has a matching game_end.
    const validIds = new Set(gameIds);
    for (const rec of records) {
      if (rec.type === 'decision') expect(validIds.has(rec.gameId)).toBe(true);
    }
  }, 60_000);

  it('resume: re-running the same command picks up where it left off', () => {
    // First run: 2 games.
    const a = runDatagen(['--games', '2', '--out', outFile, ...COMMON_ARGS]);
    expect(a.code, a.stderr).toBe(0);
    const after2 = readJsonl(outFile);
    const ends2 = after2.filter((r) => r.type === 'game_end').map((r) => r.gameId);
    expect(ends2.sort()).toEqual([0, 1]);

    // Second run: ask for 4 games total. Should add 2 more, not redo 0/1.
    const b = runDatagen(['--games', '4', '--out', outFile, ...COMMON_ARGS]);
    expect(b.code, b.stderr).toBe(0);
    expect(b.stdout).toMatch(/resuming/);
    expect(b.stdout).toMatch(/2 games already complete/);

    const after4 = readJsonl(outFile);
    const ends4 = after4
      .filter((r) => r.type === 'game_end')
      .map((r) => r.gameId)
      .sort((a, b) => (a ?? 0) - (b ?? 0));
    expect(ends4).toEqual([0, 1, 2, 3]);
    // Manifest still appears exactly once.
    const manifests = after4.filter((r) => r.type === 'manifest');
    expect(manifests).toHaveLength(1);
  }, 60_000);

  it('resume: truncated tail line is ignored, affected game replays', () => {
    // First run: 2 complete games.
    const a = runDatagen(['--games', '2', '--out', outFile, ...COMMON_ARGS]);
    expect(a.code, a.stderr).toBe(0);

    // Simulate a crash mid-flush by appending a partial JSON line.
    fs.appendFileSync(outFile, '{"type":"decision","gameId":2,"turn":');

    // Resume: should warn, then continue from gameId=2.
    const b = runDatagen(['--games', '3', '--out', outFile, ...COMMON_ARGS]);
    expect(b.code, b.stderr).toBe(0);
    expect(b.stdout).toMatch(/resuming/);
    const ends = readJsonl(outFile)
      .filter((r) => r.type === 'game_end')
      .map((r) => r.gameId)
      .sort((a, b) => (a ?? 0) - (b ?? 0));
    expect(ends).toEqual([0, 1, 2]);
  }, 60_000);

  it('survives a budget so tight that ISMCTS often cannot complete a single iteration', () => {
    // Regression test for the parallel-shard crash:
    // Under heavy CPU contention (many shards / few cores) the search
    // can occasionally fail to complete one ISMCTS iteration in the
    // budget, in which case it returns `rootStats: []` and a fallback
    // bestMove. The recorder must NOT crash on this — it should play
    // the fallback move, skip writing a JSONL record for that turn,
    // and continue the game.
    //
    // We force the empty-rootStats path deterministically by setting
    // --budget-ms 1, which is shorter than the per-iteration cost of
    // building the public view + computing PUCT priors. Most turns of
    // the resulting game will be "skipped" (played but not recorded).
    const argsWithTinyBudget = [
      '--difficulty',
      'medium',
      '--budget-ms',
      '1',
      '--exploration-moves',
      '5',
      '--seed',
      '42',
      '--progress-every',
      '999',
      '--max-turns',
      '60',
    ];
    const r = runDatagen(['--games', '1', '--out', outFile, ...argsWithTinyBudget]);
    expect(r.code, r.stderr).toBe(0);
    const records = readJsonl(outFile);

    // We still get exactly one manifest and one game_end.
    expect(records.filter((rec) => rec.type === 'manifest')).toHaveLength(1);
    expect(records.filter((rec) => rec.type === 'game_end')).toHaveLength(1);

    // No decision record may have an empty rootVisits array — those
    // would feed a degenerate (all-zero) policy target into training
    // and produce NaN losses in the masked softmax.
    type DecisionRec = AnyRecord & { rootVisits?: { v: number }[] };
    const decisions = records.filter((rec): rec is DecisionRec => rec.type === 'decision');
    for (const d of decisions) {
      expect(d.rootVisits).toBeDefined();
      expect((d.rootVisits ?? []).length).toBeGreaterThan(0);
    }

    // The progress + completion logs should mention skipped turns —
    // both prove the path triggered AND that we surface it for ops.
    expect(r.stdout).toMatch(/skipped/);
  }, 60_000);

  it('--variant category-registry: manifest carries the variant and decisions include registryBurns', () => {
    // End-to-end smoke for the registry variant. We assert three
    // properties that matter for downstream training:
    //   1. The manifest record records `variant: 'category-registry'`.
    //   2. Every decision's state block includes a `registryBurns`
    //      object (even if all counts are zero) — the encoder
    //      conditionally appends an 18-dim tail block when the variant
    //      is registry, so a missing field would silently degrade
    //      to a classic-shaped sample.
    //   3. We get the right number of game_ends. The registry
    //      ruleset's deck-out fallback (registryDeckOutWinner)
    //      means games can end via a different path than classic,
    //      but the launcher must still emit one game_end per game.
    //
    // Timeout: 180s (was 90s). The registry claim-check path is
    // somewhat heavier than classic because the engine has to
    // probe every category for structural eligibility; under
    // sandboxed CPU contention the 2-game self-play comfortably
    // fits in 90s on bare metal but creeps past on shared
    // infrastructure. The bot's own claim-action enumerator
    // already short-circuits partial-side claims (full-side only)
    // so we can't trim much more without affecting variant
    // semantics. Treating this as an environment-variance allowance
    // rather than a perf regression.
    const r = runDatagen([
      '--games', '2',
      '--variant', 'category-registry',
      '--out', outFile,
      ...COMMON_ARGS,
    ]);
    expect(r.code, r.stderr).toBe(0);
    const records = readJsonl(outFile) as (AnyRecord & {
      variant?: string;
      state?: { registryBurns?: { me: Record<string, number>; opp: Record<string, number> } };
    })[];

    const manifest = records.find((rec) => rec.type === 'manifest');
    expect(manifest).toBeDefined();
    expect(manifest!.variant).toBe('category-registry');

    expect(records.filter((rec) => rec.type === 'game_end')).toHaveLength(2);

    const decisions = records.filter((rec) => rec.type === 'decision');
    expect(decisions.length).toBeGreaterThan(0);
    for (const d of decisions) {
      expect(d.state).toBeDefined();
      expect(d.state!.registryBurns).toBeDefined();
      // Both sides present, even if empty (the encoder reads `me`/`opp`
      // unconditionally and uses 0 for missing categories).
      expect(d.state!.registryBurns!.me).toBeDefined();
      expect(d.state!.registryBurns!.opp).toBeDefined();
    }
  }, 180_000);

  it('--variant: resuming with a different variant is rejected as a manifest mismatch', () => {
    // First run: classic.
    const a = runDatagen(['--games', '1', '--out', outFile, ...COMMON_ARGS]);
    expect(a.code, a.stderr).toBe(0);

    // Resume against the same file but with a different variant.
    // The variant is folded into the configHash, so this surfaces as
    // a manifest mismatch (exit code 3).
    const b = runDatagen([
      '--games', '2',
      '--variant', 'category-registry',
      '--out', outFile,
      ...COMMON_ARGS,
    ]);
    expect(b.code).toBe(3);
    expect(b.stderr).toMatch(/manifest mismatch/);
  }, 90_000);

  it('config mismatch is rejected without --force', () => {
    const a = runDatagen(['--games', '1', '--out', outFile, ...COMMON_ARGS]);
    expect(a.code, a.stderr).toBe(0);

    // Same file, different budget — manifest hashes will differ.
    const argsWithDifferentBudget = [
      '--difficulty',
      'medium',
      '--budget-ms',
      '120',
      '--exploration-moves',
      '2',
      '--seed',
      '42',
      '--progress-every',
      '999',
      '--max-turns',
      '200',
    ];
    const b = runDatagen(['--games', '2', '--out', outFile, ...argsWithDifferentBudget]);
    expect(b.code).toBe(3);
    expect(b.stderr).toMatch(/manifest mismatch/);
  }, 60_000);
});
