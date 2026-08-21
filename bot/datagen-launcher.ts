/**
 * Multi-process self-play data generator (dynamic queue + single writer).
 *
 * Spawns N `bot/datagen-worker.ts` IPC workers and feeds them gameIds
 * from a shared FIFO queue. Each worker:
 *
 *   1. Receives an `init` message with the BotConfig + run params.
 *   2. Sends `ready` once.
 *   3. Receives one `task { gameId }` at a time, plays the game,
 *      sends back `result { gameId, records[], stats }`.
 *   4. Repeats until the launcher sends `done`, then exits cleanly.
 *
 * The launcher is the SOLE WRITER to the output file. Every game's
 * records arrive over IPC, are committed to disk in a single
 * `appendFileSync` call, then the launcher hands the worker its next
 * task. Two games physically cannot interleave on disk because there's
 * exactly one process writing.
 *
 * Why dynamic queue rather than static sharding?
 *
 *   - **No long tail.** A slow worker doesn't drag out wall time;
 *     fast workers naturally pick up more games. The cluster finishes
 *     within ~one game's worth of each other instead of one shard's.
 *
 *   - **Failed-worker recovery is automatic.** If a worker crashes
 *     mid-task, the launcher requeues that gameId for whichever worker
 *     asks for work next. No retry loop, no per-shard scheduling.
 *
 *   - **One output file, easy to inspect.** Trains directly off of
 *     `selfplay.jsonl` — no per-shard glob, no merge step. The
 *     training script's `iter_decisions_with_outcome([path])` call
 *     just takes a single file.
 *
 * Resume: same as the standalone CLI. The output file's manifest line
 * pins the BotConfig; on restart we scan for completed game_ends, skip
 * those gameIds in the queue, and pick up where we left off.
 *
 * Run:
 *
 *   npx tsx bot/datagen-launcher.ts \
 *     --workers 40 --games 300000 \
 *     --out-dir bot/data/gen0 --difficulty medium --budget-ms 200
 *
 * Output: `bot/data/gen0/selfplay.jsonl` (single file).
 */
import { spawn, type ChildProcess } from 'node:child_process';
import * as os from 'node:os';
import * as path from 'node:path';
import * as fs from 'node:fs';
import * as readline from 'node:readline';
import { fileURLToPath } from 'node:url';
import type { GameVariant } from '../game/types.ts';
import type { BotConfig, BotDifficulty } from './types.ts';
import { PRESETS } from './types.ts';
import {
  type AnyRecord,
  type ManifestRecord,
  type NnFingerprint,
  configHash,
  scanForResume,
} from './datagen-core.ts';

/** Self-play actor mode. `heuristic` (default) preserves the gen0
 *  behaviour: the worker plays both sides with the heuristic-driven
 *  ISMCTS bot. The `nn-*` modes mirror `bot/tournament.ts`'s naming
 *  exactly so the same actor that won evaluation tournaments is the
 *  one driving self-play. `nn-full` is the strongest configuration
 *  and the recommended choice for AlphaZero-style data generation. */
type ActorMode =
  | 'heuristic'
  | 'nn'
  | 'nn-policy-only'
  | 'nn-value-only'
  | 'nn-rollout'
  | 'nn-full';

const NN_MODES: readonly ActorMode[] = [
  'nn',
  'nn-policy-only',
  'nn-value-only',
  'nn-rollout',
  'nn-full',
];

interface LauncherArgs {
  workers: number;
  games: number;
  outDir: string;
  outFile: string;
  difficulty: BotDifficulty;
  budgetMs?: number;
  explorationMoves: number;
  baseSeed: number;
  progressEvery: number;
  maxTurns: number;
  force: boolean;
  yes: boolean;
  variant: GameVariant;
  mode: ActorMode;
  /** Resolved absolute path of the NN weights JSON sidecar. Required
   *  when `mode` is any of the `nn-*` variants; ignored otherwise. */
  nnWeightsPath?: string;
  nnBackend: 'pure-ts' | 'ort';
  /** Optional override for `nnValueBlend`; when undefined the value
   *  is derived from `mode` to match `tournament.ts`'s defaults. */
  nnValueBlendOverride?: number;
}

function parseArgs(argv: string[]): LauncherArgs {
  const cpu = os.availableParallelism?.() ?? os.cpus().length;
  const defaultWorkers = Math.max(1, Math.min(12, cpu - 2));

  let workers = defaultWorkers;
  let games = 10_000;
  let outDir = 'bot/data/gen0';
  let outFile: string | null = null;
  let difficulty: BotDifficulty = 'medium';
  let budgetMs: number | undefined;
  let explorationMoves = 15;
  let baseSeed = 1;
  let progressEvery = 100;
  let maxTurns = 400;
  let force = false;
  let yes = false;
  let variant: GameVariant = 'classic';
  let mode: ActorMode = 'heuristic';
  let nnWeightsPath: string | undefined;
  let nnBackend: 'pure-ts' | 'ort' = 'ort';
  let nnValueBlendOverride: number | undefined;

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--workers') workers = Number(argv[++i]) || workers;
    else if (a === '--games') games = Number(argv[++i]) || games;
    else if (a === '--out-dir') outDir = argv[++i] ?? outDir;
    else if (a === '--out') outFile = argv[++i] ?? outFile;
    else if (a === '--difficulty') {
      const d = argv[++i];
      if (d === 'easy' || d === 'medium' || d === 'hard') difficulty = d;
      else throw new Error(`unknown difficulty ${d}`);
    } else if (a === '--budget-ms') budgetMs = Number(argv[++i]) || budgetMs;
    else if (a === '--exploration-moves')
      explorationMoves = Number(argv[++i]) || explorationMoves;
    else if (a === '--seed') baseSeed = Number(argv[++i]) || baseSeed;
    else if (a === '--progress-every')
      progressEvery = Number(argv[++i]) || progressEvery;
    else if (a === '--max-turns') maxTurns = Number(argv[++i]) || maxTurns;
    else if (a === '--force') force = true;
    else if (a === '--yes' || a === '-y') yes = true;
    else if (a === '--variant') {
      const v = argv[++i];
      if (v === 'classic' || v === 'category-registry') variant = v;
      else throw new Error(`unknown variant ${v}`);
    } else if (a === '--mode') {
      const m = argv[++i];
      if (
        m === 'heuristic' ||
        m === 'nn' ||
        m === 'nn-policy-only' ||
        m === 'nn-value-only' ||
        m === 'nn-rollout' ||
        m === 'nn-full'
      ) {
        mode = m;
      } else {
        throw new Error(
          `unknown --mode ${m} (valid: heuristic, nn, nn-policy-only, ` +
            `nn-value-only, nn-rollout, nn-full)`,
        );
      }
    } else if (a === '--nn-weights') nnWeightsPath = argv[++i];
    else if (a === '--nn-backend') {
      const b = argv[++i];
      if (b === 'pure-ts' || b === 'ort') nnBackend = b;
      else throw new Error(`unknown --nn-backend ${b} (use pure-ts or ort)`);
    } else if (a === '--nn-value-blend') {
      const v = Number(argv[++i]);
      if (Number.isFinite(v) && v >= 0 && v <= 1) nnValueBlendOverride = v;
      else throw new Error(`--nn-value-blend must be in [0, 1], got ${argv[i]}`);
    } else if (a === '--help' || a === '-h') {
      printHelp();
      process.exit(0);
    } else {
      console.error(`unknown arg: ${a}`);
      process.exit(2);
    }
  }
  if (NN_MODES.includes(mode) && !nnWeightsPath) {
    throw new Error(
      `--mode ${mode} requires --nn-weights <path>. Export a model with ` +
        `bot/training/export.py first (you'll get a JSON sidecar plus an ` +
        `.onnx alongside it).`,
    );
  }
  if (mode === 'heuristic' && nnWeightsPath !== undefined) {
    throw new Error(
      `--nn-weights provided but --mode is heuristic. Pass --mode nn-full ` +
        `(or another nn-* mode) to actually use the weights.`,
    );
  }
  // Resolve to an absolute path before hashing so a relative
  // `bot/data/...` path produces the same hash regardless of which
  // directory the launcher was invoked from.
  const resolvedNnWeightsPath = nnWeightsPath
    ? path.resolve(nnWeightsPath)
    : undefined;
  return {
    workers,
    games,
    outDir,
    outFile: outFile ?? path.join(outDir, 'selfplay.jsonl'),
    difficulty,
    budgetMs,
    explorationMoves,
    baseSeed,
    progressEvery,
    maxTurns,
    force,
    yes,
    variant,
    mode,
    nnWeightsPath: resolvedNnWeightsPath,
    nnBackend,
    nnValueBlendOverride,
  };
}

function printHelp(): void {
  // eslint-disable-next-line no-console
  console.log(
    [
      'Multi-process self-play data generator (dynamic queue, single output file).',
      '',
      'Usage: npx tsx bot/datagen-launcher.ts [options]',
      '',
      'Options:',
      '  --workers N            number of parallel workers (default: cores-2, capped at 12)',
      '  --games N              total games to generate (default 10000)',
      '  --out-dir DIR          where the output file is written (default bot/data/gen0)',
      '  --out FILE             explicit output path (overrides --out-dir, default <out-dir>/selfplay.jsonl)',
      "  --difficulty LEVEL     'easy' | 'medium' | 'hard' (default medium)",
      '  --budget-ms N          per-decision budget passed to each worker (default: difficulty preset)',
      '  --exploration-moves N  passed through to playOneGame (default 15)',
      '  --seed N               base seed; gameSeed = mix(baseSeed, gameId) (default 1)',
      '  --progress-every N     log progress every N completed games (default 100)',
      '  --max-turns N          per-game safety cap (default 400)',
      "  --variant V            'classic' | 'category-registry' (default classic)",
      "  --mode MODE            self-play actor: 'heuristic' (default), 'nn',",
      "                         'nn-policy-only', 'nn-value-only', 'nn-rollout', 'nn-full'.",
      '                         The nn-* modes require --nn-weights.',
      '  --nn-weights PATH      JSON sidecar produced by bot/training/export.py',
      '                         (the matching .onnx must live alongside it).',
      "  --nn-backend B         'pure-ts' | 'ort' (default ort, ~10× faster).",
      '  --nn-value-blend X     override default value blend in [0, 1]; defaults',
      '                         per mode follow tournament.ts (1.0 for nn-full,',
      '                         1.0 for nn-value-only, 0.5 for plain nn, else 0).',
      '  --force                overwrite-mismatched-manifest (resume safety bypass)',
      '  --yes / -y             skip the size estimate confirmation',
      '',
      'Output: bot/data/<DIR>/selfplay.jsonl (a single file, manifest first,',
      'then decision + game_end records in commit order). Re-running the same',
      'command resumes from completed games.',
    ].join('\n'),
  );
}

function fmtBytes(n: number): string {
  if (n < 1024) return `${n}B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)}KB`;
  if (n < 1024 * 1024 * 1024) return `${(n / 1024 / 1024).toFixed(1)}MB`;
  return `${(n / 1024 / 1024 / 1024).toFixed(2)}GB`;
}

function fmtSeconds(s: number): string {
  if (s < 60) return `${s.toFixed(0)}s`;
  if (s < 3600) return `${(s / 60).toFixed(1)}m`;
  if (s < 86400) return `${(s / 3600).toFixed(1)}h`;
  return `${(s / 86400).toFixed(1)}d`;
}

// ---------------------------------------------------------------------------
// Worker management
// ---------------------------------------------------------------------------

interface Worker {
  id: number;
  child: ChildProcess;
  /** Game currently being played by this worker, or null if idle. The
   *  launcher uses this to requeue the gameId if the worker dies. */
  inFlight: number | null;
  /** True once the worker has sent us the `ready` message. New tasks
   *  may only be dispatched after that. */
  ready: boolean;
  /** True once we've seen the worker exit; it will not get more
   *  tasks. */
  exited: boolean;
}

interface ResultPayload {
  gameId: number;
  records: AnyRecord[];
  stats: {
    durationMs: number;
    winner: 'P1' | 'P2' | 'Draw' | null;
    turns: number;
    skippedTurns: number;
    decisions: number;
    iterations: number;
    decisionMs: number;
  };
}

/** Convert the resolved actor mode into the BotConfig flag triple
 *  (`useNnPolicy` / `nnRolloutPolicy` / `nnValueBlend`). Mirrors the
 *  switch in `tournament.ts:464-489` so the self-play actor and the
 *  tournament evaluator are byte-identical for the same `--mode`. */
function applyActorMode(config: BotConfig, args: LauncherArgs): BotConfig {
  if (args.mode === 'heuristic') return config;
  const useNnPolicy =
    args.mode === 'nn' || args.mode === 'nn-policy-only' || args.mode === 'nn-full';
  const blendDefault = (() => {
    switch (args.mode) {
      case 'nn-value-only':
      case 'nn-full':
        return 1.0;
      case 'nn':
        return 0.5;
      default:
        return 0;
    }
  })();
  const nnValueBlend = args.nnValueBlendOverride ?? blendDefault;
  const nnRolloutPolicy = args.mode === 'nn-rollout' || args.mode === 'nn-full';
  return {
    ...config,
    useNnPolicy,
    nnValueBlend,
    nnRolloutPolicy,
  };
}

function spawnWorker(args: LauncherArgs, config: BotConfig, id: number): Worker {
  const here = path.dirname(fileURLToPath(import.meta.url));
  const workerScript = path.join(here, 'datagen-worker.ts');
  const child = spawn(
    process.execPath,
    ['--import', 'tsx/esm', workerScript],
    {
      // stdin: piped (we send tasks)
      // stdout: piped (we read results)
      // stderr: inherited (worker logs surface in our terminal)
      stdio: ['pipe', 'pipe', 'inherit'],
      env: process.env,
    },
  );

  const w: Worker = {
    id,
    child,
    inFlight: null,
    ready: false,
    exited: false,
  };

  // Send the init message. The worker will reply with 'ready' once it
  // has parsed our config; we don't dispatch tasks until then.
  // For nn-* modes we hand the worker the resolved sidecar path so each
  // worker loads its own ORT / pure-ts backend; the launcher never
  // touches the model itself.
  const initMsg = {
    type: 'init',
    config,
    explorationMoves: args.explorationMoves,
    baseSeed: args.baseSeed,
    maxTurns: args.maxTurns,
    workerId: id,
    variant: args.variant,
    nnConfig: args.nnWeightsPath
      ? { weightsPath: args.nnWeightsPath, backend: args.nnBackend }
      : undefined,
  };
  child.stdin?.write(JSON.stringify(initMsg) + '\n');

  return w;
}

function sendTask(w: Worker, gameId: number): boolean {
  if (w.exited || !w.child.stdin || w.child.stdin.destroyed) return false;
  w.inFlight = gameId;
  w.child.stdin.write(JSON.stringify({ type: 'task', gameId }) + '\n');
  return true;
}

function sendDone(w: Worker): void {
  if (w.exited || !w.child.stdin || w.child.stdin.destroyed) return;
  w.child.stdin.write(JSON.stringify({ type: 'done' }) + '\n');
  w.child.stdin.end();
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  fs.mkdirSync(args.outDir, { recursive: true });
  fs.mkdirSync(path.dirname(args.outFile), { recursive: true });

  const cpu = os.availableParallelism?.() ?? os.cpus().length;
  const preset = PRESETS[args.difficulty];
  const baseConfig: BotConfig = {
    ...preset,
    budgetMs: args.budgetMs ?? preset.budgetMs,
  };
  const config = applyActorMode(baseConfig, args);
  const nnFingerprint: NnFingerprint | undefined = args.nnWeightsPath
    ? { weightsPath: args.nnWeightsPath, backend: args.nnBackend }
    : undefined;
  const ch = configHash(
    config,
    args.explorationMoves,
    args.baseSeed,
    args.variant,
    nnFingerprint,
  );

  console.log('plan:');
  console.log(`  workers:           ${args.workers}  (machine reports ${cpu} hardware threads)`);
  console.log(`  total games:       ${args.games}`);
  console.log(`  out file:          ${args.outFile}`);
  console.log(`  difficulty:        ${args.difficulty}`);
  console.log(`  variant:           ${args.variant}`);
  console.log(`  budget-ms:         ${args.budgetMs ?? '(preset default)'}`);
  console.log(`  exploration:       ${args.explorationMoves} moves`);
  console.log(`  baseSeed:          ${args.baseSeed}`);
  console.log(`  actor mode:        ${args.mode}`);
  if (args.nnWeightsPath) {
    console.log(`  nn weights:        ${args.nnWeightsPath}`);
    console.log(`  nn backend:        ${args.nnBackend}`);
    console.log(
      `  nn flags:          useNnPolicy=${config.useNnPolicy} ` +
        `nnRolloutPolicy=${config.nnRolloutPolicy} ` +
        `nnValueBlend=${config.nnValueBlend}`,
    );
  }

  const approxBytesPerGame = 425_000;
  const estTotalBytes = args.games * approxBytesPerGame;
  console.log(`  est. data volume:  ~${fmtBytes(estTotalBytes)} raw (uncompressed)`);

  // Estimated wall time. Two parts:
  //   - Single-process per-game cost ≈ 85 turns × (budget + ~50ms prep).
  //   - Contention multiplier — beyond ~half the available CPU threads,
  //     per-game time grows because ISMCTS iterations are bottlenecked
  //     on shared resources. Empirical: 40 workers on a 48-thread VM
  //     ran medium-200ms at ~42s/game vs ~21s baseline (≈ 2×). Modeled
  //     as a linear ramp from 1.0 at workers≤cpus/2 to 2.0 at workers=cpus.
  // The first progress line in the actual run is the source of truth;
  // this estimate is approximate.
  const budgetForEst = args.budgetMs ?? preset.budgetMs;
  const turnsPerGame = 85;
  const prepMsPerTurn = 50;
  const baseSecPerGame = (turnsPerGame * (budgetForEst + prepMsPerTurn)) / 1000;
  const halfCpus = Math.max(1, cpu / 2);
  const overload = Math.max(0, args.workers - halfCpus) / halfCpus;
  const contentionFactor = 1.0 + Math.min(1.0, overload);
  const sPerGame = baseSecPerGame * contentionFactor;
  const wallSec = (args.games * sPerGame) / args.workers;
  console.log(
    `  est. wall time:    ~${fmtSeconds(wallSec)}  ` +
      `(${sPerGame.toFixed(1)}s/game × ${args.games} games / ${args.workers} workers; ` +
      `contention ${contentionFactor.toFixed(2)}×)`,
  );
  console.log('  resume policy:     re-run the same command to continue from completed games.');
  console.log('');

  if (!args.yes && estTotalBytes > 5 * 1024 * 1024 * 1024) {
    console.error(
      `est. data volume exceeds 5GB. Pass --yes to proceed, or reduce --games.`,
    );
    process.exit(2);
  }

  // ---------- Resume scan ----------
  const scan = await scanForResume(args.outFile);
  const isFreshFile = !fs.existsSync(args.outFile) || fs.statSync(args.outFile).size === 0;

  if (!isFreshFile) {
    if (!scan.manifest) {
      console.error(
        `output ${args.outFile} exists but has no manifest line; refusing to append. ` +
          `Use --out a different file or delete this one.`,
      );
      process.exit(2);
    }
    if (scan.manifest.configHash !== ch && !args.force) {
      // Pull out a friendlier hint for the most common case: someone
      // pointed `--variant category-registry` at a classic file.
      const existingVariant = scan.manifest.variant ?? 'classic';
      const hint =
        existingVariant !== args.variant
          ? ` (existing file is variant=${existingVariant}, this run is variant=${args.variant} — write registry data to a different --out-dir)`
          : '';
      console.error(
        `manifest mismatch in ${args.outFile}: existing configHash ${scan.manifest.configHash} ` +
          `≠ this run's ${ch}.${hint} Re-run with --force to bypass (NOT recommended — mixed config ` +
          `produces incompatible training data) or use a different --out.`,
      );
      process.exit(3);
    }
    if (scan.truncatedTail) {
      fs.truncateSync(args.outFile, scan.validBytes);
      console.warn(
        `note: ${args.outFile} ended with a partially-written record. Truncated at byte ` +
          `${scan.validBytes}; the affected game will be regenerated deterministically.`,
      );
    }
    if (scan.orphanDecisions > 0) {
      console.warn(
        `note: ${scan.orphanDecisions} decision record(s) had no matching game_end ` +
          `(crash mid-game). These are ignored on resume; the games will replay.`,
      );
    }
    console.log(
      `resuming ${args.outFile} — ${scan.completedGameIds.size} games already complete, ` +
        `${scan.completedDecisions} decisions logged.`,
    );
  } else {
    const manifest: ManifestRecord = {
      type: 'manifest',
      configHash: ch,
      config,
      explorationMoves: args.explorationMoves,
      baseSeed: args.baseSeed,
      difficulty: args.difficulty,
      variant: args.variant,
      nnFingerprint,
      createdAt: new Date().toISOString(),
    };
    fs.appendFileSync(args.outFile, JSON.stringify(manifest) + '\n');
    console.log(
      `fresh run — manifest written to ${args.outFile} (variant=${args.variant})`,
    );
  }

  // ---------- Build the queue ----------
  // The queue contains gameIds we need to produce records for. We
  // start with [0..games), filter out the ones already in the file,
  // and let workers drain it. Failed gameIds (from worker crashes)
  // are pushed back onto the head, so they get retried promptly.
  const completed = new Set<number>(scan.completedGameIds);
  const queue: number[] = [];
  for (let id = 0; id < args.games; id++) {
    if (!completed.has(id)) queue.push(id);
  }
  if (queue.length === 0) {
    console.log(`nothing to do — all ${args.games} games already complete.`);
    return;
  }
  console.log(`queue: ${queue.length} games to dispatch`);

  // ---------- Spawn workers ----------
  const workers: Worker[] = [];
  const workerCount = Math.min(args.workers, queue.length);
  for (let i = 0; i < workerCount; i++) {
    workers.push(spawnWorker(args, config, i));
  }

  // ---------- Stats accumulators ----------
  const stats = {
    p1Wins: 0,
    p2Wins: 0,
    draws: 0,
    decisions: 0,
    iterations: 0,
    decisionMs: 0,
    games: 0,
    skippedTurns: 0,
  };
  const t0 = Date.now();
  let lastProgressAt = Date.now();

  const totalToDoThisRun = queue.length;

  // ---------- Result handler ----------
  // When we get a result, write it to disk synchronously (single
  // appendFileSync per game = atomic for our payload size), update
  // stats, and dispatch the next gameId to that worker.
  function commitResult(payload: ResultPayload, w: Worker): void {
    let buf = '';
    for (const r of payload.records) buf += JSON.stringify(r) + '\n';
    fs.appendFileSync(args.outFile, buf);

    completed.add(payload.gameId);
    stats.games++;
    stats.skippedTurns += payload.stats.skippedTurns;
    stats.decisions += payload.stats.decisions;
    stats.iterations += payload.stats.iterations;
    stats.decisionMs += payload.stats.decisionMs;
    if (payload.stats.winner === 'P1') stats.p1Wins++;
    else if (payload.stats.winner === 'P2') stats.p2Wins++;
    else stats.draws++;

    w.inFlight = null;

    if (stats.games % args.progressEvery === 0) {
      const elapsed = (Date.now() - t0) / 1000;
      const sinceLast = (Date.now() - lastProgressAt) / 1000;
      lastProgressAt = Date.now();
      const remaining = totalToDoThisRun - stats.games;
      const ratePerGame = elapsed / stats.games;
      const eta = ratePerGame * remaining;
      console.log(
        [
          `[gameId=${payload.gameId}]`,
          `done ${stats.games}/${totalToDoThisRun}`,
          `(${stats.p1Wins}/${stats.p2Wins}/${stats.draws}` +
            ` w/l/d, ${(stats.decisionMs / Math.max(1, stats.decisions)).toFixed(0)}ms/move,` +
            ` ${(stats.iterations / Math.max(1, stats.decisions)).toFixed(0)} iters/move,` +
            ` ${stats.skippedTurns} skipped)`,
          `last ${args.progressEvery} took ${sinceLast.toFixed(1)}s`,
          `ETA ${fmtSeconds(eta)}`,
        ].join(' '),
      );
    }
  }

  // ---------- Wire up workers ----------
  // Each worker has an attached readline interface on its stdout. We
  // resolve the all-finished promise when every worker has exited
  // AND the queue is empty.
  let stopRequested = false;

  // Promise that resolves once every worker has exited (cleanly or
  // not). The main function returns when this resolves.
  const allDone = new Promise<void>((resolve) => {
    const checkDone = (): void => {
      if (workers.every((w) => w.exited)) resolve();
    };

    for (const w of workers) {
      const rl = readline.createInterface({
        input: w.child.stdout!,
        crlfDelay: Infinity,
      });

      rl.on('line', (line: string) => {
        if (!line) return;
        let msg: { type: string; gameId?: number; records?: AnyRecord[]; stats?: ResultPayload['stats']; message?: string } | null = null;
        try {
          msg = JSON.parse(line);
        } catch {
          // The worker emits stack traces on uncaught exceptions
          // through stderr (which we inherit), but if anything weird
          // gets onto stdout we just log and ignore.
          console.error(`[worker ${w.id}] non-JSON on stdout: ${line.slice(0, 120)}`);
          return;
        }
        if (!msg) return;

        if (msg.type === 'ready') {
          w.ready = true;
          dispatchOne(w);
          return;
        }

        if (msg.type === 'result') {
          if (msg.gameId === undefined || !msg.records || !msg.stats) return;
          commitResult({ gameId: msg.gameId, records: msg.records, stats: msg.stats }, w);
          // Hand it the next task right away (or 'done' if queue
          // is empty + no other workers still have in-flight games
          // that could fail and need requeue — for simplicity, we
          // just send 'done' when the queue is empty).
          dispatchOne(w);
          return;
        }

        if (msg.type === 'error') {
          console.error(
            `[worker ${w.id}] reported error on gameId=${msg.gameId ?? 'unknown'}: ${msg.message ?? '(no message)'}`,
          );
          // The worker will exit shortly; the exit handler below
          // requeues the in-flight gameId. Don't re-process here.
          return;
        }
      });

      w.child.on('exit', (code, signal) => {
        w.exited = true;
        const elapsed = (Date.now() - t0) / 1000;
        if (w.inFlight !== null) {
          // Worker died holding a gameId. Push it back onto the
          // queue head so another worker picks it up promptly.
          console.error(
            `[worker ${w.id}] exited unexpectedly (code=${code ?? 'null'} signal=${signal ?? 'null'}) ` +
              `with gameId=${w.inFlight} in flight after ${fmtSeconds(elapsed)} — requeueing.`,
          );
          queue.unshift(w.inFlight);
          w.inFlight = null;
          // Try to hand the requeued gameId to any idle worker right now.
          tryDispatchToIdle();
        } else if (code !== 0 && !stopRequested) {
          console.error(
            `[worker ${w.id}] exited code=${code ?? 'null'} (no in-flight task) after ${fmtSeconds(elapsed)}`,
          );
        }
        checkDone();
      });
    }
  });

  function dispatchOne(w: Worker): void {
    if (stopRequested) {
      sendDone(w);
      return;
    }
    if (queue.length === 0) {
      // Queue is empty AND this worker is idle. Tell it to exit.
      sendDone(w);
      return;
    }
    if (!w.ready || w.exited) return;
    const gameId = queue.shift()!;
    sendTask(w, gameId);
  }

  function tryDispatchToIdle(): void {
    for (const w of workers) {
      if (w.ready && !w.exited && w.inFlight === null) {
        dispatchOne(w);
      }
    }
  }

  // ---------- Signal handling ----------
  // First Ctrl-C: mark stopRequested. Workers finish their current
  // game (results commit normally), then receive `done` and exit.
  // Second Ctrl-C: hard kill all workers immediately.
  for (const sig of ['SIGINT', 'SIGTERM'] as const) {
    process.on(sig, () => {
      if (stopRequested) {
        console.error(`\n${sig} received twice — killing all workers.`);
        for (const w of workers) {
          if (!w.exited) w.child.kill('SIGKILL');
        }
        return;
      }
      stopRequested = true;
      console.error(
        `\n${sig} received — workers will finish their current game then stop. ^C again to abort.`,
      );
      // Don't dispatch new tasks; idle workers will shut down on their own.
      // In-flight workers will deliver their result, then be told 'done'.
    });
  }

  await allDone;

  // ---------- Final summary ----------
  const totalSec = (Date.now() - t0) / 1000;
  const remaining = queue.length;
  console.log(
    [
      'done.',
      `wrote ${stats.games} games (${stats.decisions} decisions, ${stats.skippedTurns} skipped turns)`,
      `in ${fmtSeconds(totalSec)}`,
      remaining > 0 ? `(${remaining} game(s) still in queue — re-run to finish)` : '',
      `→ ${args.outFile}`,
    ]
      .filter((s) => s.length > 0)
      .join(' '),
  );

  if (remaining > 0 && !stopRequested) {
    // We had remaining games but every worker exited. That means
    // every worker died non-cleanly. Surface this as a non-zero
    // exit so monitoring catches it.
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
