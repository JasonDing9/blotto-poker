/**
 * IPC self-play worker — spawned by `bot/datagen-launcher.ts`.
 *
 * Reads JSON tasks from stdin (one per line), runs `playOneGame`
 * locally, writes JSON results to stdout (one per line). Never touches
 * the output file directly — the launcher is the sole writer to disk.
 *
 * Protocol — newline-delimited JSON, one direction per line:
 *
 *   launcher → worker:
 *     { type: 'init', config: BotConfig, explorationMoves, baseSeed,
 *                     maxTurns, workerId }
 *     { type: 'task', gameId: N }
 *     { type: 'done' }
 *
 *   worker → launcher:
 *     { type: 'ready' }                               — sent once after init
 *     { type: 'result', gameId, records, stats }      — game completed
 *     { type: 'error',  gameId | null, message }      — fatal in-worker error
 *
 * The result message contains the exact same record array `playOneGame`
 * returns, plus aggregated stats the launcher uses for progress logs.
 *
 * Crash handling: if the worker process dies mid-task (uncaught
 * exception, OOM, segfault, etc.), the launcher detects the exit
 * event, finds the gameId that was in flight for that worker, and
 * re-dispatches it to another worker. Nothing reaches disk for the
 * dropped game so there's no risk of partial JSONL.
 *
 * Why a dedicated process per worker rather than `node:worker_threads`?
 * Crash isolation. A bug in `playOneGame` for one task can't take
 * down sibling workers — the OS kills only the offending process,
 * the launcher requeues the gameId and life goes on.
 */
import * as fs from 'node:fs';
import * as path from 'node:path';
import * as readline from 'node:readline';
import type { GameVariant } from '../game/types.ts';
import { backendForBlottoNN, type INNBackend } from './nn-backend.ts';
import { loadFromJson } from './nn-eval.ts';
import type { BotConfig } from './types.ts';
import {
  type AnyRecord,
  gameSeed,
  mulberry32,
  playOneGame,
} from './datagen-core.ts';

/** Sub-payload of `InitMessage` for NN-actor runs. Heuristic-only runs
 *  leave this undefined and skip the ORT/pure-ts load entirely so
 *  startup cost matches the gen0 baseline. */
interface NnInitConfig {
  weightsPath: string;
  backend: 'pure-ts' | 'ort';
}

interface InitMessage {
  type: 'init';
  config: BotConfig;
  explorationMoves: number;
  baseSeed: number;
  maxTurns: number;
  workerId: number;
  variant?: GameVariant;
  nnConfig?: NnInitConfig;
}

interface TaskMessage {
  type: 'task';
  gameId: number;
}

interface DoneMessage {
  type: 'done';
}

type IncomingMessage = InitMessage | TaskMessage | DoneMessage;

interface ResultMessage {
  type: 'result';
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

interface ErrorMessage {
  type: 'error';
  gameId: number | null;
  message: string;
}

interface ReadyMessage {
  type: 'ready';
}

type OutgoingMessage = ResultMessage | ErrorMessage | ReadyMessage;

/** Send a single newline-delimited JSON message. We use `process.stdout.write`
 *  rather than `console.log` because the launcher's stdin reader expects
 *  exactly one newline-terminated record per write — `console.log` is fine
 *  but `write` makes the contract obvious and avoids any chance of a
 *  printf-format injection from an unexpected substitution token. */
function send(msg: OutgoingMessage): void {
  process.stdout.write(JSON.stringify(msg) + '\n');
}

interface WorkerState {
  initialized: boolean;
  config: BotConfig | null;
  explorationMoves: number;
  baseSeed: number;
  maxTurns: number;
  workerId: number;
  variant: GameVariant;
}

const state: WorkerState = {
  initialized: false,
  config: null,
  explorationMoves: 10,
  baseSeed: 1,
  maxTurns: 400,
  workerId: -1,
  variant: 'classic',
};

/** Mirrors `tournament-worker.ts`'s `loadNn`. Kept as a private helper
 *  rather than shared so a future change to either pipeline (e.g. a new
 *  backend) doesn't accidentally couple them. The two implementations
 *  are intentionally identical today; a refactor into a shared module
 *  is fine when there's a third caller. */
async function loadNn(
  weightsPath: string,
  backend: 'pure-ts' | 'ort',
): Promise<INNBackend> {
  if (backend === 'ort') {
    const dir = path.dirname(weightsPath);
    const base = path.basename(weightsPath, path.extname(weightsPath));
    const candidates = [
      path.join(dir, `${base}.onnx`),
      path.join(dir, 'model.onnx'),
    ];
    const onnxPath = candidates.find((p) => fs.existsSync(p));
    if (!onnxPath) {
      throw new Error(
        `--nn-backend ort requires an .onnx file alongside ${weightsPath} ` +
          `(looked for: ${candidates.join(', ')}). ` +
          `Re-run bot/training/export.py to emit it (or pass --nn-backend pure-ts).`,
      );
    }
    const mod = await import('./nn-eval-ort.ts');
    const text = fs.readFileSync(weightsPath, 'utf8');
    const sidecar = loadFromJson(text);
    return mod.loadOrtFromPath(onnxPath, {
      variant: sidecar.variant,
      hidden: sidecar.hidden,
      headHidden: sidecar.headHidden,
      trainedAtEpoch: sidecar.meta.trainedAtEpoch,
      valLoss: sidecar.meta.valLoss,
    });
  }
  const text = fs.readFileSync(weightsPath, 'utf8');
  return backendForBlottoNN(loadFromJson(text));
}

async function handleInit(msg: InitMessage): Promise<void> {
  if (state.initialized) {
    // Double-init is a launcher bug — refuse loudly.
    throw new Error('worker received init twice');
  }
  state.config = msg.config;
  state.explorationMoves = msg.explorationMoves;
  state.baseSeed = msg.baseSeed;
  state.maxTurns = msg.maxTurns;
  state.workerId = msg.workerId;
  state.variant = msg.variant ?? 'classic';
  if (msg.nnConfig) {
    // Each worker owns its own NN backend instance — ORT sessions are
    // not safe to share across workers, and pure-ts is cheap enough
    // that per-worker copies don't matter.
    state.config.nn = await loadNn(msg.nnConfig.weightsPath, msg.nnConfig.backend);
  }
  state.initialized = true;
  send({ type: 'ready' });
}

async function handleTask(msg: TaskMessage): Promise<void> {
  if (!state.initialized || !state.config) {
    throw new Error('worker received task before init');
  }
  const seed = gameSeed(state.baseSeed, msg.gameId);
  const rng = mulberry32(seed);
  const result = await playOneGame(
    msg.gameId,
    state.config,
    {
      maxTurns: state.maxTurns,
      explorationMoves: state.explorationMoves,
      variant: state.variant,
    },
    rng,
  );

  // Aggregate per-task stats the launcher needs for progress logging.
  // We could compute these on the launcher side from the records, but
  // doing it here keeps the launcher's hot path JSON-string-only —
  // the result message it writes to disk is exactly the records, no
  // re-walk needed.
  let decisions = 0;
  let iterations = 0;
  let decisionMs = 0;
  for (const r of result.records) {
    if (r.type === 'decision') {
      decisions++;
      iterations += r.iterations;
      decisionMs += r.decisionMs;
    }
  }

  send({
    type: 'result',
    gameId: msg.gameId,
    records: result.records,
    stats: {
      durationMs: result.durationMs,
      winner: result.winner,
      turns: result.turns,
      skippedTurns: result.skippedTurns,
      decisions,
      iterations,
      decisionMs,
    },
  });
}

function handleDone(): void {
  // Clean exit. The launcher closed the task stream because we're done.
  process.exit(0);
}

function handleLine(line: string): void {
  if (!line) return;
  let msg: IncomingMessage;
  try {
    msg = JSON.parse(line) as IncomingMessage;
  } catch (e) {
    // Malformed message from the launcher is fatal — there's no way
    // to recover without losing protocol sync.
    send({
      type: 'error',
      gameId: null,
      message: `invalid JSON from launcher: ${(e as Error).message}`,
    });
    process.exit(2);
  }

  // `handleTask` became async when the MCTS path went async (NN
  // backends are async). The other handlers stay sync. We funnel
  // task errors through the same exit-after-error path the sync
  // version used by awaiting the promise inline and rejecting any
  // failure into the catch block.
  const onError = (e: unknown): void => {
    const err = e as Error;
    const gameId = msg.type === 'task' ? msg.gameId : null;
    send({ type: 'error', gameId, message: `${err.message}\n${err.stack ?? ''}` });
    process.exit(1);
  };

  try {
    switch (msg.type) {
      case 'init':
        // `handleInit` became async with NN-actor support — the ORT
        // session load takes a few hundred ms per worker. Funnel its
        // failures through the same exit-after-error path as task
        // failures.
        handleInit(msg).catch(onError);
        return;
      case 'task':
        handleTask(msg).catch(onError);
        return;
      case 'done':
        handleDone();
        return;
      default:
        send({
          type: 'error',
          gameId: null,
          message: `unknown message type: ${(msg as { type: string }).type}`,
        });
        process.exit(2);
    }
  } catch (e) {
    // Sync errors only reach here for init/done dispatch. Task
    // errors land in `onError` above.
    onError(e);
  }
}

// Set up the line reader on stdin. We deliberately use readline rather
// than streaming JSON parsing because the protocol is "one message per
// line" — readline gives us natural framing for free and is robust
// against partial reads spanning chunk boundaries.
const rl = readline.createInterface({
  input: process.stdin,
  crlfDelay: Infinity,
});
rl.on('line', handleLine);
rl.on('close', () => {
  // Launcher closed our stdin without sending 'done'. Treat as
  // graceful shutdown.
  process.exit(0);
});

// Ensure stack traces from uncaught errors land in the launcher's
// stderr (we inherit the parent's stderr by default).
process.on('uncaughtException', (err) => {
  // eslint-disable-next-line no-console
  console.error(`worker ${state.workerId} uncaught:`, err);
  send({ type: 'error', gameId: null, message: err.message });
  process.exit(1);
});
