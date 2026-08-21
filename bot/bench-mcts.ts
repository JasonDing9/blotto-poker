/* eslint-disable no-console */
/**
 * MCTS-level benchmark for NN backends.
 *
 * Pins the position, the budget, and the search config — only the NN
 * inference path varies. This isolates the *MCTS-iteration* speedup
 * (which is what the tournament actually uses), as opposed to the
 * raw single-call speedup that the unit benchmarks measure.
 *
 * Configurations tested (all on the same mid-game position):
 *
 *   1. heuristic-only  — no NN; matches the heuristic side of every
 *                        tournament pairing.
 *   2. nn-full pure-TS — NN policy at root, NN value at leaf, NN-policy
 *                        rollouts. JS forward pass.
 *   3. nn-full ORT     — same as #2 but onnxruntime-node forward pass.
 *   4. nn-rollout pure-TS — NN-policy rollouts only, no value head, no
 *                           NN root prior. JS forward pass.
 *   5. nn-rollout ORT  — same as #4 but ORT.
 *
 * Run with:
 *   node --import tsx/esm bot/bench-mcts.ts \
 *     --weights bot/data/models/gen0_small/weights_best.json \
 *     --budgets 200,1000,2500
 */

import { createNewGame, applyMove, applyDraw } from '../game/engine.ts';
import { canClaimTower, applyClaim } from '../game/claim.ts';
import * as fs from 'node:fs';
import * as path from 'node:path';
import { runISMCTS } from './ismcts.ts';
import { chooseActionWithConfig } from './player.ts';
import type { BotConfig } from './types.ts';
import { PRESETS } from './types.ts';
import type { GameState, PlayerId } from '../game/types.ts';
import { loadFromJson } from './nn-eval.ts';
import { backendForBlottoNN, type INNBackend } from './nn-backend.ts';

interface Args {
  weightsPath: string;
  budgets: number[];
  turn: number;
  seed: number;
}

function parseArgs(argv: string[]): Args {
  const out: Args = {
    weightsPath: '',
    budgets: [800, 2500],
    turn: 12,
    seed: 12345,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--weights') out.weightsPath = argv[++i];
    else if (a === '--budgets') {
      out.budgets = argv[++i]
        .split(',')
        .map((s) => Number(s.trim()))
        .filter((n) => Number.isFinite(n) && n > 0);
    } else if (a === '--turn') out.turn = Number(argv[++i]) || out.turn;
    else if (a === '--seed') out.seed = Number(argv[++i]) || out.seed;
  }
  if (!out.weightsPath) {
    throw new Error('--weights <path-to-weights.json> is required');
  }
  return out;
}

function mulberry32(seed: number): () => number {
  let a = seed | 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Drive a game forward with two heuristic medium-difficulty bots
 *  until the target turn. Identical to profile-mcts.ts so benchmarks
 *  are comparable. */
async function buildTestState(targetTurn: number, seed: number): Promise<GameState> {
  const rng = mulberry32(seed);
  const cfg: BotConfig = { ...PRESETS.medium, budgetMs: 50 };
  let state = createNewGame(
    { startingHandSize: 5, lanes: 5, variant: 'classic' },
    rng() < 0.5 ? 'P1' : 'P2',
  );
  while (!state.winner && state.turnNumber < targetTurn) {
    const seat: PlayerId = state.currentPlayer;
    const decision = await chooseActionWithConfig(state, seat, cfg, rng);
    const intent = decision.intent;
    switch (intent.type) {
      case 'play':
        state = applyMove(state, {
          player: seat,
          cardIndexInHand: intent.cardIndexInHand,
          laneId: intent.laneId,
        });
        break;
      case 'draw':
        state = applyDraw(state, { player: seat, source: intent.source });
        break;
      case 'claim': {
        const r = canClaimTower(state, seat, intent.laneId);
        if (!r.canClaim) throw new Error('unexpected illegal claim');
        state = applyClaim(state, {
          player: seat,
          laneId: intent.laneId,
          cardsToReveal: r.cardsToReveal,
        });
        break;
      }
    }
  }
  return state;
}

async function loadOrt(weightsPath: string): Promise<INNBackend> {
  const dir = path.dirname(weightsPath);
  const base = path.basename(weightsPath, path.extname(weightsPath));
  const candidates = [
    path.join(dir, `${base}.onnx`),
    path.join(dir, 'model.onnx'),
  ];
  const onnxPath = candidates.find((p) => fs.existsSync(p));
  if (!onnxPath) {
    throw new Error(
      `no .onnx alongside ${weightsPath} (looked for: ${candidates.join(', ')})`,
    );
  }
  const sidecar = loadFromJson(fs.readFileSync(weightsPath, 'utf8'));
  const mod = await import('./nn-eval-ort.ts');
  return mod.loadOrtFromPath(onnxPath, {
    variant: sidecar.variant,
    hidden: sidecar.hidden,
    headHidden: sidecar.headHidden,
    trainedAtEpoch: sidecar.meta.trainedAtEpoch,
    valLoss: sidecar.meta.valLoss,
  });
}

interface BenchSetup {
  label: string;
  config: BotConfig;
  // Lazy so we only load ORT when needed and only once.
  resolveBackend?: () => Promise<INNBackend | undefined>;
}

interface BenchResult {
  label: string;
  budgetMs: number;
  iterations: number;
  wallMs: number;
  itersPerSec: number;
  usPerIter: number;
}

async function runBench(
  state: GameState,
  seat: PlayerId,
  setup: BenchSetup,
  budgetMs: number,
  warmupMs: number,
): Promise<BenchResult> {
  const nn = setup.resolveBackend ? await setup.resolveBackend() : undefined;
  const cfg: BotConfig = { ...setup.config, budgetMs, nn };
  const seedBase = 31;
  // Warm-up so JIT / OS file caches don't dominate the first measurement.
  await runISMCTS(state, seat, { ...cfg, budgetMs: warmupMs }, mulberry32(seedBase));

  const start = process.hrtime.bigint();
  const result = await runISMCTS(state, seat, cfg, mulberry32(seedBase));
  const wallNs = Number(process.hrtime.bigint() - start);
  const wallMs = wallNs / 1e6;
  return {
    label: setup.label,
    budgetMs,
    iterations: result.iterations,
    wallMs,
    itersPerSec: (result.iterations * 1e9) / wallNs,
    usPerIter: wallNs / 1e3 / Math.max(1, result.iterations),
  };
}

function fmt(r: BenchResult): string {
  return (
    `${r.label.padEnd(28)} ` +
    `budget=${String(r.budgetMs).padStart(5)}ms  ` +
    `wall=${r.wallMs.toFixed(0).padStart(5)}ms  ` +
    `iters=${String(r.iterations).padStart(6)}  ` +
    `${r.itersPerSec.toFixed(0).padStart(6)} iters/s  ` +
    `${r.usPerIter.toFixed(1).padStart(6)} µs/iter`
  );
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  console.log('='.repeat(96));
  console.log('MCTS-LEVEL BACKEND BENCHMARK');
  console.log('='.repeat(96));
  console.log(`weights: ${args.weightsPath}`);
  console.log(`budgets: ${args.budgets.map((b) => `${b}ms`).join(', ')}`);
  console.log(`target turn: ${args.turn}, seed: ${args.seed}`);
  console.log('');

  const state = await buildTestState(args.turn, args.seed);
  if (state.winner) {
    console.log(`game ended at turn ${state.turnNumber}; try a smaller --turn`);
    return;
  }
  const seat: PlayerId = state.currentPlayer;
  console.log(
    `Test position: turn ${state.turnNumber}, seat=${seat}, ` +
    `myHand=${state.players[seat].hand.length}, ` +
    `deck=${state.deck.length}, ` +
    `lanesOwned=P1:${state.lanes.filter((l) => l.owner === 'P1').length} ` +
    `P2:${state.lanes.filter((l) => l.owner === 'P2').length}`,
  );
  console.log('');

  // Cache backends across budgets so we only pay the load cost once each.
  let pureTsBackend: INNBackend | null = null;
  let ortBackend: INNBackend | null = null;
  const getPureTs = async (): Promise<INNBackend> => {
    if (!pureTsBackend) {
      pureTsBackend = backendForBlottoNN(loadFromJson(fs.readFileSync(args.weightsPath, 'utf8')));
    }
    return pureTsBackend;
  };
  const getOrt = async (): Promise<INNBackend> => {
    if (!ortBackend) ortBackend = await loadOrt(args.weightsPath);
    return ortBackend;
  };

  // Five setups, all built on the same FULL search-side flags so the
  // *only* difference is the NN config / backend.
  const fullSearch: BotConfig = {
    ...PRESETS.medium,
    informedSampling: true,
    useMctsSolver: true,
    usePuct: true,
    enhancedHeuristic: true,
  };
  const setups: BenchSetup[] = [
    {
      label: 'heuristic only',
      config: { ...fullSearch },
    },
    {
      // Matches the tournament `nn-full` default (blend=1.0 → NN value
      // exclusively at leaf, no heuristic). At blend=0.5 each leaf
      // would run both NN and heuristic value, costing ~50µs more per
      // iter for no measurement gain.
      label: 'nn-full  pure-TS',
      config: { ...fullSearch, useNnPolicy: true, nnValueBlend: 1.0, nnRolloutPolicy: true },
      resolveBackend: getPureTs,
    },
    {
      label: 'nn-full  ORT',
      config: { ...fullSearch, useNnPolicy: true, nnValueBlend: 1.0, nnRolloutPolicy: true },
      resolveBackend: getOrt,
    },
    {
      label: 'nn-rollout  pure-TS',
      config: { ...fullSearch, useNnPolicy: false, nnValueBlend: 0, nnRolloutPolicy: true },
      resolveBackend: getPureTs,
    },
    {
      label: 'nn-rollout  ORT',
      config: { ...fullSearch, useNnPolicy: false, nnValueBlend: 0, nnRolloutPolicy: true },
      resolveBackend: getOrt,
    },
  ];

  for (const budgetMs of args.budgets) {
    console.log(`── budget = ${budgetMs}ms ─────────────────────────────────────────────────────────`);
    const results: BenchResult[] = [];
    for (const setup of setups) {
      // Warm-up time scaled to the budget but capped so we don't waste
      // 10s on a 4s budget run.
      const warmupMs = Math.min(200, Math.max(50, budgetMs / 4));
      const r = await runBench(state, seat, setup, budgetMs, warmupMs);
      results.push(r);
      console.log('  ' + fmt(r));
    }
    // Pretty-print the speedup ratios across configurations so the
    // headline number is obvious without doing arithmetic by hand.
    const heuristic = results.find((r) => r.label === 'heuristic only')!;
    const nnFullPureTs = results.find((r) => r.label === 'nn-full  pure-TS')!;
    const nnFullOrt = results.find((r) => r.label === 'nn-full  ORT')!;
    const nnRolloutPureTs = results.find((r) => r.label === 'nn-rollout  pure-TS')!;
    const nnRolloutOrt = results.find((r) => r.label === 'nn-rollout  ORT')!;
    console.log('');
    console.log(
      `  speedup vs heuristic:  ` +
      `nn-full ORT ${(nnFullOrt.itersPerSec / heuristic.itersPerSec).toFixed(2)}x, ` +
      `nn-full pure-TS ${(nnFullPureTs.itersPerSec / heuristic.itersPerSec).toFixed(2)}x`,
    );
    console.log(
      `  ORT vs pure-TS (MCTS): ` +
      `nn-full ${(nnFullOrt.itersPerSec / nnFullPureTs.itersPerSec).toFixed(2)}x, ` +
      `nn-rollout ${(nnRolloutOrt.itersPerSec / nnRolloutPureTs.itersPerSec).toFixed(2)}x`,
    );
    console.log('');
  }

  // Best-effort cleanup of any native handles ORT is holding. Cast
  // through `unknown` because TS narrowed the closure-mutated local
  // back to its initial `null` type.
  const maybeOrt = ortBackend as unknown as INNBackend | null;
  if (maybeOrt?.dispose) await maybeOrt.dispose();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
