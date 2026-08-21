/* eslint-disable no-console */
/**
 * MCTS performance profiler.
 *
 * Answers two questions the bench.ts micro-benchmarks can't:
 *
 *   1. End-to-end: at a realistic budget (400ms / 1.5s / 4s), how many
 *      ISMCTS iterations do we actually complete per move on a typical
 *      mid-game position?
 *   2. Breakdown: of the per-iteration cost, what fraction goes to
 *      cloneStateForSim, scoreAllActions (the rollout policy), evaluateState
 *      (the leaf evaluator), and the rest?
 *
 * The breakdown is constructed by independently benchmarking each
 * sub-operation in isolation against the same mid-game state, then
 * dividing the total wall-clock by the number of iterations. The
 * difference between (sum of pieces) and (total wall) is "everything
 * else" — selection, expansion, backprop, world sampling, allocation,
 * etc.
 *
 * Run with:
 *   node --import tsx/esm bot/profile-mcts.ts
 *
 * Optional flags:
 *   --difficulty medium|hard           (default: medium; controls config presets)
 *   --budgets 200,400,1500,4000        (comma-separated ms budgets to test)
 *   --turn 12                          (target turn for the test position; deeper = harder)
 *   --seed 12345                       (deterministic position selection)
 */

import { createNewGame, applyMove, applyDraw } from '../game/engine.ts';
import { canClaimTower, applyClaim } from '../game/claim.ts';
import { cloneStateForSim } from './sim.ts';
import { evaluateState, scoreAllActions } from './heuristic.ts';
import { runISMCTS } from './ismcts.ts';
import { sampleWorld, buildPublicView } from './observer.ts';
import { chooseActionWithConfig } from './player.ts';
import type { BotConfig, BotDifficulty } from './types.ts';
import { PRESETS } from './types.ts';
import type { GameState, PlayerId } from '../game/types.ts';

interface Args {
  difficulty: BotDifficulty;
  budgets: number[];
  turn: number;
  seed: number;
}

function parseArgs(argv: string[]): Args {
  const out: Args = {
    difficulty: 'medium',
    budgets: [200, 400, 1500, 4000],
    turn: 12,
    seed: 12345,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--difficulty') {
      const d = argv[++i];
      if (d === 'easy' || d === 'medium' || d === 'hard') out.difficulty = d;
    } else if (a === '--budgets') {
      out.budgets = argv[++i]
        .split(',')
        .map((s) => Number(s.trim()))
        .filter((n) => Number.isFinite(n) && n > 0);
    } else if (a === '--turn') {
      out.turn = Number(argv[++i]) || out.turn;
    } else if (a === '--seed') {
      out.seed = Number(argv[++i]) || out.seed;
    }
  }
  return out;
}

/** Cheap deterministic RNG so the test position is reproducible. */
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

/** Drive a game forward with two heuristic-only bots until reaching
 *  the target turn (or game ends). Returns whatever non-terminal state
 *  we reach. Used to construct a realistic mid-game position for
 *  profiling — the alternative (fresh game) only exercises easy
 *  early-game positions. */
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
        if (!r.canClaim) throw new Error(`unexpected illegal claim`);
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

function fmtMs(ns: number): string {
  return `${(ns / 1e6).toFixed(3)}ms`;
}
function fmtUs(ns: number): string {
  return `${(ns / 1e3).toFixed(1)}µs`;
}

function bench(label: string, fn: () => void, iterations: number, warmup = 200): {
  perOpNs: number;
  totalNs: number;
} {
  for (let i = 0; i < warmup; i++) fn();
  const start = process.hrtime.bigint();
  for (let i = 0; i < iterations; i++) fn();
  const totalNs = Number(process.hrtime.bigint() - start);
  const perOpNs = totalNs / iterations;
  console.log(`  ${label.padEnd(40)} ${fmtUs(perOpNs).padStart(10)} / op`);
  return { perOpNs, totalNs };
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  const config: BotConfig = PRESETS[args.difficulty];

  console.log('='.repeat(72));
  console.log('MCTS PROFILER');
  console.log('='.repeat(72));
  console.log(
    `difficulty=${args.difficulty}, target_turn=${args.turn}, seed=${args.seed}`,
  );
  console.log(`budgets to test: ${args.budgets.map((b) => `${b}ms`).join(', ')}`);
  console.log('');

  // ── Build a realistic mid-game test state ──
  const state = await buildTestState(args.turn, args.seed);
  if (state.winner) {
    console.log(`game ended at turn ${state.turnNumber} (winner=${state.winner}); ` +
                `try a smaller --turn`);
    return;
  }
  const seat: PlayerId = state.currentPlayer;
  console.log(
    `Test position: turn ${state.turnNumber}, seat=${seat}, ` +
    `myHand.size=${state.players[seat].hand.length}, ` +
    `deck.size=${state.deck.length}, ` +
    `phase=${state.phase}, ` +
    `lanesOwned=P1:${state.lanes.filter((l) => l.owner === 'P1').length} ` +
    `P2:${state.lanes.filter((l) => l.owner === 'P2').length}`,
  );
  console.log('');

  // ── Phase-level micro-benchmarks ──
  console.log('Per-phase cost (independent measurement):');
  console.log('-'.repeat(72));

  const view = buildPublicView(state, seat, config);
  const rng = mulberry32(args.seed);

  // 1. Determinization (sampleWorld) + clone — the iteration setup.
  const setup = bench(
    'sampleWorld + cloneStateForSim',
    () => {
      const det = sampleWorld(view, rng, config.informedSampling);
      cloneStateForSim(det);
    },
    5_000,
  );

  // 2. The rollout policy: one heuristic decision step. Rollouts call
  //    this at every ply until the cutoff (8 plies for medium/hard).
  const fastConfig: BotConfig = {
    ...config,
    pimcSamples: 0,
    lookaheadPlies: 0,
    equitySamples: 6,
    maxClaimReveals: 0,
    moveTemperature: 0.6,
  };
  const rolloutStep = bench(
    'scoreAllActions (one rollout ply)',
    () => {
      scoreAllActions(state, seat, fastConfig, rng);
    },
    5_000,
  );

  // 3. The static leaf evaluator — called once per iteration at the cutoff.
  const leafEval = bench(
    'evaluateState (one leaf eval)',
    () => {
      evaluateState(state, seat, config, rng);
    },
    5_000,
  );

  // 4. Heuristic root prior — called once per decision (not per iteration),
  //    so only matters at low iter counts.
  const rootPrior = bench(
    'computeRootPriors (heuristic, 1× per decision)',
    () => {
      scoreAllActions(state, seat, config, rng);
    },
    1_000,
  );

  // ── Synthesize a per-iteration cost estimate ──
  const ROLLOUT_PLIES = 8;
  const synthesizedPerIterNs =
    setup.perOpNs +
    ROLLOUT_PLIES * rolloutStep.perOpNs +
    leafEval.perOpNs;
  console.log('');
  console.log(
    `Synthesized per-iter cost (setup + ${ROLLOUT_PLIES} × rollout + leaf eval):`,
  );
  console.log(`  ≈ ${fmtMs(synthesizedPerIterNs)}`);
  console.log('');

  // ── End-to-end: actual iters/sec at each budget ──
  console.log('End-to-end MCTS at target budgets (real ISMCTS, real position):');
  console.log('-'.repeat(72));
  console.log(
    'budget       wall      iters    µs/iter   iters/s   rollout%   note',
  );

  for (const budgetMs of args.budgets) {
    const cfg: BotConfig = { ...config, budgetMs };
    // Warm up first
    await runISMCTS(state, seat, { ...cfg, budgetMs: 100 }, mulberry32(args.seed * 31));

    const start = process.hrtime.bigint();
    const result = await runISMCTS(state, seat, cfg, mulberry32(args.seed * 31));
    const wallNs = Number(process.hrtime.bigint() - start);
    const iters = result.iterations;
    const perIterNs = wallNs / Math.max(1, iters);
    const itersPerSec = (iters / wallNs) * 1e9;
    const rolloutShareEst =
      (ROLLOUT_PLIES * rolloutStep.perOpNs) / perIterNs;
    const note = budgetMs <= 100 ? '(may be too short)' : '';
    console.log(
      `${(budgetMs + 'ms').padEnd(10)} ` +
        `${fmtMs(wallNs).padEnd(9)} ` +
        `${String(iters).padStart(6)}    ` +
        `${(perIterNs / 1e3).toFixed(1).padStart(6)}    ` +
        `${itersPerSec.toFixed(0).padStart(6)}    ` +
        `${(rolloutShareEst * 100).toFixed(1).padStart(5)}%    ` +
        note,
    );
  }
  console.log('');

  // ── Cost breakdown summary ──
  console.log('Cost breakdown (assuming the synthesized model):');
  console.log('-'.repeat(72));
  const setupShare = setup.perOpNs / synthesizedPerIterNs;
  const rolloutShare = (ROLLOUT_PLIES * rolloutStep.perOpNs) / synthesizedPerIterNs;
  const leafShare = leafEval.perOpNs / synthesizedPerIterNs;
  console.log(
    `  setup (clone + determinize)    ${(setupShare * 100).toFixed(1).padStart(5)}%   ${fmtUs(setup.perOpNs)}`,
  );
  console.log(
    `  rollout (${ROLLOUT_PLIES} × scoreAllActions)    ${(rolloutShare * 100).toFixed(1).padStart(5)}%   ${fmtUs(ROLLOUT_PLIES * rolloutStep.perOpNs)}`,
  );
  console.log(
    `  leaf eval                       ${(leafShare * 100).toFixed(1).padStart(5)}%   ${fmtUs(leafEval.perOpNs)}`,
  );
  console.log(`  ──────────────────────────────────────────`);
  console.log(`  total per iter                  100.0%   ${fmtUs(synthesizedPerIterNs)}`);
  console.log('');
  console.log('Note: end-to-end may differ from synthesized due to');
  console.log('selection / expansion / backprop / GC / JIT effects.');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
