/**
 * Worker-thread side of the parallel tournament harness. Each worker
 * receives a (pair, variantSpec, gameCount, seed) job, plays the games
 * one at a time, and reports back per-game outcomes plus aggregate
 * timing stats.
 *
 * No DOM, no Web Workers — this runs under `node:worker_threads` so the
 * tournament harness can fan out across CPU cores.
 */
import { parentPort, workerData } from 'node:worker_threads';
import * as fs from 'node:fs';
import * as path from 'node:path';
import { createNewGame, applyMove, applyDraw, applyMulligan } from '../game/engine.ts';
import { canClaimTower, applyClaim } from '../game/claim.ts';
import type { GameState, GameVariant, PlayerId } from '../game/types.ts';
import type { Intent } from '../protocol/types.ts';
import type { BotConfig, BotDifficulty } from './types.ts';
import { PRESETS } from './types.ts';
import { chooseActionWithConfig } from './player.ts';
import { runISMCTS } from './ismcts.ts';
import { BotSession } from './session.ts';
import { runParallelISMCTS } from './parallel.ts';
import { moveToIntent } from './moves.ts';
import { loadFromJson } from './nn-eval.ts';
import { backendForBlottoNN, type INNBackend } from './nn-backend.ts';
import { handQualityScore } from './mulligan.ts';

/** Feature flags applied on top of the difficulty preset's base config.
 *  Used by the tournament harness so we can A/B individual upgrades
 *  rather than only "everything on / everything off." */
export interface VariantFlags {
  /** ISMCTS biased opponent-hand sampling (`bot/observer.ts`). */
  informedSampling: boolean;
  /** Persist the search tree across this seat's decisions in a game so
   *  the prior decision's iterations warm-start the next decision. */
  treeReuse: boolean;
  /** Track per-action terminal-outcome counts inside ISMCTS and bias
   *  selection toward proven wins / away from proven losses
   *  (Saffidine et al. 2012). */
  mctsSolver: boolean;
  /** Use PUCT (predictor-UCB) at the root with priors derived from the
   *  heuristic action scorer. Concentrates early visits on
   *  heuristically promising moves so a small budget converges faster. */
  puct: boolean;
  /** Number of independent ISMCTS roots to run per decision. >1 is
   *  ensemble determinization / root parallelism: each root searches
   *  with its own RNG seed, and the harness merges their root-action
   *  statistics before picking. The harness runs them sequentially in
   *  the worker thread, so wall-clock scales linearly — but that's a
   *  faithful simulation of what would happen on a K-core machine
   *  with true root parallelism. Tree reuse is disabled for parallel
   *  variants for now (each tree is recreated fresh per decision). */
  parallelism: number;
  /** When `parallelism > 1`, divide the per-tree budget by `parallelism`
   *  so the variant uses the same total compute as the single-tree
   *  baseline. Useful for testing whether ensemble determinization
   *  helps even *without* the wall-clock benefit of multiple cores. */
  costNeutralParallel?: boolean;
  /** Enable the synergy / hand-followup / rank-prior / denial terms in
   *  the heuristic policy. Defaults to `true` for both BASELINE and
   *  FULL variants since this is a permanent eval upgrade — the
   *  `eval-upgrade` mode flips the comparison side off so we can A/B
   *  this contribution specifically. */
  enhancedHeuristic?: boolean;
  /** Use the NN policy head's distribution as the PUCT root prior. Has
   *  no effect unless `TournamentJob.nnWeightsPath` is set so the
   *  worker can actually load a model. Defaults to false. */
  useNnPolicy?: boolean;
  /** Blend the NN value head into the rollout-cutoff leaf evaluator.
   *  0 = pure heuristic, 1 = pure NN. Same gating as `useNnPolicy`
   *  above — without `nnWeightsPath` it's silently a no-op. Defaults
   *  to 0. */
  nnValueBlend?: number;
  /** Drive each rollout ply with the NN policy head (sampled from the
   *  masked softmax) instead of the heuristic `scoreAllActions`.
   *  Combined with the ORT backend this is significantly faster than
   *  the heuristic and lets MCTS keep rollouts on at higher iter
   *  counts. With the pure-TS backend the per-ply cost is comparable
   *  to the heuristic, so the flag still works but the speedup
   *  vanishes. Defaults to false. */
  nnRolloutPolicy?: boolean;
  /** Disable rollouts entirely — leaf is evaluated immediately by
   *  the leaf evaluator (heuristic or NN) without any simulated
   *  play-out. Only used by the `no-rollout` mode for A/B testing
   *  whether rollouts actually improve play. Defaults to false. */
  disableRollouts?: boolean;
  /** If set, mulligan when handQualityScore < this threshold.
   *  ~14.0 = 50th percentile (median hand). undefined = no mulligan. */
  mulliganThreshold?: number;
  /** If true, use the NN backend to evaluate the starting hand via
   *  a brief MCTS search. Mulligan if root value < 0 (bot thinks
   *  it's starting behind). Requires NN to be loaded for this seat. */
  nnMulligan?: boolean;
  /** Budget (ms) for the NN mulligan MCTS search. Defaults to 3000. */
  nnMulliganBudgetMs?: number;
}

export const VARIANT_BASELINE: VariantFlags = {
  informedSampling: false,
  treeReuse: false,
  mctsSolver: false,
  puct: false,
  parallelism: 1,
};

export const VARIANT_FULL: VariantFlags = {
  informedSampling: true,
  treeReuse: true,
  mctsSolver: true,
  puct: true,
  parallelism: 1,
};

/** Per-side NN model + backend selector. Used when P1 and P2 should
 *  evaluate against *different* models (e.g. gen2 vs gen1 head-to-head)
 *  rather than the default "one model on the NN-augmented side"
 *  arrangement. The fields mirror the job-level `nnWeightsPath` /
 *  `nnBackend` pair so the resolver can fall back to the single-NN
 *  config without special-casing. */
export interface NnSideConfig {
  weightsPath: string;
  backend: 'pure-ts' | 'ort';
}

export interface TournamentJob {
  jobId: number;
  pair: [BotDifficulty, BotDifficulty];
  variants: [VariantFlags, VariantFlags];
  games: number;
  /** Seed used by Math.random's stand-in (xorshift). */
  baseSeed: number;
  /** Optional budgetMs override. When set, every ISMCTS-driven move
   *  runs with this budget regardless of difficulty preset. Used by
   *  the tournament harness to cap per-game wall-clock so 100+ game
   *  experiments finish in minutes rather than hours. */
  budgetMsOverride?: number;
  /** Per-seat budget override. When set, `[0]` applies to P1 and
   *  `[1]` applies to P2 — either entry can be undefined to fall
   *  back to `budgetMsOverride`, and `budgetMsOverride` itself falls
   *  back to the difficulty preset. Useful for "same bot at
   *  different budgets" experiments where we want to measure the
   *  wall-clock-vs-strength tradeoff cleanly. */
  budgetMsPerSeatOverride?: [number | undefined, number | undefined];
  /** Game-rule variant the matches are played under. Defaults to
   *  'classic' so existing call sites keep working. The bot itself
   *  is variant-blind — the only thing this changes is which
   *  ruleset `createNewGame` initializes the state with, which then
   *  routes every claim/end-game lookup through the right entry in
   *  `game/variants/index.ts → VARIANT_RULES`. */
  gameVariant?: GameVariant;
  /** Optional path to a `weights.json` produced by
   *  `bot/training/export.py`. The worker loads + parses this file
   *  exactly once at job start (so per-game cost is a single
   *  matrix-construction pass) and shares the resulting `BlottoNN`
   *  instance across every game in the job. Variants that don't set
   *  `useNnPolicy` / `nnValueBlend` leave the NN dormant — the model
   *  is only consulted when explicitly opted into per-side.
   *
   *  When `nnBackend === 'ort'`, the worker instead loads `model.onnx`
   *  from the same directory (the file emitted alongside
   *  `weights.json` by `export.py`) and runs inference through
   *  onnxruntime-node — substantially faster than the pure-TS path. */
  nnWeightsPath?: string;
  /** Inference backend for the NN. 'pure-ts' is the JavaScript matmul
   *  path (default; no native dependencies). 'ort' uses
   *  onnxruntime-node, which loads `model.onnx` from the same
   *  directory as `nnWeightsPath` and is roughly 10× faster on
   *  single inferences. ORT is async at the syscall level, but MCTS
   *  awaits its result the same way for both backends so this knob
   *  is purely a performance toggle. */
  nnBackend?: 'pure-ts' | 'ort';
  /** Per-side NN configs. When set, *replaces* the single
   *  `nnWeightsPath`/`nnBackend` pair and lets each seat point at its
   *  own model. Used by the NN-vs-NN harness mode where (e.g.) P1 is
   *  the previous champion and P2 is the new candidate. Either side
   *  may be omitted — an absent side falls back to the single-NN
   *  config above (or stays purely heuristic if its `VariantFlags`
   *  don't request any NN head). When P1 and P2 happen to share the
   *  same `(weightsPath, backend)` the worker dedupes the load. */
  nnPerSide?: { P1?: NnSideConfig; P2?: NnSideConfig };
}

export interface GameResult {
  winner: GameState['winner'];
  turns: number;
  durationMs: number;
  mulliganed?: { P1: boolean; P2: boolean };
}

export interface JobResult {
  jobId: number;
  pair: [BotDifficulty, BotDifficulty];
  variants: [VariantFlags, VariantFlags];
  games: GameResult[];
  /** Aggregate timing for telemetry. Per-seat (P1, P2). */
  totalDecisionMs: { P1: number; P2: number };
  totalDecisions: { P1: number; P2: number };
  totalIterations: { P1: number; P2: number };
  maxDecisionMs: { P1: number; P2: number };
}

/**
 * Build the BotConfig for a given (difficulty, variant) pair. Easy
 * ignores all flags — its policy is heuristic-only and doesn't
 * participate in the search-time experiments. Tree reuse isn't part
 * of `BotConfig` (it's a session-level feature), so it's threaded
 * through to `playOneGame` separately.
 */
function configFor(
  d: BotDifficulty,
  flags: VariantFlags,
  budgetMsOverride?: number,
  nn?: INNBackend,
): BotConfig {
  const preset = PRESETS[d];
  if (d === 'easy') {
    return {
      ...preset,
      enhancedHeuristic: flags.enhancedHeuristic ?? preset.enhancedHeuristic,
    };
  }
  const budgetMs = budgetMsOverride ?? preset.budgetMs;
  const useNnPolicy = nn !== undefined && (flags.useNnPolicy ?? false);
  const nnValueBlend = nn !== undefined ? (flags.nnValueBlend ?? 0) : 0;
  const nnRolloutPolicy = nn !== undefined && (flags.nnRolloutPolicy ?? false);
  const anyNnUse = useNnPolicy || nnValueBlend > 0 || nnRolloutPolicy;
  return {
    ...preset,
    informedSampling: flags.informedSampling,
    useMctsSolver: flags.mctsSolver,
    usePuct: flags.puct,
    enhancedHeuristic: flags.enhancedHeuristic ?? preset.enhancedHeuristic,
    budgetMs,
    nn: anyNnUse ? nn : undefined,
    useNnPolicy,
    nnValueBlend,
    nnRolloutPolicy,
    disableRollouts: flags.disableRollouts ?? false,
  };
}

function applyIntent(state: GameState, seat: PlayerId, intent: Intent): GameState {
  switch (intent.type) {
    case 'play':
      return applyMove(state, {
        player: seat,
        cardIndexInHand: intent.cardIndexInHand,
        laneId: intent.laneId,
      });
    case 'draw':
      return applyDraw(state, {
        player: seat,
        source: intent.source,
        ...(intent.slot !== undefined ? { slot: intent.slot } : {}),
      });
    case 'claim': {
      const result = canClaimTower(state, seat, intent.laneId);
      if (!result.canClaim) throw new Error(`illegal claim on lane ${intent.laneId}`);
      return applyClaim(state, {
        player: seat,
        laneId: intent.laneId,
        cardsToReveal: result.cardsToReveal,
      });
    }
    case 'mid-mulligan':
      return applyMulligan(state, { player: seat });
    default:
      throw new Error(`unsupported intent ${(intent as Intent).type}`);
  }
}

/** Cheap deterministic RNG so each game is reproducible from its seed. */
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

async function playOneGame(
  pair: [BotDifficulty, BotDifficulty],
  variants: [VariantFlags, VariantFlags],
  seed: number,
  stats: {
    totalDecisionMs: { P1: number; P2: number };
    totalDecisions: { P1: number; P2: number };
    totalIterations: { P1: number; P2: number };
    maxDecisionMs: { P1: number; P2: number };
  },
  budgetMsOverride?: number,
  gameVariant: GameVariant = 'classic',
  nnPerSeat?: [INNBackend | undefined, INNBackend | undefined],
  budgetMsPerSeatOverride?: [number | undefined, number | undefined],
): Promise<GameResult> {
  const rng = mulberry32(seed);
  const startingPlayer: PlayerId = rng() < 0.5 ? 'P1' : 'P2';
  let state = createNewGame(
    { startingHandSize: 5, lanes: 5, variant: gameVariant },
    startingPlayer,
  );

  // Mulligan: evaluate starting hand and redraw if below threshold.
  const mulliganed: { P1: boolean; P2: boolean } = { P1: false, P2: false };
  for (const seat of ['P1', 'P2'] as PlayerId[]) {
    const seatIdx = seat === 'P1' ? 0 : 1;
    const mulliganThreshold = variants[seatIdx].mulliganThreshold;
    const nnMulligan = variants[seatIdx].nnMulligan;
    let shouldMulligan = false;

    if (nnMulligan && nnPerSeat?.[seatIdx]) {
      // NN-based: run brief MCTS, mulligan if root value < 0
      const nn = nnPerSeat[seatIdx]!;
      const mulliganConfig = configFor(pair[seatIdx], variants[seatIdx], 3000, nn);
      const result = await runISMCTS(state, seat, mulliganConfig, rng);
      const totalVisits = result.rootStats.reduce((s, r) => s + r.visits, 0);
      const rootQ = totalVisits > 0
        ? result.rootStats.reduce((s, r) => s + r.visits * r.meanValue, 0) / totalVisits
        : 0;
      shouldMulligan = rootQ < 0.087;
    } else if (mulliganThreshold != null) {
      // Heuristic-based: mulligan if hand quality score < threshold
      const score = handQualityScore(state.players[seat].hand);
      shouldMulligan = score < mulliganThreshold;
    }

    if (shouldMulligan) {
      mulliganed[seat] = true;
      const hand = state.players[seat].hand;
      const newDeck = [...hand, ...state.deck];
      for (let i = newDeck.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [newDeck[i], newDeck[j]] = [newDeck[j], newDeck[i]];
      }
      state = {
        ...state,
        players: {
          ...state.players,
          [seat]: { ...state.players[seat], hand: newDeck.slice(0, 5) },
        },
        deck: newDeck.slice(5),
      };
    }
  }

  // One persistent session per seat per game. Variants with treeReuse
  // disabled simply pass `undefined` to the bot — every decision starts
  // from a fresh root.
  const sessions: Record<PlayerId, BotSession | undefined> = {
    P1: variants[0].treeReuse ? new BotSession() : undefined,
    P2: variants[1].treeReuse ? new BotSession() : undefined,
  };

  const start = Date.now();
  let turns = 0;
  const maxTurns = 400;

  while (!state.winner && turns < maxTurns) {
    const seat = state.currentPlayer;
    const seatIdx = seat === 'P1' ? 0 : 1;
    // Per-seat override takes priority over the global override,
    // which takes priority over the difficulty preset's default.
    const seatBudgetOverride =
      budgetMsPerSeatOverride?.[seatIdx] ?? budgetMsOverride;
    const seatNn = nnPerSeat?.[seatIdx];
    const config = configFor(pair[seatIdx], variants[seatIdx], seatBudgetOverride, seatNn);
    const t0 = Date.now();
    const parallelism = Math.max(1, variants[seatIdx].parallelism);
    const decisionCtx = seatBudgetOverride
      ? { hardCapMs: seatBudgetOverride }
      : undefined;

    let intent: Intent;
    let iterations: number;
    if (parallelism > 1 && pair[seatIdx] !== 'easy') {
      // Root parallelism: K independent ISMCTS roots, then merge.
      // Bypasses the BotSession path because each tree is fresh per
      // decision; tree-reuse + parallelism is a future composition.
      // When `costNeutralParallel` is set we give each tree only
      // budget/K so total compute matches the single-tree variant —
      // useful for testing pure ensemble determinization gain on
      // single-core hardware.
      const k = parallelism;
      const perTreeBudget = variants[seatIdx].costNeutralParallel
        ? Math.max(1, Math.floor(config.budgetMs / k))
        : config.budgetMs;
      const perTreeConfig = { ...config, budgetMs: perTreeBudget };
      const baseSeed = (seed * 16807 + turns * 7919) | 0;
      const result = await runParallelISMCTS(state, seat, perTreeConfig, k, (i) =>
        mulberry32((baseSeed ^ (i * 2654435761)) | 0),
      );
      intent = moveToIntent(result.bestMove, state, seat);
      iterations = result.iterations;
    } else {
      const decision = await chooseActionWithConfig(
        state,
        seat,
        config,
        rng,
        decisionCtx,
        sessions[seat],
      );
      intent = decision.intent;
      iterations = decision.iterations;
    }

    const dt = Date.now() - t0;
    stats.totalDecisionMs[seat] += dt;
    stats.totalDecisions[seat]++;
    stats.totalIterations[seat] += iterations;
    if (dt > stats.maxDecisionMs[seat]) stats.maxDecisionMs[seat] = dt;
    state = applyIntent(state, seat, intent);
    turns++;
  }

  return {
    winner: state.winner,
    turns,
    durationMs: Date.now() - start,
    mulliganed,
  };
}

/** Construct the right backend for the job. ORT is dynamically
 *  imported so jobs that don't request it never load the native
 *  bindings (which can take ~150 ms cold). The .onnx file is
 *  expected to live next to weights.json — that's the contract the
 *  Python `export.py` honours: the default ONNX sibling has the
 *  same basename as the JSON, so `weights_best.json` →
 *  `weights_best.onnx`. We also accept `model.onnx` as a legacy
 *  fallback in case someone exported with the older convention. */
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
    // Read the JSON sidecar for variant + diagnostic metadata so the
    // ORT backend self-validates against the game variant. `inputDim`
    // and `actionDim` are intentionally omitted — ORT infers them
    // from the model's I/O tensor shapes, which is the source of
    // truth.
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

/** In-process job runner — exported so the tournament can fall back to
 *  serial execution when worker threads aren't usable (sandboxed envs,
 *  tsx pipe failures, etc.). */
export async function runJobInProcess(job: TournamentJob): Promise<JobResult> {
  return runJob(job);
}

/** Pick the NN-source config for a single seat. Returns undefined when
 *  the seat's variant flags don't request any NN head (so we skip the
 *  load entirely) or when no source path is available. Per-side
 *  configs in `nnPerSide` take precedence; otherwise we fall back to
 *  the job-level `nnWeightsPath`/`nnBackend` pair so legacy callers
 *  that only set the single-NN fields keep working. */
function resolveSideNnSource(
  job: TournamentJob,
  seatIdx: 0 | 1,
): NnSideConfig | undefined {
  const variant = job.variants[seatIdx];
  const seatNeedsNn =
    variant.useNnPolicy === true ||
    (variant.nnValueBlend ?? 0) > 0 ||
    variant.nnRolloutPolicy === true;
  if (!seatNeedsNn) return undefined;
  const seat = seatIdx === 0 ? 'P1' : 'P2';
  const explicit = job.nnPerSide?.[seat];
  if (explicit) return explicit;
  if (job.nnWeightsPath) {
    return {
      weightsPath: job.nnWeightsPath,
      backend: job.nnBackend ?? 'pure-ts',
    };
  }
  return undefined;
}

async function runJob(job: TournamentJob): Promise<JobResult> {
  // Resolve each seat's NN source independently. The two seats may
  // share a backend (single-model nn-full) or use different ones
  // (gen0 vs gen1 head-to-head). The cache key is `path|backend` so
  // an accidental P1/P2 path mismatch produces two distinct loads,
  // not a silent re-use.
  const p1Source = resolveSideNnSource(job, 0);
  const p2Source = resolveSideNnSource(job, 1);
  const cache = new Map<string, INNBackend>();
  async function getBackend(
    src: NnSideConfig | undefined,
  ): Promise<INNBackend | undefined> {
    if (!src) return undefined;
    const key = `${src.weightsPath}|${src.backend}`;
    const cached = cache.get(key);
    if (cached) return cached;
    const nn = await loadNn(src.weightsPath, src.backend);
    cache.set(key, nn);
    return nn;
  }
  const nnP1 = await getBackend(p1Source);
  const nnP2 = await getBackend(p2Source);

  const stats = {
    totalDecisionMs: { P1: 0, P2: 0 },
    totalDecisions: { P1: 0, P2: 0 },
    totalIterations: { P1: 0, P2: 0 },
    maxDecisionMs: { P1: 0, P2: 0 },
  };
  const games: GameResult[] = [];
  for (let i = 0; i < job.games; i++) {
    // Each game gets its own derived seed, so a job that gets re-run
    // would reproduce the exact same sequence of games — useful for
    // debugging a tournament outlier.
    const seed = job.baseSeed * 1_000_003 + i * 17;
    games.push(
      await playOneGame(
        job.pair,
        job.variants,
        seed,
        stats,
        job.budgetMsOverride,
        job.gameVariant,
        [nnP1, nnP2],
        job.budgetMsPerSeatOverride,
      ),
    );
  }
  for (const nn of cache.values()) {
    if (nn.dispose) await nn.dispose();
  }
  return {
    jobId: job.jobId,
    pair: job.pair,
    variants: job.variants,
    games,
    ...stats,
  };
}

if (parentPort) {
  // Two modes: long-lived worker (process messages) or one-shot
  // (workerData carries the job, we run + post + exit).
  if (workerData && (workerData as TournamentJob).games !== undefined) {
    runJob(workerData as TournamentJob).then(
      (result) => parentPort!.postMessage(result),
      (err) => {
        parentPort!.postMessage({
          jobError: err instanceof Error ? err.message : String(err),
        });
        process.exit(1);
      },
    );
  } else {
    parentPort.on('message', (job: TournamentJob) => {
      runJob(job).then(
        (result) => parentPort!.postMessage(result),
        (err) => {
          parentPort!.postMessage({
            jobError: err instanceof Error ? err.message : String(err),
          });
        },
      );
    });
  }
}
