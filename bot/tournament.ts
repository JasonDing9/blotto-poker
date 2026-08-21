/**
 * Parallel bot tournament harness. Spawns N worker threads, each
 * running a chunk of self-play games for the configured pairings, and
 * aggregates the results into a single summary table.
 *
 * Run with:
 *   npx tsx bot/tournament.ts                       # default ladder, 100 games/pairing
 *   npx tsx bot/tournament.ts --games 200
 *   npx tsx bot/tournament.ts --workers 8
 *   npx tsx bot/tournament.ts --mode improvement    # everything-off vs everything-on
 *   npx tsx bot/tournament.ts --mode ladder         # easy/medium/hard ladder
 *   npx tsx bot/tournament.ts --mode tree-reuse     # tree-reuse only, vs without
 *   npx tsx bot/tournament.ts --mode mcts-solver    # solver only
 *   npx tsx bot/tournament.ts --mode parallel       # multi-worker fan-out
 *   npx tsx bot/tournament.ts --mode puct           # PUCT priors
 *
 * Each `--mode` selects a different feature flag to A/B test against
 * the prior baseline. The flags compose, so the typical workflow is to
 * land each upgrade and re-run that mode to measure its uplift.
 *
 * NN-vs-NN tournaments (compare two trained models head-to-head):
 *   npx tsx bot/tournament.ts \
 *     --mode nn-full       --nn-weights gen2.json    --nn-backend ort \
 *     --p1-mode nn-full    --p1-nn-weights gen1.json --p1-nn-backend ort \
 *     --budget-ms 1500 --games 1000 --workers 64
 *
 * The default heuristic-vs-NN configuration (no `--p1-mode`) keeps P1
 * heuristic; setting `--p1-mode` to one of the `nn-*` modes puts an
 * NN actor on P1 too, and `--p1-nn-weights` selects which model.
 */
import { Worker } from 'node:worker_threads';
import { spawn, type ChildProcess } from 'node:child_process';
import * as readline from 'node:readline';
import * as os from 'node:os';
import * as path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { GameVariant } from '../game/types.ts';
import type { BotDifficulty } from './types.ts';
import type {
  GameResult,
  JobResult,
  TournamentJob,
  VariantFlags,
} from './tournament-worker.ts';
import type { NnSideConfig } from './tournament-worker.ts';
import {
  runJobInProcess,
  VARIANT_BASELINE,
  VARIANT_FULL,
} from './tournament-worker.ts';

interface PairSpec {
  pair: [BotDifficulty, BotDifficulty];
  variants: [VariantFlags, VariantFlags];
  label: string;
  /** Per-side NN model overrides. Set when --p1-mode is used to put an
   *  NN on P1, so the harness can route different model files to each
   *  seat. Undefined for the standard heuristic-vs-NN configuration —
   *  the worker falls back to the job-level `nnWeightsPath` then. */
  nnPerSide?: { P1?: NnSideConfig; P2?: NnSideConfig };
}

type NnMode = 'nn' | 'nn-policy-only' | 'nn-value-only' | 'nn-rollout' | 'nn-full';

/** Derive `(VariantFlags, label-tag)` for one side from a `--mode`-style
 *  selector. Used both by the existing P2 pairing builder and by the
 *  P1-side overlay so the two sides stay symmetric and tagged
 *  consistently in the printed output. The `valueBlendOverride`
 *  argument matches the existing `--nn-value-blend` semantics: when
 *  set it overrides the mode's default 0.0/0.5/1.0. */
function nnFlagsForMode(
  mode: NnMode,
  valueBlendOverride?: number,
): { flags: VariantFlags; tag: string } {
  const useNnPolicy =
    mode === 'nn' || mode === 'nn-policy-only' || mode === 'nn-full';
  const blendDefault = (() => {
    switch (mode) {
      case 'nn-value-only':
      case 'nn-full':
        return 1.0;
      case 'nn':
        return 0.5;
      default:
        return 0;
    }
  })();
  const nnValueBlend = valueBlendOverride ?? blendDefault;
  const nnRolloutPolicy = mode === 'nn-rollout' || mode === 'nn-full';
  const flags: VariantFlags = {
    ...VARIANT_FULL,
    useNnPolicy,
    nnValueBlend,
    nnRolloutPolicy,
  };
  const blendStr = nnValueBlend > 0 ? `+nn-value(${nnValueBlend})` : '';
  const policyStr = useNnPolicy ? '+nn-policy' : '';
  const rolloutStr = nnRolloutPolicy ? '+nn-rollout' : '';
  const tagParts = [policyStr, rolloutStr, blendStr].filter(Boolean);
  return {
    flags,
    tag: tagParts.length > 0 ? tagParts.join(' ') : '+nn(?)',
  };
}

/** Display label for an NN weights file. Includes the parent directory
 *  so generations can be told apart even when the exporter's default
 *  basename collides (e.g. `gen1_h1500_200k_30ep/weights_ep30` vs
 *  `gen2_h1500_200k_30ep/weights_ep30`). Falls back to bare basename
 *  when the path has no parent (root-level files, etc.). */
function modelLabelFor(weightsPath: string): string {
  const base = path.basename(weightsPath, path.extname(weightsPath));
  const parent = path.basename(path.dirname(weightsPath));
  return parent && parent !== '.' && parent !== '' ? `${parent}/${base}` : base;
}

interface AggregatedResult extends PairSpec {
  games: GameResult[];
  totalDecisionMs: { P1: number; P2: number };
  totalDecisions: { P1: number; P2: number };
  totalIterations: { P1: number; P2: number };
  maxDecisionMs: { P1: number; P2: number };
}

type Mode =
  | 'ladder'
  | 'improvement'
  | 'tree-reuse'
  | 'mcts-solver'
  | 'parallel'
  | 'parallel-cost-neutral'
  | 'puct'
  | 'eval-upgrade'
  | 'nn'
  | 'nn-policy-only'
  | 'nn-value-only'
  | 'nn-rollout'
  | 'nn-full'
  | 'no-rollout';

/** Parse a single budget-sweep spec. Accepts "N" (both sides at N ms)
 *  or "NxM" (P1 at N, P2 at M). Returns the resolved (p1, p2) pair.
 *  Throws on malformed input. */
function parseBudgetSpec(spec: string): { p1: number; p2: number } {
  const trimmed = spec.trim();
  const xIdx = trimmed.indexOf('x');
  if (xIdx < 0) {
    const n = Number(trimmed);
    if (!Number.isFinite(n) || n <= 0) {
      throw new Error(`invalid budget sweep entry ${JSON.stringify(spec)}; expected "N" or "NxM"`);
    }
    return { p1: n, p2: n };
  }
  const p1 = Number(trimmed.slice(0, xIdx));
  const p2 = Number(trimmed.slice(xIdx + 1));
  if (!Number.isFinite(p1) || p1 <= 0 || !Number.isFinite(p2) || p2 <= 0) {
    throw new Error(`invalid budget sweep entry ${JSON.stringify(spec)}; expected "N" or "NxM"`);
  }
  return { p1, p2 };
}

function parseArgs(argv: string[]): {
  games: number;
  workers: number;
  mode: Mode;
  inline: boolean;
  budgetMs?: number;
  budgetMsP1?: number;
  budgetMsP2?: number;
  budgetSweep?: { p1: number; p2: number }[];
  pairOnly?: [BotDifficulty, BotDifficulty];
  gameVariant: GameVariant;
  nnWeightsPath?: string;
  nnBackend: 'pure-ts' | 'ort';
  nnValueBlend?: number;
  /** When set to one of the `nn-*` modes, P1 also runs an NN actor
   *  (default is heuristic). Lets the harness compare two NN models
   *  head-to-head rather than always using the heuristic as P1. */
  p1Mode?: NnMode;
  p1NnWeightsPath?: string;
  p1NnBackend: 'pure-ts' | 'ort';
  p1NnValueBlend?: number;
  disableRollouts: boolean;
  mulliganThreshold?: number;
  nnMulligan: boolean;
  p1MulliganThreshold?: number;
  p2MulliganThreshold?: number;
  p1NnMulligan: boolean;
  p2NnMulligan: boolean;
  seedOffset: number;
} {
  let games = 100;
  let workers = Math.max(1, Math.min(os.cpus().length - 2, 64));
  let mode: Mode = 'ladder';
  let inline = false;
  let budgetMs: number | undefined;
  let budgetMsP1: number | undefined;
  let budgetMsP2: number | undefined;
  let budgetSweep: { p1: number; p2: number }[] | undefined;
  let pairP1: BotDifficulty | undefined;
  let pairP2: BotDifficulty | undefined;
  let gameVariant: GameVariant = 'classic';
  let nnWeightsPath: string | undefined;
  let nnBackend: 'pure-ts' | 'ort' = 'pure-ts';
  let nnValueBlend: number | undefined;
  let p1Mode: NnMode | undefined;
  let p1NnWeightsPath: string | undefined;
  let p1NnBackend: 'pure-ts' | 'ort' = 'pure-ts';
  let p1NnValueBlend: number | undefined;
  let disableRollouts = false;
  let mulliganThreshold: number | undefined;
  let nnMulligan = false;
  let p1MulliganThreshold: number | undefined;
  let p2MulliganThreshold: number | undefined;
  let p1NnMulligan = false;
  let p2NnMulligan = false;
  let seedOffset = 0;
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--games') games = Number(argv[++i]) || games;
    else if (a === '--workers') workers = Number(argv[++i]) || workers;
    else if (a === '--seed-offset') {
      const v = Number(argv[++i]);
      if (!Number.isFinite(v) || !Number.isInteger(v) || v < 0) {
        throw new Error(`--seed-offset must be a non-negative integer, got ${argv[i]}`);
      }
      seedOffset = v;
    }
    else if (a === '--budget-ms') budgetMs = Number(argv[++i]) || budgetMs;
    else if (a === '--budget-ms-p1') budgetMsP1 = Number(argv[++i]) || budgetMsP1;
    else if (a === '--budget-ms-p2') budgetMsP2 = Number(argv[++i]) || budgetMsP2;
    else if (a === '--budget-sweep') {
      // Comma-separated list of budget specs. Each entry is either "N"
      // (both sides at N ms) or "NxM" (P1 at N, P2 at M). Runs the
      // selected mode + pairing once per entry, sequentially, with a
      // banner before each. Useful for asking "how does win rate scale
      // with wall-clock?" in a single command.
      const spec = argv[++i];
      budgetSweep = spec.split(',').map((s) => parseBudgetSpec(s));
    } else if (a === '--p1-difficulty' || a === '--p2-difficulty') {
      const d = argv[++i];
      if (d !== 'easy' && d !== 'medium' && d !== 'hard') {
        throw new Error(`unknown difficulty ${d}; expected easy|medium|hard`);
      }
      if (a === '--p1-difficulty') pairP1 = d;
      else pairP2 = d;
    }
    else if (a === '--nn-weights') nnWeightsPath = argv[++i];
    else if (a === '--nn-backend') {
      const b = argv[++i];
      if (b === 'pure-ts' || b === 'ort') nnBackend = b;
      else throw new Error(`unknown --nn-backend ${b} (use pure-ts or ort)`);
    } else if (a === '--nn-value-blend') {
      const v = Number(argv[++i]);
      if (Number.isFinite(v) && v >= 0 && v <= 1) nnValueBlend = v;
      else throw new Error(`--nn-value-blend must be in [0, 1], got ${argv[i]}`);
    } else if (a === '--p1-mode') {
      // Parallel surface to --mode but specifically scoped to P1.
      // Accepts the same nn-* selector vocabulary; `heuristic` is
      // the default when the flag is absent. Letting P1 carry an NN
      // actor unlocks NN-vs-NN tournaments (gen2 vs gen1 etc.) on
      // top of the existing heuristic-vs-NN pairing list.
      const m = argv[++i];
      if (
        m === 'nn' ||
        m === 'nn-policy-only' ||
        m === 'nn-value-only' ||
        m === 'nn-rollout' ||
        m === 'nn-full'
      ) {
        p1Mode = m;
      } else if (m === 'heuristic') {
        p1Mode = undefined;
      } else {
        throw new Error(
          `unknown --p1-mode ${m} (use heuristic, nn, nn-policy-only, nn-value-only, nn-rollout, or nn-full)`,
        );
      }
    } else if (a === '--p1-nn-weights') p1NnWeightsPath = argv[++i];
    else if (a === '--p1-nn-backend') {
      const b = argv[++i];
      if (b === 'pure-ts' || b === 'ort') p1NnBackend = b;
      else throw new Error(`unknown --p1-nn-backend ${b} (use pure-ts or ort)`);
    } else if (a === '--p1-nn-value-blend') {
      const v = Number(argv[++i]);
      if (Number.isFinite(v) && v >= 0 && v <= 1) p1NnValueBlend = v;
      else throw new Error(`--p1-nn-value-blend must be in [0, 1], got ${argv[i]}`);
    } else if (a === '--disable-rollouts') {
      // Forces rollouts off on BOTH sides of every pairing, regardless
      // of mode. Useful for isolating "does the rollout phase actually
      // help?" within an otherwise-NN config — e.g. `nn-full
      // --disable-rollouts` strips the bad NN-policy rollout step and
      // leaves us with NN policy at root + NN value at leaves only.
      disableRollouts = true;
    } else if (a === '--mulligan') {
      const v = Number(argv[++i]);
      if (Number.isFinite(v) && v > 0) mulliganThreshold = v;
      else throw new Error(`--mulligan requires a positive threshold (e.g. 14.0 for 50th percentile)`);
    } else if (a === '--nn-mulligan') {
      nnMulligan = true;
    } else if (a === '--p1-mulligan') {
      const v = Number(argv[++i]);
      if (Number.isFinite(v) && v > 0) p1MulliganThreshold = v;
      else throw new Error(`--p1-mulligan requires a positive threshold`);
    } else if (a === '--p2-mulligan') {
      const v = Number(argv[++i]);
      if (Number.isFinite(v) && v > 0) p2MulliganThreshold = v;
      else throw new Error(`--p2-mulligan requires a positive threshold`);
    } else if (a === '--p1-nn-mulligan') {
      p1NnMulligan = true;
    } else if (a === '--p2-nn-mulligan') {
      p2NnMulligan = true;
    } else if (a === '--variant') {
      const v = argv[++i];
      if (v === 'classic' || v === 'category-registry') gameVariant = v;
      else throw new Error(`unknown variant ${v}`);
    } else if (a === '--mode') {
      const m = argv[++i];
      if (
        m === 'ladder' ||
        m === 'improvement' ||
        m === 'tree-reuse' ||
        m === 'mcts-solver' ||
        m === 'parallel' ||
        m === 'parallel-cost-neutral' ||
        m === 'puct' ||
        m === 'eval-upgrade' ||
        m === 'nn' ||
        m === 'nn-policy-only' ||
        m === 'nn-value-only' ||
        m === 'nn-rollout' ||
        m === 'nn-full' ||
        m === 'no-rollout'
      ) {
        mode = m;
      }
    } else if (a === '--inline') inline = true;
  }
  if (mode.startsWith('nn') && !nnWeightsPath) {
    throw new Error(
      `--mode ${mode} requires --nn-weights <path>. Export a model with ` +
        `\`python -m bot.training.export --ckpt ... --out weights.json\` first.`,
    );
  }
  if (p1Mode !== undefined && !p1NnWeightsPath) {
    throw new Error(
      `--p1-mode ${p1Mode} requires --p1-nn-weights <path>. Export the ` +
        `comparison model with \`python -m bot.training.export\` first.`,
    );
  }
  if (p1Mode !== undefined && !mode.startsWith('nn')) {
    // Allowing --p1-mode without --mode pointing at an nn-* mode would
    // be ambiguous (P2 would silently fall back to the ladder). The
    // expected use case is NN-vs-NN, where both sides need a model.
    throw new Error(
      `--p1-mode requires --mode to also be one of the nn-* selectors ` +
        `(got --mode ${mode}). For heuristic-vs-NN, leave --p1-mode unset.`,
    );
  }
  if ((pairP1 !== undefined) !== (pairP2 !== undefined)) {
    throw new Error('--p1-difficulty and --p2-difficulty must be set together');
  }
  const pairOnly: [BotDifficulty, BotDifficulty] | undefined =
    pairP1 !== undefined && pairP2 !== undefined ? [pairP1, pairP2] : undefined;
  return {
    games, workers, mode, inline, budgetMs, budgetMsP1, budgetMsP2,
    budgetSweep, pairOnly,
    gameVariant, nnWeightsPath, nnBackend, nnValueBlend,
    p1Mode, p1NnWeightsPath, p1NnBackend, p1NnValueBlend,
    disableRollouts, mulliganThreshold, nnMulligan,
    p1MulliganThreshold, p2MulliganThreshold, p1NnMulligan, p2NnMulligan,
    seedOffset,
  };
}

function buildPairings(mode: Mode, nnValueBlendOverride?: number): PairSpec[] {
  if (mode === 'ladder') {
    const ds: BotDifficulty[] = ['easy', 'medium', 'hard'];
    const out: PairSpec[] = [];
    for (let i = 0; i < ds.length; i++) {
      for (let j = i; j < ds.length; j++) {
        out.push({
          pair: [ds[i], ds[j]],
          variants: [VARIANT_FULL, VARIANT_FULL],
          label: `${ds[i]} vs ${ds[j]} (improved)`,
        });
      }
    }
    return out;
  }
  if (mode === 'improvement') {
    return [
      {
        pair: ['medium', 'medium'],
        variants: [VARIANT_BASELINE, VARIANT_FULL],
        label: 'medium baseline vs medium improved',
      },
      {
        pair: ['hard', 'hard'],
        variants: [VARIANT_BASELINE, VARIANT_FULL],
        label: 'hard baseline vs hard improved',
      },
    ];
  }
  if (mode === 'tree-reuse') {
    // Holds informedSampling + mctsSolver constant (off) and toggles
    // only treeReuse so the comparison isolates that upgrade.
    const without: VariantFlags = {
      informedSampling: false,
      treeReuse: false,
      mctsSolver: false,
      puct: false,
      parallelism: 1,
    };
    const withReuse: VariantFlags = {
      informedSampling: false,
      treeReuse: true,
      mctsSolver: false,
      puct: false,
      parallelism: 1,
    };
    return [
      {
        pair: ['medium', 'medium'],
        variants: [without, withReuse],
        label: 'medium no-tree-reuse vs medium tree-reuse',
      },
      {
        pair: ['hard', 'hard'],
        variants: [without, withReuse],
        label: 'hard no-tree-reuse vs hard tree-reuse',
      },
    ];
  }
  if (mode === 'mcts-solver') {
    // Holds tree-reuse on (it landed first and is now the new baseline).
    // Toggles only mctsSolver. informedSampling stays off so we don't
    // muddy the experiment with another change.
    const without: VariantFlags = {
      informedSampling: false,
      treeReuse: true,
      mctsSolver: false,
      puct: false,
      parallelism: 1,
    };
    const withSolver: VariantFlags = {
      informedSampling: false,
      treeReuse: true,
      mctsSolver: true,
      puct: false,
      parallelism: 1,
    };
    return [
      {
        pair: ['medium', 'medium'],
        variants: [without, withSolver],
        label: 'medium no-solver vs medium +mcts-solver',
      },
      {
        pair: ['hard', 'hard'],
        variants: [without, withSolver],
        label: 'hard no-solver vs hard +mcts-solver',
      },
    ];
  }
  if (mode === 'parallel-cost-neutral') {
    // Same total compute budget on both sides: 4 roots each running for
    // budget/4 ms. Tests whether ensemble determinization is a win even
    // when we *don't* get extra wall-clock from parallel hardware.
    const single: VariantFlags = {
      informedSampling: false,
      treeReuse: true,
      mctsSolver: true,
      puct: false,
      parallelism: 1,
    };
    const ensemble4: VariantFlags = {
      informedSampling: false,
      treeReuse: false,
      mctsSolver: true,
      puct: false,
      parallelism: 4,
      costNeutralParallel: true,
    };
    return [
      {
        pair: ['medium', 'medium'],
        variants: [single, ensemble4],
        label: 'medium 1 root vs medium 4 roots (cost-neutral, /4 budget)',
      },
      {
        pair: ['hard', 'hard'],
        variants: [single, ensemble4],
        label: 'hard 1 root vs hard 4 roots (cost-neutral, /4 budget)',
      },
    ];
  }
  if (mode === 'parallel') {
    // 1-tree vs 4-tree root parallelism. Tree reuse + MCTS-Solver land
    // on both sides so we isolate the parallelism contribution. Note
    // the per-decision wall clock for the K=4 side is ~4× longer
    // (sequential simulation of what a multi-core machine would do
    // concurrently) — interpret iter counts accordingly.
    const single: VariantFlags = {
      informedSampling: false,
      treeReuse: true,
      mctsSolver: true,
      puct: false,
      parallelism: 1,
    };
    const parallel4: VariantFlags = {
      informedSampling: false,
      // Tree reuse currently incompatible with parallelism (each tree
      // would need its own session); disable so the comparison is
      // honest. Composition is a future improvement.
      treeReuse: false,
      mctsSolver: true,
      puct: false,
      parallelism: 4,
    };
    return [
      {
        pair: ['medium', 'medium'],
        variants: [single, parallel4],
        label: 'medium 1 root vs medium 4 roots (parallel)',
      },
      {
        pair: ['hard', 'hard'],
        variants: [single, parallel4],
        label: 'hard 1 root vs hard 4 roots (parallel)',
      },
    ];
  }
  if (mode === 'eval-upgrade') {
    // Holds the search-side flags constant on both sides (everything on
    // for the running baseline). Toggles only `enhancedHeuristic` so we
    // can measure the gain from the synergy / followup / rank-prior /
    // denial terms in isolation.
    const without: VariantFlags = {
      informedSampling: true,
      treeReuse: true,
      mctsSolver: true,
      puct: true,
      parallelism: 1,
      enhancedHeuristic: false,
    };
    const withEval: VariantFlags = {
      informedSampling: true,
      treeReuse: true,
      mctsSolver: true,
      puct: true,
      parallelism: 1,
      enhancedHeuristic: true,
    };
    return [
      {
        pair: ['easy', 'easy'],
        variants: [without, withEval],
        label: 'easy old-eval vs easy +new-eval',
      },
      {
        pair: ['medium', 'medium'],
        variants: [without, withEval],
        label: 'medium old-eval vs medium +new-eval',
      },
      {
        pair: ['hard', 'hard'],
        variants: [without, withEval],
        label: 'hard old-eval vs hard +new-eval',
      },
    ];
  }
  if (mode === 'puct') {
    // Holds tree-reuse + MCTS-Solver on (the new running baseline).
    // Toggles only PUCT priors. informedSampling stays off so the
    // comparison isolates the PUCT contribution.
    const without: VariantFlags = {
      informedSampling: false,
      treeReuse: true,
      mctsSolver: true,
      puct: false,
      parallelism: 1,
    };
    const withPuct: VariantFlags = {
      informedSampling: false,
      treeReuse: true,
      mctsSolver: true,
      puct: true,
      parallelism: 1,
    };
    return [
      {
        pair: ['medium', 'medium'],
        variants: [without, withPuct],
        label: 'medium no-puct vs medium +puct',
      },
      {
        pair: ['hard', 'hard'],
        variants: [without, withPuct],
        label: 'hard no-puct vs hard +puct',
      },
    ];
  }
  if (
    mode === 'nn' ||
    mode === 'nn-policy-only' ||
    mode === 'nn-value-only' ||
    mode === 'nn-rollout' ||
    mode === 'nn-full'
  ) {
    // Common baseline = current FULL config (tree-reuse + MCTS-Solver +
    // PUCT + informed sampling, no NN). The NN side enables one or
    // more NN heads on top of the same search-side configuration so
    // the A/B isolates exactly the NN contribution.
    const baseline: VariantFlags = {
      ...VARIANT_FULL,
      useNnPolicy: false,
      nnValueBlend: 0,
      nnRolloutPolicy: false,
    };
    const { flags: withNn, tag } = nnFlagsForMode(mode, nnValueBlendOverride);
    return [
      {
        pair: ['medium', 'medium'],
        variants: [baseline, withNn],
        label: `medium heuristic vs medium ${tag}`,
      },
      {
        pair: ['hard', 'hard'],
        variants: [baseline, withNn],
        label: `hard heuristic vs hard ${tag}`,
      },
    ];
  }
  if (mode === 'no-rollout') {
    // A/B whether the rollout phase actually contributes anything for
    // a heuristic-only configuration. Both sides keep the full search-
    // side feature set (informed sampling + MCTS-Solver + PUCT + tree
    // reuse + enhanced heuristic); the only difference is whether the
    // leaf gets a rollout play-out before being scored.
    const withRollouts: VariantFlags = { ...VARIANT_FULL };
    const noRollouts: VariantFlags = { ...VARIANT_FULL, disableRollouts: true };
    return [
      {
        pair: ['medium', 'medium'],
        variants: [withRollouts, noRollouts],
        label: 'medium +rollouts vs medium no-rollouts',
      },
      {
        pair: ['hard', 'hard'],
        variants: [withRollouts, noRollouts],
        label: 'hard +rollouts vs hard no-rollouts',
      },
    ];
  }
  return [
    {
      pair: ['medium', 'medium'],
      variants: [VARIANT_BASELINE, VARIANT_FULL],
      label: `medium baseline vs medium improved (mode=${mode}, fallback)`,
    },
    {
      pair: ['hard', 'hard'],
      variants: [VARIANT_BASELINE, VARIANT_FULL],
      label: `hard baseline vs hard improved (mode=${mode}, fallback)`,
    },
  ];
}

function chunkJobs(
  spec: PairSpec,
  totalGames: number,
  workerCount: number,
  budgetMsOverride?: number,
  gameVariant: GameVariant = 'classic',
  nnWeightsPath?: string,
  nnBackend: 'pure-ts' | 'ort' = 'pure-ts',
  budgetMsPerSeatOverride?: [number | undefined, number | undefined],
  seedOffset = 0,
): TournamentJob[] {
  const perWorker = Math.ceil(totalGames / workerCount);
  const jobs: TournamentJob[] = [];
  for (let w = 0; w < workerCount; w++) {
    const remaining = totalGames - w * perWorker;
    if (remaining <= 0) break;
    const games = Math.min(perWorker, remaining);
    jobs.push({
      jobId: w,
      pair: spec.pair,
      variants: spec.variants,
      games,
      baseSeed: (w + seedOffset) * 7919 + 1,
      budgetMsOverride,
      gameVariant,
      nnWeightsPath,
      nnBackend,
      budgetMsPerSeatOverride,
      nnPerSide: spec.nnPerSide,
    });
  }
  return jobs;
}

function runJobInWorker(workerScript: string, job: TournamentJob): Promise<JobResult> {
  return new Promise((resolve, reject) => {
    // Workers don't inherit the parent process's `--import` flag, so we
    // have to re-register the tsx loader for each worker we spawn. Both
    // `tsx/esm` (loader-only) and `tsx` (alias) work in Node ≥ 20.6 via
    // --import; we use `tsx/esm` for explicitness.
    const worker = new Worker(workerScript, {
      workerData: job,
      execArgv: ['--import', 'tsx/esm'],
    });
    worker.once('message', (msg: JobResult | { jobError: string }) => {
      // The worker uses `{ jobError }` to surface caught exceptions
      // (e.g. missing model.onnx, ORT load failure). Treat it as a
      // hard reject so the parent prints the underlying message
      // instead of crashing on an undefined `.games` field.
      if ('jobError' in msg) {
        reject(new Error(msg.jobError));
      } else {
        resolve(msg);
      }
      worker.terminate();
    });
    worker.once('error', (err) => {
      reject(err);
      worker.terminate();
    });
    worker.once('exit', (code) => {
      if (code !== 0) reject(new Error(`worker exited with code ${code}`));
    });
  });
}

/** Run a job in-process (no worker threads). The worker is now async
 *  so this is a thin wrapper that just propagates the promise. */
async function runJobInline(job: TournamentJob): Promise<JobResult> {
  return runJobInProcess(job);
}

async function runPair(
  spec: PairSpec,
  totalGames: number,
  workerCount: number,
  workerScript: string,
  inline: boolean,
  budgetMsOverride?: number,
  gameVariant: GameVariant = 'classic',
  nnWeightsPath?: string,
  nnBackend: 'pure-ts' | 'ort' = 'pure-ts',
  budgetMsPerSeatOverride?: [number | undefined, number | undefined],
  seedOffset = 0,
): Promise<AggregatedResult> {
  if (inline) {
    const jobs = chunkJobs(
      spec, totalGames, workerCount, budgetMsOverride, gameVariant, nnWeightsPath, nnBackend,
      budgetMsPerSeatOverride, seedOffset,
    );
    const results = await Promise.all(jobs.map((j) => runJobInline(j)));
    return aggregateResults(spec, results);
  }

  // Dynamic queue with child processes. Each child has its own event
  // loop so ORT completion callbacks don't queue behind other workers
  // (the root cause of budget violations at high parallelism with
  // worker_threads).
  const here = path.dirname(fileURLToPath(import.meta.url));
  const childScript = path.join(here, 'tournament-child.ts');

  const agg: AggregatedResult = {
    ...spec,
    games: [],
    totalDecisionMs: { P1: 0, P2: 0 },
    totalDecisions: { P1: 0, P2: 0 },
    totalIterations: { P1: 0, P2: 0 },
    maxDecisionMs: { P1: 0, P2: 0 },
  };

  const initMsg = {
    type: 'init',
    pair: spec.pair,
    variants: spec.variants,
    budgetMsOverride,
    budgetMsPerSeatOverride,
    gameVariant,
    nnWeightsPath,
    nnBackend,
    nnPerSide: spec.nnPerSide,
  };

  let nextGame = 0;
  let completed = 0;
  const actualWorkers = Math.min(workerCount, totalGames);

  interface ChildWorker {
    proc: ChildProcess;
    ready: boolean;
    exited: boolean;
  }

  return new Promise((resolve, reject) => {
    let failed = false;
    const children: ChildWorker[] = [];

    function sendTo(cw: ChildWorker, msg: Record<string, unknown>): void {
      if (cw.exited || !cw.proc.stdin || cw.proc.stdin.destroyed) return;
      cw.proc.stdin.write(JSON.stringify(msg) + '\n');
    }

    function dispatch(cw: ChildWorker): void {
      if (nextGame >= totalGames) {
        sendTo(cw, { type: 'done' });
        return;
      }
      const gameIndex = nextGame++;
      const seed = (seedOffset + gameIndex) * 7919 + 1;
      sendTo(cw, { type: 'task', gameIndex, seed });
    }

    function onResult(msg: Record<string, unknown>): void {
      if (failed) return;
      const game = msg.game as GameResult;
      agg.games.push(game);
      const tDMs = msg.totalDecisionMs as { P1: number; P2: number };
      const tDs = msg.totalDecisions as { P1: number; P2: number };
      const tIs = msg.totalIterations as { P1: number; P2: number };
      const mDMs = msg.maxDecisionMs as { P1: number; P2: number };
      agg.totalDecisionMs.P1 += tDMs.P1;
      agg.totalDecisionMs.P2 += tDMs.P2;
      agg.totalDecisions.P1 += tDs.P1;
      agg.totalDecisions.P2 += tDs.P2;
      agg.totalIterations.P1 += tIs.P1;
      agg.totalIterations.P2 += tIs.P2;
      agg.maxDecisionMs.P1 = Math.max(agg.maxDecisionMs.P1, mDMs.P1);
      agg.maxDecisionMs.P2 = Math.max(agg.maxDecisionMs.P2, mDMs.P2);
      completed++;
      if (completed >= totalGames) {
        for (const cw of children) {
          if (!cw.exited) { sendTo(cw, { type: 'done' }); }
        }
        resolve(agg);
      }
    }

    for (let i = 0; i < actualWorkers; i++) {
      const proc = spawn(process.execPath, ['--import', 'tsx/esm', childScript], {
        stdio: ['pipe', 'pipe', 'inherit'],
        env: process.env,
      });
      const cw: ChildWorker = { proc, ready: false, exited: false };
      children.push(cw);

      const rl = readline.createInterface({ input: proc.stdout!, crlfDelay: Infinity });
      rl.on('line', (line: string) => {
        if (!line || failed) return;
        let msg: Record<string, unknown>;
        try { msg = JSON.parse(line); } catch { return; }

        if (msg.type === 'ready') {
          cw.ready = true;
          dispatch(cw);
          return;
        }
        if (msg.type === 'result') {
          onResult(msg);
          if (!failed && nextGame < totalGames) dispatch(cw);
          return;
        }
        if (msg.type === 'error') {
          failed = true;
          for (const c of children) { if (!c.exited) c.proc.kill(); }
          reject(new Error(msg.message as string));
        }
      });

      proc.on('exit', () => { cw.exited = true; });
      proc.on('error', (err) => {
        if (!failed) {
          failed = true;
          for (const c of children) { if (!c.exited) c.proc.kill(); }
          reject(err);
        }
      });

      // Send init — child will reply 'ready' then we dispatch first task
      sendTo(cw, initMsg);
    }
  });
}

function aggregateResults(spec: PairSpec, results: JobResult[]): AggregatedResult {
  const agg: AggregatedResult = {
    ...spec,
    games: [],
    totalDecisionMs: { P1: 0, P2: 0 },
    totalDecisions: { P1: 0, P2: 0 },
    totalIterations: { P1: 0, P2: 0 },
    maxDecisionMs: { P1: 0, P2: 0 },
  };
  for (const r of results) {
    agg.games.push(...r.games);
    agg.totalDecisionMs.P1 += r.totalDecisionMs.P1;
    agg.totalDecisionMs.P2 += r.totalDecisionMs.P2;
    agg.totalDecisions.P1 += r.totalDecisions.P1;
    agg.totalDecisions.P2 += r.totalDecisions.P2;
    agg.totalIterations.P1 += r.totalIterations.P1;
    agg.totalIterations.P2 += r.totalIterations.P2;
    agg.maxDecisionMs.P1 = Math.max(agg.maxDecisionMs.P1, r.maxDecisionMs.P1);
    agg.maxDecisionMs.P2 = Math.max(agg.maxDecisionMs.P2, r.maxDecisionMs.P2);
  }
  return agg;
}

/** 95% Wilson confidence interval for a win rate. We want this rather
 *  than a normal-approximation interval because at small N (or extreme
 *  win rates) the normal approximation is wrong. */
function wilson95(wins: number, n: number): { lo: number; hi: number } {
  if (n === 0) return { lo: 0, hi: 0 };
  const z = 1.96;
  const phat = wins / n;
  const denom = 1 + (z * z) / n;
  const center = phat + (z * z) / (2 * n);
  const half = z * Math.sqrt((phat * (1 - phat) + (z * z) / (4 * n)) / n);
  return {
    lo: Math.max(0, (center - half) / denom),
    hi: Math.min(1, (center + half) / denom),
  };
}

function fmt(agg: AggregatedResult): string {
  const n = agg.games.length;
  let p1Wins = 0, p2Wins = 0, draws = 0, totalTurns = 0;
  for (const g of agg.games) {
    totalTurns += g.turns;
    if (g.winner === 'P1') p1Wins++;
    else if (g.winner === 'P2') p2Wins++;
    else draws++;
  }
  const p1Rate = p1Wins / n;
  const p2Rate = p2Wins / n;
  const ci1 = wilson95(p1Wins, n);
  const ci2 = wilson95(p2Wins, n);
  const avgDecisionMs = (seat: 'P1' | 'P2') =>
    agg.totalDecisions[seat] > 0
      ? (agg.totalDecisionMs[seat] / agg.totalDecisions[seat]).toFixed(1)
      : '—';
  const avgIters = (seat: 'P1' | 'P2') =>
    agg.totalDecisions[seat] > 0
      ? (agg.totalIterations[seat] / agg.totalDecisions[seat]).toFixed(0)
      : '—';
  return [
    `${agg.label}`,
    `  games:        ${n}`,
    `  P1 wins:      ${p1Wins} (${(p1Rate * 100).toFixed(1)}%, 95% CI [${(ci1.lo * 100).toFixed(1)}, ${(ci1.hi * 100).toFixed(1)}])`,
    `  P2 wins:      ${p2Wins} (${(p2Rate * 100).toFixed(1)}%, 95% CI [${(ci2.lo * 100).toFixed(1)}, ${(ci2.hi * 100).toFixed(1)}])`,
    `  draws:        ${draws}`,
    `  avg turns:    ${(totalTurns / n).toFixed(1)}`,
    `  avg ms/move:  P1 ${avgDecisionMs('P1')} | P2 ${avgDecisionMs('P2')}`,
    `  max ms/move:  P1 ${agg.maxDecisionMs.P1} | P2 ${agg.maxDecisionMs.P2}`,
    `  ISMCTS iters: P1 ${avgIters('P1')} | P2 ${avgIters('P2')}`,
    ...(() => {
      const p1Mull = agg.games.filter(g => g.mulliganed?.P1).length;
      const p2Mull = agg.games.filter(g => g.mulliganed?.P2).length;
      if (p1Mull > 0 || p2Mull > 0) {
        return [`  mulliganed:   P1 ${p1Mull}/${n} (${(p1Mull/n*100).toFixed(0)}%) | P2 ${p2Mull}/${n} (${(p2Mull/n*100).toFixed(0)}%)`];
      }
      return [];
    })(),
  ].join('\n');
}

async function main(): Promise<void> {
  const {
    games, workers, mode, inline, budgetMs, budgetMsP1, budgetMsP2,
    budgetSweep, pairOnly,
    gameVariant, nnWeightsPath, nnBackend, nnValueBlend,
    p1Mode, p1NnWeightsPath, p1NnBackend, p1NnValueBlend,
    disableRollouts, mulliganThreshold, nnMulligan,
    p1MulliganThreshold, p2MulliganThreshold, p1NnMulligan, p2NnMulligan,
    seedOffset,
  } = parseArgs(process.argv.slice(2));
  const here = path.dirname(fileURLToPath(import.meta.url));
  const workerScript = path.join(here, 'tournament-worker-shim.mjs');

  const useInline = inline || workers <= 1;
  let pairings = buildPairings(mode, nnValueBlend);
  if (pairOnly) {
    // --p1-difficulty / --p2-difficulty restricts the run to a single
    // pairing of our choosing, overriding whatever the mode produced.
    // Useful for budget-sweep experiments where we want medium-vs-hard
    // (or medium-vs-medium) specifically, without running the full
    // ladder's 6 pairings for every budget step.
    const [d1, d2] = pairOnly;
    pairings = [
      {
        pair: [d1, d2],
        variants: [VARIANT_FULL, VARIANT_FULL],
        label: `${d1} vs ${d2}`,
      },
    ];
  }
  if (p1Mode !== undefined && p1NnWeightsPath !== undefined) {
    // NN-vs-NN tournament. parseArgs guarantees --mode is one of the
    // nn-* selectors when --p1-mode is set, so we can re-derive both
    // sides' flags from their respective modes via `nnFlagsForMode`.
    // This makes the overlay robust to the pairOnly override that
    // wipes mode-derived flags from buildPairings(): we don't depend
    // on the existing pair's variants — only on its difficulty pair.
    // P1 routes to its own weights via `nnPerSide`; P2 falls back to
    // the job-level nnWeightsPath/nnBackend through the worker's
    // resolveSideNnSource helper, which is enough for gen-vs-gen.
    const p2Mode = mode as NnMode;
    const { flags: p1Flags, tag: p1Tag } = nnFlagsForMode(p1Mode, p1NnValueBlend);
    const { flags: p2Flags, tag: p2Tag } = nnFlagsForMode(p2Mode, nnValueBlend);
    const p1ModelLabel = modelLabelFor(p1NnWeightsPath);
    const p2ModelLabel = nnWeightsPath ? modelLabelFor(nnWeightsPath) : 'nn';
    pairings = pairings.map((p) => ({
      pair: p.pair,
      variants: [p1Flags, p2Flags],
      label: `${p.pair[0]} ${p1Tag}(${p1ModelLabel}) vs ${p.pair[1]} ${p2Tag}(${p2ModelLabel})`,
      nnPerSide: {
        P1: { weightsPath: p1NnWeightsPath, backend: p1NnBackend },
      },
    }));
  }
  if (disableRollouts) {
    pairings = pairings.map((p) => ({
      ...p,
      variants: [
        { ...p.variants[0], disableRollouts: true },
        { ...p.variants[1], disableRollouts: true },
      ],
    }));
  }
  if (mulliganThreshold != null) {
    pairings = pairings.map((p) => ({
      ...p,
      variants: [
        { ...p.variants[0], mulliganThreshold },
        { ...p.variants[1], mulliganThreshold },
      ],
    }));
  }
  if (nnMulligan) {
    pairings = pairings.map((p) => ({
      ...p,
      variants: [
        { ...p.variants[0], nnMulligan: true },
        { ...p.variants[1], nnMulligan: true },
      ],
    }));
  }
  // Per-side mulligan overrides (for asymmetric A/B tests)
  if (p1MulliganThreshold != null || p1NnMulligan || p2MulliganThreshold != null || p2NnMulligan) {
    pairings = pairings.map((p) => ({
      ...p,
      variants: [
        {
          ...p.variants[0],
          ...(p1MulliganThreshold != null ? { mulliganThreshold: p1MulliganThreshold } : {}),
          ...(p1NnMulligan ? { nnMulligan: true } : {}),
        },
        {
          ...p.variants[1],
          ...(p2MulliganThreshold != null ? { mulliganThreshold: p2MulliganThreshold } : {}),
          ...(p2NnMulligan ? { nnMulligan: true } : {}),
        },
      ],
    }));
  }

  // Build the list of (sweep step) budget configs to run through. When
  // --budget-sweep is unset this is a single entry that respects the
  // existing --budget-ms / --budget-ms-pN flags.
  interface BudgetStep {
    label: string;
    budgetMs?: number;
    perSeatBudget?: [number | undefined, number | undefined];
  }
  const defaultPerSeat: [number | undefined, number | undefined] | undefined =
    budgetMsP1 !== undefined || budgetMsP2 !== undefined
      ? [budgetMsP1, budgetMsP2]
      : undefined;
  const steps: BudgetStep[] = budgetSweep
    ? budgetSweep.map(({ p1, p2 }) =>
        p1 === p2
          ? { label: `budget=${p1}ms`, budgetMs: p1, perSeatBudget: undefined }
          : { label: `budget=P1:${p1}ms|P2:${p2}ms`, perSeatBudget: [p1, p2] },
      )
    : [{
        label: defaultPerSeat
          ? `budget=P1:${defaultPerSeat[0] ?? budgetMs ?? '(preset)'}ms|P2:${defaultPerSeat[1] ?? budgetMs ?? '(preset)'}ms`
          : budgetMs
            ? `budget=${budgetMs}ms`
            : 'budget=(presets)',
        budgetMs,
        perSeatBudget: defaultPerSeat,
      }];

  const execMode = useInline ? 'inline' : `${workers} workers`;
  const variantSuffix = gameVariant !== 'classic' ? `, variant=${gameVariant}` : '';
  const nnSuffix = nnWeightsPath
    ? p1NnWeightsPath
      ? `, nn(P1)=${modelLabelFor(p1NnWeightsPath)} (${p1NnBackend}) vs nn(P2)=${modelLabelFor(nnWeightsPath)} (${nnBackend})`
      : `, nn=${modelLabelFor(nnWeightsPath)} (${nnBackend})`
    : '';
  const rolloutSuffix = disableRollouts ? ', rollouts=off (override)' : '';
  const sweepSuffix = budgetSweep ? `, sweep=${budgetSweep.length} step(s)` : '';
  const seedSuffix = seedOffset > 0 ? `, seed-offset=${seedOffset}` : '';
  console.log(
    `bot tournament — mode=${mode}, games/pairing=${games}, exec=${execMode}${variantSuffix}${nnSuffix}${rolloutSuffix}${sweepSuffix}${seedSuffix}`,
  );
  console.log('---');

  const tStart = Date.now();
  // Aggregate row of (step label, pairing label, P1 win count, P2 win count, draws)
  const sweepRows: Array<{
    step: string;
    pair: string;
    p1Wins: number;
    p2Wins: number;
    draws: number;
    total: number;
  }> = [];
  for (const step of steps) {
    if (budgetSweep) {
      console.log(`\n=== sweep step: ${step.label} ===`);
    }
    for (const spec of pairings) {
      const t0 = Date.now();
      process.stdout.write(`▶ ${spec.label} (${games} games)…\n`);
      try {
        const result = await runPair(
          spec,
          games,
          workers,
          workerScript,
          useInline,
          step.budgetMs,
          gameVariant,
          nnWeightsPath,
          nnBackend,
          step.perSeatBudget,
          seedOffset,
        );
        const elapsedSec = ((Date.now() - t0) / 1000).toFixed(1);
        console.log(fmt(result));
        console.log(`  wall-clock:   ${elapsedSec}s`);
        console.log('');
        const p1Wins = result.games.filter((g) => g.winner === 'P1').length;
        const p2Wins = result.games.filter((g) => g.winner === 'P2').length;
        const draws = result.games.length - p1Wins - p2Wins;
        sweepRows.push({
          step: step.label,
          pair: spec.label,
          p1Wins, p2Wins, draws, total: result.games.length,
        });
      } catch (err) {
        console.error(`pairing "${spec.label}" failed:`, err);
      }
    }
  }

  // Sweep summary table: only print when there's more than one row to
  // compare, and only when a sweep was actually requested (single
  // tournament runs already self-print their pairing summaries).
  if (budgetSweep && sweepRows.length > 1) {
    console.log('\n========== sweep summary ==========');
    const pairWidth = Math.max(
      'pair'.length,
      ...sweepRows.map((r) => r.pair.length),
    );
    const stepWidth = Math.max(
      'step'.length,
      ...sweepRows.map((r) => r.step.length),
    );
    const header =
      'step'.padEnd(stepWidth) +
      '  ' +
      'pair'.padEnd(pairWidth) +
      '  ' +
      'P1 wins / P2 wins (P1 %)';
    console.log(header);
    console.log('-'.repeat(header.length));
    for (const r of sweepRows) {
      const pct = r.total > 0 ? (100 * r.p1Wins) / r.total : 0;
      const drawsSuffix = r.draws > 0 ? `, ${r.draws} draws` : '';
      console.log(
        r.step.padEnd(stepWidth) +
        '  ' +
        r.pair.padEnd(pairWidth) +
        `  ${r.p1Wins} / ${r.p2Wins} (P1 ${pct.toFixed(1)}%${drawsSuffix})`,
      );
    }
  }

  const totalSec = ((Date.now() - tStart) / 1000).toFixed(1);
  console.log(`\ntournament total wall-clock: ${totalSec}s`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
