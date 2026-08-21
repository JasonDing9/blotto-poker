import type { GameState, PlayerId } from '../game/types.ts';
import type { BotConfig } from './types.ts';
import { sampleWorld, buildPublicView } from './observer.ts';
import {
  type Move,
  moveKey,
  legalMoves,
  applyMoveDescriptorInPlace,
} from './moves.ts';
import { evaluateState, scoreAllActions } from './heuristic.ts';
import { cloneStateForSim } from './sim.ts';
import { isEndgameSolvable, solveEndgame } from './endgame.ts';
import type { BotAction } from './types.ts';
import type { INNBackend } from './nn-backend.ts';

/**
 * Information Set Monte Carlo Tree Search.
 *
 * Each tree node represents an information set from the bot's POV (i.e.
 * "the public state plus our hand"). Each iteration:
 *
 *   1. Sample a determinization (one possible opponent hand + deck order
 *      consistent with public information).
 *   2. Walk down the tree using UCB1 restricted to actions legal in the
 *      sampled determinization, expanding the first unvisited frontier.
 *   3. Run a depth-limited rollout from the frontier using the existing
 *      heuristic policy, then evaluate the leaf with `evaluateState`.
 *   4. Backpropagate the leaf value (from the bot's POV) along the visit
 *      path, updating both visit counts and "availability" counts.
 *
 * Final action choice: the most-visited child of the root. Visit count is
 * a more robust signal than mean value — high-variance estimates with
 * few visits can spuriously top a value-based ranking.
 *
 * References:
 *   - Cowling, Powley, Whitehouse (2012), "Information Set Monte Carlo Tree
 *     Search." This is the canonical ISMCTS paper for imperfect-info card
 *     games (originally applied to Magic and Lord of the Rings).
 */

const C_UCB = Math.SQRT2;
/** PUCT exploration constant. AlphaGo Zero used 1.0 — we go a touch
 *  higher because our heuristic priors are noisier than a learned NN. */
const C_PUCT = 1.5;
/** Temperature for converting heuristic action scores to PUCT priors.
 *  Lower = sharper distribution (concentrate on top moves). The
 *  scoreAllActions output spans roughly [-3, +3] for normal positions
 *  with claim wins at +100, so a temperature near 1 gives a softmax
 *  that's confident on a winning claim and gradually flatter elsewhere. */
const PUCT_PRIOR_TEMPERATURE = 1.5;
const UNIFORM_PRIOR_FALLBACK = (n: number): number => 1 / Math.max(1, n);

export interface ActionStats {
  visits: number;
  totalValue: number;
  /** How many iterations had this action available (its determinization
   *  permitted the move). UCB normalizes against availability rather than
   *  parent.visits to avoid penalizing actions that are simply legal less
   *  often than others. */
  availability: number;
  /** MCTS-Solver counters. Each iteration that ends in a *proven*
   *  terminal outcome (game ended naturally or the endgame solver
   *  returned a definite value) bumps one of these. Across many
   *  determinizations, an action that *always* leads to a forced win
   *  (terminalWins > 0, terminalLosses == 0) is "proven win"; an action
   *  that always leads to a forced loss is "proven loss." Selection
   *  strongly prefers proven wins and prunes proven losses; the final
   *  root-action choice prefers proven wins to high-mean unproven
   *  actions. References: Saffidine et al. (2012) and the imperfect-info
   *  extension in Cowling et al. (2012). */
  terminalWins: number;
  terminalLosses: number;
  move: Move;
}

/** Information-set node in the ISMCTS tree. Exposed (rather than module-
 *  private) so a session wrapper can persist trees across decisions and
 *  walk children to re-root after the actual move sequence. */
export class ISNode {
  visits = 0;
  actionStats = new Map<string, ActionStats>();
  children = new Map<string, ISNode>();
}

export interface ISMCTSResult {
  bestMove: Move;
  iterations: number;
  /** Per-action visit / value summary at the root, sorted highest visits
   *  first. Useful for debugging / telemetry. */
  rootStats: { move: Move; visits: number; meanValue: number; availability: number }[];
  elapsedMs: number;
  /** Total visits at the root after this decision completed. With tree
   *  reuse this includes prior iterations from the rerooted subtree, so
   *  this is generally larger than `iterations`. */
  rootVisits: number;
}

export async function runISMCTS(
  state: GameState,
  rootSeat: PlayerId,
  config: BotConfig,
  rng: () => number = Math.random,
): Promise<ISMCTSResult> {
  return runISMCTSFromRoot(new ISNode(), state, rootSeat, config, rng);
}

/**
 * Resolve the rollout depth cap for a given configuration.
 *
 * When the NN value head is enabled with a meaningful blend (>=0.5),
 * rollouts are skipped entirely: the NN value is an O(1) leaf
 * estimator trained on full-game outcomes, so the rollout's job
 * (extrapolating to a terminal value via heuristic play) is already
 * covered. Rollouts dominate per-iteration cost (~200-540us per ply
 * vs ~415us per NN call in pure TS), so dropping them recovers
 * roughly a 3-5x iteration-count speedup for NN-enabled bots —
 * making wall-clock tournaments against the heuristic baseline fair
 * (or slightly favourable to the NN side) without needing the ORT
 * runtime integration.
 *
 * Heuristic-only bots and NN configs with a small blend (<0.5) still
 * need the rollout as a safety net, so they keep the original
 * ceilings (8 plies when one-step lookahead is on, 4 plies otherwise).
 *
 * Exported so tests can pin the dispatch table independently of the
 * full MCTS run.
 */
export function computeMaxRolloutPlies(
  config: BotConfig,
  nn: INNBackend | null,
): number {
  // Explicit user override wins over every auto rule. Used by the
  // tournament harness to A/B "does the rollout phase actually help?"
  // for a given leaf evaluator (heuristic or NN).
  if (config.disableRollouts) return 0;
  // Skip rollouts only in the AlphaZero-style "trust NN value
  // entirely" config (NN value head with high blend, no NN rollout
  // policy requested). When `nnRolloutPolicy` is on, the rollout is
  // cheap (NN-policy-driven) and adds genuine signal — the NN value
  // at the rollout cutoff still runs after the rollout, so we keep
  // both. The original auto-skip rule predates NN-policy rollouts.
  const skipRolloutsForNN =
    nn !== null && config.nnValueBlend >= 0.5 && !config.nnRolloutPolicy;
  if (skipRolloutsForNN) return 0;
  return config.lookaheadPlies >= 1 ? 8 : 4;
}

/** Variant that runs additional iterations against an existing root node.
 *  Intended for `BotSession` to reuse the subtree rooted at the prior
 *  decision rather than rebuilding the tree from scratch each move.
 *  When no prior state exists, callers pass a fresh `new ISNode()` and
 *  this behaves identically to `runISMCTS`. */
export async function runISMCTSFromRoot(
  root: ISNode,
  state: GameState,
  rootSeat: PlayerId,
  config: BotConfig,
  rng: () => number = Math.random,
): Promise<ISMCTSResult> {
  const start = Date.now();
  const view = buildPublicView(state, rootSeat, config);
  let iterations = 0;
  // The NN was trained on a specific variant's encoding; using a
  // classic-trained model in a registry game (or vice versa) silently
  // produces meaningless outputs. We treat any mismatch as "no NN
  // available for this game" rather than throwing — the bot still
  // works, it just falls back to pure heuristic. Tournaments that
  // misconfigure this will see no NN signal and a corresponding lack
  // of strength gain, which is the right failure mode.
  const gameVariant = state.config?.variant ?? 'classic';
  const nnEnabled = config.nn !== undefined && config.nn.variant === gameVariant;
  const nn = nnEnabled ? config.nn! : null;

  // Tree-reuse hygiene: after walking the tree forward across the
  // opponent's moves and our own prior decision, the rerooted node's
  // `actionStats` may carry entries for moves that *were* legal in
  // some sampled determinization of the prior decision but are no
  // longer legal now — most commonly because we drew different cards
  // in reality than in the determinizations that explored this
  // subtree. We prune those entries so the final root-action choice
  // can never pick an illegal move (caught downstream in
  // `moveToBotAction` as "card not in hand").
  if (root.actionStats.size > 0 && rootSeat === state.currentPlayer) {
    const legalAtRoot = legalMoves(state, rootSeat);
    const legalKeys = new Set(legalAtRoot.map((m) => moveKey(m)));
    for (const k of Array.from(root.actionStats.keys())) {
      if (!legalKeys.has(k)) root.actionStats.delete(k);
    }
  }

  const maxRolloutPlies = computeMaxRolloutPlies(config, nn);

  // PUCT priors: derive a normalized probability per legal root move
  // key. Source order:
  //   1. NN policy head, when configured + variant-compatible.
  //   2. Heuristic softmax (the original AlphaZero-without-the-NN
  //      approach used since the bot shipped).
  //   3. Skipped entirely (UCB1 selection) when usePuct is false.
  // Computed once per decision (cheap relative to the search itself).
  let rootPriors: Map<string, number> | null = null;
  if (nn !== null && config.useNnPolicy) {
    rootPriors = await computeRootPriorsFromNN(state, rootSeat, view.knownInOpponentHand, nn);
  } else if (config.usePuct) {
    rootPriors = computeRootPriors(state, rootSeat, config, rng);
  }

  // Cache the bot's known-opponent-hand view once per decision; the
  // rollouts call the leaf evaluator many times and re-deriving this
  // every call would dominate NN inference cost.
  const knownInOpponentHand = view.knownInOpponentHand;

  const minIters = config.minIterations ?? 0;
  while (Date.now() - start < config.budgetMs || iterations < minIters) {
    // sampleWorld returns a state with shared refs into view.state; we
    // clone-for-sim so the iteration can mutate freely without leaking
    // back into the live game state. The clone+rollout cost is now
    // dominated by `compareHands`, not JSON serialization.
    const det = cloneStateForSim(sampleWorld(view, rng, config.informedSampling));
    await runIteration(root, det, rootSeat, config, maxRolloutPlies, rng, rootPriors,
                       nn, knownInOpponentHand);
    iterations++;
    if (iterations >= 50_000) break;
  }

  // Final choice — MCTS-Solver style ordering:
  //   1. Proven wins beat everything else (any visits, any mean).
  //   2. Among non-proven actions, most-visited wins; tie-break by
  //      mean value.
  //   3. Proven losses are last-resort (only chosen if every other
  //      action is also proven loss — happens in solved-loss positions).
  // This prevents the all-too-common ISMCTS failure where the bot picks
  // a high-visit action that has slightly lower mean than a less-visited
  // proven-win action. When the solver is disabled (`useMctsSolver`
  // false) we fall back to the classic visit-count + mean rule so the
  // tournament A/B compares cleanly.
  let best: ActionStats | null = null;
  const useSolverFinal = config.useMctsSolver;
  for (const stats of root.actionStats.values()) {
    if (best === null) {
      best = stats;
      continue;
    }
    const cmp = useSolverFinal
      ? compareForFinalChoice(stats, best)
      : compareByVisitsThenMean(stats, best);
    if (cmp > 0) best = stats;
  }

  if (!best) {
    // No actions explored — fall back to the heuristic. This can only
    // happen if budgetMs is so small that we couldn't complete one
    // iteration, or if there are no legal moves (which would be a bug).
    const fallback = scoreAllActions(state, rootSeat, config, rng);
    if (fallback.length === 0) {
      throw new Error(`ISMCTS: no legal actions for ${rootSeat}`);
    }
    const action = fallback[0].action;
    const move: Move =
      action.kind === 'play'
        ? { kind: 'play', suit: action.card.suit, rank: action.card.rank, laneId: action.laneId }
        : action.kind === 'draw'
          ? { kind: 'draw', source: action.source, slot: action.slot }
          : action.kind === 'claim'
            ? { kind: 'claim', laneId: action.laneId }
            : { kind: 'mulligan' };
    return {
      bestMove: move,
      iterations: 0,
      rootStats: [],
      elapsedMs: Date.now() - start,
      rootVisits: root.visits,
    };
  }

  const rootStats = Array.from(root.actionStats.values())
    .map((s) => ({
      move: s.move,
      visits: s.visits,
      meanValue: s.totalValue / Math.max(1, s.visits),
      availability: s.availability,
    }))
    .sort((a, b) => b.visits - a.visits);

  return {
    bestMove: best.move,
    iterations,
    rootStats,
    elapsedMs: Date.now() - start,
    rootVisits: root.visits,
  };
}

interface PathStep {
  node: ISNode;
  actionKey: string;
  seat: PlayerId;
}

async function runIteration(
  root: ISNode,
  det: GameState,
  rootSeat: PlayerId,
  config: BotConfig,
  maxRolloutPlies: number,
  rng: () => number,
  rootPriors: Map<string, number> | null,
  nn: INNBackend | null,
  knownInOpponentHand: ReturnType<typeof buildPublicView>['knownInOpponentHand'],
): Promise<void> {
  const path: PathStep[] = [];
  let state = det;
  let node = root;
  node.visits++;

  // ── Selection + Expansion ──
  while (!state.winner) {
    const seat = state.currentPlayer;
    const isRoot = node === root;
    const moves = legalMoves(state, seat);
    if (moves.length === 0) break;

    // Register every legal move in this determinization (creates entries
    // for first-seen moves; bumps availability for already-known ones).
    const untriedKeys: string[] = [];
    for (const m of moves) {
      const k = moveKey(m);
      let stats = node.actionStats.get(k);
      if (!stats) {
        stats = {
          visits: 0,
          totalValue: 0,
          availability: 0,
          terminalWins: 0,
          terminalLosses: 0,
          move: m,
        };
        node.actionStats.set(k, stats);
      }
      stats.availability++;
      if (stats.visits === 0) untriedKeys.push(k);
    }

    let chosenKey: string;
    let chosenMove: Move;
    let isExpansion = false;

    if (untriedKeys.length > 0) {
      // Expand a random untried action and stop selection — rollouts run
      // from the new frontier.
      chosenKey = untriedKeys[Math.floor(rng() * untriedKeys.length)];
      chosenMove = node.actionStats.get(chosenKey)!.move;
      isExpansion = true;
    } else {
      // UCB1 over moves legal in this determinization. We invert the mean
      // value for opponent nodes since they're maximizing their own
      // perspective (which is the negation of root's). MCTS-Solver
      // adjustments:
      //   - "Proven loss" actions (always lost in determinizations) get
      //     a -1 bias added to UCB so they're effectively pruned.
      //   - "Proven win" actions get +1 bias so the search concentrates
      //     more visits on confirming the win across new determinizations.
      //   - For the opponent's turns the polarities flip with `sign`.
      let best: { key: string; move: Move; ucb: number } | null = null;
      const sign = seat === rootSeat ? 1 : -1;
      const useSolver = config.useMctsSolver;
      // PUCT only at the root — interior nodes use vanilla UCB1
      // because computing fresh priors at every interior expansion
      // would dominate the iteration budget.
      const useRootPuct = isRoot && rootPriors !== null;
      const totalRootVisits = useRootPuct ? Math.max(1, node.visits) : 0;
      for (const m of moves) {
        const k = moveKey(m);
        const s = node.actionStats.get(k)!;
        const meanQ = (s.totalValue / s.visits) * sign;
        let exploration: number;
        if (useRootPuct) {
          // PUCT formula (Silver et al. 2017, AlphaGo Zero):
          //   U(s,a) = c_puct * P(a) * sqrt(N(s)) / (1 + N(s,a))
          const prior = rootPriors.get(k) ?? UNIFORM_PRIOR_FALLBACK(moves.length);
          exploration = C_PUCT * prior * Math.sqrt(totalRootVisits) / (1 + s.visits);
        } else {
          exploration = C_UCB * Math.sqrt(Math.log(s.availability) / s.visits);
        }
        const provenBias = useSolver ? solverBias(s) * sign : 0;
        const u = meanQ + exploration + provenBias;
        if (!best || u > best.ucb) best = { key: k, move: m, ucb: u };
      }
      chosenKey = best!.key;
      chosenMove = best!.move;
    }

    try {
      applyMoveDescriptorInPlace(state, seat, chosenMove);
    } catch {
      // Stale claim or other engine rejection in this particular
      // determinization. Skip the iteration so the tree isn't poisoned
      // with bogus stats.
      return;
    }

    path.push({ node, actionKey: chosenKey, seat });

    if (isExpansion) {
      const child = new ISNode();
      node.children.set(chosenKey, child);
      node = child;
      node.visits++;
      break;
    }

    let child = node.children.get(chosenKey);
    if (!child) {
      child = new ISNode();
      node.children.set(chosenKey, child);
    }
    node = child;
    node.visits++;
  }

  // ── Rollout + Evaluation ──
  // `isProvenTerminal` distinguishes leaves whose value is exact (a
  // terminal game state, or one the endgame solver returned a value
  // for) from heuristic-evaluated cutoffs. MCTS-Solver only treats the
  // exact ones as proven outcomes.
  let value: number;
  let isProvenTerminal: boolean;
  if (state.winner) {
    value = terminalValue(state, rootSeat);
    isProvenTerminal = true;
  } else {
    const rollout = await rolloutAndEvaluate(
      state, rootSeat, config, maxRolloutPlies, rng, nn, knownInOpponentHand,
    );
    value = rollout.value;
    isProvenTerminal = rollout.proven;
  }

  // ── Backpropagation ──
  for (const step of path) {
    const stats = step.node.actionStats.get(step.actionKey);
    if (!stats) continue;
    stats.visits++;
    stats.totalValue += value;
    if (isProvenTerminal) {
      // From the *root's* POV: a +1 leaf is a win regardless of which
      // seat moved on the way down. Counting from-the-root preserves
      // semantics across the whole path.
      if (value > 0.5) stats.terminalWins++;
      else if (value < -0.5) stats.terminalLosses++;
    }
  }
}

function terminalValue(state: GameState, rootSeat: PlayerId): number {
  if (state.winner === rootSeat) return 1;
  if (state.winner === 'Draw') return 0;
  return -1;
}

interface RolloutResult {
  value: number;
  /** True iff the value is *game-theoretically exact* — either the
   *  rollout reached a terminal state or the endgame solver returned a
   *  definite value. Heuristic-evaluated cutoffs are not proven. The
   *  MCTS-Solver bookkeeping only counts proven outcomes. */
  proven: boolean;
}

async function rolloutAndEvaluate(
  state: GameState,
  rootSeat: PlayerId,
  config: BotConfig,
  maxPlies: number,
  rng: () => number,
  nn: INNBackend | null,
  knownInOpponentHand: ReturnType<typeof buildPublicView>['knownInOpponentHand'],
): Promise<RolloutResult> {
  // `state` is owned by the iteration — we mutate it directly. Use a
  // stripped-down config for the rollout policy: no PIMC, no claim
  // reveals, low equity sampling. The point of the rollout is
  // "plausible continuation," not perfect play — paying full heuristic
  // cost per step would cap the iteration count too low.
  const fastConfig: BotConfig = {
    ...config,
    pimcSamples: 0,
    lookaheadPlies: 0,
    equitySamples: 6,
    maxClaimReveals: 0,
    moveTemperature: 0.6,
  };
  // Whether to drive each rollout ply with the NN policy head instead
  // of the heuristic policy. Only meaningful when an NN is loaded.
  // With ORT this is dramatically faster than `scoreAllActions`; with
  // pure-TS it's roughly comparable so the flag still works but the
  // speedup vanishes.
  const useNnRollout = nn !== null && config.nnRolloutPolicy;

  for (let ply = 0; ply < maxPlies && !state.winner; ply++) {
    // Endgame shortcut: when the deck is empty and no face-up card
    // remains, the position is fully observable in this determinization
    // and (typically) small enough to solve exactly. The solver may
    // return null on its internal time budget; in that case we keep
    // running the heuristic rollout instead.
    if (isEndgameSolvable(state)) {
      const exact = solveEndgame(state, rootSeat);
      if (exact !== null) return { value: exact, proven: true };
    }

    const seat = state.currentPlayer;
    let move: Move;
    if (useNnRollout) {
      const moves = legalMoves(state, seat);
      if (moves.length === 0) break;
      // The NN policy is conditioned on the *root* observer's
      // knowledge of the opponent's hand. Inside a rollout we keep
      // using that same view rather than trying to track what the
      // current seat would know — the NN was trained on the same
      // observer-relative encoding so this matches its
      // distribution. The masked softmax automatically collapses to
      // a single-action distribution when `moves.length === 1`.
      const picked = await pickFromNnPolicy(
        nn!, state, seat, knownInOpponentHand, moves, rng,
      );
      if (picked === null) break;
      move = picked;
    } else {
      const ranked = scoreAllActions(state, seat, fastConfig, rng);
      if (ranked.length === 0) break;
      const pick = pickWithSoftmax(ranked.slice(0, 3), fastConfig.moveTemperature, rng);
      const action = pick.action;
      move =
        action.kind === 'play'
          ? { kind: 'play', suit: action.card.suit, rank: action.card.rank, laneId: action.laneId }
          : action.kind === 'draw'
            ? { kind: 'draw', source: action.source, slot: action.slot }
            : action.kind === 'claim'
              ? { kind: 'claim', laneId: action.laneId }
              : { kind: 'mulligan' };
    }

    try {
      applyMoveDescriptorInPlace(state, seat, move);
    } catch {
      break;
    }
  }

  if (state.winner) return { value: terminalValue(state, rootSeat), proven: true };
  if (isEndgameSolvable(state)) {
    const exact = solveEndgame(state, rootSeat);
    if (exact !== null) return { value: exact, proven: true };
  }
  return {
    value: await leafValue(state, rootSeat, config, rng, nn, knownInOpponentHand),
    proven: false,
  };
}

/** Sample one move from the NN policy distribution, restricted to the
 *  legal action set. Returns null if the policy is degenerate (all
 *  zero — typically from a rounding edge case the masked softmax
 *  guards against, included as belt-and-braces). The temperature
 *  matches PUCT's expectation of a sharper distribution near the
 *  argmax; we do *not* re-soften it here. */
async function pickFromNnPolicy(
  nn: INNBackend,
  state: GameState,
  seat: PlayerId,
  knownInOpponentHand: ReturnType<typeof buildPublicView>['knownInOpponentHand'],
  moves: readonly Move[],
  rng: () => number,
): Promise<Move | null> {
  const priors = await nn.policyPriors(state, seat, knownInOpponentHand, moves);
  let total = 0;
  for (const p of priors.values()) total += p;
  if (total <= 0) return moves[Math.floor(rng() * moves.length)];
  const r = rng() * total;
  let acc = 0;
  for (const m of moves) {
    const p = priors.get(moveKey(m)) ?? 0;
    acc += p;
    if (r < acc) return m;
  }
  return moves[moves.length - 1];
}

/** Combine the heuristic and NN value evaluators per `nnValueBlend`.
 *  When the NN is unavailable or the blend is 0 we short-circuit to
 *  the heuristic so callers without a model see byte-identical
 *  behaviour to before this integration landed. */
async function leafValue(
  state: GameState,
  rootSeat: PlayerId,
  config: BotConfig,
  rng: () => number,
  nn: INNBackend | null,
  knownInOpponentHand: ReturnType<typeof buildPublicView>['knownInOpponentHand'],
): Promise<number> {
  const blend = nn !== null ? Math.max(0, Math.min(1, config.nnValueBlend)) : 0;
  if (blend === 0) return evaluateState(state, rootSeat, config, rng);
  // The NN value head was trained on the seat-to-move's perspective at
  // the *root*, but rollouts may end mid-game on either seat's turn.
  // For the leaf, we always want the value from `rootSeat`'s POV. The
  // network always outputs from-the-current-seat-to-move's POV (which
  // is how `encodeStateForNN` orients the input), so we negate when
  // it's the opponent's turn at the leaf.
  const seatAtLeaf = state.currentPlayer;
  const nnEval = await nn!.evaluate(state, seatAtLeaf, knownInOpponentHand, null);
  const nnVal = nnEval.value;
  const orientedNn = seatAtLeaf === rootSeat ? nnVal : -nnVal;
  if (blend >= 1) return orientedNn;
  const heur = evaluateState(state, rootSeat, config, rng);
  return blend * orientedNn + (1 - blend) * heur;
}

/** MCTS-Solver bias added to the UCB score (always from rootSeat POV).
 *  +∞-equivalent (large positive) for actions that never lost across
 *  multiple proven terminal visits, and a large negative for actions
 *  that always lost. The `sign` multiplier in the caller flips polarity
 *  for opponent nodes. We require ≥ MIN_PROVEN_VISITS to avoid letting
 *  a single fluky terminal rollout dominate selection. */
const MIN_PROVEN_VISITS = 3;
const SOLVER_BIAS = 1000;

function solverBias(s: ActionStats): number {
  const total = s.terminalWins + s.terminalLosses;
  if (total < MIN_PROVEN_VISITS) return 0;
  if (s.terminalLosses === 0 && s.terminalWins >= MIN_PROVEN_VISITS) return SOLVER_BIAS;
  if (s.terminalWins === 0 && s.terminalLosses >= MIN_PROVEN_VISITS) return -SOLVER_BIAS;
  return 0;
}

/** Total ordering used for the *final* root-action choice. Returns
 *  `> 0` when `a` should be preferred over `b`. The hierarchy:
 *  proven-win > unproven > proven-loss; within tier, more-visited
 *  beats less-visited; within visits, higher mean wins. */
function compareForFinalChoice(a: ActionStats, b: ActionStats): number {
  const aProvenWin = isProvenWin(a);
  const bProvenWin = isProvenWin(b);
  if (aProvenWin !== bProvenWin) return aProvenWin ? 1 : -1;

  const aProvenLoss = isProvenLoss(a);
  const bProvenLoss = isProvenLoss(b);
  if (aProvenLoss !== bProvenLoss) return aProvenLoss ? -1 : 1;

  if (a.visits !== b.visits) return a.visits - b.visits;
  const aMean = a.totalValue / Math.max(1, a.visits);
  const bMean = b.totalValue / Math.max(1, b.visits);
  return aMean - bMean;
}

function isProvenWin(s: ActionStats): boolean {
  return s.terminalLosses === 0 && s.terminalWins >= MIN_PROVEN_VISITS;
}

function isProvenLoss(s: ActionStats): boolean {
  return s.terminalWins === 0 && s.terminalLosses >= MIN_PROVEN_VISITS;
}

/** Pre-MCTS-Solver action selection: most-visited wins, tie-break on
 *  mean value. Used as the fallback when `BotConfig.useMctsSolver` is
 *  false so the tournament can isolate the solver's contribution. */
function compareByVisitsThenMean(a: ActionStats, b: ActionStats): number {
  if (a.visits !== b.visits) return a.visits - b.visits;
  const aMean = a.totalValue / Math.max(1, a.visits);
  const bMean = b.totalValue / Math.max(1, b.visits);
  return aMean - bMean;
}

/** Build the root-action prior distribution from the NN policy head.
 *  The NN already outputs a softmax-normalized distribution over the
 *  267-dim action space, and `policyPriors` masks it to the legal
 *  subset and re-keys by `moveKey` for O(1) selection lookup. We do
 *  NOT renormalize again — the NN's masked softmax already sums to 1
 *  over the legal moves. */
async function computeRootPriorsFromNN(
  state: GameState,
  rootSeat: PlayerId,
  knownInOpponentHand: ReturnType<typeof buildPublicView>['knownInOpponentHand'],
  nn: INNBackend,
): Promise<Map<string, number> | null> {
  const moves = legalMoves(state, rootSeat);
  if (moves.length === 0) return null;
  return nn.policyPriors(state, rootSeat, knownInOpponentHand, moves);
}

/** Build the root-action prior distribution for PUCT. Calls
 *  `scoreAllActions` once on the real (non-determinized) state and
 *  applies a softmax over the resulting scores. Returns a map keyed
 *  by `moveKey(move)` so selection can look up the prior in O(1).
 *  Returns null on degenerate inputs (no legal actions) — caller treats
 *  that as "skip PUCT for this decision," falling back to UCB1. */
function computeRootPriors(
  state: GameState,
  rootSeat: PlayerId,
  config: BotConfig,
  rng: () => number,
): Map<string, number> | null {
  const scored = scoreAllActions(state, rootSeat, config, rng);
  if (scored.length === 0) return null;

  const priors = new Map<string, number>();
  const scores = scored.map((s) => s.score);
  const maxScore = Math.max(...scores);
  let sum = 0;
  const expScores: number[] = [];
  for (const s of scores) {
    const e = Math.exp((s - maxScore) / PUCT_PRIOR_TEMPERATURE);
    expScores.push(e);
    sum += e;
  }
  if (sum <= 0) return null;
  for (let i = 0; i < scored.length; i++) {
    const a = scored[i].action;
    const move = botActionToMove(a);
    priors.set(moveKey(move), expScores[i] / sum);
  }
  return priors;
}

/** scoreAllActions returns BotActions; ISMCTS keys children by Move
 *  descriptors. They carry the same semantic data, just in different
 *  shapes. Centralized here so selection and prior computation use the
 *  same key derivation. */
function botActionToMove(action: BotAction): Move {
  switch (action.kind) {
    case 'play':
      return {
        kind: 'play',
        suit: action.card.suit,
        rank: action.card.rank,
        laneId: action.laneId,
      };
    case 'draw':
      return { kind: 'draw', source: action.source, slot: action.slot };
    case 'claim':
      return { kind: 'claim', laneId: action.laneId };
    case 'mulligan':
      return { kind: 'mulligan' };
  }
}

function pickWithSoftmax<T extends { score: number }>(
  pool: T[],
  temperature: number,
  rng: () => number,
): T {
  if (pool.length === 1 || temperature <= 0) return pool[0];
  const maxScore = pool[0].score;
  const weights = pool.map((c) => Math.exp((c.score - maxScore) / temperature));
  const total = weights.reduce((a, b) => a + b, 0);
  let r = rng() * total;
  for (let i = 0; i < pool.length; i++) {
    r -= weights[i];
    if (r <= 0) return pool[i];
  }
  return pool[pool.length - 1];
}
