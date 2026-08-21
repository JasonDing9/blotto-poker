import type { GameState, PlayerId } from '../game/types.ts';
import type { Intent } from '../protocol/types.ts';
import { canClaimTower } from '../game/claim.ts';
import type {
  BotAction,
  BotConfig,
  BotDecision,
  BotDecisionContext,
  BotDifficulty,
  ScoredAction,
} from './types.ts';
import { PRESETS } from './types.ts';
import { scoreAllActions } from './heuristic.ts';
import { runISMCTS } from './ismcts.ts';
import { BotSession } from './session.ts';
import { computeEffectiveBudget } from './budget.ts';
import type { Move } from './moves.ts';

export { PRESETS } from './types.ts';
export { BotSession } from './session.ts';
export type { BotConfig, BotDecision, BotDifficulty } from './types.ts';

/** Top-level bot entry point: given the current state and the bot's seat,
 *  decide what to do and return both the chosen action and the wire-format
 *  Intent that the orchestrator will commit. The optional `ctx` argument
 *  carries clock / increment information so the bot can scale its budget
 *  dynamically; omitting it falls back to the preset's static budget.
 *  The optional `session` enables tree reuse across decisions in the
 *  same game (a 2-5x effective speedup); pass `undefined` for a fresh
 *  search every move. */
export async function chooseAction(
  state: GameState,
  seat: PlayerId,
  difficulty: BotDifficulty,
  rng: () => number = Math.random,
  ctx: BotDecisionContext = {},
  session?: BotSession,
): Promise<BotDecision> {
  const config = PRESETS[difficulty];
  return chooseActionWithConfig(state, seat, config, rng, ctx, session);
}

/** Strategy router: easy uses heuristic + softmax (cheap, beginner-feeling),
 *  medium and hard use ISMCTS with dynamically-sized time budgets.
 *
 *  Async because the underlying ISMCTS path may await the NN backend
 *  (ORT). Easy still resolves immediately. */
export async function chooseActionWithConfig(
  state: GameState,
  seat: PlayerId,
  config: BotConfig,
  rng: () => number = Math.random,
  ctx: BotDecisionContext = {},
  session?: BotSession,
): Promise<BotDecision> {
  const start = Date.now();

  if (config.difficulty === 'easy') {
    const ranked = scoreAllActions(state, seat, config, rng);
    if (ranked.length === 0) {
      throw new Error(`bot has no legal actions for ${seat} (phase=${state.phase})`);
    }
    const chosen = pickWithTemperature(ranked, config.moveTemperature, rng);
    return {
      action: chosen,
      intent: actionToIntent(chosen, state, seat),
      considered: ranked,
      elapsedMs: Date.now() - start,
      iterations: 0,
    };
  }

  // Dynamic budget: factors in phase (play vs draw), position complexity
  // (opening vs midgame vs endgame), and — for timed games — clock + the
  // estimated turns remaining. See `bot/budget.ts` for the formula.
  const effectiveBudgetMs = computeEffectiveBudget(state, seat, config, ctx);
  const phaseConfig: BotConfig = { ...config, budgetMs: effectiveBudgetMs };

  // Medium / hard go through ISMCTS. With a session, we reuse the
  // subtree built during the prior decision (warm-started priors);
  // without one, every decision rebuilds from zero visits.
  const result = session
    ? await session.decide(state, seat, phaseConfig, rng)
    : await runISMCTS(state, seat, phaseConfig, rng);
  const action = resolveBestMove(result.bestMove, state, seat, config, rng);
  // Telemetry only — drop entries that fail legality so a stale stat
  // can't crash the renderer's "considered moves" panel either.
  const considered: ScoredAction[] = [];
  for (const s of result.rootStats) {
    const a = tryMoveToBotAction(s.move, state, seat);
    if (a) considered.push({ action: a, score: s.meanValue });
  }
  return {
    action,
    intent: actionToIntent(action, state, seat),
    considered,
    elapsedMs: Date.now() - start,
    iterations: result.iterations,
    effectiveBudgetMs,
  };
}

function tryMoveToBotAction(move: Move, state: GameState, seat: PlayerId): BotAction | null {
  switch (move.kind) {
    case 'play': {
      const hand = state.players[seat].hand;
      const idx = hand.findIndex((c) => c.suit === move.suit && c.rank === move.rank);
      if (idx < 0) return null;
      return {
        kind: 'play',
        cardIndexInHand: idx,
        laneId: move.laneId,
        card: hand[idx],
      };
    }
    case 'draw':
      return { kind: 'draw', source: move.source, slot: move.slot };
    case 'claim':
      return { kind: 'claim', laneId: move.laneId };
    case 'mulligan':
      return { kind: 'mulligan' };
  }
}

/** Convert ISMCTS's chosen Move into a BotAction. ISMCTS very
 *  occasionally surfaces stale moves — e.g. when tree-reuse carries
 *  forward action stats whose underlying card the bot never actually
 *  drew in reality. We've added a defensive prune in
 *  `runISMCTSFromRoot` for the most common path, but rather than
 *  throw if anything still slips through we fall back to the heuristic
 *  top action so the bot can always make a move. */
function resolveBestMove(
  move: Move,
  state: GameState,
  seat: PlayerId,
  config: BotConfig,
  rng: () => number,
): BotAction {
  const direct = tryMoveToBotAction(move, state, seat);
  if (direct) return direct;
  console.warn(
    `[bot] ISMCTS picked illegal move ${moveDebug(move)}; falling back to heuristic.`,
  );
  const ranked = scoreAllActions(state, seat, config, rng);
  if (ranked.length === 0) {
    throw new Error(`bot has no legal actions for ${seat} (phase=${state.phase})`);
  }
  return ranked[0].action;
}

function moveDebug(move: Move): string {
  switch (move.kind) {
    case 'play':
      return `play ${move.suit} ${move.rank} → lane ${move.laneId}`;
    case 'draw':
      return `draw ${move.source}${move.slot != null ? `:${move.slot}` : ''}`;
    case 'claim':
      return `claim lane ${move.laneId}`;
    case 'mulligan':
      return 'mulligan';
  }
}

/** Pick from the ranked candidates, applying softmax noise when temperature
 *  > 0. Argmax otherwise. */
function pickWithTemperature(
  ranked: ScoredAction[],
  temperature: number,
  rng: () => number,
): BotAction {
  if (temperature <= 0 || ranked.length === 1) return ranked[0].action;

  // Bound the candidate pool — even at high temperature we don't want
  // the bot picking truly terrible moves (e.g. throwing a king into a
  // lane it's lost). Cap to the top 4.
  const pool = ranked.slice(0, Math.min(4, ranked.length));
  const maxScore = pool[0].score;
  const weights = pool.map((c) => Math.exp((c.score - maxScore) / temperature));
  const total = weights.reduce((a, b) => a + b, 0);
  let r = rng() * total;
  for (let i = 0; i < pool.length; i++) {
    r -= weights[i];
    if (r <= 0) return pool[i].action;
  }
  return pool[pool.length - 1].action;
}

function actionToIntent(action: BotAction, state: GameState, seat: PlayerId): Intent {
  switch (action.kind) {
    case 'play':
      return {
        type: 'play',
        cardIndexInHand: action.cardIndexInHand,
        laneId: action.laneId,
      };
    case 'draw':
      return { type: 'draw', source: action.source, slot: action.slot };
    case 'claim': {
      const result = canClaimTower(state, seat, action.laneId);
      if (!result.canClaim) {
        throw new Error(`bot tried to claim lane ${action.laneId} but no longer legal`);
      }
      return { type: 'claim', laneId: action.laneId };
    }
    case 'mulligan':
      return { type: 'mid-mulligan' } as Intent;
  }
}
