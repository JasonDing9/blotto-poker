import type { GameState, PlayerId } from '../game/types.ts';
import { applyMove, applyDraw, applyMulligan } from '../game/engine.ts';
import { applyClaim } from '../game/claim.ts';
import { canClaimTower } from '../game/claim.ts';
import type { BotAction, BotConfig, ScoredAction } from './types.ts';
import { buildPublicView, sampleWorld } from './observer.ts';
import { scoreAllActions, evaluateState } from './heuristic.ts';

/** Perfect-Information Monte Carlo over the bot's information set.
 *
 *  For each candidate action, average a heuristic evaluation over N sampled
 *  worlds (concrete opponent hand + deck order consistent with public info).
 *  Within each world, optionally let the opponent take their best heuristic
 *  reply before scoring.
 *
 *  Returns the candidates re-ranked by their averaged score. Falls back to
 *  the pure heuristic ranking when `pimcSamples === 0`.
 */
export function pimcRankActions(
  state: GameState,
  seat: PlayerId,
  config: BotConfig,
  rng: () => number = Math.random,
): ScoredAction[] {
  // Always start from the heuristic ranking — even with PIMC enabled we
  // only want to evaluate the top few candidates per world (otherwise the
  // sampling cost balloons unnecessarily).
  const heuristic = scoreAllActions(state, seat, config, rng);
  if (config.pimcSamples <= 0 || heuristic.length === 0) return heuristic;

  // Restrict PIMC to a shortlist: claims always survive (they're terminal
  // for that lane), plus the top K play/draw candidates from the
  // heuristic. K scales with budget — 6 for easy/medium, up to 10 for hard.
  const shortlistSize = Math.min(
    heuristic.length,
    config.difficulty === 'hard' ? 10 : 6,
  );
  const claimCandidates = heuristic.filter((a) => a.action.kind === 'claim');
  const otherCandidates = heuristic
    .filter((a) => a.action.kind !== 'claim')
    .slice(0, shortlistSize);
  const shortlist = [...claimCandidates, ...otherCandidates];

  const opponent: PlayerId = seat === 'P1' ? 'P2' : 'P1';
  const view = buildPublicView(state, seat, config);

  const totals = new Array<number>(shortlist.length).fill(0);
  const counts = new Array<number>(shortlist.length).fill(0);

  // Per-call hard budget — bail early if we've spent it.
  const start = Date.now();

  for (let s = 0; s < config.pimcSamples; s++) {
    if (Date.now() - start > config.budgetMs) break;
    const world = sampleWorld(view, rng);

    for (let i = 0; i < shortlist.length; i++) {
      const candidate = shortlist[i];
      const value = rolloutValue(world, seat, opponent, candidate.action, config, rng);
      if (value === null) continue;
      totals[i] += value;
      counts[i] += 1;
    }
  }

  const reranked: ScoredAction[] = shortlist.map((c, i) => ({
    action: c.action,
    // Blend PIMC value with the heuristic prior so unevaluated candidates
    // don't tank to zero, and so ties break sensibly.
    score:
      counts[i] > 0
        ? totals[i] / counts[i] + c.score * 0.05
        : c.score * 0.05,
  }));

  reranked.sort((a, b) => b.score - a.score);
  return reranked;
}

/** Apply `action` to a sampled world, optionally let the opponent reply
 *  using the same heuristic, then return the position's value from
 *  `seat`'s perspective. Returns null if the action turns out to be
 *  illegal in this particular world (rare; can happen for stale claims
 *  after sample regeneration).
 */
function rolloutValue(
  world: GameState,
  seat: PlayerId,
  opponent: PlayerId,
  action: BotAction,
  config: BotConfig,
  rng: () => number,
): number | null {
  let next: GameState;
  try {
    next = applyAction(world, seat, action);
  } catch {
    return null;
  }

  if (next.winner) return next.winner === seat ? 1 : next.winner === 'Draw' ? 0 : -1;

  // For 'play' actions the engine moves into 'draw' phase but stays on the
  // same player. We don't search the draw choice — pick the heuristic best
  // immediately, since draw decisions are low-impact relative to plays.
  if (next.phase === 'draw' && next.currentPlayer === seat) {
    const drawShortlist = scoreAllActions(next, seat, config, rng);
    if (drawShortlist.length > 0) {
      try {
        next = applyAction(next, seat, drawShortlist[0].action);
      } catch {
        // ignore — fall through with the post-play state
      }
    }
  }

  if (next.winner) return next.winner === seat ? 1 : next.winner === 'Draw' ? 0 : -1;

  if (config.lookaheadPlies >= 1 && next.currentPlayer === opponent) {
    // Let the opponent take their best heuristic reply (no nested PIMC —
    // we only need a plausible response to penalize obviously gift-wrapped
    // moves).
    const oppActions = scoreAllActions(next, opponent, config, rng);
    if (oppActions.length > 0) {
      try {
        next = applyAction(next, opponent, oppActions[0].action);
      } catch {
        return evaluateState(next, seat, config, rng);
      }
      if (next.winner) {
        return next.winner === seat ? 1 : next.winner === 'Draw' ? 0 : -1;
      }
      if (next.phase === 'draw' && next.currentPlayer === opponent) {
        const drawShortlist = scoreAllActions(next, opponent, config, rng);
        if (drawShortlist.length > 0) {
          try {
            next = applyAction(next, opponent, drawShortlist[0].action);
          } catch {
            // ignore
          }
        }
      }
      if (next.winner) {
        return next.winner === seat ? 1 : next.winner === 'Draw' ? 0 : -1;
      }
    }
  }

  return evaluateState(next, seat, config, rng);
}

function applyAction(state: GameState, seat: PlayerId, action: BotAction): GameState {
  switch (action.kind) {
    case 'play':
      return applyMove(state, {
        player: seat,
        cardIndexInHand: action.cardIndexInHand,
        laneId: action.laneId,
      });
    case 'draw':
      return applyDraw(state, { player: seat, source: action.source });
    case 'claim': {
      const result = canClaimTower(state, seat, action.laneId);
      if (!result.canClaim) throw new Error('claim no longer legal');
      return applyClaim(state, {
        player: seat,
        laneId: action.laneId,
        cardsToReveal: result.cardsToReveal,
      });
    }
    case 'mulligan':
      return applyMulligan(state, { player: seat });
  }
}
