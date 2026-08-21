/**
 * Public claim API. Variant-blind: every caller (UI, bot, server,
 * replay) imports from here and the dispatch table in
 * `game/variants/index.ts` routes to the active ruleset.
 *
 * Historical note: this file used to contain the classic ruleset
 * inline. As of the variant refactor, the classic implementation lives
 * in `game/variants/classic-claim.ts` and the shared combinatorial
 * helpers in `game/variants/shared.ts`. Re-exporting the helpers keeps
 * any external imports stable (the bot in particular uses
 * `subtractCardSet` and friends from `game/claim.ts`).
 */
import type {
  ClaimAction,
  ClaimResult,
  GameState,
  PlayerId,
} from './types.ts';
import { advanceAfterTurnAction } from './engine.ts';
import { rulesFor } from './variants/index.ts';

export function canClaimTower(
  state: GameState,
  player: PlayerId,
  laneId: number,
): ClaimResult {
  return rulesFor(state).canClaim(state, player, laneId);
}

export function applyClaim(state: GameState, action: ClaimAction): GameState {
  const rules = rulesFor(state);
  // Phase gate for variants where claiming consumes a turn: a claim is
  // a play-phase action (alternative to placing a card), never a
  // draw-phase action and never a free side-action. Classic stays
  // wide-open because its claims have no per-turn cost.
  if (rules.claimReplacesPlay && state.phase !== 'play') {
    throw new Error('Cannot claim outside the play phase');
  }
  const next = rules.applyClaim(state, action);
  // When claim replaces play, advance the same way `applyMove` does:
  // either head into draw (if there are cards available) or hand the
  // turn off to the opponent. The variant's own applyClaim already
  // ran `determineWinner`, so we skip the transition for terminal
  // states.
  if (rules.claimReplacesPlay) {
    advanceAfterTurnAction(next);
  }
  return next;
}

// Re-exported so existing call sites that imported helpers from
// `game/claim.ts` keep working. New code should prefer importing from
// `game/variants/shared.ts` directly.
export {
  subtractCardSet,
  combinations,
  canOpponentBeatHand,
  computeWorstScore,
} from './variants/shared.ts';
