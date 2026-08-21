/**
 * Classic claim ruleset (the original Blotto Poker rules).
 *
 * To claim a tower, the player must prove that *no matter how their
 * remaining tower slots are filled* AND *no matter how the opponent
 * fills their remaining slots*, the player's hand still beats the
 * opponent's. Concretely:
 *
 *   - "Worst-case me" = the lowest-scoring 5-card hand achievable by
 *     completing my side from any subset of the unseen card pool.
 *   - "Best-case them" = the highest-scoring hand achievable by the
 *     opponent over the same pool.
 *
 * If `worstMe > bestThem` the tower locks. The player may also commit
 * cards from their hand to the *reveal set* (those cards are then
 * publicly known and removed from the unseen pool when the engine
 * recomputes the bound), which sometimes flips an unclaimable tower
 * into a claimable one — at the cost of telegraphing those cards to
 * the opponent.
 *
 * This file is the *exact* logic that used to live in `game/claim.ts`
 * before the variant refactor. The shared combinatorial helpers
 * (`subtractCardSet`, `combinations`, `canOpponentBeatHand`,
 * `computeWorstScore`) are still exported from `game/claim.ts` so
 * future variants can reuse them; we only relocated the
 * variant-specific glue.
 */
import type { Card, GameState, PlayerId, ClaimAction, ClaimResult } from '../types.ts';
import { createOrderedDeck } from '../deck.ts';
import { evaluateHand, compareScores } from '../hand-eval.ts';
import { determineWinner } from '../engine.ts';
import {
  subtractCardSet,
  combinations,
  canOpponentBeatHand,
  computeWorstScore,
  NO_CLAIM,
} from './shared.ts';

export function classicCanClaim(
  state: GameState,
  player: PlayerId,
  laneId: number,
): ClaimResult {
  const lane = state.lanes.find((l) => l.id === laneId);
  if (!lane || lane.owner !== 'None') return NO_CLAIM;

  const opponent: PlayerId = player === 'P1' ? 'P2' : 'P1';
  const ourSide = lane.sides[player];
  const oppSide = lane.sides[opponent];

  if (ourSide.cards.length < 3) return NO_CLAIM;
  const kOpp = 5 - oppSide.cards.length;
  const kMe = 5 - ourSide.cards.length;
  if (kOpp <= 0 && kMe <= 0) return NO_CLAIM;

  const onTowers: Card[] = [];
  for (const l of state.lanes) {
    onTowers.push(...l.sides.P1.cards);
    onTowers.push(...l.sides.P2.cards);
  }
  const pool = subtractCardSet(createOrderedDeck(), onTowers);

  if (kOpp === 0) {
    const oppScore = evaluateHand(oppSide.cards).score;

    const targetScore = computeWorstScore(ourSide.cards, pool, kMe);
    if (targetScore === null) return NO_CLAIM;
    if (compareScores(targetScore, oppScore) > 0) {
      return { canClaim: true, needsReveal: false, cardsToReveal: [] };
    }

    const hand = state.players[player].hand;
    if (hand.length > 0 && kMe > 0) {
      for (let size = 1; size <= hand.length; size++) {
        for (const subset of combinations(hand, size)) {
          const reducedPool = subtractCardSet(pool, subset);
          const revealScore = computeWorstScore(ourSide.cards, reducedPool, kMe);
          if (revealScore === null) continue;
          if (compareScores(revealScore, oppScore) > 0) {
            return { canClaim: true, needsReveal: true, cardsToReveal: subset };
          }
        }
      }
    }

    return NO_CLAIM;
  }

  const targetScore = computeWorstScore(ourSide.cards, pool, kMe);
  if (targetScore === null) return NO_CLAIM;

  if (!canOpponentBeatHand(targetScore, oppSide.cards, kOpp, pool)) {
    return { canClaim: true, needsReveal: false, cardsToReveal: [] };
  }

  const hand = state.players[player].hand;
  if (hand.length > 0) {
    for (let size = 1; size <= hand.length; size++) {
      for (const subset of combinations(hand, size)) {
        const reducedPool = subtractCardSet(pool, subset);
        const revealScore = computeWorstScore(ourSide.cards, reducedPool, kMe);
        if (revealScore === null) continue;
        if (!canOpponentBeatHand(revealScore, oppSide.cards, kOpp, reducedPool)) {
          return { canClaim: true, needsReveal: true, cardsToReveal: subset };
        }
      }
    }
  }

  return NO_CLAIM;
}

export function classicApplyClaim(
  state: GameState,
  action: ClaimAction,
): GameState {
  if (state.winner) throw new Error('Game is already over');
  const { player, laneId, cardsToReveal } = action;
  const result = classicCanClaim(state, player, laneId);
  if (!result.canClaim) throw new Error('Cannot claim this tower');

  const next = JSON.parse(JSON.stringify(state)) as GameState;
  if (!next.revealedToOpponent) next.revealedToOpponent = { P1: [], P2: [] };
  const lane = next.lanes.find((l) => l.id === laneId)!;
  lane.owner = player;
  next.moveLog.push({ type: 'claim', player, laneId, revealed: cardsToReveal });

  if (cardsToReveal.length > 0) {
    const existing = next.revealedToOpponent[player] ?? [];
    next.revealedToOpponent[player] = [...existing, ...cardsToReveal];
  }

  next.winner = determineWinner(next, player);
  return next;
}
