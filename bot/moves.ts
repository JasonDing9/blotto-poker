import type { Card, GameState, PlayerId, Suit, Rank } from '../game/types.ts';
import type { Intent } from '../protocol/types.ts';
import { applyMove, applyDraw, applyMulligan } from '../game/engine.ts';
import { applyClaim, canClaimTower } from '../game/claim.ts';
import {
  applyMoveInPlace,
  applyDrawInPlace,
  applyClaimInPlace,
  applyMulliganInPlace,
} from './sim.ts';

/**
 * Canonical, world-independent move representation for ISMCTS.
 *
 * `cardIndexInHand` is unstable across determinizations — the opponent's
 * hand contents change with each sampled world, so the same "play the 8
 * of clubs" semantic move appears at a different index. ISMCTS keys
 * children by the *semantic* action (suit + rank + lane) so the tree
 * accumulates statistics correctly across rollouts.
 *
 * For draw and claim actions there's nothing to canonicalize — those are
 * already world-stable.
 */
export type Move =
  | { kind: 'play'; suit: Suit; rank: Rank; laneId: number }
  | { kind: 'draw'; source: 'deck' | 'faceUp'; slot?: number }
  | { kind: 'claim'; laneId: number }
  | { kind: 'mulligan' };

export function moveKey(m: Move): string {
  switch (m.kind) {
    case 'play':
      return `p:${m.suit[0]}${m.rank}:${m.laneId}`;
    case 'draw':
      return m.slot != null ? `d:${m.source}:${m.slot}` : `d:${m.source}`;
    case 'claim':
      return `c:${m.laneId}`;
    case 'mulligan':
      return 'm';
  }
}

export function moveToIntent(m: Move, state: GameState, seat: PlayerId): Intent {
  switch (m.kind) {
    case 'play': {
      const idx = findCardIndex(state.players[seat].hand, m.suit, m.rank);
      if (idx < 0) {
        throw new Error(`card ${m.suit} ${m.rank} not in ${seat}'s hand`);
      }
      return { type: 'play', cardIndexInHand: idx, laneId: m.laneId };
    }
    case 'draw': {
      if (m.source !== 'faceUp') {
        return { type: 'draw', source: m.source };
      }
      // Use the explicit slot if specified, otherwise pick lowest non-empty.
      const slot = m.slot ?? state.faceUpCards.findIndex((c) => c !== null);
      if (slot < 0) {
        throw new Error('moveToIntent: no non-empty face-up slot');
      }
      return { type: 'draw', source: 'faceUp', slot };
    }
    case 'claim':
      return { type: 'claim', laneId: m.laneId };
    case 'mulligan':
      return { type: 'mid-mulligan' } as Intent;
  }
}

export function applyMoveDescriptor(
  state: GameState,
  seat: PlayerId,
  move: Move,
): GameState {
  switch (move.kind) {
    case 'play': {
      const idx = findCardIndex(state.players[seat].hand, move.suit, move.rank);
      if (idx < 0) {
        throw new Error(`card ${move.suit} ${move.rank} not in ${seat}'s hand`);
      }
      return applyMove(state, { player: seat, cardIndexInHand: idx, laneId: move.laneId });
    }
    case 'draw':
      return applyDraw(state, { player: seat, source: move.source, slot: move.slot });
    case 'claim': {
      const result = canClaimTower(state, seat, move.laneId);
      if (!result.canClaim) throw new Error(`claim on lane ${move.laneId} no longer legal`);
      return applyClaim(state, {
        player: seat,
        laneId: move.laneId,
        cardsToReveal: result.cardsToReveal,
      });
    }
    case 'mulligan':
      return applyMulligan(state, { player: seat });
  }
}

/** In-place variant of `applyMoveDescriptor`. The caller MUST own `state`
 *  end-to-end (no shared refs to anything mutable) — `bot/sim.ts ->
 *  cloneStateForSim` produces such a state. ISMCTS uses this on the
 *  freshly-cloned-per-iteration world to skip the engine's deep clone
 *  in the hot rollout loop. */
export function applyMoveDescriptorInPlace(
  state: GameState,
  seat: PlayerId,
  move: Move,
): void {
  switch (move.kind) {
    case 'play': {
      const idx = findCardIndex(state.players[seat].hand, move.suit, move.rank);
      if (idx < 0) {
        throw new Error(`card ${move.suit} ${move.rank} not in ${seat}'s hand`);
      }
      applyMoveInPlace(state, {
        player: seat,
        cardIndexInHand: idx,
        laneId: move.laneId,
      });
      return;
    }
    case 'draw':
      applyDrawInPlace(state, { player: seat, source: move.source, slot: move.slot });
      return;
    case 'claim': {
      const result = canClaimTower(state, seat, move.laneId);
      if (!result.canClaim) throw new Error(`claim on lane ${move.laneId} no longer legal`);
      applyClaimInPlace(state, {
        player: seat,
        laneId: move.laneId,
        cardsToReveal: result.cardsToReveal,
      });
      return;
    }
    case 'mulligan':
      applyMulliganInPlace(state, seat);
      return;
  }
}

/** All moves the engine will accept for `seat` in the current state.
 *  Includes claims (with arbitrary reveal sizes) — callers can filter
 *  these by `maxClaimReveals` if they want. */
export function legalMoves(state: GameState, seat: PlayerId): Move[] {
  if (state.winner) return [];
  const out: Move[] = [];
  if (state.phase === 'play') {
    const hand = state.players[seat].hand;
    // De-duplicate by (suit, rank): if the seat happens to hold the same
    // card identity twice (engine doesn't allow this in practice but we
    // guard anyway), we'd otherwise generate redundant moves.
    const seen = new Set<string>();
    for (const c of hand) {
      const cardKey = `${c.suit}-${c.rank}`;
      if (seen.has(cardKey)) continue;
      seen.add(cardKey);
      for (const lane of state.lanes) {
        // Engine permits placing into already-owned lanes (the cards
        // become a discard, but it's legal). Include them so the bot
        // doesn't crash at end-game when every unowned lane is full on
        // its side. The scorer assigns these a heavy penalty so the
        // tree prunes them via UCB.
        if (lane.sides[seat].cards.length >= 5) continue;
        out.push({ kind: 'play', suit: c.suit, rank: c.rank, laneId: lane.id });
      }
    }
    for (const lane of state.lanes) {
      if (lane.owner !== 'None') continue;
      // Bot legality is intentionally a *subset* of engine legality:
      // we only emit claim moves for fully-completed (5-card) own
      // sides. Partial-side claims (3- or 4-card sides in the
      // category-registry variant) are legal in the engine for humans
      // who want to lock a category early, but they explode the
      // MCTS branching factor and aren't part of the trained bot's
      // action space anyway. Skipping them here keeps PIMC rollouts
      // tractable; the engine still accepts them when a human chooses
      // to make one against the bot, which the bot treats as an
      // exogenous state transition.
      if (lane.sides[seat].cards.length < 5) continue;
      const result = canClaimTower(state, seat, lane.id);
      if (result.canClaim) out.push({ kind: 'claim', laneId: lane.id });
    }
    // Mid-game mulligan: available once per turn during play phase if
    // the player has budget remaining and hasn't already mulliganed.
    // Mirror the engine's check: last moveLog entry is NOT a mulligan
    // by this player (engine rejects consecutive mulligans).
    if (state.mulligansLeft[seat] > 0) {
      const last = state.moveLog[state.moveLog.length - 1];
      const alreadyMulliganed = last?.type === 'mulligan' && last.player === seat;
      if (!alreadyMulliganed) {
        out.push({ kind: 'mulligan' });
      }
    }
  } else if (state.phase === 'draw') {
    // Multi-slot pool: enumerate each non-empty face-up slot as a
    // distinct draw action so the bot can choose which card to take.
    for (let i = 0; i < state.faceUpCards.length; i++) {
      if (state.faceUpCards[i] !== null) {
        out.push({ kind: 'draw', source: 'faceUp', slot: i });
      }
    }
    if (state.deck.length > 0) out.push({ kind: 'draw', source: 'deck' });
  }
  return out;
}

function findCardIndex(hand: Card[], suit: Suit, rank: Rank): number {
  for (let i = 0; i < hand.length; i++) {
    if (hand[i].suit === suit && hand[i].rank === rank) return i;
  }
  return -1;
}
