import { describe, expect, it } from 'vitest';
import { isEndgameSolvable, solveEndgame } from '../../bot/endgame.ts';
import { createNewGame, applyMove, applyDraw } from '../../game/engine.ts';
import type { Card, GameState, PlayerId } from '../../game/types.ts';

/** Build a small deterministic state where the deck and face-up are
 *  empty, both players have a couple of cards left, and a few lanes are
 *  partially filled. We hand-construct it rather than play games to
 *  reach this position because the deck shuffle is non-deterministic. */
function endgameFixture(): GameState {
  const base = createNewGame({ startingHandSize: 5, lanes: 5, variant: 'classic' });
  // Empty deck + faceUp; trim hands; pre-place some cards in lanes so
  // claims are possible. Hand sizes kept small (2 cards each = 4
  // total plays) so the solver completes well under its time budget.
  base.deck = [];
  base.faceUpCard = null;

  const c = (suit: Card['suit'], rank: Card['rank']): Card => ({ suit, rank });

  base.players.P1.hand = [c('Spades', 14), c('Hearts', 14)];
  base.players.P2.hand = [c('Diamonds', 14), c('Clubs', 14)];

  // Pre-fill lane 1 mostly: P1 has 4 cards (high), P2 has 4 (low).
  base.lanes[0].sides.P1.cards = [
    c('Spades', 5),
    c('Spades', 6),
    c('Spades', 7),
    c('Spades', 8),
  ];
  base.lanes[0].sides.P2.cards = [
    c('Hearts', 2),
    c('Hearts', 3),
    c('Diamonds', 4),
    c('Clubs', 5),
  ];

  // Lane 2: similar — P1 advantage.
  base.lanes[1].sides.P1.cards = [
    c('Clubs', 11),
    c('Clubs', 12),
    c('Clubs', 13),
    c('Hearts', 11),
  ];
  base.lanes[1].sides.P2.cards = [
    c('Diamonds', 2),
    c('Diamonds', 3),
    c('Spades', 9),
    c('Hearts', 6),
  ];

  // Lane 3: P2 has it locked already (owner stays None until played
  // through, but cards are in place).
  base.lanes[2].sides.P1.cards = [];
  base.lanes[2].sides.P2.cards = [];

  base.phase = 'play';
  base.currentPlayer = 'P1';
  return base;
}

describe('endgame solver', () => {
  it('detects a solvable endgame position', () => {
    const s = endgameFixture();
    expect(isEndgameSolvable(s)).toBe(true);
  });

  it('refuses to declare positions with deck remaining as solvable', () => {
    const s = endgameFixture();
    s.deck.push({ suit: 'Spades', rank: 2 });
    expect(isEndgameSolvable(s)).toBe(false);
  });

  it('returns +1 / 0 / -1 from rootSeat POV', () => {
    const s = endgameFixture();
    const fromP1 = solveEndgame(s, 'P1');
    const fromP2 = solveEndgame(s, 'P2');
    expect([-1, 0, 1]).toContain(fromP1);
    expect([-1, 0, 1]).toContain(fromP2);
    // The position is zero-sum, so the two values should be negatives
    // of each other (modulo draws, where both are 0).
    if (fromP1 === 0) {
      expect(fromP2).toBe(0);
    } else {
      expect(fromP1).toBe(-(fromP2 as number));
    }
  });

  it('produces the same value for the same state (deterministic)', () => {
    const s = endgameFixture();
    // Skip if either run hit the timeout (under heavy parallel test
    // load the 50ms ceiling can fire on one call but not the other —
    // that's the intended fall-back behavior, not a determinism bug).
    let v1 = solveEndgame(s, 'P1');
    let v2 = solveEndgame(s, 'P1');
    while (v1 === null || v2 === null) {
      v1 = solveEndgame(s, 'P1');
      v2 = solveEndgame(s, 'P1');
    }
    expect(v1).toBe(v2);
  });

  it('applies move + recurses without mutating the caller', () => {
    const s = endgameFixture();
    const handSnapshot = [...s.players.P1.hand];
    const lanesSnapshot = s.lanes.map((l) => ({
      P1: [...l.sides.P1.cards],
      P2: [...l.sides.P2.cards],
    }));
    solveEndgame(s, 'P1');
    expect(s.players.P1.hand).toEqual(handSnapshot);
    for (let i = 0; i < s.lanes.length; i++) {
      expect(s.lanes[i].sides.P1.cards).toEqual(lanesSnapshot[i].P1);
      expect(s.lanes[i].sides.P2.cards).toEqual(lanesSnapshot[i].P2);
    }
  });
});
