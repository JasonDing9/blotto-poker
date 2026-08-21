import { describe, expect, it } from 'vitest';
import {
  ACTION_DIM,
  BASE_STATE_DIM,
  INPUT_DIM_BY_VARIANT,
  REGISTRY_TAIL_DIM,
  actionIndexToMove,
  encodeStateForNN,
  inputDimFor,
  moveToActionIndex,
} from '../../bot/nn-encode.ts';
import type { Move } from '../../bot/moves.ts';
import { createNewGame } from '../../game/engine.ts';
import type { GameState, Rank, Suit } from '../../game/types.ts';

/**
 * Tests for the runtime state/action encoder.
 *
 * The encoder must be byte-identical to `bot/training/encode.py`. We
 * verify three properties:
 *
 *   1. Dimension constants match the Python side
 *      (BASE_STATE_DIM, REGISTRY_TAIL_DIM, ACTION_DIM, per-variant input_dim).
 *   2. Move ↔ action-index conversion is a perfect round-trip across
 *      every legal (rank, suit, lane), every draw source, every claim lane.
 *   3. A freshly dealt game state encodes to the right shape, with the
 *      correct number of card-indicators set (5 in myHand, 0 elsewhere)
 *      and scalar features in the right slots.
 *
 * If you change `nn-encode.ts` or `bot/training/encode.py`, both must
 * be updated in lock-step — these tests catch dimension drift but not
 * subtle layout changes (those need a Python parity check).
 */

describe('bot/nn-encode dimension constants', () => {
  it('matches the Python encoder constants (v2 layout)', () => {
    expect(BASE_STATE_DIM).toBe(431);
    expect(REGISTRY_TAIL_DIM).toBe(190); // 16 burns + 174 v2 features
    expect(ACTION_DIM).toBe(267);
    expect(INPUT_DIM_BY_VARIANT.classic).toBe(431);
    expect(INPUT_DIM_BY_VARIANT['category-registry']).toBe(621);
  });

  it('falls back to classic for unknown variants', () => {
    expect(inputDimFor('classic')).toBe(431);
    expect(inputDimFor('category-registry')).toBe(621);
    expect(inputDimFor('something-new')).toBe(431);
  });
});

describe('bot/nn-encode move ↔ action index', () => {
  const SUITS: Suit[] = ['Clubs', 'Diamonds', 'Hearts', 'Spades'];
  const RANKS: Rank[] = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];

  it('round-trips every play action index', () => {
    for (const suit of SUITS) {
      for (const rank of RANKS) {
        for (let lane = 1; lane <= 5; lane++) {
          const m: Move = { kind: 'play', suit, rank, laneId: lane };
          const idx = moveToActionIndex(m);
          expect(idx).toBeGreaterThanOrEqual(0);
          expect(idx).toBeLessThan(260);
          const back = actionIndexToMove(idx);
          expect(back).toEqual(m);
        }
      }
    }
  });

  it('round-trips both draw actions', () => {
    const deck: Move = { kind: 'draw', source: 'deck' };
    const faceUp: Move = { kind: 'draw', source: 'faceUp' };
    expect(moveToActionIndex(deck)).toBe(260);
    expect(moveToActionIndex(faceUp)).toBe(261);
    expect(actionIndexToMove(260)).toEqual(deck);
    expect(actionIndexToMove(261)).toEqual(faceUp);
  });

  it('round-trips every claim action', () => {
    for (let lane = 1; lane <= 5; lane++) {
      const m: Move = { kind: 'claim', laneId: lane };
      const idx = moveToActionIndex(m);
      expect(idx).toBe(262 + lane - 1);
      expect(actionIndexToMove(idx)).toEqual(m);
    }
  });

  it('rejects out-of-range action indices', () => {
    expect(() => actionIndexToMove(-1)).toThrow();
    expect(() => actionIndexToMove(ACTION_DIM)).toThrow();
  });
});

describe('bot/nn-encode encodeStateForNN', () => {
  function freshClassic(): GameState {
    return createNewGame({ startingHandSize: 5, lanes: 5, variant: 'classic' }, 'P1');
  }

  it('emits a Float32Array of the correct length per variant', () => {
    const state = freshClassic();
    const x = encodeStateForNN(state, 'P1', [], 'classic');
    expect(x).toBeInstanceOf(Float32Array);
    expect(x.length).toBe(431);

    const xReg = encodeStateForNN(state, 'P1', [], 'category-registry');
    expect(xReg.length).toBe(621);
  });

  it('marks exactly the bot\'s 5 cards in the myHand block', () => {
    const state = freshClassic();
    const x = encodeStateForNN(state, 'P1', [], 'classic');
    let setCount = 0;
    for (let i = 0; i < 52; i++) {
      if (x[i] === 1) setCount++;
      else expect(x[i]).toBe(0);
    }
    expect(setCount).toBe(state.players.P1.hand.length);
    expect(setCount).toBeGreaterThan(0);
  });

  it('leaves knownInOpponentHand empty when no card-counting was done', () => {
    const state = freshClassic();
    const x = encodeStateForNN(state, 'P1', [], 'classic');
    for (let i = 52; i < 104; i++) expect(x[i]).toBe(0);
  });

  it('marks the face-up card when one exists', () => {
    const state = freshClassic();
    expect(state.faceUpCard).not.toBeNull();
    const x = encodeStateForNN(state, 'P1', [], 'classic');
    let setCount = 0;
    for (let i = 104; i < 156; i++) if (x[i] === 1) setCount++;
    expect(setCount).toBe(1);
  });

  it('zero-fills the face-up block when no face-up card', () => {
    const state = freshClassic();
    state.faceUpCard = null;
    const x = encodeStateForNN(state, 'P1', [], 'classic');
    for (let i = 104; i < 156; i++) expect(x[i]).toBe(0);
  });

  it('writes scalar features at the documented offsets', () => {
    const state = freshClassic();
    const x = encodeStateForNN(state, 'P1', [], 'classic');
    expect(x[351]).toBeCloseTo(state.deck.length / 35, 6);
    expect(x[352]).toBeCloseTo(state.players.P2.hand.length / 12, 6);
    expect(x[353]).toBeCloseTo(state.turnNumber / 100, 6);
  });

  it('marks all 5 lanes as owner=none for a fresh game', () => {
    const state = freshClassic();
    const x = encodeStateForNN(state, 'P1', [], 'classic');
    for (let lane = 0; lane < 5; lane++) {
      const base = 156 + lane * 39;
      expect(x[base + 36]).toBe(0); // me
      expect(x[base + 37]).toBe(0); // opp
      expect(x[base + 38]).toBe(1); // none
    }
  });

  it('orients lane ownership relative to the bot\'s seat', () => {
    const state = freshClassic();
    state.lanes[0].owner = 'P1';
    state.lanes[1].owner = 'P2';
    const xAsP1 = encodeStateForNN(state, 'P1', [], 'classic');
    expect(xAsP1[156 + 36]).toBe(1); // lane 1 owner = me (P1)
    expect(xAsP1[156 + 39 + 37]).toBe(1); // lane 2 owner = opp (P2)
    const xAsP2 = encodeStateForNN(state, 'P2', [], 'classic');
    expect(xAsP2[156 + 37]).toBe(1); // lane 1 owner = opp (P1)
    expect(xAsP2[156 + 39 + 36]).toBe(1); // lane 2 owner = me (P2)
  });

  it('appends a zero-filled registry burns block when no claims', () => {
    const state = createNewGame(
      { startingHandSize: 4, lanes: 5, variant: 'category-registry' },
      'P1',
    );
    const x = encodeStateForNN(state, 'P1', [], 'category-registry');
    expect(x.length).toBe(621);
    // Registry burns starts after the v2 base block (431), 16 dims.
    for (let i = 431; i < 447; i++) expect(x[i]).toBe(0);
  });

  it('encodes registry burns for the seat-to-move\'s perspective', () => {
    const state = createNewGame(
      { startingHandSize: 5, lanes: 5, variant: 'category-registry' },
      'P1',
    );
    state.claimedCategories = {
      P1: [
        { category: 'OnePair', effectiveCategory: 'OnePair', laneId: 1, turnNumber: 1 },
      ],
      P2: [
        { category: 'TwoPair', effectiveCategory: 'TwoPair', laneId: 2, turnNumber: 2 },
        { category: 'TwoPair', effectiveCategory: 'OnePair', laneId: 3, turnNumber: 3 },
      ],
    };
    // Encoded from P1's POV: me=OnePair(1), opp=TwoPair(2).
    // OnePair index 7, TwoPair index 6 (per REGISTRY_CATEGORIES order
    // in encode.py: SF, 4OAK, FH, F, S, 3OAK, 2P, 1P).
    // Registry tail starts at offset 431 in the v2 layout.
    const x = encodeStateForNN(state, 'P1', [], 'category-registry');
    expect(x[431 + 7]).toBeCloseTo(1 / 4, 6); // me OnePair = 1, normalized /4
    expect(x[431 + 8 + 6]).toBeCloseTo(2 / 4, 6); // opp TwoPair = 2, normalized /4
    // Encoded from P2's POV the values flip.
    const xP2 = encodeStateForNN(state, 'P2', [], 'category-registry');
    expect(xP2[431 + 6]).toBeCloseTo(2 / 4, 6); // me TwoPair = 2
    expect(xP2[431 + 8 + 7]).toBeCloseTo(1 / 4, 6); // opp OnePair = 1
  });
});

/**
 * Tests for the v2 derived feature block at [354, 414).
 *
 * Each lane gets 12 dims: 6 for me-side then 6 for opp-side, in this
 * order — max_rank_count, second_max_rank_count, max_suit_count,
 * is_monochrome, is_straight_possible, straight_high_rank.
 *
 * These tests pin specific hand-crafted positions and check the
 * exact derived values. They mirror the Python `.tmp/test_encoder.py`
 * smoke checks so any drift between encoders is caught here.
 */
describe('bot/nn-encode v2 derived features', () => {
  function emptyClassic(): GameState {
    // Start from a fresh game then strip lane contents so we can hand-
    // place cards. Touching state.players[*].hand is fine since the
    // encoder reads through state shape, not via apply* engines.
    const s = createNewGame({ startingHandSize: 5, lanes: 5, variant: 'classic' }, 'P1');
    for (const lane of s.lanes) {
      lane.sides.P1.cards = [];
      lane.sides.P2.cards = [];
    }
    return s;
  }

  const meBase = (laneIdx: number) => 354 + laneIdx * 12;       // me-side derived
  const oppBase = (laneIdx: number) => 354 + laneIdx * 12 + 6;  // opp-side derived

  it('empty tower: monochrome + straight-possible vacuously true, high_rank = 1.0', () => {
    const s = emptyClassic();
    const x = encodeStateForNN(s, 'P1', [], 'classic');
    const b = meBase(0);
    expect(x[b + 0]).toBe(0); // max_rank_count
    expect(x[b + 1]).toBe(0); // second_max_rank_count
    expect(x[b + 2]).toBe(0); // max_suit_count
    expect(x[b + 3]).toBe(1); // is_monochrome
    expect(x[b + 4]).toBe(1); // is_straight_possible
    expect(x[b + 5]).toBe(1); // straight_high_rank (A-high reachable)
  });

  it('pair of 9s: max=2, second=0, monochrome=false (2 different suits), straight impossible (duplicate rank)', () => {
    const s = emptyClassic();
    s.lanes[0].sides.P1.cards = [
      { suit: 'Spades', rank: 9 },
      { suit: 'Hearts', rank: 9 },
    ];
    const x = encodeStateForNN(s, 'P1', [], 'classic');
    const b = meBase(0);
    expect(x[b + 0]).toBe(2); // pair
    expect(x[b + 1]).toBe(0);
    expect(x[b + 2]).toBe(1); // 1 of each suit
    expect(x[b + 3]).toBe(0); // not monochrome
    // Pair → duplicate rank → can never be a straight (need 5 distinct ranks).
    expect(x[b + 4]).toBe(0);
  });

  it('two-pair (9-9-5-5): max=2, second=2', () => {
    const s = emptyClassic();
    s.lanes[0].sides.P1.cards = [
      { suit: 'Spades', rank: 9 },
      { suit: 'Hearts', rank: 9 },
      { suit: 'Clubs', rank: 5 },
      { suit: 'Diamonds', rank: 5 },
    ];
    const x = encodeStateForNN(s, 'P1', [], 'classic');
    const b = meBase(0);
    expect(x[b + 0]).toBe(2);
    expect(x[b + 1]).toBe(2); // two-pair signature
  });

  it('full house (9-9-9-5-5): max=3, second=2', () => {
    const s = emptyClassic();
    s.lanes[0].sides.P1.cards = [
      { suit: 'Spades', rank: 9 },
      { suit: 'Hearts', rank: 9 },
      { suit: 'Diamonds', rank: 9 },
      { suit: 'Clubs', rank: 5 },
      { suit: 'Spades', rank: 5 },
    ];
    const x = encodeStateForNN(s, 'P1', [], 'classic');
    const b = meBase(0);
    expect(x[b + 0]).toBe(3);
    expect(x[b + 1]).toBe(2); // full-house signature
  });

  it('flush alive (3 hearts) vs flush dead (3 hearts + 1 spade)', () => {
    const sAlive = emptyClassic();
    sAlive.lanes[0].sides.P1.cards = [
      { suit: 'Hearts', rank: 5 },
      { suit: 'Hearts', rank: 9 },
      { suit: 'Hearts', rank: 13 },
    ];
    const xA = encodeStateForNN(sAlive, 'P1', [], 'classic');
    const b = meBase(0);
    expect(xA[b + 2]).toBe(3); // max_suit
    expect(xA[b + 3]).toBe(1); // alive

    const sDead = emptyClassic();
    sDead.lanes[0].sides.P1.cards = [
      { suit: 'Hearts', rank: 5 },
      { suit: 'Hearts', rank: 9 },
      { suit: 'Hearts', rank: 13 },
      { suit: 'Spades', rank: 2 },
    ];
    const xD = encodeStateForNN(sDead, 'P1', [], 'classic');
    expect(xD[b + 2]).toBe(3); // max_suit unchanged
    expect(xD[b + 3]).toBe(0); // DEAD — is_monochrome correctly catches the off-suit pollution
  });

  it('straight 6-7-8 with 2 slots remaining: alive, high rank = 8/12 (best feasible window 6-7-8-9-T)', () => {
    const s = emptyClassic();
    s.lanes[0].sides.P1.cards = [
      { suit: 'Clubs', rank: 6 },
      { suit: 'Diamonds', rank: 7 },
      { suit: 'Hearts', rank: 8 },
    ];
    const x = encodeStateForNN(s, 'P1', [], 'classic');
    const b = meBase(0);
    expect(x[b + 4]).toBe(1);
    expect(x[b + 5]).toBeCloseTo(8 / 12, 6); // T-high, idx 8
  });

  it('straight 2-7-8 with 2 slots remaining: impossible (gap too large)', () => {
    const s = emptyClassic();
    s.lanes[0].sides.P1.cards = [
      { suit: 'Clubs', rank: 2 },
      { suit: 'Clubs', rank: 7 },
      { suit: 'Clubs', rank: 8 },
    ];
    const x = encodeStateForNN(s, 'P1', [], 'classic');
    const b = meBase(0);
    expect(x[b + 4]).toBe(0); // impossible — best window has only 2 of 5 ranks, need 3 more, only 2 slots
  });

  it('wheel A-2-3-4: high rank = 5/12 (only feasible window is A-2-3-4-5)', () => {
    const s = emptyClassic();
    s.lanes[0].sides.P1.cards = [
      { suit: 'Clubs', rank: 14 }, // A
      { suit: 'Diamonds', rank: 2 },
      { suit: 'Hearts', rank: 3 },
      { suit: 'Spades', rank: 4 },
    ];
    const x = encodeStateForNN(s, 'P1', [], 'classic');
    const b = meBase(0);
    expect(x[b + 4]).toBe(1); // wheel still alive
    // Wheel high rank idx is 3 (rank 5), normalized 3/12 = 0.25.
    expect(x[b + 5]).toBeCloseTo(3 / 12, 6);
  });

  it('opp-side derived block uses offsets [base+6 .. base+12)', () => {
    const s = emptyClassic();
    s.lanes[0].sides.P2.cards = [
      { suit: 'Hearts', rank: 9 },
      { suit: 'Hearts', rank: 9 },
    ];
    const x = encodeStateForNN(s, 'P1', [], 'classic');
    const o = oppBase(0);
    expect(x[o + 0]).toBe(2); // opp pair of 9s
    expect(x[o + 2]).toBe(2); // both hearts → max_suit = 2
    expect(x[o + 3]).toBe(1); // monochrome (both hearts)
  });
});

describe('bot/nn-encode hand histograms', () => {
  it('writes rank + suit histograms at offsets [414 .. 431)', () => {
    // Hand: 9♠ 9♥ 9♦ K♠ → 3 nines, 1 king, 2 spades, 1 heart, 1 diamond.
    const s = createNewGame({ startingHandSize: 5, lanes: 5, variant: 'classic' }, 'P1');
    s.players.P1.hand = [
      { suit: 'Spades', rank: 9 },
      { suit: 'Hearts', rank: 9 },
      { suit: 'Diamonds', rank: 9 },
      { suit: 'Spades', rank: 13 },
    ];
    const x = encodeStateForNN(s, 'P1', [], 'classic');
    // Rank hist at [414, 427); rank 9 = idx 7, rank K = idx 11.
    expect(x[414 + 7]).toBe(3);
    expect(x[414 + 11]).toBe(1);
    // Suit hist at [427, 431); C=0, D=1, H=2, S=3.
    expect(x[427 + 3]).toBe(2); // Spades
    expect(x[427 + 2]).toBe(1); // Hearts
    expect(x[427 + 1]).toBe(1); // Diamonds
    expect(x[427 + 0]).toBe(0); // Clubs
  });
});
