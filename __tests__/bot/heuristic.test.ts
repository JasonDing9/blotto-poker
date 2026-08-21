import { describe, expect, it } from 'vitest';
import { scoreAllActions } from '../../bot/heuristic.ts';
import { PRESETS } from '../../bot/types.ts';
import { createNewGame } from '../../game/engine.ts';
import type {
  Card,
  GameState,
  GameVariant,
  PlayerId,
  Suit,
} from '../../game/types.ts';

const SEAT: PlayerId = 'P1';
const OPP: PlayerId = 'P2';

/** Deterministic RNG so test ordering doesn't flake. */
function seededRng(seed: number): () => number {
  let a = seed | 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const SUITS: Suit[] = ['Clubs', 'Diamonds', 'Hearts', 'Spades'];

function card(rank: number, suit: Suit = 'Clubs'): Card {
  return { suit, rank: rank as Card['rank'] };
}

/**
 * Build a "blank slate" mid-game state where we control the bot's hand,
 * lane contents, and phase. The deck is mostly the unused remainder of a
 * shuffled deck minus everything we've assigned, which is fine for the
 * tests since the heuristic only looks at unseen cards as a pool, not at
 * the deck order.
 */
function buildState(opts: {
  ownHand: Card[];
  lanes?: { id: number; mySide?: Card[]; oppSide?: Card[] }[];
  phase?: 'play' | 'draw';
  faceUp?: Card | null;
  oppRevealedToMe?: Card[];
  variant?: GameVariant;
}): GameState {
  const state = createNewGame({
    startingHandSize: 5,
    lanes: 5,
    variant: opts.variant ?? 'classic',
  });
  state.players.P1.hand = opts.ownHand.slice();
  // Give opp a token hand of unrelated cards so opponentHandSize is
  // non-zero. The exact contents don't matter for these tests since
  // observer.ts only reads opponent hand size, not contents.
  state.players.P2.hand = [
    card(2, 'Spades'), card(3, 'Spades'), card(4, 'Spades'),
    card(5, 'Spades'), card(6, 'Spades'),
  ];
  for (const lane of state.lanes) {
    lane.sides.P1.cards = [];
    lane.sides.P2.cards = [];
    lane.owner = 'None';
  }
  for (const l of opts.lanes ?? []) {
    const lane = state.lanes.find((x) => x.id === l.id)!;
    if (l.mySide) lane.sides.P1.cards = l.mySide.slice();
    if (l.oppSide) lane.sides.P2.cards = l.oppSide.slice();
  }
  state.phase = opts.phase ?? 'play';
  state.faceUpCard = opts.faceUp ?? null;
  // Keep a small non-empty deck so the draw phase's deck-source action
  // is legal. The bot only reads `.length` of the deck (everything else
  // goes through `unseenPool`), so contents don't matter here.
  state.deck = [card(2, 'Hearts'), card(3, 'Spades'), card(4, 'Clubs')];
  state.revealedToOpponent = {
    P1: [],
    P2: opts.oppRevealedToMe ?? [],
  };
  state.currentPlayer = SEAT;
  return state;
}

function bestPlay(state: GameState, config = PRESETS.hard) {
  const actions = scoreAllActions(state, SEAT, config, seededRng(123));
  return actions[0];
}

describe('scorePlay synergy', () => {
  it('keeps a pair together rather than splitting it across lanes', () => {
    // Hand: two 9s plus three irrelevant low cards. All lanes empty.
    // The bot should put the second 9 on the same lane as the first,
    // not on a fresh lane.
    const state = buildState({
      ownHand: [
        card(9, 'Clubs'),
        card(9, 'Diamonds'),
        card(2, 'Hearts'),
        card(3, 'Hearts'),
        card(4, 'Hearts'),
      ],
      lanes: [{ id: 3, mySide: [card(9, 'Spades')] }],
    });

    const actions = scoreAllActions(state, SEAT, PRESETS.hard, seededRng(7));
    const top = actions[0];
    expect(top.action.kind).toBe('play');
    if (top.action.kind !== 'play') throw new Error('not a play');
    // Top action should be one of the two 9s, on lane 3 (where the 9 is).
    expect(top.action.card.rank).toBe(9);
    expect(top.action.laneId).toBe(3);
  });

  it('on an empty board, prefers committing the first of a pair to one lane over splitting', () => {
    // Hand has two 10s. All lanes empty, no signals. The hand-followup
    // bonus should make the bot's best 10 placement score higher than
    // its best non-paired alternative split.
    const state = buildState({
      ownHand: [
        card(10, 'Clubs'),
        card(10, 'Diamonds'),
        card(3, 'Hearts'),
        card(4, 'Hearts'),
        card(5, 'Hearts'),
      ],
    });
    const actions = scoreAllActions(state, SEAT, PRESETS.hard, seededRng(11));
    // The single best play should be a 10 (the rank with paired follow-up
    // potential), not a 3/4/5 with no synergy.
    const top = actions[0];
    if (top.action.kind !== 'play') throw new Error('not a play');
    expect(top.action.card.rank).toBe(10);
  });

  it('rank potential prefers high cards on otherwise-empty lanes', () => {
    const state = buildState({
      ownHand: [
        card(14, 'Clubs'),
        card(2, 'Diamonds'),
      ],
    });
    const actions = scoreAllActions(state, SEAT, PRESETS.hard, seededRng(99));
    const top = actions[0];
    if (top.action.kind !== 'play') throw new Error('not a play');
    expect(top.action.card.rank).toBe(14);
  });

  it('builds a flush when 4 same-suit are already on the lane', () => {
    // Lane 1 has 4 clubs. Hand has a club and three off-suit cards.
    // The bot should slam the 5th club onto lane 1 to lock the flush.
    const state = buildState({
      ownHand: [
        card(7, 'Clubs'),
        card(8, 'Hearts'),
        card(9, 'Diamonds'),
        card(10, 'Spades'),
        card(11, 'Hearts'),
      ],
      lanes: [{
        id: 1,
        mySide: [
          card(2, 'Clubs'), card(3, 'Clubs'), card(5, 'Clubs'), card(6, 'Clubs'),
        ],
      }],
    });
    const top = bestPlay(state);
    if (top.action.kind !== 'play') throw new Error('not a play');
    expect(top.action.card.suit).toBe('Clubs');
    expect(top.action.laneId).toBe(1);
  });
});

describe('scoreDraw denial', () => {
  it('takes a face-up card that pairs with opponent\'s revealed lane card on hard', () => {
    // Opponent has a 12 on lane 2 and the face-up is a 12. Drawing the
    // 12 denies opp a free pair on a lane they're invested in. Bot has
    // no immediate use for the 12 itself (lane 2 is opp's; bot is empty).
    const state = buildState({
      ownHand: [
        card(3, 'Diamonds'),
        card(4, 'Diamonds'),
        card(5, 'Diamonds'),
      ],
      lanes: [{ id: 2, oppSide: [card(12, 'Hearts')] }],
      phase: 'draw',
      faceUp: card(12, 'Spades'),
    });
    const actions = scoreAllActions(state, SEAT, PRESETS.hard, seededRng(31));
    const top = actions[0];
    expect(top.action.kind).toBe('draw');
    if (top.action.kind !== 'draw') throw new Error('not a draw');
    expect(top.action.source).toBe('faceUp');
  });

  it('easy bot does not denial-grab', () => {
    // Same situation, easy bot. With cardCounting='none' and weight 0,
    // denial contributes nothing. It should *not* prefer face-up just
    // because the opponent might want it.
    const state = buildState({
      ownHand: [
        card(3, 'Diamonds'),
        card(4, 'Diamonds'),
        card(5, 'Diamonds'),
      ],
      lanes: [{ id: 2, oppSide: [card(12, 'Hearts')] }],
      phase: 'draw',
      faceUp: card(12, 'Spades'),
    });
    const actions = scoreAllActions(state, SEAT, PRESETS.easy, seededRng(31));
    // Easy doesn't denial-grab; either action is acceptable, but the
    // denial term must not dominate. We assert that scores are within a
    // reasonable margin of each other (no big denial multiplier present).
    const draw = actions.find((a) => a.action.kind === 'draw' && a.action.source === 'deck');
    const grab = actions.find((a) => a.action.kind === 'draw' && a.action.source === 'faceUp');
    expect(draw).toBeDefined();
    expect(grab).toBeDefined();
    // A pure-self-interested take of a 12 still has +intrinsic ~0.04 over
    // the deck draw's 0; that's fine. We just want to confirm denial
    // isn't piled on top — gap stays small.
    if (draw && grab) {
      expect(grab.score - draw.score).toBeLessThan(0.20);
    }
  });

  it('hard bot also values pairing with cards revealed in opponent\'s hand', () => {
    // Opponent took a 7 face-up earlier (revealed in our `revealedToOpponent`).
    // The new face-up is also a 7. Hard bot should denial-grab it: opp
    // could pair their hand-7 with this 7 on any lane.
    const state = buildState({
      ownHand: [
        card(2, 'Diamonds'),
        card(3, 'Diamonds'),
        card(4, 'Diamonds'),
      ],
      phase: 'draw',
      faceUp: card(7, 'Hearts'),
      // Opp grabbed a 7 from face-up earlier.
      oppRevealedToMe: [card(7, 'Spades')],
    });
    const actions = scoreAllActions(state, SEAT, PRESETS.hard, seededRng(17));
    const top = actions[0];
    expect(top.action.kind).toBe('draw');
    if (top.action.kind !== 'draw') throw new Error('not a draw');
    expect(top.action.source).toBe('faceUp');
  });
});

describe('scoreClaimAction', () => {
  // Royal flush of hearts beats every possible opponent fill, so
  // canClaimTower returns true on lane 1. Re-used across the tests below.
  function royalFlushScenario(opts: { ownLanes?: number[] } = {}) {
    const state = buildState({
      ownHand: [
        card(2, 'Diamonds'),
        card(3, 'Diamonds'),
        card(4, 'Diamonds'),
      ],
      lanes: [
        {
          id: 1,
          mySide: [
            card(14, 'Hearts'), card(13, 'Hearts'), card(12, 'Hearts'),
            card(11, 'Hearts'), card(10, 'Hearts'),
          ],
          oppSide: [card(2, 'Spades'), card(3, 'Spades')],
        },
      ],
    });
    for (const id of opts.ownLanes ?? []) {
      const lane = state.lanes.find((l) => l.id === id);
      if (lane) lane.owner = SEAT;
    }
    return state;
  }

  it('enhanced: a game-winning claim dominates every other action', () => {
    // Bot already owns lane 2. Claiming lane 1 (with the royal flush)
    // would give us the {1, 2} adjacent-pair winning combination →
    // game over. With enhancedHeuristic on, the claim must be the top
    // action.
    const state = royalFlushScenario({ ownLanes: [2] });
    const actions = scoreAllActions(state, SEAT, PRESETS.hard, seededRng(1));
    const top = actions[0];
    expect(top.action.kind).toBe('claim');
    if (top.action.kind !== 'claim') throw new Error('not a claim');
    expect(top.action.laneId).toBe(1);
  });

  it('enhanced: a non-winning claim does NOT outscore plays', () => {
    // Bot has the royal flush on lane 1 but owns no other lanes, so
    // claiming wins only the lane (which we'd auto-win at game-end
    // anyway via resolveFinalWinner) and reveals exactly which 5 cards
    // are on our side. With enhancedHeuristic on, the heuristic should
    // refuse to claim — the top action must be a play.
    const state = royalFlushScenario();
    const actions = scoreAllActions(state, SEAT, PRESETS.hard, seededRng(1));
    const top = actions[0];
    expect(top.action.kind).toBe('play');
    // The claim should still be in the action list (it's legal), just
    // ranked far below every play.
    const claim = actions.find((a) => a.action.kind === 'claim');
    expect(claim).toBeDefined();
    expect(claim!.score).toBeLessThan(top.score);
  });

  it('legacy: every legal claim still beats plays when enhancedHeuristic is off', () => {
    // Same setup as the previous test, but with enhancedHeuristic=false
    // we keep the old behavior so the tournament A/B harness can
    // measure the upgrade against the baseline.
    const state = royalFlushScenario();
    const actions = scoreAllActions(
      state,
      SEAT,
      { ...PRESETS.hard, enhancedHeuristic: false },
      seededRng(1),
    );
    const top = actions[0];
    expect(top.action.kind).toBe('claim');
  });
});

describe('scoreClaimAction (category-registry variant)', () => {
  // Registry-specific claim policy: non-winning claims are scored on
  // a tempo-vs-burn tradeoff (see `scoreClaimAction` in
  // `bot/heuristic.ts`). Premium-tier burns (Quads, SF, FH) stay
  // negative so claims that waste a precious slot lose to plays;
  // cheap-tier burns (HighCard, OnePair, TwoPair) get a small
  // positive baseline so opportunistic claims actually fire when
  // the in-hand options aren't great. Game-winning claims always
  // dominate.

  // Lane 1 has my royal flush. Same shape as the classic helper,
  // but built on a category-registry game state so the engine routes
  // canClaimTower / applyClaim through the registry codepath.
  function registryRoyalFlushScenario(opts: { ownLanes?: number[] } = {}) {
    const state = buildState({
      variant: 'category-registry',
      ownHand: [
        card(2, 'Diamonds'),
        card(3, 'Diamonds'),
        card(4, 'Diamonds'),
      ],
      lanes: [
        {
          id: 1,
          mySide: [
            card(14, 'Hearts'), card(13, 'Hearts'), card(12, 'Hearts'),
            card(11, 'Hearts'), card(10, 'Hearts'),
          ],
          oppSide: [card(2, 'Spades'), card(3, 'Spades')],
        },
      ],
    });
    for (const id of opts.ownLanes ?? []) {
      const lane = state.lanes.find((l) => l.id === id);
      if (lane) lane.owner = SEAT;
    }
    return state;
  }

  it('enhanced: a game-winning claim still dominates under registry rules', () => {
    const state = registryRoyalFlushScenario({ ownLanes: [2] });
    const actions = scoreAllActions(state, SEAT, PRESETS.hard, seededRng(1));
    const top = actions[0];
    expect(top.action.kind).toBe('claim');
    if (top.action.kind !== 'claim') throw new Error('not a claim');
    expect(top.action.laneId).toBe(1);
  });

  it('enhanced: a non-winning claim that burns a premium category still ranks below plays', () => {
    // Without owning any other lanes, claiming lane 1 wins one tower
    // but doesn't end the game, AND under registry it permanently
    // burns the StraightFlush slot for the seat. Premium burn → the
    // heuristic should still rank a play above the claim.
    const state = registryRoyalFlushScenario();
    const actions = scoreAllActions(state, SEAT, PRESETS.hard, seededRng(1));
    const top = actions[0];
    expect(top.action.kind).toBe('play');
    const claim = actions.find((a) => a.action.kind === 'claim');
    expect(claim).toBeDefined();
    expect(claim!.score).toBeLessThan(top.score);
  });

  it('enhanced: a non-winning claim with a cheap auto-category beats the classic -50 floor', () => {
    // Two Pair vs HighCard: auto-claim should pick the cheapest
    // locking category (likely OnePair or TwoPair), which is a
    // tier-0 burn. Under classic the score would be -50; under
    // registry the tempo-aware scorer should rate this much higher
    // (5 - 0*8 = +5 if the auto-pick lands on a tier-0 category).
    const state = buildState({
      variant: 'category-registry',
      ownHand: [
        card(2, 'Hearts'),
        card(3, 'Hearts'),
        card(4, 'Hearts'),
      ],
      lanes: [
        {
          id: 1,
          mySide: [
            card(10, 'Hearts'), card(10, 'Spades'),
            card(9, 'Hearts'), card(9, 'Spades'),
            card(2, 'Diamonds'),
          ],
          oppSide: [
            card(7, 'Clubs'), card(5, 'Clubs'),
            card(4, 'Spades'), card(3, 'Spades'),
            card(2, 'Spades'),
          ],
        },
      ],
    });
    const actions = scoreAllActions(state, SEAT, PRESETS.hard, seededRng(1));
    const claim = actions.find((a) => a.action.kind === 'claim');
    expect(claim).toBeDefined();
    // Substantially better than the classic -50 floor — registry
    // tempo accounting kicks in.
    expect(claim!.score).toBeGreaterThan(-15);
  });
});
