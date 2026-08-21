/**
 * Tests for the mid-game mulligan mechanic.
 *
 * Coverage:
 *   - `createNewGame` seeds the per-player budget from the variant
 *     (classic = 0, category-registry = 3).
 *   - Phase / turn / variant / budget / one-per-turn rejection paths.
 *   - Successful mulligan reshuffles the entire hand back into the
 *     deck, redeals to `startingHandSize`, leaves the face-up card
 *     and opponent's hand untouched, stays in `'play'` phase.
 *   - The actor can still play (or claim) after mulliganing in the
 *     same turn — mulligan is a free step, not a turn-replacing
 *     action.
 *   - Mulligan with a hand larger than `startingHandSize` drops the
 *     player to `startingHandSize` (real late-game card cost).
 *   - Log entry shape: discarded + drawn + remaining are populated.
 */
import { describe, expect, it } from 'vitest';
import {
  applyMove,
  applyMulligan,
  createNewGame,
} from '../../game/engine.ts';
import type { Card, GameConfig, GameState, PlayerId } from '../../game/types.ts';

const REGISTRY_CONFIG: GameConfig = {
  startingHandSize: 5,
  lanes: 5,
  variant: 'category-registry',
};

const CLASSIC_CONFIG: GameConfig = {
  startingHandSize: 5,
  lanes: 5,
  variant: 'classic',
};

function multisetEqual(a: Card[], b: Card[]): boolean {
  if (a.length !== b.length) return false;
  const key = (c: Card) => `${c.suit}-${c.rank}`;
  const counts = new Map<string, number>();
  for (const c of a) counts.set(key(c), (counts.get(key(c)) ?? 0) + 1);
  for (const c of b) {
    const k = key(c);
    const n = counts.get(k);
    if (!n) return false;
    counts.set(k, n - 1);
  }
  return true;
}

describe('createNewGame mulligan budget seeding', () => {
  it('classic starts both players at 0 mulligans', () => {
    const g = createNewGame(CLASSIC_CONFIG, 'P1');
    expect(g.mulligansLeft).toEqual({ P1: 0, P2: 0 });
  });

  it('category-registry starts both players at 2 mulligans', () => {
    const g = createNewGame(REGISTRY_CONFIG, 'P1');
    expect(g.mulligansLeft).toEqual({ P1: 2, P2: 2 });
  });
});

describe('applyMulligan rejection paths', () => {
  it('throws when the game is already over', () => {
    const g = createNewGame(REGISTRY_CONFIG, 'P1');
    g.winner = 'P1';
    expect(() => applyMulligan(g, { player: 'P1' })).toThrow(/already over/);
  });

  it("throws when it is not the acting player's turn", () => {
    const g = createNewGame(REGISTRY_CONFIG, 'P1');
    expect(() => applyMulligan(g, { player: 'P2' })).toThrow(/Not this player/);
  });

  it("throws when the variant disables mulligans (classic)", () => {
    const g = createNewGame(CLASSIC_CONFIG, 'P1');
    expect(() => applyMulligan(g, { player: 'P1' })).toThrow(/disabled in this variant/);
  });

  it('throws when the player has used all their mulligans', () => {
    const g = createNewGame(REGISTRY_CONFIG, 'P1');
    g.mulligansLeft.P1 = 0;
    expect(() => applyMulligan(g, { player: 'P1' })).toThrow(/No mulligans left/);
  });

  it('throws when the player tries to mulligan twice in a row', () => {
    const g = createNewGame(REGISTRY_CONFIG, 'P1');
    // Bump the budget so the budget check (`No mulligans left`) doesn't
    // mask the per-turn cap we're actually trying to assert here.
    // Default budget is 1, so a second mulligan would otherwise fail
    // on budget first.
    g.mulligansLeft.P1 = 2;
    const after = applyMulligan(g, { player: 'P1' });
    expect(() => applyMulligan(after, { player: 'P1' })).toThrow(/Only one mulligan per turn/);
  });

  it('throws when not in the play phase', () => {
    const g = createNewGame(REGISTRY_CONFIG, 'P1');
    // Manually flip to draw phase to simulate "you already played, now we
    // are in draw". Mulligan must not be available here.
    g.phase = 'draw';
    expect(() => applyMulligan(g, { player: 'P1' })).toThrow(/play phase/);
  });

  it('does not consume the caller-provided state on a throw', () => {
    const g = createNewGame(REGISTRY_CONFIG, 'P1');
    const originalHand = [...g.players.P1.hand];
    g.mulligansLeft.P1 = 0;
    expect(() => applyMulligan(g, { player: 'P1' })).toThrow();
    expect(g.players.P1.hand).toEqual(originalHand);
    expect(g.mulligansLeft.P1).toBe(0);
  });
});

describe('applyMulligan successful flow', () => {
  it('reshuffles the actor hand into the deck and deals fresh cards', () => {
    const g = createNewGame(REGISTRY_CONFIG, 'P1');
    const originalDeckCount = g.deck.length;
    const originalHand = [...g.players.P1.hand];
    const next = applyMulligan(g, { player: 'P1' });

    // Hand is the same size as before (refilled to startingHandSize).
    expect(next.players.P1.hand).toHaveLength(g.config.startingHandSize);
    // Deck plus hand together is the same size as before (the actor's
    // cards moved through but the total cards "downstream of the player"
    // is preserved).
    expect(next.deck.length + next.players.P1.hand.length).toBe(
      originalDeckCount + originalHand.length,
    );
  });

  it("does not touch the opponent's hand or the face-up card", () => {
    const g = createNewGame(REGISTRY_CONFIG, 'P1');
    const oppHandBefore = [...g.players.P2.hand];
    const faceUpBefore = g.faceUpCard;
    const next = applyMulligan(g, { player: 'P1' });
    expect(next.players.P2.hand).toEqual(oppHandBefore);
    expect(next.faceUpCard).toEqual(faceUpBefore);
  });

  it('stays in the play phase with the same current player', () => {
    const g = createNewGame(REGISTRY_CONFIG, 'P1');
    const next = applyMulligan(g, { player: 'P1' });
    expect(next.phase).toBe('play');
    expect(next.currentPlayer).toBe('P1');
    expect(next.turnNumber).toBe(g.turnNumber);
  });

  it('decrements the mulligan budget by 1 only for the actor', () => {
    const g = createNewGame(REGISTRY_CONFIG, 'P1');
    const next = applyMulligan(g, { player: 'P1' });
    expect(next.mulligansLeft.P1).toBe(1);
    expect(next.mulligansLeft.P2).toBe(2);
  });

  it('appends a mulligan log entry with discarded, drawn, and remaining', () => {
    const g = createNewGame(REGISTRY_CONFIG, 'P1');
    const originalHand = [...g.players.P1.hand];
    const next = applyMulligan(g, { player: 'P1' });
    const last = next.moveLog.at(-1);
    expect(last).toMatchObject({
      type: 'mulligan',
      player: 'P1',
      remaining: 1,
    });
    if (last && last.type === 'mulligan') {
      expect(multisetEqual(last.discarded, originalHand)).toBe(true);
      expect(last.drawn).toHaveLength(g.config.startingHandSize);
    }
  });

  it('preserves card identity across the reshuffle (deck + hand multiset is invariant)', () => {
    const g = createNewGame(REGISTRY_CONFIG, 'P1');
    const before = [...g.deck, ...g.players.P1.hand];
    const next = applyMulligan(g, { player: 'P1' });
    const after = [...next.deck, ...next.players.P1.hand];
    expect(multisetEqual(before, after)).toBe(true);
  });

  it('drops a 7-card hand back down to startingHandSize (5) — the late-game cost', () => {
    const g = createNewGame(REGISTRY_CONFIG, 'P1');
    // Simulate a registry player who has claimed twice and grown their
    // hand to 7 cards before mulliganing.
    g.players.P1.hand.push(g.deck.shift()!, g.deck.shift()!);
    expect(g.players.P1.hand).toHaveLength(7);
    const next = applyMulligan(g, { player: 'P1' });
    expect(next.players.P1.hand).toHaveLength(5);
    // The two surplus cards land in the deck, not lost — multiset
    // invariant still holds.
    expect(multisetEqual([...g.deck, ...g.players.P1.hand], [...next.deck, ...next.players.P1.hand])).toBe(true);
  });
});

describe('mulligan + play composition', () => {
  it('allows the actor to play a card on the same turn after mulliganing', () => {
    const g = createNewGame(REGISTRY_CONFIG, 'P1');
    const afterMull = applyMulligan(g, { player: 'P1' });
    // Pick whichever card landed in slot 0 after the redeal and play it.
    const playedCard = afterMull.players.P1.hand[0];
    const afterPlay = applyMove(afterMull, {
      player: 'P1',
      cardIndexInHand: 0,
      laneId: 1,
    });
    expect(afterPlay.players.P1.hand).toHaveLength(4);
    expect(afterPlay.lanes[0].sides.P1.cards[0]).toEqual(playedCard);
    expect(afterPlay.phase).toBe('draw');
    // Budget stays decremented after the play (starts at 2, mulligan
    // brings it to 1).
    expect(afterPlay.mulligansLeft.P1).toBe(1);
  });

  it('lets the mulligan budget recover after the opponent moves in between (next turn allows another mulligan)', () => {
    const g = createNewGame(REGISTRY_CONFIG, 'P1');
    // P1 mulligans, plays, draws. P2 starts their turn — should be
    // free to mulligan immediately.
    let s: GameState = applyMulligan(g, { player: 'P1' });
    s = applyMove(s, { player: 'P1', cardIndexInHand: 0, laneId: 1 });
    expect(s.phase).toBe('draw');
    expect(s.currentPlayer).toBe('P1');
    // Drain the draw step (face-up card always available pre-deal).
    // Importing applyDraw here would couple this test to the draw API
    // we're about to extend; manually flip instead.
    const drawCard = s.faceUpCard;
    if (drawCard) {
      s.players.P1.hand.push(drawCard);
      s.faceUpCard = s.deck.shift() ?? null;
    }
    s.phase = 'play';
    s.currentPlayer = 'P2';
    s.turnNumber += 1;
    expect(() => applyMulligan(s, { player: 'P2' })).not.toThrow();
  });
});

describe('classic variant regression', () => {
  it("does not surface mulligans on the classic ruleset", () => {
    const g = createNewGame(CLASSIC_CONFIG, 'P1');
    // mulligansLeft is zero — the action rejects.
    expect(g.mulligansLeft.P1).toBe(0);
    expect(g.mulligansLeft.P2).toBe(0);
    expect(() => applyMulligan(g, { player: 'P1' })).toThrow();
    // Classic games never log a mulligan entry through normal play.
    expect(g.moveLog.filter((e) => e.type === 'mulligan')).toHaveLength(0);
  });
});
