import { describe, expect, it } from 'vitest';
import {
  applyDraw,
  applyMove,
  createNewGame,
  determineWinner,
  resolveFinalWinner,
} from '../../game/engine.ts';
import type { Card, GameState, LaneState, PlayerId } from '../../game/types.ts';

function makeGame(): GameState {
  return createNewGame({ startingHandSize: 5, lanes: 5, variant: 'classic' }, 'P1');
}

function setLaneOwner(state: GameState, laneId: number, owner: PlayerId) {
  const lane = state.lanes.find((l) => l.id === laneId)!;
  lane.owner = owner;
}

describe('createNewGame', () => {
  it('deals 5 cards to each player and leaves 42 in the deck + face-up', () => {
    const g = makeGame();
    expect(g.players.P1.hand).toHaveLength(5);
    expect(g.players.P2.hand).toHaveLength(5);
    // 52 total - 5 - 5 - 1 (face-up) = 41 deck, 1 face-up.
    expect(g.deck).toHaveLength(41);
    expect(g.faceUpCard).not.toBeNull();
  });

  it('builds five empty lanes', () => {
    const g = makeGame();
    expect(g.lanes).toHaveLength(5);
    for (const lane of g.lanes) {
      expect(lane.owner).toBe('None');
      expect(lane.sides.P1.cards).toHaveLength(0);
      expect(lane.sides.P2.cards).toHaveLength(0);
    }
  });

  it('honours the startingPlayer argument', () => {
    const g = createNewGame({ startingHandSize: 5, lanes: 5, variant: 'classic' }, 'P2');
    expect(g.currentPlayer).toBe('P2');
  });
});

describe('applyMove', () => {
  it('rejects out-of-range card indices without mutating state', () => {
    const g = makeGame();
    expect(() => applyMove(g, { player: 'P1', cardIndexInHand: -1, laneId: 1 })).toThrow();
    expect(() => applyMove(g, { player: 'P1', cardIndexInHand: 99, laneId: 1 })).toThrow();
    expect(g.players.P1.hand).toHaveLength(5);
  });

  it('rejects a move when it is not the player\'s turn', () => {
    const g = makeGame();
    expect(() => applyMove(g, { player: 'P2', cardIndexInHand: 0, laneId: 1 })).toThrow();
  });

  it('rejects playing onto a full lane side (5 cards already)', () => {
    const g = makeGame();
    const lane = g.lanes.find((l) => l.id === 1)!;
    const fillers: Card[] = Array.from({ length: 5 }, (_, i) => ({ suit: 'Clubs', rank: 2 } as Card));
    lane.sides.P1.cards.push(...fillers);
    expect(() => applyMove(g, { player: 'P1', cardIndexInHand: 0, laneId: 1 })).toThrow();
  });

  it('moves a card from hand to the lane and transitions to draw phase', () => {
    const g = makeGame();
    const playedCard = g.players.P1.hand[0];
    const next = applyMove(g, { player: 'P1', cardIndexInHand: 0, laneId: 1 });
    expect(next.players.P1.hand).toHaveLength(4);
    expect(next.lanes.find((l) => l.id === 1)!.sides.P1.cards[0]).toEqual(playedCard);
    expect(next.phase).toBe('draw');
    expect(next.moveLog.at(-1)).toMatchObject({ type: 'play', player: 'P1', laneId: 1 });
  });

  it('marks completedAtTurn once a side reaches 5 cards', () => {
    const g = makeGame();
    // Pre-fill P1's lane 1 with four dummies and make hand[0] the fifth.
    const lane = g.lanes.find((l) => l.id === 1)!;
    lane.sides.P1.cards.push(
      { suit: 'Clubs', rank: 2 },
      { suit: 'Clubs', rank: 3 },
      { suit: 'Clubs', rank: 4 },
      { suit: 'Clubs', rank: 5 },
    );
    const next = applyMove(g, { player: 'P1', cardIndexInHand: 0, laneId: 1 });
    expect(next.lanes.find((l) => l.id === 1)!.sides.P1.completedAtTurn).toBeTypeOf('number');
  });
});

describe('applyDraw', () => {
  it('refuses to draw outside the draw phase', () => {
    const g = makeGame();
    expect(() =>
      applyDraw(g, { player: 'P1', source: 'deck' }),
    ).toThrow(/Not in draw phase/);
  });

  it('draws from the deck and flips turn', () => {
    const g = makeGame();
    const afterPlay = applyMove(g, { player: 'P1', cardIndexInHand: 0, laneId: 1 });
    const afterDraw = applyDraw(afterPlay, { player: 'P1', source: 'deck' });
    expect(afterDraw.currentPlayer).toBe('P2');
    expect(afterDraw.players.P1.hand).toHaveLength(5);
    expect(afterDraw.phase).toBe('play');
  });

  it('draws the face-up card and refills it from the deck, marking it public', () => {
    const g = makeGame();
    const afterPlay = applyMove(g, { player: 'P1', cardIndexInHand: 0, laneId: 1 });
    const takenFaceUp = afterPlay.faceUpCard!;
    const afterDraw = applyDraw(afterPlay, { player: 'P1', source: 'faceUp' });
    expect(afterDraw.revealedToOpponent.P1).toContainEqual(takenFaceUp);
    expect(afterDraw.faceUpCard).not.toBeNull();
  });
});

describe('determineWinner / resolveFinalWinner', () => {
  it('awards P1 when they own two adjacent towers (1+2)', () => {
    const g = makeGame();
    setLaneOwner(g, 1, 'P1');
    setLaneOwner(g, 2, 'P1');
    expect(determineWinner(g, 'P1')).toBe('P1');
  });

  it('awards P1 when they own lanes 1 + 3 + 5', () => {
    const g = makeGame();
    setLaneOwner(g, 1, 'P1');
    setLaneOwner(g, 3, 'P1');
    setLaneOwner(g, 5, 'P1');
    expect(determineWinner(g, 'P1')).toBe('P1');
  });

  it('returns null when nobody meets a winning condition', () => {
    const g = makeGame();
    setLaneOwner(g, 1, 'P1');
    setLaneOwner(g, 3, 'P2');
    expect(determineWinner(g, 'P1')).toBeNull();
  });

  it('calls it a Draw when both players simultaneously satisfy a winning condition', () => {
    const g = makeGame();
    setLaneOwner(g, 1, 'P1');
    setLaneOwner(g, 2, 'P1');
    setLaneOwner(g, 4, 'P2');
    setLaneOwner(g, 5, 'P2');
    expect(determineWinner(g, 'P1')).toBe('Draw');
  });

  it('resolveFinalWinner tallies tower counts when nobody won outright', () => {
    const g = makeGame();
    setLaneOwner(g, 1, 'P1');
    setLaneOwner(g, 2, 'P2');
    setLaneOwner(g, 3, 'P1');
    // P1: lanes 1 + 3 -> pattern [1, 3] which is NOT winning (needs 1+3+5).
    // But tower count P1=2, P2=1 → P1 wins the tally.
    const w = resolveFinalWinner(g);
    expect(w).toBe('P1');
  });
});
