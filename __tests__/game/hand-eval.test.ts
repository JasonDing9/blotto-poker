import { describe, expect, it } from 'vitest';
import { compareHands, compareScores, evaluateHand } from '../../game/hand-eval.ts';
import type { Card, Rank, Suit } from '../../game/types.ts';

// Compact helper: `c('AS')` = Ace of Spades, `c('10H')` = 10 of Hearts. Keeps
// the test cases readable; the logic is agnostic to casing.
function c(s: string): Card {
  const suitChar = s.slice(-1).toUpperCase();
  const rankStr = s.slice(0, -1).toUpperCase();
  const suitMap: Record<string, Suit> = { C: 'Clubs', D: 'Diamonds', H: 'Hearts', S: 'Spades' };
  const rankMap: Record<string, Rank> = {
    '2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8, '9': 9, '10': 10,
    J: 11, Q: 12, K: 13, A: 14,
  };
  const suit = suitMap[suitChar];
  const rank = rankMap[rankStr];
  if (!suit || !rank) throw new Error(`bad card literal: ${s}`);
  return { suit, rank };
}

describe('evaluateHand', () => {
  it('rejects hands that are not exactly five cards', () => {
    expect(() => evaluateHand([])).toThrow();
    expect(() => evaluateHand([c('AS'), c('KS')])).toThrow();
  });

  it('ranks a royal flush above everything else', () => {
    expect(evaluateHand([c('AS'), c('KS'), c('QS'), c('JS'), c('10S')]).category).toBe('RoyalFlush');
  });

  it('ranks an ace-high straight flush (not royal) as a straight flush', () => {
    const hand = [c('9S'), c('10S'), c('JS'), c('QS'), c('KS')];
    expect(evaluateHand(hand).category).toBe('StraightFlush');
  });

  it('recognises the wheel straight (A-2-3-4-5) with 5 as high', () => {
    const wheel = [c('AS'), c('2D'), c('3C'), c('4H'), c('5S')];
    const ev = evaluateHand(wheel);
    expect(ev.category).toBe('Straight');
    expect(ev.score).toEqual([5, 5]);
  });

  it('scores four of a kind with a kicker tiebreaker', () => {
    const quads = [c('8S'), c('8D'), c('8C'), c('8H'), c('KS')];
    const ev = evaluateHand(quads);
    expect(ev.category).toBe('FourOfAKind');
    expect(ev.score).toEqual([8, 8, 13]);
  });

  it('distinguishes a full house from three of a kind', () => {
    const boat = [c('9S'), c('9D'), c('9C'), c('2H'), c('2S')];
    const trips = [c('9S'), c('9D'), c('9C'), c('2H'), c('5S')];
    expect(evaluateHand(boat).category).toBe('FullHouse');
    expect(evaluateHand(trips).category).toBe('ThreeOfAKind');
  });

  it('orders flush kickers high-to-low', () => {
    const flush = [c('2S'), c('5S'), c('7S'), c('9S'), c('KS')];
    const ev = evaluateHand(flush);
    expect(ev.category).toBe('Flush');
    expect(ev.score).toEqual([6, 13, 9, 7, 5, 2]);
  });

  it('ranks two pair by high pair first, then low pair, then kicker', () => {
    const tp = [c('KH'), c('KS'), c('3D'), c('3C'), c('9S')];
    const ev = evaluateHand(tp);
    expect(ev.category).toBe('TwoPair');
    expect(ev.score).toEqual([3, 13, 3, 9]);
  });
});

describe('compareHands / compareScores', () => {
  it('returns 1 / -1 / 0 consistently', () => {
    const royal = [c('AS'), c('KS'), c('QS'), c('JS'), c('10S')];
    const quadK = [c('KS'), c('KD'), c('KC'), c('KH'), c('2S')];
    expect(compareHands(royal, quadK)).toBe(1);
    expect(compareHands(quadK, royal)).toBe(-1);
    // Same category, identical ranks, different suits => tie.
    const a = [c('2S'), c('3S'), c('5D'), c('8C'), c('KH')];
    const b = [c('2H'), c('3C'), c('5S'), c('8D'), c('KC')];
    expect(compareHands(a, b)).toBe(0);
  });

  it('pads shorter score arrays with zeros', () => {
    expect(compareScores([5], [5, 0])).toBe(0);
    expect(compareScores([5], [5, 1])).toBe(-1);
    expect(compareScores([5, 2], [5])).toBe(1);
  });
});
