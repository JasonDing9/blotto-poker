import { describe, expect, it } from 'vitest';
import {
  GLICKO_DEFAULT,
  updateFromMatch,
  type GlickoState,
} from '../../../server/rating/glicko2.ts';

// Tight-enough tolerance for numeric regression on a fixed 64-bit FP path.
// 1e-6 is overkill for a rating that'll be displayed rounded to the integer.
const EPS = 1e-6;
const close = (a: number, b: number) => expect(Math.abs(a - b)).toBeLessThan(EPS);

describe('updateFromMatch — invariants', () => {
  it('winner\'s rating rises, loser\'s falls', () => {
    const a: GlickoState = { rating: 1500, rd: 200, volatility: 0.06 };
    const b: GlickoState = { rating: 1500, rd: 200, volatility: 0.06 };
    const aAfterWin = updateFromMatch(a, b, 1);
    const bAfterLoss = updateFromMatch(b, a, 0);
    expect(aAfterWin.rating).toBeGreaterThan(a.rating);
    expect(bAfterLoss.rating).toBeLessThan(b.rating);
  });

  it('a draw between equals leaves the rating essentially unchanged', () => {
    const a: GlickoState = { rating: 1500, rd: 200, volatility: 0.06 };
    const b: GlickoState = { rating: 1500, rd: 200, volatility: 0.06 };
    const aAfterDraw = updateFromMatch(a, b, 0.5);
    expect(Math.abs(aAfterDraw.rating - a.rating)).toBeLessThan(1e-6);
  });

  it('RD shrinks after playing a game', () => {
    const a: GlickoState = { ...GLICKO_DEFAULT };
    const b: GlickoState = { ...GLICKO_DEFAULT };
    const next = updateFromMatch(a, b, 1);
    expect(next.rd).toBeLessThan(a.rd);
  });

  it('wider underdog wins are rewarded more than favourite wins', () => {
    const me: GlickoState = { rating: 1500, rd: 100, volatility: 0.06 };
    const weakOpp: GlickoState = { rating: 1200, rd: 100, volatility: 0.06 };
    const strongOpp: GlickoState = { rating: 1800, rd: 100, volatility: 0.06 };
    const vsWeak = updateFromMatch(me, weakOpp, 1);
    const vsStrong = updateFromMatch(me, strongOpp, 1);
    expect(vsStrong.rating - me.rating).toBeGreaterThan(vsWeak.rating - me.rating);
  });

  it('higher RD means bigger rating swing for the same result', () => {
    const loose: GlickoState = { rating: 1500, rd: 350, volatility: 0.06 };
    const tight: GlickoState = { rating: 1500, rd: 50, volatility: 0.06 };
    const opp: GlickoState = { rating: 1500, rd: 50, volatility: 0.06 };
    const looseAfter = updateFromMatch(loose, opp, 1);
    const tightAfter = updateFromMatch(tight, opp, 1);
    expect(looseAfter.rating - 1500).toBeGreaterThan(tightAfter.rating - 1500);
  });

  it('volatility stays close to its starting value after a single ordinary result', () => {
    const a: GlickoState = { rating: 1500, rd: 200, volatility: 0.06 };
    const b: GlickoState = { rating: 1500, rd: 200, volatility: 0.06 };
    const next = updateFromMatch(a, b, 1);
    expect(Math.abs(next.volatility - a.volatility)).toBeLessThan(1e-3);
  });

  it('zero-sum symmetry: new draw ratings match their starting ratings exactly', () => {
    const a: GlickoState = { rating: 1600, rd: 120, volatility: 0.06 };
    const b: GlickoState = { rating: 1600, rd: 120, volatility: 0.06 };
    const aAfter = updateFromMatch(a, b, 0.5);
    const bAfter = updateFromMatch(b, a, 0.5);
    close(aAfter.rating, a.rating);
    close(bAfter.rating, b.rating);
  });

  it('does not mutate the inputs', () => {
    const a: GlickoState = { rating: 1500, rd: 200, volatility: 0.06 };
    const b: GlickoState = { rating: 1500, rd: 200, volatility: 0.06 };
    const before = JSON.stringify(a);
    updateFromMatch(a, b, 1);
    expect(JSON.stringify(a)).toBe(before);
  });
});

describe('updateFromMatch — numeric regression', () => {
  // Fixed inputs so we spot any drift in the math. The concrete outputs below
  // are what the current implementation produces; if we ever refactor it
  // these assertions should pull double-duty as "what broke?".
  it('a new 1500/350 player beating another new 1500/350 player', () => {
    const a = { ...GLICKO_DEFAULT };
    const b = { ...GLICKO_DEFAULT };
    const after = updateFromMatch(a, b, 1);
    // A brand-new player is uncertain; a single win against an equally
    // uncertain opponent should bump rating substantially and cut RD.
    expect(after.rating).toBeGreaterThan(1600);
    expect(after.rating).toBeLessThan(1700);
    expect(after.rd).toBeGreaterThan(270);
    expect(after.rd).toBeLessThan(320);
  });

  it('a stable 1500/50 player loses to a 1500/50 opponent', () => {
    const a: GlickoState = { rating: 1500, rd: 50, volatility: 0.06 };
    const b: GlickoState = { rating: 1500, rd: 50, volatility: 0.06 };
    const after = updateFromMatch(a, b, 0);
    // Established players (low RD) move slowly; single-game loss against
    // an equal opponent should cost ~5–10 points, never >15.
    expect(after.rating).toBeLessThan(1500);
    expect(1500 - after.rating).toBeGreaterThan(3);
    expect(1500 - after.rating).toBeLessThan(15);
  });
});
