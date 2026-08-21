import { describe, expect, it } from 'vitest';
import { computeEffectiveBudget } from '../../bot/budget.ts';
import { PRESETS } from '../../bot/types.ts';
import { createNewGame } from '../../game/engine.ts';
import type { GameState, PlayerId } from '../../game/types.ts';

const SEAT: PlayerId = 'P1';

function freshState(): GameState {
  return createNewGame({ startingHandSize: 5, lanes: 5, variant: 'classic' });
}

describe('computeEffectiveBudget', () => {
  it('untimed play decision sits between floor and 1.5× the preset', () => {
    const state = freshState();
    const budget = computeEffectiveBudget(state, SEAT, PRESETS.hard, {});
    const base = PRESETS.hard.budgetMs;
    // Opening with all 5 lanes open → complexity = 1.0 (no reduction).
    expect(budget).toBe(base);
    expect(budget).toBeGreaterThanOrEqual(200);
    expect(budget).toBeLessThanOrEqual(Math.floor(base * 1.5));
  });

  it('untimed draw decision is much smaller than the play decision', () => {
    const state = freshState();
    state.phase = 'draw';
    const drawB = computeEffectiveBudget(state, SEAT, PRESETS.hard, {});
    state.phase = 'play';
    const playB = computeEffectiveBudget(state, SEAT, PRESETS.hard, {});
    expect(drawB).toBeLessThan(playB * 0.5);
    expect(drawB).toBeGreaterThanOrEqual(100);
  });

  it('timed games respect the safety buffer (low clock → tiny budget)', () => {
    const state = freshState();
    const tiny = computeEffectiveBudget(state, SEAT, PRESETS.hard, {
      clockMs: 4500,
      incrementMs: 0,
    });
    // 500ms usable / 15 turns ≈ 33ms allocated → clamped up to 200ms floor.
    expect(tiny).toBe(200);
  });

  it('timed games scale up with more clock', () => {
    const state = freshState();
    // Use low clock values so neither hits the cap (base*1.5 = 3750).
    const small = computeEffectiveBudget(state, SEAT, PRESETS.hard, {
      clockMs: 8_000,
      incrementMs: 0,
    });
    const big = computeEffectiveBudget(state, SEAT, PRESETS.hard, {
      clockMs: 20_000,
      incrementMs: 0,
    });
    expect(big).toBeGreaterThan(small);
  });

  it('endgame (≤2 unfilled lanes) gets a complexity bonus', () => {
    const state = freshState();
    // Mark 3 lanes as owned so only 2 are unfilled.
    for (let i = 0; i < 3; i++) state.lanes[i].owner = 'P1';
    const endgame = computeEffectiveBudget(state, SEAT, PRESETS.hard, {});
    // Reset for comparison.
    const fresh = freshState();
    const opening = computeEffectiveBudget(fresh, SEAT, PRESETS.hard, {});
    expect(endgame).toBeGreaterThan(opening);
  });

  it('hardCapMs is honoured', () => {
    const state = freshState();
    const capped = computeEffectiveBudget(state, SEAT, PRESETS.hard, {
      hardCapMs: 300,
    });
    expect(capped).toBeLessThanOrEqual(300);
  });

  it('hardCapMs can override the play floor for tournament A/B testing', () => {
    const state = freshState();
    // 50ms is below the 200ms interactive-play floor. The tournament
    // harness needs the cap to be respected exactly so each variant
    // gets the same compute envelope.
    const capped = computeEffectiveBudget(state, SEAT, PRESETS.hard, {
      hardCapMs: 50,
    });
    expect(capped).toBeLessThanOrEqual(50);
    expect(capped).toBeGreaterThanOrEqual(1);
  });
});
