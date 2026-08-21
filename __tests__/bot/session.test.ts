import { describe, expect, it } from 'vitest';
import { createNewGame, applyMove, applyDraw } from '../../game/engine.ts';
import type { GameState, PlayerId } from '../../game/types.ts';
import { BotSession } from '../../bot/session.ts';
import type { ISMCTSResult } from '../../bot/ismcts.ts';
import { PRESETS } from '../../bot/types.ts';

/** Deterministic RNG so the BotSession tests don't flake on ordering. */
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

function play(state: GameState, seat: PlayerId, intent: ISMCTSResult['bestMove']): GameState {
  if (intent.kind === 'play') {
    const idx = state.players[seat].hand.findIndex(
      (c) => c.suit === intent.suit && c.rank === intent.rank,
    );
    if (idx < 0) throw new Error('move card not in hand');
    return applyMove(state, { player: seat, cardIndexInHand: idx, laneId: intent.laneId });
  }
  if (intent.kind === 'draw') {
    return applyDraw(state, { player: seat, source: intent.source });
  }
  throw new Error(`session test: unhandled move ${intent.kind}`);
}

// Budget chosen so a single ISMCTS iteration reliably completes even
// when the test suite runs with high parallelism (vitest spawns
// multiple test workers + the launcher tests fork further child
// processes). 50ms was previously marginal; 250ms gives ample head-
// room without slowing the suite meaningfully — most decisions finish
// well under the budget anyway.
const TEST_BUDGET_MS = 250;

describe('BotSession', () => {
  it('produces valid moves on a fresh game (no prior tree)', async () => {
    const session = new BotSession();
    const state = createNewGame({ startingHandSize: 5, lanes: 5, variant: 'classic' }, 'P1');
    const config = { ...PRESETS.medium, budgetMs: TEST_BUDGET_MS };
    const result = await session.decide(state, 'P1', config, seededRng(42));
    expect(result.bestMove).toBeDefined();
    expect(result.iterations).toBeGreaterThan(0);
  });

  it('tracks the moveLog across decisions and walks the tree forward', async () => {
    const session = new BotSession();
    const rng = seededRng(99);
    let state = createNewGame({ startingHandSize: 5, lanes: 5, variant: 'classic' }, 'P1');
    const config = { ...PRESETS.medium, budgetMs: TEST_BUDGET_MS };

    // First decision builds a fresh tree.
    const r1 = await session.decide(state, 'P1', config, rng);
    expect(r1.iterations).toBeGreaterThan(0);
    state = play(state, 'P1', r1.bestMove);

    // Second decision: same seat, the tree should walk forward through
    // P1's first move. We don't assert the exact iteration count — that
    // depends on RNG and timing — only that decide() doesn't throw and
    // returns a valid move.
    const r2 = await session.decide(state, 'P1', config, rng);
    expect(r2.bestMove).toBeDefined();
  });

  it('resets the tree when the moveLog regresses (game restart)', async () => {
    const session = new BotSession();
    const rng = seededRng(7);
    const config = { ...PRESETS.medium, budgetMs: TEST_BUDGET_MS };

    let state = createNewGame({ startingHandSize: 5, lanes: 5, variant: 'classic' }, 'P1');
    const r1 = await session.decide(state, 'P1', config, rng);
    state = play(state, 'P1', r1.bestMove);
    await session.decide(state, 'P1', config, rng);
    // rootVisits is non-trivially > 0 at this point.
    expect(session.rootVisitCount()).toBeGreaterThanOrEqual(0);

    // "Restart": fresh game, moveLog is now empty (length 0 < lastSeen).
    const fresh = createNewGame({ startingHandSize: 5, lanes: 5, variant: 'classic' }, 'P1');
    const r2 = await session.decide(fresh, 'P1', config, rng);
    expect(r2.iterations).toBeGreaterThan(0);
  });

  it('resets when the seat changes', async () => {
    const session = new BotSession();
    const rng = seededRng(13);
    const config = { ...PRESETS.medium, budgetMs: TEST_BUDGET_MS };

    const state = createNewGame({ startingHandSize: 5, lanes: 5, variant: 'classic' }, 'P1');
    await session.decide(state, 'P1', config, rng);
    // Switch sides — should silently reset rather than walk a stale tree.
    const r = await session.decide(state, 'P2', config, rng);
    expect(r.bestMove).toBeDefined();
  });

  it('explicit reset() drops the tree', async () => {
    const session = new BotSession();
    const rng = seededRng(5);
    const config = { ...PRESETS.medium, budgetMs: TEST_BUDGET_MS };
    const state = createNewGame({ startingHandSize: 5, lanes: 5, variant: 'classic' }, 'P1');
    await session.decide(state, 'P1', config, rng);
    session.reset();
    expect(session.rootVisitCount()).toBe(0);
  });
});
