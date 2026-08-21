/**
 * Tests for the multi-slot face-up draft pool + timer rotation.
 *
 * Coverage:
 *   - `createNewGame` deals N slots for category-registry (3) vs 1
 *     slot for classic (no change to classic).
 *   - Legacy `faceUpCard` field stays mirrored to `faceUpCards[0]`
 *     after every engine write — the bot heuristic, nn-encoder, and
 *     protocol filter all read the legacy field and would silently
 *     break if it drifted from slot 0.
 *   - `applyDraw` with explicit `slot` takes the targeted slot and
 *     refills just that slot, leaving the others untouched.
 *   - `applyDraw` without `slot` defaults to slot 0 (back-compat).
 *   - Out-of-range / empty-slot draws throw without mutating state.
 *   - End-of-turn timer tick decrements every non-null slot for
 *     variants with `faceUpTimerTurns != null`. Slots that hit 0
 *     shuffle the expired card back into the deck and replenish from
 *     the (now-bigger) deck, logging an `expired` + `replenished`
 *     pair.
 *   - Classic variant: no timer ticks, no expiry, single slot, legacy
 *     behaviour preserved.
 *   - Conservation: total card multiset (hand + deck + faceUpCards +
 *     lanes + discard + revealed) is invariant across every kind of
 *     pool mutation.
 */
import { describe, expect, it } from 'vitest';
import {
  applyDraw,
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

/** All cards "in the game world" — hands, deck, face-up slots, lanes,
 *  discard. Should always equal the 52-card deck modulo whatever's
 *  been permanently removed (nothing, in Blotto). */
function allCards(state: GameState): Card[] {
  const cards: Card[] = [];
  cards.push(...state.deck);
  cards.push(...state.discard);
  for (const c of state.faceUpCards) {
    if (c) cards.push(c);
  }
  cards.push(...state.players.P1.hand);
  cards.push(...state.players.P2.hand);
  for (const lane of state.lanes) {
    cards.push(...lane.sides.P1.cards);
    cards.push(...lane.sides.P2.cards);
  }
  return cards;
}

describe('createNewGame face-up pool', () => {
  it('classic deals exactly 1 face-up slot (no behaviour change)', () => {
    const g = createNewGame(CLASSIC_CONFIG, 'P1');
    expect(g.faceUpCards).toHaveLength(1);
    expect(g.faceUpCards[0]).not.toBeNull();
    expect(g.faceUpCard).toEqual(g.faceUpCards[0]);
    // 52 total - 5 hand - 5 hand - 1 face-up = 41 deck.
    expect(g.deck).toHaveLength(41);
  });

  it('category-registry deals 3 face-up slots', () => {
    const g = createNewGame(REGISTRY_CONFIG, 'P1');
    expect(g.faceUpCards).toHaveLength(3);
    for (const c of g.faceUpCards) expect(c).not.toBeNull();
    // 52 - 5 - 5 - 3 = 39 deck.
    expect(g.deck).toHaveLength(39);
  });

  it('registry mirrors slot 0 on the legacy faceUpCard alias', () => {
    const g = createNewGame(REGISTRY_CONFIG, 'P1');
    expect(g.faceUpCard).toEqual(g.faceUpCards[0]);
  });

  it('registry seeds per-slot timers from the variant rules (5 each)', () => {
    const g = createNewGame(REGISTRY_CONFIG, 'P1');
    expect(g.faceUpTimers).toHaveLength(3);
    for (const t of g.faceUpTimers) expect(t).toBe(5);
  });

  it('classic seeds zero-filled timers (variant has null timer turns)', () => {
    const g = createNewGame(CLASSIC_CONFIG, 'P1');
    // length 1 to match faceUpCards; value 0 because the variant
    // disables timers entirely.
    expect(g.faceUpTimers).toEqual([0]);
  });
});

/**
 * Drive the state to the draw phase by playing a single card. Returns
 * the state ready for applyDraw and the played card so the caller can
 * verify replacement / replenishment logic.
 */
function playOneCard(state: GameState): GameState {
  return applyMove(state, {
    player: state.currentPlayer,
    cardIndexInHand: 0,
    laneId: 1,
  });
}

describe('applyDraw slot routing', () => {
  it('drawing from slot 2 takes that slot and refills just that slot', () => {
    const g0 = createNewGame(REGISTRY_CONFIG, 'P1');
    const beforeDraw = playOneCard(g0);
    const slot0Before = beforeDraw.faceUpCards[0];
    const slot1Before = beforeDraw.faceUpCards[1];
    const slot2Before = beforeDraw.faceUpCards[2];

    const next = applyDraw(beforeDraw, {
      player: beforeDraw.currentPlayer,
      source: 'faceUp',
      slot: 2,
    });

    // Slots 0 and 1 are untouched — *exactly* the same cards.
    expect(next.faceUpCards[0]).toEqual(slot0Before);
    expect(next.faceUpCards[1]).toEqual(slot1Before);
    // Slot 2 has a new card (drawn from deck top).
    expect(next.faceUpCards[2]).not.toBeNull();
    expect(next.faceUpCards[2]).not.toEqual(slot2Before);
    // The slot-2 card landed in the drawer's hand.
    expect(next.players.P1.hand).toContainEqual(slot2Before);
  });

  it('drawing from slot 2 logs the draw with slot:2 and a face_up_replenished follow-up', () => {
    const g0 = createNewGame(REGISTRY_CONFIG, 'P1');
    const beforeDraw = playOneCard(g0);
    const next = applyDraw(beforeDraw, {
      player: beforeDraw.currentPlayer,
      source: 'faceUp',
      slot: 2,
    });

    // The last few log entries should be: …play, draw{slot:2},
    // face_up_replenished{slot:2, cause:'drawn'}. We don't assert on
    // the play entry index (mulligan in some test setups could move
    // it) — we read the tail.
    const tail = next.moveLog.slice(-2);
    expect(tail[0]).toMatchObject({
      type: 'draw',
      source: 'faceUp',
      slot: 2,
    });
    expect(tail[1]).toMatchObject({
      type: 'face_up_replenished',
      slot: 2,
      cause: 'drawn',
    });
  });

  it('drawing without a slot defaults to slot 0 (back-compat)', () => {
    const g0 = createNewGame(REGISTRY_CONFIG, 'P1');
    const beforeDraw = playOneCard(g0);
    const slot0Before = beforeDraw.faceUpCards[0];
    const next = applyDraw(beforeDraw, {
      player: beforeDraw.currentPlayer,
      source: 'faceUp',
      // no `slot` field
    });
    expect(next.players.P1.hand).toContainEqual(slot0Before);
    // Slot 0 was replenished from the deck.
    expect(next.faceUpCards[0]).not.toEqual(slot0Before);
  });

  it('rejects out-of-range slot indices without mutating state', () => {
    const g0 = createNewGame(REGISTRY_CONFIG, 'P1');
    const beforeDraw = playOneCard(g0);
    const handBefore = [...beforeDraw.players[beforeDraw.currentPlayer].hand];
    expect(() =>
      applyDraw(beforeDraw, {
        player: beforeDraw.currentPlayer,
        source: 'faceUp',
        slot: 99,
      }),
    ).toThrow(/out of range/);
    expect(beforeDraw.players[beforeDraw.currentPlayer].hand).toEqual(handBefore);
  });

  it('rejects draws from an empty slot without mutating state', () => {
    const g0 = createNewGame(REGISTRY_CONFIG, 'P1');
    const beforeDraw = playOneCard(g0);
    // Manually empty slot 1 to simulate the "deck ran dry before this
    // slot could be refilled" edge case the engine handles cleanly.
    beforeDraw.faceUpCards[1] = null;
    expect(() =>
      applyDraw(beforeDraw, {
        player: beforeDraw.currentPlayer,
        source: 'faceUp',
        slot: 1,
      }),
    ).toThrow(/slot 1 is empty/);
  });

  it('keeps legacy faceUpCard mirrored to slot 0 after a slot-0 draw', () => {
    const g0 = createNewGame(REGISTRY_CONFIG, 'P1');
    const beforeDraw = playOneCard(g0);
    const next = applyDraw(beforeDraw, {
      player: beforeDraw.currentPlayer,
      source: 'faceUp',
      slot: 0,
    });
    expect(next.faceUpCard).toEqual(next.faceUpCards[0]);
  });

  it('keeps legacy faceUpCard mirrored to slot 0 when drawing from a non-zero slot', () => {
    const g0 = createNewGame(REGISTRY_CONFIG, 'P1');
    const beforeDraw = playOneCard(g0);
    const slot0Before = beforeDraw.faceUpCards[0];
    const next = applyDraw(beforeDraw, {
      player: beforeDraw.currentPlayer,
      source: 'faceUp',
      slot: 2,
    });
    // Slot 0 unchanged → alias should still equal it.
    expect(next.faceUpCard).toEqual(slot0Before);
    expect(next.faceUpCard).toEqual(next.faceUpCards[0]);
  });
});

describe('face-up timer ticking', () => {
  it('decrements every non-null slot timer at the end of each turn', () => {
    const g0 = createNewGame(REGISTRY_CONFIG, 'P1');
    expect(g0.faceUpTimers).toEqual([5, 5, 5]);
    // P1 plays + draws → one full turn elapsed.
    const afterPlay = playOneCard(g0);
    const afterDraw = applyDraw(afterPlay, {
      player: afterPlay.currentPlayer,
      source: 'deck',
    });
    // Slot 0 hasn't been taken so its timer should be 4. Slots 1 & 2
    // are also still original cards (we drew from deck, not face-up),
    // so they should also be at 4.
    expect(afterDraw.faceUpTimers).toEqual([4, 4, 4]);
  });

  it('refilling a slot via player draw resets that slot timer to 5', () => {
    const g0 = createNewGame(REGISTRY_CONFIG, 'P1');
    const beforeDraw = playOneCard(g0);
    // Burn a turn worth of timer first by playing+drawing as P1, then
    // do P2's full turn so we end on P2 drawing slot 1.
    const afterP1Draw = applyDraw(beforeDraw, {
      player: beforeDraw.currentPlayer,
      source: 'deck',
    });
    // Now P2's turn — play, then take face-up from slot 1.
    const p2Play = playOneCard(afterP1Draw);
    const next = applyDraw(p2Play, {
      player: p2Play.currentPlayer,
      source: 'faceUp',
      slot: 1,
    });
    // After P2's draw, the engine ticks the still-alive slots (slot 0,
    // slot 2) and then refills slot 1 with a brand-new card at full
    // timer. Slot 1's fresh card hasn't been alive for any turn yet
    // so it starts at 5, matching the expiry-replenishment path.
    // Slot 0 and 2 are twice-ticked (P1's turn + P2's turn): 5 → 3.
    expect(next.faceUpTimers[0]).toBe(3);
    expect(next.faceUpTimers[1]).toBe(5);
    expect(next.faceUpTimers[2]).toBe(3);
  });

  it('classic ignores timer ticking (single slot, no rotation)', () => {
    const g0 = createNewGame(CLASSIC_CONFIG, 'P1');
    const afterPlay = playOneCard(g0);
    const afterDraw = applyDraw(afterPlay, {
      player: afterPlay.currentPlayer,
      source: 'deck',
    });
    // Classic seeds timers to 0 and tickFaceUpTimers is a no-op for
    // null-timer variants — so timer stays at 0 and nothing expires.
    expect(afterDraw.faceUpTimers).toEqual([0]);
    expect(afterDraw.faceUpCards[0]).toEqual(g0.faceUpCards[0]);
  });

  it('expired slot shuffles its card back into the deck and replenishes', () => {
    const g0 = createNewGame(REGISTRY_CONFIG, 'P1');
    // Manually drop slot 1's timer to 1 so the next end-of-turn tick
    // expires it. Deterministic — no fragile turn counting needed.
    g0.faceUpTimers[1] = 1;
    const slot1Card = g0.faceUpCards[1] as Card;
    const deckBefore = g0.deck.length;

    const afterPlay = playOneCard(g0);
    const afterDraw = applyDraw(afterPlay, {
      player: afterPlay.currentPlayer,
      source: 'deck',
    });

    // Slot 1 now holds *some* card from the replenishment draw. We
    // intentionally don't assert it's not the same card — the
    // post-expiry shuffle CAN land the expired card right back at the
    // top of the deck and re-deal it into the same slot (1-in-deck.length
    // chance, but non-zero); the engine doesn't dedup that case and
    // the rule "expired card goes back into deck" is satisfied either
    // way. What we DO require is that the expired card is present
    // somewhere reachable (either back in the deck or back in slot 1).
    expect(afterDraw.faceUpCards[1]).not.toBeNull();
    const expiredStillReachable =
      afterDraw.deck.some(
        (c) => c.suit === slot1Card.suit && c.rank === slot1Card.rank,
      ) ||
      (afterDraw.faceUpCards[1]?.suit === slot1Card.suit &&
        afterDraw.faceUpCards[1]?.rank === slot1Card.rank);
    expect(expiredStillReachable).toBe(true);
    // Deck size: deckBefore - 1 (P1's deck draw) - 1 (slot 1 refill) + 1 (expired card returned).
    expect(afterDraw.deck.length).toBe(deckBefore - 1 - 1 + 1);
    // Slot 1 expired during this end-of-turn tick and got refilled
    // with a fresh card + fresh timer (5). The tick doesn't run a
    // second time on the new card — `tickFaceUpTimers` is once per
    // turn end, single pass.
    expect(afterDraw.faceUpTimers[1]).toBe(5);
  });

  it('logs a face_up_expired + face_up_replenished{cause:expired} pair on expiry', () => {
    const g0 = createNewGame(REGISTRY_CONFIG, 'P1');
    g0.faceUpTimers[1] = 1;
    const slot1Card = g0.faceUpCards[1] as Card;
    const afterPlay = playOneCard(g0);
    const afterDraw = applyDraw(afterPlay, {
      player: afterPlay.currentPlayer,
      source: 'deck',
    });
    const tail = afterDraw.moveLog.slice(-2);
    expect(tail[0]).toEqual({
      type: 'face_up_expired',
      slot: 1,
      expiredCard: slot1Card,
    });
    expect(tail[1]).toMatchObject({
      type: 'face_up_replenished',
      slot: 1,
      cause: 'expired',
    });
  });
});

describe('card conservation invariants', () => {
  it('classic game: deck draw preserves 52-card multiset', () => {
    const g0 = createNewGame(CLASSIC_CONFIG, 'P1');
    const before = allCards(g0);
    const afterPlay = playOneCard(g0);
    const afterDraw = applyDraw(afterPlay, {
      player: afterPlay.currentPlayer,
      source: 'deck',
    });
    expect(multisetEqual(before, allCards(afterDraw))).toBe(true);
  });

  it('registry game: face-up draw + replenish preserves 52-card multiset', () => {
    const g0 = createNewGame(REGISTRY_CONFIG, 'P1');
    const before = allCards(g0);
    const afterPlay = playOneCard(g0);
    const afterDraw = applyDraw(afterPlay, {
      player: afterPlay.currentPlayer,
      source: 'faceUp',
      slot: 1,
    });
    expect(multisetEqual(before, allCards(afterDraw))).toBe(true);
  });

  it('registry game: timer expiry preserves 52-card multiset', () => {
    const g0 = createNewGame(REGISTRY_CONFIG, 'P1');
    g0.faceUpTimers[2] = 1;
    const before = allCards(g0);
    const afterPlay = playOneCard(g0);
    const afterDraw = applyDraw(afterPlay, {
      player: afterPlay.currentPlayer,
      source: 'deck',
    });
    expect(multisetEqual(before, allCards(afterDraw))).toBe(true);
  });

  it('registry game: mid-game mulligan + face-up draw preserves 52-card multiset', () => {
    const g0 = createNewGame(REGISTRY_CONFIG, 'P1');
    const before = allCards(g0);
    const afterMull = applyMulligan(g0, { player: 'P1' });
    const afterPlay = playOneCard(afterMull);
    const afterDraw = applyDraw(afterPlay, {
      player: afterPlay.currentPlayer,
      source: 'faceUp',
      slot: 2,
    });
    expect(multisetEqual(before, allCards(afterDraw))).toBe(true);
  });
});
