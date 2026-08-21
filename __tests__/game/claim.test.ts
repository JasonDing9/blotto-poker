import { describe, expect, it } from 'vitest';
import { canClaimTower } from '../../game/claim.ts';
import { createNewGame } from '../../game/engine.ts';
import type { Card, GameState, PlayerId, Rank, Suit } from '../../game/types.ts';

function c(suit: Suit, rank: Rank): Card {
  return { suit, rank };
}

/** Build a minimally-populated game where the only interesting thing is
 *  lane 1. Other lanes are left empty so the claim search has a realistic
 *  remaining-pool to consider. */
function scenario(opts: {
  p1Lane1: Card[];
  p2Lane1: Card[];
  p1Hand?: Card[];
  p2Hand?: Card[];
}): GameState {
  const g = createNewGame({ startingHandSize: 5, lanes: 5, variant: 'classic' }, 'P1');
  // Wipe the randomly-dealt hands so the scenario is fully deterministic.
  g.players.P1.hand = opts.p1Hand ?? [];
  g.players.P2.hand = opts.p2Hand ?? [];
  // Clear the deck / face-up too so `subtractCardSet(createOrderedDeck, onTowers)`
  // reflects only what's actually committed to towers in the scenario.
  g.deck = [];
  g.faceUpCard = null;
  const lane = g.lanes.find((l) => l.id === 1)!;
  lane.sides.P1.cards = opts.p1Lane1.slice();
  lane.sides.P2.cards = opts.p2Lane1.slice();
  return g;
}

describe('canClaimTower', () => {
  it('refuses with fewer than three cards on our side', () => {
    const g = scenario({
      p1Lane1: [c('Hearts', 14), c('Hearts', 13)],
      p2Lane1: [],
    });
    expect(canClaimTower(g, 'P1', 1).canClaim).toBe(false);
  });

  it('refuses when the lane has no remaining capacity on either side', () => {
    const fullH = [c('Hearts', 14), c('Hearts', 13), c('Hearts', 12), c('Hearts', 11), c('Hearts', 10)];
    const fullS = [c('Spades', 14), c('Spades', 13), c('Spades', 12), c('Spades', 11), c('Spades', 10)];
    const g = scenario({ p1Lane1: fullH, p2Lane1: fullS });
    // Both sides full: `canClaimTower` short-circuits at the capacity check.
    expect(canClaimTower(g, 'P1', 1).canClaim).toBe(false);
  });

  it('refuses to claim on a lane that already has an owner', () => {
    const g = scenario({
      p1Lane1: [c('Hearts', 14), c('Hearts', 13), c('Hearts', 12), c('Hearts', 11), c('Hearts', 10)],
      p2Lane1: [c('Clubs', 2)],
    });
    g.lanes.find((l) => l.id === 1)!.owner = 'P1';
    expect(canClaimTower(g, 'P1', 1).canClaim).toBe(false);
  });

  it('lets P1 claim with a royal flush against a weak partial opponent hand', () => {
    const g = scenario({
      p1Lane1: [c('Hearts', 14), c('Hearts', 13), c('Hearts', 12), c('Hearts', 11), c('Hearts', 10)],
      p2Lane1: [c('Clubs', 2), c('Clubs', 3)], // opponent has 3 slots left; nothing can beat royal flush
    });
    const res = canClaimTower(g, 'P1', 1);
    expect(res.canClaim).toBe(true);
    expect(res.needsReveal).toBe(false);
  });

  it('refuses when the opponent can still draw into a straight that beats us', () => {
    // P1 has two pair (KK33 + kicker slot); opponent has 2-3-4 of Spades and
    // two slots left, so a 5-6 of anything makes a straight — unbeatable
    // for us pre-fill.
    const g = scenario({
      p1Lane1: [c('Clubs', 13), c('Diamonds', 13), c('Clubs', 3), c('Diamonds', 3)], // 4 cards; 1 slot
      p2Lane1: [c('Spades', 2), c('Spades', 3), c('Spades', 4)],                    // 3 cards; 2 slots
    });
    const res = canClaimTower(g, 'P1', 1);
    expect(res.canClaim).toBe(false);
  });

  it('detects a guaranteed claim when the opponent\'s tower is already full and strictly worse', () => {
    // P1 has quads-in-progress (three kings + two slots); worst fill still
    // beats a three-of-a-kind on the other side.
    const g = scenario({
      p1Lane1: [c('Clubs', 13), c('Diamonds', 13), c('Hearts', 13)], // 3 kings, 2 slots
      p2Lane1: [c('Spades', 7), c('Diamonds', 7), c('Clubs', 7), c('Hearts', 4), c('Clubs', 5)], // 777 with kickers, already full
    });
    const res = canClaimTower(g, 'P1', 1);
    // Worst "fill me to 5" outcome for P1 will still be trips kings (beats trips sevens).
    expect(res.canClaim).toBe(true);
  });
});
