/**
 * Tests for the category-registry variant.
 *
 * Coverage:
 *   - Downrank chains: per-category cascade is correct on the 1st,
 *     2nd, 3rd, ... use.
 *   - Effective category lookup: `effectiveCategoryAfter` walks the
 *     chain correctly given prior burns.
 *   - Auto-min selection: `canClaim` picks the cheapest face-value
 *     interpretation that still locks.
 *   - Override: `applyClaim` honours `claimCategory` if it's a valid
 *     alternate, falls back to auto otherwise.
 *   - Registry constrains opponent best-case: claims that wouldn't
 *     lock under classic rules become lockable once the opponent has
 *     burned the category they'd need to beat us with.
 *   - Deck-out fallback: `registryDeckOutWinner` scores tower points
 *     for unowned-but-completed lanes and resolves stalemates.
 */
import { describe, expect, it } from 'vitest';
import { canClaimTower, applyClaim } from '../../game/claim.ts';
import { applyDraw, applyMove, createNewGame, resolveFinalWinner } from '../../game/engine.ts';
import type {
  Card,
  GameState,
  HandCategory,
  Rank,
  Suit,
} from '../../game/types.ts';
import {
  DOWNRANK_CHAINS,
  REGISTRY_CATEGORIES,
  effectiveCategoryAfter,
  registryDeckOutWinner,
} from '../../game/variants/registry-claim.ts';

function c(suit: Suit, rank: Rank): Card {
  return { suit, rank };
}

function scenario(opts: {
  p1Lane1: Card[];
  p2Lane1: Card[];
  p1Hand?: Card[];
  p2Hand?: Card[];
  burns?: { P1?: HandCategory[]; P2?: HandCategory[] };
}): GameState {
  const g = createNewGame(
    { startingHandSize: 5, lanes: 5, variant: 'category-registry' },
    'P1',
  );
  g.players.P1.hand = opts.p1Hand ?? [];
  g.players.P2.hand = opts.p2Hand ?? [];
  g.deck = [];
  g.faceUpCard = null;
  const lane = g.lanes.find((l) => l.id === 1)!;
  lane.sides.P1.cards = opts.p1Lane1.slice();
  lane.sides.P2.cards = opts.p2Lane1.slice();
  // Pre-burn categories by mirroring what `applyClaim` would do.
  // Lane id is irrelevant for the lock check; we point burns at lane
  // ids that don't exist in the scenario so they don't accidentally
  // mark lane 1 as already-claimed.
  for (const seat of ['P1', 'P2'] as const) {
    const burns = opts.burns?.[seat] ?? [];
    g.claimedCategories[seat] = burns.map((cat, i) => ({
      laneId: 100 + i, // non-existent
      category: cat,
      effectiveCategory: cat, // for the test the effective doesn't matter
      turnNumber: 1,
    }));
  }
  return g;
}

describe('registry variant — downrank chains', () => {
  it('every chain ends at HighCard', () => {
    for (const cat of Object.keys(DOWNRANK_CHAINS) as HandCategory[]) {
      const chain = DOWNRANK_CHAINS[cat];
      expect(chain.length).toBeGreaterThan(0);
      expect(chain[chain.length - 1]).toBe('HighCard');
    }
  });

  it('first use of every registry-tracked category is the category itself', () => {
    // Royal collapses into the StraightFlush slot (see
    // REGISTRY_CATEGORIES doc), so its chain starts at SF rather than
    // at itself; every other key in DOWNRANK_CHAINS is a registry slot
    // and must round-trip.
    for (const cat of Object.keys(DOWNRANK_CHAINS) as HandCategory[]) {
      if (cat === 'RoyalFlush') continue;
      expect(DOWNRANK_CHAINS[cat][0]).toBe(cat);
    }
  });

  it('FullHouse downranks to ThreeOfAKind on second use', () => {
    expect(DOWNRANK_CHAINS.FullHouse[1]).toBe('ThreeOfAKind');
  });

  it('FourOfAKind downranks to ThreeOfAKind on second use', () => {
    expect(DOWNRANK_CHAINS.FourOfAKind[1]).toBe('ThreeOfAKind');
  });

  it('Straight downranks straight to HighCard', () => {
    expect(DOWNRANK_CHAINS.Straight[1]).toBe('HighCard');
  });

  it('StraightFlush downranks to Flush', () => {
    expect(DOWNRANK_CHAINS.StraightFlush[1]).toBe('Flush');
  });

  it('RoyalFlush collapses into the StraightFlush slot (no separate Royal slot)', () => {
    // The registry tracks 8 categories, not 9 — Royal hands burn the
    // SF slot. The chain starts at SF rather than RoyalFlush.
    expect(REGISTRY_CATEGORIES).not.toContain('RoyalFlush');
    expect(DOWNRANK_CHAINS.RoyalFlush[0]).toBe('StraightFlush');
    expect(DOWNRANK_CHAINS.RoyalFlush[1]).toBe('Flush');
  });
});

describe('registry variant — effectiveCategoryAfter', () => {
  it('returns the category itself on first use', () => {
    const g = scenario({ p1Lane1: [], p2Lane1: [] });
    expect(effectiveCategoryAfter(g, 'P1', 'FullHouse')).toBe('FullHouse');
  });

  it('returns the second-chain entry after one burn', () => {
    const g = scenario({
      p1Lane1: [],
      p2Lane1: [],
      burns: { P1: ['FullHouse'] },
    });
    expect(effectiveCategoryAfter(g, 'P1', 'FullHouse')).toBe('ThreeOfAKind');
  });

  it('returns HighCard once chain is exhausted', () => {
    const g = scenario({
      p1Lane1: [],
      p2Lane1: [],
      burns: { P1: ['FullHouse', 'FullHouse', 'FullHouse', 'FullHouse'] },
    });
    expect(effectiveCategoryAfter(g, 'P1', 'FullHouse')).toBe('HighCard');
  });

  it('opponent burns do not affect player downrank', () => {
    const g = scenario({
      p1Lane1: [],
      p2Lane1: [],
      burns: { P2: ['FullHouse', 'FullHouse'] },
    });
    expect(effectiveCategoryAfter(g, 'P1', 'FullHouse')).toBe('FullHouse');
  });
});

describe('registry variant — canClaim', () => {
  it('lets P1 claim a full-house tower against a fully-completed weak opponent', () => {
    // Lock check requires the opponent's *best possible completion*
    // to lose. With a partial opp side, drawing 3 of one rank from
    // the pool can produce quads, so a partial opp generally beats a
    // full house. We use a fully-committed weak opp so kOpp=0 and
    // their score is fixed at high card.
    const fullHouse = [
      c('Hearts', 14),
      c('Spades', 14),
      c('Diamonds', 14),
      c('Hearts', 13),
      c('Spades', 13),
    ];
    const oppHighCard = [
      c('Clubs', 2),
      c('Diamonds', 4),
      c('Spades', 7),
      c('Hearts', 9),
      c('Clubs', 11),
    ];
    const g = scenario({
      p1Lane1: fullHouse,
      p2Lane1: oppHighCard,
    });
    const result = canClaimTower(g, 'P1', 1);
    expect(result.canClaim).toBe(true);
    expect(result.registryClaim).toBeDefined();
    // Auto-min picks the cheapest interpretation that still locks.
    // Against a high-card opponent, even our HighCard interpretation
    // wins (our 5 high cards descending easily out-rank theirs).
    expect(result.registryClaim?.autoCategory).toBe('HighCard');
  });

  it('exposes alternate interpretations for the override picker', () => {
    const fullHouse = [
      c('Hearts', 14),
      c('Spades', 14),
      c('Diamonds', 14),
      c('Hearts', 13),
      c('Spades', 13),
    ];
    const oppHighCard = [
      c('Clubs', 2),
      c('Diamonds', 4),
      c('Spades', 7),
      c('Hearts', 9),
      c('Clubs', 11),
    ];
    const g = scenario({
      p1Lane1: fullHouse,
      p2Lane1: oppHighCard,
    });
    const result = canClaimTower(g, 'P1', 1);
    // The cards AAAKK can be interpreted as: HighCard, OnePair,
    // TwoPair, ThreeOfAKind, FullHouse — and against this weak opp
    // every one of them locks. So the override picker should offer
    // the four non-auto categories.
    const altCategories = result.registryClaim?.alternates.map((a) => a.category) ?? [];
    expect(altCategories).toContain('FullHouse');
    expect(altCategories).toContain('ThreeOfAKind');
    expect(altCategories).toContain('TwoPair');
    expect(altCategories).toContain('OnePair');
  });

  it('opponent burns reduce their effective best-case, opening up weak claims', () => {
    // P1 has two pair. Opponent's side is fully committed but
    // they've burned every category — their effective ceiling is
    // HighCard regardless of what their cards actually are. So our
    // TwoPair (cat 3) trivially out-ranks their HighCard (cat 1).
    const twoPair = [
      c('Hearts', 14),
      c('Spades', 14),
      c('Diamonds', 13),
      c('Hearts', 13),
      c('Clubs', 7),
    ];
    const oppHand = [
      c('Clubs', 2),
      c('Diamonds', 4),
      c('Spades', 6),
      c('Hearts', 8),
      c('Clubs', 10),
    ];
    const heavyBurns: HandCategory[] = [
      'StraightFlush',
      'FourOfAKind',
      'FullHouse',
      'Flush',
      'Straight',
      'ThreeOfAKind',
      'TwoPair',
      'OnePair',
    ];
    const gWithBurns = scenario({
      p1Lane1: twoPair,
      p2Lane1: oppHand,
      burns: { P2: heavyBurns },
    });
    const result = canClaimTower(gWithBurns, 'P1', 1);
    expect(result.canClaim).toBe(true);
  });

});

describe('registry variant — applyClaim', () => {
  function fullHouseScenario(burns?: { P1?: HandCategory[]; P2?: HandCategory[] }): GameState {
    return scenario({
      p1Lane1: [
        c('Hearts', 14),
        c('Spades', 14),
        c('Diamonds', 14),
        c('Hearts', 13),
        c('Spades', 13),
      ],
      p2Lane1: [
        c('Clubs', 2),
        c('Diamonds', 4),
        c('Spades', 7),
        c('Hearts', 9),
        c('Clubs', 11),
      ],
      burns,
    });
  }

  it('records the chosen face-value category in the registry', () => {
    const g = fullHouseScenario();
    const result = canClaimTower(g, 'P1', 1);
    expect(result.canClaim).toBe(true);
    const next = applyClaim(g, {
      player: 'P1',
      laneId: 1,
      cardsToReveal: result.cardsToReveal,
      claimCategory: result.registryClaim?.autoCategory,
    });
    expect(next.claimedCategories.P1).toHaveLength(1);
    expect(next.claimedCategories.P1[0].category).toBe(
      result.registryClaim?.autoCategory,
    );
    expect(next.claimedCategories.P1[0].laneId).toBe(1);
  });

  it('honours a valid override claimCategory', () => {
    const g = fullHouseScenario();
    const next = applyClaim(g, {
      player: 'P1',
      laneId: 1,
      cardsToReveal: [],
      claimCategory: 'FullHouse',
    });
    expect(next.claimedCategories.P1[0].category).toBe('FullHouse');
    // First use of FH → effective is also FH (no downrank).
    expect(next.claimedCategories.P1[0].effectiveCategory).toBe('FullHouse');
  });

  it('records effective category after downrank for repeat claims', () => {
    // Pre-burn FH so the next FH claim downranks to ThreeOfAKind.
    const g = fullHouseScenario({ P1: ['FullHouse'] });
    const next = applyClaim(g, {
      player: 'P1',
      laneId: 1,
      cardsToReveal: [],
      claimCategory: 'FullHouse',
    });
    // Two FH entries now (the pre-burn synthesised one + this claim).
    const fhEntries = next.claimedCategories.P1.filter((e) => e.category === 'FullHouse');
    expect(fhEntries.length).toBe(2);
    // The new entry is the second one — it was downranked to ThreeOfAKind.
    const newEntry = next.claimedCategories.P1.find((e) => e.laneId === 1);
    expect(newEntry?.effectiveCategory).toBe('ThreeOfAKind');
  });

  it('falls back to auto when claimCategory is not a valid alternate', () => {
    const g = fullHouseScenario();
    const next = applyClaim(g, {
      player: 'P1',
      laneId: 1,
      cardsToReveal: [],
      claimCategory: 'RoyalFlush',
    });
    expect(next.claimedCategories.P1).toHaveLength(1);
    expect(next.claimedCategories.P1[0].category).not.toBe('RoyalFlush');
  });

  it('a Royal Flush hand burns the StraightFlush slot, not a separate Royal slot', () => {
    // Royal hands collapse into the SF slot in the registry. The
    // claim should record `StraightFlush` as the burn category, and
    // a subsequent SF claim must downrank to Flush.
    const royalSpades = [
      c('Spades', 14),
      c('Spades', 13),
      c('Spades', 12),
      c('Spades', 11),
      c('Spades', 10),
    ];
    const oppWeak = [
      c('Clubs', 2),
      c('Diamonds', 4),
      c('Hearts', 6),
      c('Spades', 8),
      c('Clubs', 9),
    ];
    const g = scenario({ p1Lane1: royalSpades, p2Lane1: oppWeak });
    const result = canClaimTower(g, 'P1', 1);
    expect(result.canClaim).toBe(true);
    // The auto-pick walks weak→strong; for a Royal hand the cheapest
    // *locking* interpretation may well be HighCard (since opponent
    // is obviously weak), but Royal must NEVER appear among options.
    const altCats =
      result.registryClaim?.alternates.map((a) => a.category) ?? [];
    expect(altCats).not.toContain('RoyalFlush');
    expect([...altCats, result.registryClaim?.autoCategory]).not.toContain(
      'RoyalFlush',
    );
    // Force the Royal-strength claim by overriding to SF.
    const next = applyClaim(g, {
      player: 'P1',
      laneId: 1,
      cardsToReveal: result.cardsToReveal,
      claimCategory: 'StraightFlush',
    });
    const burn = next.claimedCategories.P1[0];
    expect(burn.category).toBe('StraightFlush');
    expect(burn.effectiveCategory).toBe('StraightFlush');
    // Second SF burn from the same player must downrank to Flush.
    expect(effectiveCategoryAfter(next, 'P1', 'StraightFlush')).toBe('Flush');
  });
});

describe('registry variant — no auto-resolve at 5v5', () => {
  it('a play that fills both sides of a tower leaves it unclaimed', () => {
    // Set up a game where playing the 5th card on P1's side of lane 1
    // closes a 5v5 tower. The classic engine would auto-set
    // `lane.owner` to whoever wins the simple compareHands, skipping
    // the registry burn entirely. The registry variant must instead
    // leave the lane open so the player can manually claim with the
    // category of their choice.
    const g = createNewGame(
      { startingHandSize: 5, lanes: 5, variant: 'category-registry' },
      'P1',
    );
    // Drain the rest of the deck and clear hands so we control what
    // each player has and what's on the tower.
    g.deck = [];
    g.faceUpCard = null;
    g.players.P1.hand = [c('Spades', 14)];
    g.players.P2.hand = [];
    const lane1 = g.lanes.find((l) => l.id === 1)!;
    lane1.sides.P1.cards = [
      c('Hearts', 14),
      c('Diamonds', 14),
      c('Hearts', 13),
      c('Spades', 13),
    ];
    lane1.sides.P2.cards = [
      c('Clubs', 2),
      c('Diamonds', 4),
      c('Spades', 7),
      c('Hearts', 9),
      c('Clubs', 11),
    ];
    // Sanity: opponent side is already at 5 cards, P1 has 4. Playing
    // the ace of spades fills the tower 5v5.
    expect(lane1.sides.P2.cards.length).toBe(5);
    expect(lane1.sides.P1.cards.length).toBe(4);

    const next = applyMove(g, {
      player: 'P1',
      cardIndexInHand: 0,
      laneId: 1,
    });

    const nextLane1 = next.lanes.find((l) => l.id === 1)!;
    expect(nextLane1.sides.P1.cards.length).toBe(5);
    expect(nextLane1.sides.P2.cards.length).toBe(5);
    // KEY: lane.owner stays 'None' — no engine-side auto-resolve.
    expect(nextLane1.owner).toBe('None');
    // KEY: no category was burned.
    expect(next.claimedCategories.P1).toHaveLength(0);
    expect(next.claimedCategories.P2).toHaveLength(0);
  });

  it('classic-variant tower auto-resolves at 5v5 (regression guard)', () => {
    // Mirror of the above with the classic ruleset: auto-resolve must
    // still flip the owner so we don't accidentally regress classic
    // behaviour when wiring up the variant flag.
    const g = createNewGame(
      { startingHandSize: 5, lanes: 5, variant: 'classic' },
      'P1',
    );
    g.deck = [];
    g.faceUpCard = null;
    g.players.P1.hand = [c('Spades', 14)];
    g.players.P2.hand = [];
    const lane1 = g.lanes.find((l) => l.id === 1)!;
    lane1.sides.P1.cards = [
      c('Hearts', 14),
      c('Diamonds', 14),
      c('Hearts', 13),
      c('Spades', 13),
    ];
    lane1.sides.P2.cards = [
      c('Clubs', 2),
      c('Diamonds', 4),
      c('Spades', 7),
      c('Hearts', 9),
      c('Clubs', 11),
    ];
    const next = applyMove(g, {
      player: 'P1',
      cardIndexInHand: 0,
      laneId: 1,
    });
    const nextLane1 = next.lanes.find((l) => l.id === 1)!;
    expect(nextLane1.owner).toBe('P1');
  });
});

describe('registry variant — final resolution', () => {
  it('does not auto-classic-resolve unclaimed lanes at deck-out', () => {
    // Build a state with two completed unclaimed lanes. In classic,
    // resolveFinalWinner mutates lane.owner via simple compareHands.
    // In registry, lane.owner must stay 'None' — the deck-out fallback
    // does the tower-points tally without burning a category.
    const g = createNewGame(
      { startingHandSize: 5, lanes: 5, variant: 'category-registry' },
      'P1',
    );
    g.deck = [];
    g.faceUpCard = null;
    const fullHouse = [
      c('Hearts', 14),
      c('Spades', 14),
      c('Diamonds', 14),
      c('Hearts', 13),
      c('Spades', 13),
    ];
    const highCard = [
      c('Clubs', 2),
      c('Diamonds', 4),
      c('Spades', 7),
      c('Hearts', 9),
      c('Clubs', 11),
    ];
    g.lanes[0].sides.P1.cards = fullHouse.slice();
    g.lanes[0].sides.P2.cards = highCard.slice();
    g.lanes[1].sides.P1.cards = highCard.slice();
    g.lanes[1].sides.P2.cards = fullHouse.slice();
    // (Other lanes left empty.)

    const winner = resolveFinalWinner(g);

    // Owners stayed 'None': registry never mutates lane.owner via
    // implicit auto-resolution.
    expect(g.lanes[0].owner).toBe('None');
    expect(g.lanes[1].owner).toBe('None');
    // No categories burned.
    expect(g.claimedCategories.P1).toHaveLength(0);
    expect(g.claimedCategories.P2).toHaveLength(0);
    // But the deck-out fallback still picks a winner via tower-points
    // (1 each, so a Draw).
    expect(winner).toBe('Draw');
  });
});

describe('registry variant — deck-out fallback', () => {
  it('scores 1 per claimed lane and 1 per dominant unclaimed lane', () => {
    const g = scenario({ p1Lane1: [], p2Lane1: [] });
    // P1 owns lanes 1, 2. P2 owns lane 4. Lane 3 is unclaimed but
    // P1 has the higher hand. Lane 5 is unclaimed and incomplete.
    g.lanes[0].owner = 'P1';
    g.lanes[1].owner = 'P1';
    g.lanes[3].owner = 'P2';

    g.lanes[2].sides.P1.cards = [
      c('Hearts', 14),
      c('Hearts', 13),
      c('Hearts', 12),
      c('Hearts', 11),
      c('Hearts', 10),
    ];
    g.lanes[2].sides.P2.cards = [
      c('Clubs', 2),
      c('Diamonds', 3),
      c('Spades', 4),
      c('Hearts', 5),
      c('Clubs', 7),
    ];

    expect(registryDeckOutWinner(g)).toBe('P1'); // 3 vs 1
  });

  it('returns Draw on equal tower-points', () => {
    const g = scenario({ p1Lane1: [], p2Lane1: [] });
    g.lanes[0].owner = 'P1';
    g.lanes[1].owner = 'P2';
    expect(registryDeckOutWinner(g)).toBe('Draw');
  });

  it('ignores incomplete unclaimed lanes', () => {
    const g = scenario({ p1Lane1: [], p2Lane1: [] });
    g.lanes[0].owner = 'P1';
    // Other lanes have only a few cards each — neither side completes.
    g.lanes[1].sides.P1.cards = [c('Hearts', 14), c('Hearts', 13)];
    expect(registryDeckOutWinner(g)).toBe('P1'); // 1 vs 0
  });
});

describe('registry variant — keeps game alive while claims are possible', () => {
  /**
   * Regression: if every lane is full on both sides but unclaimed, the
   * engine used to call `resolveFinalWinner` the moment neither player
   * could place a card — even though both players could still LOCK a
   * tower with a manual claim. The fix extends the action check in
   * `advanceToNextPlayer` to look for legal claims too. Without it,
   * registry games regularly ended on "deck-out" while real claim
   * actions were still on the board, robbing players of points they
   * would have scored.
   */
  it('does not end the game when a player can still claim an unclaimed completed tower', () => {
    const g = createNewGame(
      { startingHandSize: 5, lanes: 5, variant: 'category-registry' },
      'P1',
    );
    g.deck = [];
    g.faceUpCards = [null, null, null];
    g.faceUpCard = null;
    g.faceUpTimers = [0, 0, 0];
    g.players.P1.hand = [c('Hearts', 5)];
    g.players.P2.hand = [c('Hearts', 6)];

    // Quads-of-Aces (P1) vs Pair-of-3s (P2) on every lane so P1 has
    // a guaranteed lock available on at least one of them under the
    // variant's `canClaim` check.
    const p1Side: Card[] = [
      c('Spades', 14),
      c('Hearts', 14),
      c('Diamonds', 14),
      c('Clubs', 14),
      c('Spades', 2),
    ];
    const p2Side: Card[] = [
      c('Spades', 3),
      c('Hearts', 3),
      c('Diamonds', 4),
      c('Clubs', 5),
      c('Spades', 6),
    ];
    for (const lane of g.lanes) {
      lane.sides.P1.cards = p1Side.slice();
      lane.sides.P2.cards = p2Side.slice();
      lane.sides.P1.completedAtTurn = 1;
      lane.sides.P2.completedAtTurn = 1;
    }

    // Trigger the post-action transition by freeing one slot on lane 1
    // and playing into it. The play fills lane 1 to 5v5, the deck is
    // empty so the draw phase is skipped, and `advanceToNextPlayer`
    // runs the legal-action check. A buggy engine would resolve a
    // winner here; the fix keeps the game alive because P1 (and
    // possibly P2) still has lockable lanes.
    const setup = JSON.parse(JSON.stringify(g)) as GameState;
    setup.lanes[0].sides.P1.cards = setup.lanes[0].sides.P1.cards.slice(0, 4);
    setup.lanes[0].sides.P1.completedAtTurn = undefined;
    const next = applyMove(setup, {
      player: 'P1',
      cardIndexInHand: 0,
      laneId: 1,
    });

    expect(next.winner).toBeNull();
  });

  it('ends the game once neither player has plays OR claims left', () => {
    const g = createNewGame(
      { startingHandSize: 5, lanes: 5, variant: 'category-registry' },
      'P1',
    );
    g.deck = [];
    g.faceUpCards = [null, null, null];
    g.faceUpCard = null;
    g.faceUpTimers = [0, 0, 0];
    g.players.P1.hand = [c('Hearts', 5)];
    g.players.P2.hand = [c('Hearts', 6)];

    // Every lane already CLAIMED by someone — no remaining unclaimed
    // tower for either side to lock, and no slot to play into. The
    // play that triggers the transition lands into the one lane we
    // re-open and re-fills it; the variant doesn't auto-resolve so
    // it lands at 5v5 unclaimed. We work around that by also assigning
    // an owner to that lane in advance so the post-play state has zero
    // unowned lanes and the game-end check fires.
    const p1Side: Card[] = [
      c('Spades', 14),
      c('Hearts', 14),
      c('Diamonds', 14),
      c('Clubs', 14),
      c('Spades', 2),
    ];
    const p2Side: Card[] = [
      c('Spades', 3),
      c('Hearts', 3),
      c('Diamonds', 4),
      c('Clubs', 5),
      c('Spades', 6),
    ];
    for (let i = 0; i < g.lanes.length; i++) {
      g.lanes[i].owner = i % 2 === 0 ? 'P1' : 'P2';
      g.lanes[i].sides.P1.cards = p1Side.slice();
      g.lanes[i].sides.P2.cards = p2Side.slice();
      g.lanes[i].sides.P1.completedAtTurn = 1;
      g.lanes[i].sides.P2.completedAtTurn = 1;
    }

    // applyMove requires a non-full side to play into. Free one slot
    // on lane 1's P1 side but KEEP the lane owned so the post-play
    // state has zero unowned lanes (no claims possible) and zero
    // empty sides (no plays possible).
    const setup = JSON.parse(JSON.stringify(g)) as GameState;
    setup.lanes[0].sides.P1.cards = setup.lanes[0].sides.P1.cards.slice(0, 4);
    setup.lanes[0].sides.P1.completedAtTurn = undefined;
    const next = applyMove(setup, {
      player: 'P1',
      cardIndexInHand: 0,
      laneId: 1,
    });

    // Every lane is owned (no unowned-completed lanes to claim), both
    // players are out of slots they could play into, so the genuine
    // game-end check should now fire and the deck-out resolver picks
    // the winner.
    expect(next.winner).not.toBeNull();
  });
});

describe('registry variant — claim replaces play', () => {
  /** Helper: a registry game with a deck and face-up so post-claim
   *  transitions to `'draw'` instead of immediately running into the
   *  no-cards-left endgame fallback. */
  function freshFullHouseScenario(): GameState {
    const g = createNewGame(
      { startingHandSize: 5, lanes: 5, variant: 'category-registry' },
      'P1',
    );
    // Loaded deck with several spare cards so the post-claim draw
    // step has something to pull from. Identity of the cards doesn't
    // matter — they're never used by the lock check (lane 1 is fully
    // completed on both sides already).
    g.deck = [
      c('Clubs', 6),
      c('Clubs', 8),
      c('Diamonds', 5),
      c('Diamonds', 8),
      c('Spades', 5),
    ];
    g.faceUpCard = c('Spades', 6);
    g.players.P1.hand = [c('Hearts', 6), c('Hearts', 7)];
    g.players.P2.hand = [c('Clubs', 9), c('Clubs', 10)];
    const lane = g.lanes.find((l) => l.id === 1)!;
    lane.sides.P1.cards = [
      c('Hearts', 14),
      c('Spades', 14),
      c('Diamonds', 14),
      c('Hearts', 13),
      c('Spades', 13),
    ];
    lane.sides.P2.cards = [
      c('Clubs', 2),
      c('Diamonds', 4),
      c('Spades', 7),
      c('Hearts', 9),
      c('Clubs', 11),
    ];
    return g;
  }

  it('claim during play phase advances to draw', () => {
    const g = freshFullHouseScenario();
    expect(g.phase).toBe('play');
    expect(g.currentPlayer).toBe('P1');

    const next = applyClaim(g, {
      player: 'P1',
      laneId: 1,
      cardsToReveal: [],
    });

    // Lane locked, registry burned, but the player hasn't drawn yet
    // — they're staring at the deck/face-up choice now.
    expect(next.lanes.find((l) => l.id === 1)!.owner).toBe('P1');
    expect(next.claimedCategories.P1).toHaveLength(1);
    expect(next.phase).toBe('draw');
    expect(next.currentPlayer).toBe('P1');
  });

  it('rejects a second claim attempt in the same turn (phase has moved to draw)', () => {
    const g = freshFullHouseScenario();
    // First claim: legal. We end up in 'draw'.
    const afterFirst = applyClaim(g, {
      player: 'P1',
      laneId: 1,
      cardsToReveal: [],
    });
    expect(afterFirst.phase).toBe('draw');

    // Now invent a second claimable lane and try to claim it without
    // drawing first. The phase gate must reject.
    afterFirst.lanes[1].sides.P1.cards = afterFirst.lanes[0].sides.P1.cards.slice();
    afterFirst.lanes[1].sides.P2.cards = afterFirst.lanes[0].sides.P2.cards.slice();
    expect(() =>
      applyClaim(afterFirst, {
        player: 'P1',
        laneId: 2,
        cardsToReveal: [],
      }),
    ).toThrow(/play phase/i);
  });

  it('grows the player\u2019s hand by 1 net card after claim + draw', () => {
    const g = freshFullHouseScenario();
    const handBefore = g.players.P1.hand.length;

    const afterClaim = applyClaim(g, {
      player: 'P1',
      laneId: 1,
      cardsToReveal: [],
    });
    // Hand untouched by the claim itself.
    expect(afterClaim.players.P1.hand.length).toBe(handBefore);
    expect(afterClaim.phase).toBe('draw');

    // Draw a card; it should now be hand+1 vs the start of turn.
    const afterDraw = applyDraw(afterClaim, { player: 'P1', source: 'deck' });
    expect(afterDraw.players.P1.hand.length).toBe(handBefore + 1);
  });

  it('hands the turn to the opponent after claim + draw', () => {
    const g = freshFullHouseScenario();
    const afterClaim = applyClaim(g, {
      player: 'P1',
      laneId: 1,
      cardsToReveal: [],
    });
    const afterDraw = applyDraw(afterClaim, { player: 'P1', source: 'deck' });
    expect(afterDraw.currentPlayer).toBe('P2');
    expect(afterDraw.phase).toBe('play');
  });

  it('classic claim does NOT consume the turn (regression guard)', () => {
    // Classic claim from a play phase: post-claim we should still be
    // in play, currentPlayer unchanged. Mirrors pre-variant behaviour.
    //
    // Note classic's claim eligibility requires at least one open slot
    // somewhere (otherwise auto-resolve has already decided the lane).
    // We give P2 four cards so kOpp=1 and the lock check has work to
    // do, then prove that even with quad aces locked, the post-claim
    // phase stays 'play' and the player can still place a card.
    const g = createNewGame(
      { startingHandSize: 5, lanes: 5, variant: 'classic' },
      'P1',
    );
    g.deck = [];
    g.faceUpCard = null;
    g.players.P1.hand = [c('Spades', 3)];
    g.players.P2.hand = [];
    const lane = g.lanes.find((l) => l.id === 1)!;
    lane.sides.P1.cards = [
      c('Hearts', 14),
      c('Spades', 14),
      c('Diamonds', 14),
      c('Clubs', 14),
      c('Hearts', 13),
    ];
    lane.sides.P2.cards = [
      c('Clubs', 2),
      c('Diamonds', 4),
      c('Spades', 7),
      c('Hearts', 9),
    ];
    expect(g.phase).toBe('play');
    const result = canClaimTower(g, 'P1', 1);
    expect(result.canClaim).toBe(true);
    const next = applyClaim(g, {
      player: 'P1',
      laneId: 1,
      cardsToReveal: result.cardsToReveal,
    });
    // Classic: lane locks but the turn isn't spent — phase stays
    // 'play', currentPlayer stays P1 (they can still play their card).
    expect(next.phase).toBe('play');
    expect(next.currentPlayer).toBe('P1');
  });
});

describe('registry variant — partial-side claims', () => {
  // The lock semantics for a partial-side registry claim:
  //   1. The chosen face-value category is *guaranteed* to hold
  //      across every possible completion of the player's side.
  //   2. The player's effective score is the *worst* score across
  //      those completions, so the claim threshold ("worst me beats
  //      best them") still holds however the cards land.
  //   3. The cards on the tower stay live — the player and opponent
  //      can both keep playing into the lane (engine-permitted, like
  //      classic), but ownership is fixed at claim time.
  //
  // These tests pin those properties on a couple of canonical shapes:
  // trips with 3 cards (the marquee use case), an SF threat with 4
  // cards (where the structural prereq is *not* guaranteed), and a
  // floor case (only 2 cards) that must be refused for being below
  // MIN_COMMITTED_FOR_CLAIM.

  it('rejects claims with fewer than 3 committed cards (MIN_COMMITTED_FOR_CLAIM gate)', () => {
    // Two tens: structurally a pair, but with 3 unfilled slots there's
    // way too much ambiguity — engine declines without enumerating.
    const g = scenario({
      p1Lane1: [c('Hearts', 10), c('Spades', 10)],
      p2Lane1: [
        c('Clubs', 2),
        c('Diamonds', 4),
        c('Spades', 7),
        c('Hearts', 9),
        c('Clubs', 11),
      ],
    });
    const result = canClaimTower(g, 'P1', 1);
    expect(result.canClaim).toBe(false);
  });

  it('allows a 3-card trips claim when opp side is locked weak', () => {
    // P1 has TTT — three tens, only structural cards. Any 2-card
    // completion of P1's side keeps trips intact (drawing 2 more T's
    // would make quads, which still scores at "ThreeOfAKind"; drawing
    // anything else just adds kickers).
    //
    // P2 is fully completed at a low pair (KK + low junk could beat
    // it, but here we give them garbage). The lock should hold on
    // worst-case kickers for P1.
    const g = scenario({
      p1Lane1: [c('Hearts', 10), c('Spades', 10), c('Diamonds', 10)],
      p2Lane1: [
        c('Clubs', 2),
        c('Diamonds', 4),
        c('Spades', 6),
        c('Hearts', 8),
        c('Clubs', 9),
      ],
    });
    const result = canClaimTower(g, 'P1', 1);
    expect(result.canClaim).toBe(true);
    expect(result.registryClaim).toBeDefined();
    // Auto-pick should be the cheapest interpretation that still
    // locks. Against a high-card-9 opponent, that's Pair (TT > 9
    // high), not Trips — so the auto-pick may downgrade further than
    // the natural strength. The important property is that
    // ThreeOfAKind is *also* in the alternates list (the player can
    // override to burn trips even though pair locks).
    const allCategories = [
      result.registryClaim?.autoCategory,
      ...(result.registryClaim?.alternates.map((a) => a.category) ?? []),
    ];
    expect(allCategories).toContain('ThreeOfAKind');
  });

  it('partial trips override: explicit Trips burn registers as Trips, downranks future Trips claims', () => {
    const g = scenario({
      p1Lane1: [c('Hearts', 10), c('Spades', 10), c('Diamonds', 10)],
      p2Lane1: [
        c('Clubs', 2),
        c('Diamonds', 4),
        c('Spades', 6),
        c('Hearts', 8),
        c('Clubs', 9),
      ],
    });
    const next = applyClaim(g, {
      player: 'P1',
      laneId: 1,
      cardsToReveal: [],
      claimCategory: 'ThreeOfAKind',
    });
    expect(next.lanes.find((l) => l.id === 1)!.owner).toBe('P1');
    expect(next.claimedCategories.P1).toHaveLength(1);
    expect(next.claimedCategories.P1[0].category).toBe('ThreeOfAKind');
    // First Trips burn → effective is Trips itself (no downrank).
    expect(next.claimedCategories.P1[0].effectiveCategory).toBe('ThreeOfAKind');
    // Future Trips burn would downrank.
    expect(effectiveCategoryAfter(next, 'P1', 'ThreeOfAKind')).toBe('OnePair');
  });

  it('partial-claim-locked tower still accepts subsequent card plays from both sides', () => {
    // The claim freezes ownership and burn-category, but cards keep
    // flowing into the lane (mirrors classic semantics — applyMove
    // doesn't gate on lane.owner). This is what makes "claim early,
    // burn now" worth the tempo cost: the lane's count of dropped
    // cards still matters for total tower-points at deck-out.
    const g = scenario({
      p1Lane1: [c('Hearts', 10), c('Spades', 10), c('Diamonds', 10)],
      p2Lane1: [
        c('Clubs', 2),
        c('Diamonds', 4),
        c('Spades', 6),
        c('Hearts', 8),
        c('Clubs', 9),
      ],
      p1Hand: [c('Clubs', 5)],
    });
    const claimed = applyClaim(g, {
      player: 'P1',
      laneId: 1,
      cardsToReveal: [],
      claimCategory: 'ThreeOfAKind',
    });
    expect(claimed.lanes.find((l) => l.id === 1)!.owner).toBe('P1');
    // Claim consumed P1's turn (claimReplacesPlay) — they're now in
    // the draw phase. Skip ahead by giving them a non-empty deck and
    // reverting to play to test the play-into-claimed-lane path.
    claimed.phase = 'play';
    claimed.currentPlayer = 'P1';
    const after = applyMove(claimed, {
      player: 'P1',
      cardIndexInHand: 0,
      laneId: 1,
    });
    const lane1 = after.lanes.find((l) => l.id === 1)!;
    expect(lane1.sides.P1.cards).toHaveLength(4); // 3 trips + the new 5
    expect(lane1.owner).toBe('P1'); // ownership unchanged
  });

  it('refuses Flush as a partial-claim category when the structure isn\'t guaranteed', () => {
    // 3 hearts + 0 committed non-hearts. Any completion that adds a
    // non-heart breaks the flush; some completions will, so Flush
    // shouldn't be in the candidate set.
    const g = scenario({
      p1Lane1: [c('Hearts', 14), c('Hearts', 13), c('Hearts', 11)],
      p2Lane1: [
        c('Clubs', 2),
        c('Diamonds', 4),
        c('Spades', 6),
        c('Hearts', 8),
        c('Clubs', 9),
      ],
    });
    const result = canClaimTower(g, 'P1', 1);
    if (result.canClaim) {
      const allCategories = [
        result.registryClaim?.autoCategory,
        ...(result.registryClaim?.alternates.map((a) => a.category) ?? []),
      ];
      expect(allCategories).not.toContain('Flush');
    }
  });

  it('refuses partial claim when worst-case completion can\'t beat opponent best-case', () => {
    // P1 has a single low pair (66) committed; opp is partial with
    // strong threats (AA + KK). With 3 unfilled slots on each side
    // there's no completion of P1 that consistently beats AA.
    const g = scenario({
      p1Lane1: [c('Hearts', 6), c('Spades', 6), c('Clubs', 4)],
      p2Lane1: [c('Clubs', 14), c('Diamonds', 14)],
    });
    const result = canClaimTower(g, 'P1', 1);
    expect(result.canClaim).toBe(false);
  });
});

describe('registry variant — late-game pool relaxation', () => {
  // Late-game gate: when the unseen pool is small enough that
  // `C(pool, kMe)` fits in the enumeration budget (~5 000), the
  // engine drops both the structural pre-filter (which would
  // otherwise reject Straight / Flush / FullHouse / StraightFlush
  // for any partial side) and the `MIN_COMMITTED_FOR_CLAIM` floor.
  // Once the deck dries up and most cards are committed to lanes /
  // hands, this lets a partial-side Flush actually get locked when
  // the pool happens to be all-suit, which is how players intuit
  // late-game claims.
  //
  // These tests construct a state where lanes 2-5 absorb every
  // card we *don't* want in the pool, so the unseen pool comes out
  // exactly as configured. The drainer doesn't worry about whether
  // the side hands look like real game positions — what matters
  // is that the pool size and pool composition are pinned.

  function lateGameScenario(opts: {
    p1Lane1: Card[];
    p2Lane1: Card[];
    /** Cards we want to leave in the unseen pool for the lock check.
     *  Every other card in the deck (minus committed cards on lane 1
     *  and hands) gets distributed to lanes 2-5 to drain it out of
     *  the pool. */
    poolKeep: Card[];
    p1Hand?: Card[];
    p2Hand?: Card[];
    burns?: { P1?: HandCategory[]; P2?: HandCategory[] };
  }): GameState {
    const g = createNewGame(
      { startingHandSize: 5, lanes: 5, variant: 'category-registry' },
      'P1',
    );
    g.players.P1.hand = opts.p1Hand ?? [];
    g.players.P2.hand = opts.p2Hand ?? [];
    g.deck = [];
    g.faceUpCard = null;
    const lane1 = g.lanes.find((l) => l.id === 1)!;
    lane1.sides.P1.cards = opts.p1Lane1.slice();
    lane1.sides.P2.cards = opts.p2Lane1.slice();

    for (const seat of ['P1', 'P2'] as const) {
      const burns = opts.burns?.[seat] ?? [];
      g.claimedCategories[seat] = burns.map((cat, i) => ({
        laneId: 100 + i,
        category: cat,
        effectiveCategory: cat,
        turnNumber: 1,
      }));
    }

    // Build the drain set: every card minus everything visible
    // (lane 1 sides + hands) minus the cards we want kept in pool.
    const visible = new Set<string>();
    for (const card of [
      ...opts.p1Lane1,
      ...opts.p2Lane1,
      ...(opts.p1Hand ?? []),
      ...(opts.p2Hand ?? []),
      ...opts.poolKeep,
    ]) {
      visible.add(`${card.suit}-${card.rank}`);
    }
    const SUITS: Suit[] = ['Clubs', 'Diamonds', 'Hearts', 'Spades'];
    const RANKS: Rank[] = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];
    const drain: Card[] = [];
    for (const s of SUITS) {
      for (const r of RANKS) {
        if (!visible.has(`${s}-${r}`)) drain.push({ suit: s, rank: r });
      }
    }

    // Distribute drain cards across lanes 2-5, alternating seats and
    // capping each side at 5 cards (the engine ceiling). Throws if
    // we'd overflow — that means `poolKeep` is too small for the
    // configuration and the test is mis-specified.
    let idx = 0;
    for (const laneId of [2, 3, 4, 5] as const) {
      const lane = g.lanes.find((l) => l.id === laneId)!;
      for (const seat of ['P1', 'P2'] as const) {
        while (idx < drain.length && lane.sides[seat].cards.length < 5) {
          lane.sides[seat].cards.push(drain[idx]);
          idx += 1;
        }
      }
    }
    if (idx < drain.length) {
      throw new Error(
        `lateGameScenario drain overflow: ${drain.length - idx} extra cards (lanes 2-5 are full)`,
      );
    }
    return g;
  }

  it('all-hearts pool unlocks a Flush partial-claim that the pre-filter would reject', () => {
    // P1 has 4 low hearts on lane 1 (kMe=1). The unseen pool is
    // exactly 5 hearts — every 1-card completion forces the 5th
    // card to also be a heart, so Flush is *guaranteed*. The
    // pre-filter would normally reject Flush as a partial-claim
    // burn, but the late-game branch enumerates and finds it
    // structurally locked. P2 holds 5 mixed cards that can't form
    // anything stronger than a one-pair high-card line, which the
    // worst-case Flush score [6, ...] dominates.
    const g = lateGameScenario({
      p1Lane1: [
        c('Hearts', 2),
        c('Hearts', 3),
        c('Hearts', 4),
        c('Hearts', 5),
      ],
      p2Lane1: [
        c('Clubs', 7),
        c('Diamonds', 9),
        c('Spades', 11),
        c('Clubs', 13),
        c('Spades', 2),
      ],
      poolKeep: [
        c('Hearts', 6),
        c('Hearts', 8),
        c('Hearts', 10),
        c('Hearts', 12),
        c('Hearts', 14),
      ],
    });
    const result = canClaimTower(g, 'P1', 1);
    expect(result.canClaim).toBe(true);
    const all = [
      result.registryClaim?.autoCategory,
      ...(result.registryClaim?.alternates.map((a) => a.category) ?? []),
    ];
    expect(all).toContain('Flush');
  });

  it('mixed pool with at least one non-suit card still drops Flush', () => {
    // Same shape as the test above except one pool card is a club
    // instead of a heart, so the 1-card completion is *not*
    // guaranteed to be a heart. Late-game enumeration disqualifies
    // Flush on the first non-heart completion. This is the
    // regression guard for "don't claim a partial Flush when the
    // pool can break it".
    const g = lateGameScenario({
      p1Lane1: [
        c('Hearts', 2),
        c('Hearts', 3),
        c('Hearts', 4),
        c('Hearts', 5),
      ],
      p2Lane1: [
        c('Clubs', 7),
        c('Diamonds', 9),
        c('Spades', 11),
        c('Clubs', 13),
        c('Spades', 2),
      ],
      poolKeep: [
        c('Hearts', 6),
        c('Hearts', 8),
        c('Hearts', 10),
        c('Hearts', 12),
        c('Clubs', 14), // non-heart breaks the flush guarantee
      ],
    });
    const result = canClaimTower(g, 'P1', 1);
    const all = result.canClaim
      ? [
          result.registryClaim?.autoCategory,
          ...(result.registryClaim?.alternates.map((a) => a.category) ?? []),
        ]
      : [];
    expect(all).not.toContain('Flush');
  });

  it('large-pool partial Flush is rejected even if committed cards are all-suit', () => {
    // 4 hearts committed but the unseen pool is large (mid-game),
    // so the structural pre-filter takes over and Flush is dropped
    // without enumeration. Confirms the late-game branch is gated
    // on pool size, not on the committed cards' suit.
    const g = scenario({
      p1Lane1: [
        c('Hearts', 2),
        c('Hearts', 3),
        c('Hearts', 4),
        c('Hearts', 5),
      ],
      p2Lane1: [
        c('Clubs', 7),
        c('Diamonds', 9),
        c('Spades', 11),
        c('Clubs', 13),
        c('Spades', 2),
      ],
    });
    const result = canClaimTower(g, 'P1', 1);
    if (result.canClaim) {
      const all = [
        result.registryClaim?.autoCategory,
        ...(result.registryClaim?.alternates.map((a) => a.category) ?? []),
      ];
      expect(all).not.toContain('Flush');
    }
  });

  it('TT vs Pair-of-6s locks at OnePair without reveals when three low-rank cards remain in pool (FullHouse-as-OnePair regression)', () => {
    // Regression: previously `scoreAtCategoryFor5(..., 'OnePair')`
    // picked the first count-≥-2 group from a count-desc-sorted list.
    // For a worst-case completion like [10,10,2,2,2] this returned a
    // score for "pair of 2s with 10-10-2 kickers" ([2, 2, 10, 10, 2])
    // instead of the player's actual strongest OnePair interpretation,
    // "pair of 10s with 2-2-2 kickers" ([2, 10, 2, 2, 2]). The bug
    // caused TT (committed) vs Pair-of-6s with three low-rank cards
    // left in the unseen pool to require reveals when it should lock
    // outright — TT always wins against 66 regardless of the kicker
    // distribution that lands in the remaining 3 user-side slots.
    //
    // This mirrors the on-board state from a real game: P1 had TT on
    // tower 1, P2 had 66Q94 (full 5 cards, Pair of 6s), P1 had FH
    // already burned (so OnePair is the player's chosen burn here),
    // and there were exactly three 2s still hiding in the pool —
    // perfectly enough to form a [10,10,2,2,2] worst-case completion.
    const g = lateGameScenario({
      p1Lane1: [c('Hearts', 10), c('Clubs', 10)],
      p2Lane1: [
        c('Hearts', 6),
        c('Clubs', 6),
        c('Diamonds', 12),
        c('Diamonds', 9),
        c('Clubs', 4),
      ],
      poolKeep: [
        c('Clubs', 2),
        c('Diamonds', 2),
        c('Spades', 2),
        c('Hearts', 3),
        c('Spades', 3),
      ],
      p1Hand: [c('Spades', 2), c('Diamonds', 3)],
      burns: { P1: ['FullHouse'] },
    });
    const result = canClaimTower(g, 'P1', 1);
    expect(result.canClaim).toBe(true);
    expect(result.needsReveal).toBe(false);
    expect(result.cardsToReveal).toEqual([]);
    expect(result.registryClaim?.autoCategory).toBe('OnePair');
    expect(result.registryClaim?.effectiveCategory).toBe('OnePair');
  });

  it('drops the 3-card minimum when late-game budget allows', () => {
    // Only 2 committed cards (a pair of fives), but the pool is
    // small enough that exhaustive enumeration is cheap and the
    // floor is dropped. With pair-of-5s + worst-case completions
    // from a small pool of low cards, OnePair locks against P2's
    // also-weak side. Without the late-game relaxation this
    // would refuse outright at the floor check.
    //
    // poolKeep must total ≥ 5 cards: lane 1 has 7 cards (2 + 5)
    // and the drain has to fit in 40 lane-2-5 slots, so
    // 52 - 7 - poolKeep ≤ 40 → poolKeep ≥ 5. We pick 5 specific
    // cards (`C(5, 3) = 10`, comfortably inside the budget) so
    // every completion of P1's side comes from this set.
    const g = lateGameScenario({
      p1Lane1: [c('Hearts', 5), c('Spades', 5)],
      p2Lane1: [
        c('Clubs', 2),
        c('Diamonds', 3),
        c('Spades', 4),
        c('Hearts', 6),
        c('Clubs', 7),
      ],
      poolKeep: [
        c('Diamonds', 5), // a third 5 — kicker improvement, not a structure breaker
        c('Clubs', 5), // fourth 5 turns the partial pair into quads-at-OnePair
        c('Diamonds', 8),
        c('Spades', 8),
        c('Diamonds', 9),
      ],
    });
    const result = canClaimTower(g, 'P1', 1);
    expect(result.canClaim).toBe(true);
  });

  it('keeps the 3-card minimum when pool is large (general case)', () => {
    // 2 cards committed, no late-game shrink — the floor still
    // applies and the claim is refused. Mirrors the partial-claim
    // floor test from the earlier suite, but pinned here to make
    // sure the late-game branch hasn't accidentally weakened the
    // general-case behaviour.
    const g = scenario({
      p1Lane1: [c('Hearts', 5), c('Spades', 5)],
      p2Lane1: [
        c('Clubs', 2),
        c('Diamonds', 3),
        c('Spades', 4),
        c('Hearts', 6),
        c('Clubs', 7),
      ],
    });
    const result = canClaimTower(g, 'P1', 1);
    expect(result.canClaim).toBe(false);
  });
});
