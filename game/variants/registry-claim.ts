/**
 * Category-registry claim ruleset.
 *
 * Each player has an 8-slot personal registry of poker categories
 * (Straight Flush, Quads, Full House, Flush, Straight, Trips, Two Pair,
 * Pair). High Card is the unbounded floor, and Royal Flush is not a
 * separate slot (a Royal burns the Straight Flush slot).
 *
 * When a player claims a tower, the *face-value* category of the
 * 5-card hand is appended to their registry, and the lock check uses
 * the hand's *effective* strength after the registry-aware downrank.
 * Repeat claims of the same category cascade down the per-category
 * downrank chain.
 *
 * The opponent's registry feeds into the lock check too: their
 * best-case completion is capped by what they can still produce given
 * their burns. As both registries fill, mid-tier categories
 * (trips, two pair) become genuinely lockable — that's the design.
 *
 * The auto-claim picks the *minimum-burning* face-value interpretation
 * of the tower's 5 cards that still locks. Players can override via
 * the UI to burn a different category — see `findValidClaims` for the
 * enumeration that drives the override picker.
 */
import type {
  Card,
  ClaimAction,
  ClaimResult,
  GameState,
  HandCategory,
  PlayerId,
  Rank,
} from '../types.ts';
import { createOrderedDeck } from '../deck.ts';
import { evaluateHand, compareScores } from '../hand-eval.ts';
import { determineWinner } from '../engine.ts';
import { subtractCardSet, combinations, NO_CLAIM } from './shared.ts';

/**
 * The 8 categories tracked in the registry. Notably absent:
 *   - HighCard: the unbounded floor any hand can always be interpreted
 *     as, with no claim limit.
 *   - RoyalFlush: collapsed into StraightFlush. Poker-strict ranking
 *     treats Royal as a special case of SF (the SF with high card =
 *     A); for registry mechanics we follow suit and bill any
 *     T-J-Q-K-A-suited hand as a StraightFlush burn so the registry
 *     stays poker-faithful and the downrank chain length isn't
 *     bloated by a slot that's almost never reached.
 */
export const REGISTRY_CATEGORIES: HandCategory[] = [
  'StraightFlush',
  'FourOfAKind',
  'FullHouse',
  'Flush',
  'Straight',
  'ThreeOfAKind',
  'TwoPair',
  'OnePair',
];

/**
 * Per-category downrank chain. Each entry is the sequence of effective
 * categories used on the 1st, 2nd, 3rd... claim of that face-value
 * category. Anything past the chain length stays at `HighCard` (the
 * floor).
 *
 * Design intent: "remove the strongest feature." Quads → trips, FH →
 * trips (the user explicitly chose trips over two pair as the next-
 * strongest interpretation), straight → high card (no pair structure
 * left after dropping the consecutive constraint), straight flush →
 * flush (drop the consecutive constraint, the suit alignment remains).
 *
 * `RoyalFlush` is intentionally absent — Royal hands burn the
 * StraightFlush slot. See `REGISTRY_CATEGORIES` doc.
 */
export const DOWNRANK_CHAINS: Record<HandCategory, HandCategory[]> = {
  RoyalFlush:    ['StraightFlush', 'Flush', 'HighCard'],
  StraightFlush: ['StraightFlush', 'Flush', 'HighCard'],
  FourOfAKind:   ['FourOfAKind', 'ThreeOfAKind', 'OnePair', 'HighCard'],
  FullHouse:     ['FullHouse', 'ThreeOfAKind', 'OnePair', 'HighCard'],
  Flush:         ['Flush', 'HighCard'],
  Straight:      ['Straight', 'HighCard'],
  ThreeOfAKind:  ['ThreeOfAKind', 'OnePair', 'HighCard'],
  TwoPair:       ['TwoPair', 'OnePair', 'HighCard'],
  OnePair:       ['OnePair', 'HighCard'],
  HighCard:      ['HighCard'],
};

/**
 * How many times has `player` already claimed at the given face-value
 * category? Used to index into `DOWNRANK_CHAINS` for the next claim's
 * effective category.
 */
function priorUseCount(state: GameState, player: PlayerId, category: HandCategory): number {
  const reg = state.claimedCategories[player] ?? [];
  let count = 0;
  for (const entry of reg) {
    if (entry.category === category) count += 1;
  }
  return count;
}

/**
 * Compute the effective category that a face-value `category` would
 * downrank to, given how many times the player has already used it.
 * The first use returns the category itself; subsequent uses walk the
 * chain; past the chain, returns `HighCard`.
 */
export function effectiveCategoryAfter(
  state: GameState,
  player: PlayerId,
  category: HandCategory,
): HandCategory {
  const used = priorUseCount(state, player, category);
  const chain = DOWNRANK_CHAINS[category];
  return chain[used] ?? 'HighCard';
}

/**
 * Cap a score at the player's strongest *available* category given
 * their registry state. Used for the opponent's best-case completion:
 * even if the cards in the pool could form a Full House for them,
 * their effective strength is capped by their registry.
 *
 * Implementation: starting from the score's category, walk the chain
 * for that category as many times as the player has used it. The
 * resulting effective category becomes the upper bound on the score's
 * first element; tiebreaker tail-bytes are zeroed out conservatively
 * to reflect "we don't know what kicker they'll have at the
 * downranked category."
 */
function capScoreByRegistry(
  score: number[],
  state: GameState,
  player: PlayerId,
): number[] {
  const cat = scoreToCategory(score[0]);
  const eff = effectiveCategoryAfter(state, player, cat);
  if (eff === cat) return score;
  // Downrank: produce a score for the effective category. We use the
  // category number as a single-element score because the lock check
  // only ever needs to compare *strictly greater* — kickers within the
  // same category don't change the outcome of a class boundary.
  // Conservatively use the high end of the effective category so the
  // claim threshold isn't artificially lax.
  return [categoryToScore(eff), 14, 14, 14, 14, 14];
}

function scoreToCategory(scoreHead: number): HandCategory {
  switch (scoreHead) {
    // Royal hands collapse into StraightFlush for registry purposes:
    // the registry doesn't track Royal as a distinct slot, so the cap
    // path lands on SF directly.
    case 10: return 'StraightFlush';
    case 9:  return 'StraightFlush';
    case 8:  return 'FourOfAKind';
    case 7:  return 'FullHouse';
    case 6:  return 'Flush';
    case 5:  return 'Straight';
    case 4:  return 'ThreeOfAKind';
    case 3:  return 'TwoPair';
    case 2:  return 'OnePair';
    default: return 'HighCard';
  }
}

function categoryToScore(cat: HandCategory): number {
  switch (cat) {
    case 'RoyalFlush':    return 9;
    case 'StraightFlush': return 9;
    case 'FourOfAKind':   return 8;
    case 'FullHouse':     return 7;
    case 'Flush':         return 6;
    case 'Straight':      return 5;
    case 'ThreeOfAKind':  return 4;
    case 'TwoPair':       return 3;
    case 'OnePair':       return 2;
    default:              return 1;
  }
}

/**
 * Registry-aware variant of `canOpponentBeatHand`: would *some*
 * completion of `opponentFixed` produce a hand whose score, after
 * being capped by the opponent's registry, beats `targetScore`?
 *
 * We walk the candidate completions and apply `capScoreByRegistry` to
 * each, instead of branching per category like the classic helper —
 * the search space is bounded by `C(|pool|, kOpp)` which the existing
 * classic helper also enumerates implicitly.
 */
function canOpponentBeatRegistryAware(
  targetScore: number[],
  opponentFixed: Card[],
  opponentSlots: number,
  pool: Card[],
  state: GameState,
  opponent: PlayerId,
): boolean {
  if (opponentSlots === 0) {
    if (opponentFixed.length !== 5) return false;
    const rawScore = evaluateHand(opponentFixed).score;
    const capped = capScoreByRegistry(rawScore, state, opponent);
    return compareScores(capped, targetScore) > 0;
  }
  // Enumerate. C(40, 5) is the worst case (~660K) which is too slow,
  // but in practice the pool shrinks fast (cards on towers reduce it)
  // and `opponentSlots` is at most 4 for a tower with 1 fixed card.
  // For the common case of `opponentSlots <= 2` this is tens of
  // thousands of evaluations, comparable to the classic check.
  const fillCombs = combinations(pool, opponentSlots);
  for (const fill of fillCombs) {
    const rawScore = evaluateHand([...opponentFixed, ...fill]).score;
    const capped = capScoreByRegistry(rawScore, state, opponent);
    if (compareScores(capped, targetScore) > 0) return true;
  }
  return false;
}

/**
 * (Legacy `possibleCategoriesFor` for fully-completed sides has been
 * folded into `worstScoresForPartialSide` below — for `kMe === 0`
 * it short-circuits to a closed-form `scoreAtCategoryFor5` sweep
 * across every category, which subsumes both the structural-set
 * computation and the score lookup the old helper used to do.)
 */

/**
 * Best score achievable for a fully-completed (5-card) side at a
 * specific face-value category. Returns `null` if the cards can't
 * structurally satisfy the category (e.g. claiming Flush on a
 * mixed-suit hand).
 *
 * Used both for the player's lock anchor (their own score under the
 * chosen interpretation) and for the alternates picker — every
 * category in `possibleCategoriesFor` has a concrete score here.
 */
function scoreAtCategoryFor5(cards: Card[], category: HandCategory): number[] | null {
  if (cards.length !== 5) return null;

  const ranksDesc = cards.map((c) => c.rank).sort((a, b) => b - a) as Rank[];
  const ranksAsc = ranksDesc.slice().reverse();
  const rankCounts = new Map<Rank, number>();
  for (const c of cards) rankCounts.set(c.rank, (rankCounts.get(c.rank) ?? 0) + 1);
  const groups = Array.from(rankCounts.entries()).sort(([ra, na], [rb, nb]) => {
    if (nb !== na) return nb - na;
    return rb - ra;
  });
  const ev = evaluateHand(cards);
  const allSameSuit = cards.every((c) => c.suit === cards[0].suit);

  // Helper: drop the first `n` cards of rank `r` from a desc-sorted
  // rank list. Used to avoid double-counting cards consumed by the
  // pair/trips/quads structure when computing kickers — e.g. AAAA
  // claimed as trips uses 3 A's and the 4th A is still a valid
  // kicker, which a naive `filter(r !== trips_rank)` would discard.
  function pluckInstances(ranks: Rank[], r: Rank, n: number): Rank[] {
    const result: Rank[] = [];
    let toSkip = n;
    for (const rank of ranks) {
      if (rank === r && toSkip > 0) {
        toSkip -= 1;
        continue;
      }
      result.push(rank);
    }
    return result;
  }

  switch (category) {
    case 'HighCard':
      return [1, ...ranksDesc];
    case 'OnePair': {
      // Pick the HIGHEST-RANKED pair, not the first group with count ≥ 2.
      // `groups` is sorted count-desc then rank-desc, so for a FullHouse
      // like [10,10,2,2,2] the first count-≥-2 group is the trips of 2s,
      // which would give a misleading OnePair score of [2, 2, 10, 10, 2]
      // (pair of 2s with leftover-10-10-2 kickers) when the player's
      // actual strongest OnePair interpretation is [2, 10, 2, 2, 2]
      // (pair of 10s with 2-2-2 kickers). For worst-case lock-check
      // enumeration this matters: every completion gets scored at its
      // *best* OnePair interpretation before we take the min across
      // completions, otherwise low-rank trips fills would spuriously
      // drag the worst-case score below the opponent's actual hand and
      // force unnecessary reveals.
      let pairRank: Rank | null = null;
      for (const [r, n] of groups) {
        if (n >= 2 && (pairRank === null || r > pairRank)) {
          pairRank = r as Rank;
        }
      }
      if (pairRank === null) return null;
      const kickers = pluckInstances(ranksDesc, pairRank, 2).slice(0, 3);
      return [2, pairRank, ...kickers];
    }
    case 'TwoPair': {
      const pairs = groups.filter(([, n]) => n >= 2);
      if (pairs.length < 2) return null;
      const [a, b] =
        pairs[0][0] >= pairs[1][0] ? [pairs[0][0], pairs[1][0]] : [pairs[1][0], pairs[0][0]];
      // Strip exactly 2 cards of each pair-rank; kicker is the highest
      // remaining card (could still be rank `a` if `a` had count >= 3,
      // e.g. AAAKK as TwoPair → kicker is the leftover A).
      const remaining = pluckInstances(pluckInstances(ranksDesc, a, 2), b, 2);
      const kicker = remaining[0];
      if (kicker == null) return null;
      return [3, a, b, kicker];
    }
    case 'ThreeOfAKind': {
      const trips = groups.find(([, n]) => n >= 3);
      if (!trips) return null;
      const rest = pluckInstances(ranksDesc, trips[0], 3).slice(0, 2);
      return [4, trips[0], ...rest];
    }
    case 'Straight':
      if (ev.category === 'Straight') return ev.score;
      if (ev.category === 'StraightFlush' || ev.category === 'RoyalFlush') {
        const isLowAce =
          JSON.stringify(ranksAsc.slice().sort((a, b) => a - b)) === JSON.stringify([2, 3, 4, 5, 14]);
        const high = isLowAce ? 5 : ranksAsc[4];
        return [5, high];
      }
      return null;
    case 'Flush':
      if (!allSameSuit) return null;
      return [6, ...ranksDesc];
    case 'FullHouse':
      if (ev.category === 'FullHouse') return ev.score;
      return null;
    case 'FourOfAKind':
      if (ev.category === 'FourOfAKind') return ev.score;
      return null;
    case 'StraightFlush':
      if (ev.category === 'StraightFlush') return ev.score;
      // Royal hands burn the SF slot; their effective SF-score has
      // high card = A.
      if (ev.category === 'RoyalFlush') return [9, 14];
      return null;
    case 'RoyalFlush':
      // Registry never tracks Royal as a slot; this branch is kept
      // only so the exhaustive switch over `HandCategory` compiles.
      return null;
  }
  return null;
}

/**
 * Apply the player's registry-driven downrank to a *score*. After
 * downrank, the score's category-head is replaced with the effective
 * category's head; the tiebreaker tail is conservatively flattened to
 * a single max-rank entry because we don't carry over kickers across
 * a category change (the player committed to "claim at category X"
 * and the engine can't synthesize kickers for the lower category from
 * an unrelated hand structure).
 *
 * For first-use of a category (no downrank), returns the original
 * score unchanged.
 */
function applyPlayerDownrank(
  score: number[],
  state: GameState,
  player: PlayerId,
  faceCategory: HandCategory,
): { effective: HandCategory; downrankedScore: number[] } {
  const effective = effectiveCategoryAfter(state, player, faceCategory);
  if (effective === faceCategory) return { effective, downrankedScore: score };
  // Conservatively use the *low* end of the effective category for our
  // own score: post-downrank we don't know what kickers we'd get, and
  // the lock check needs to hold even in our worst-tiebreaker case.
  // [catScore, 2, 2, 2, 2, 2] is the floor.
  return {
    effective,
    downrankedScore: [categoryToScore(effective), 2, 2, 2, 2, 2],
  };
}

/**
 * Description of one valid "I could claim this tower with X" choice.
 * The auto-claim picks the cheapest-burning entry; the override picker
 * shows the rest.
 */
interface RegistryClaimOption {
  category: HandCategory;
  effectiveCategory: HandCategory;
  needsReveal: boolean;
  cardsToReveal: Card[];
}

/**
 * Worst-case score the player can be locked into at face-value
 * `category`, given `kMe` slots still to fill from `pool`. Returns
 * `null` if either:
 *   - the player has more than 5 cards (caller bug), or
 *   - some completion of the player's side from `pool` can't
 *     structurally satisfy `category` — meaning the burn isn't
 *     guaranteed and we mustn't allow the claim.
 *
 * "Worst case" = the smallest score-vector across all completions, as
 * judged by `compareScores`. The lock check uses this as the player's
 * effective score, so the resulting claim is a *guaranteed* lock no
 * matter what cards land in the unfilled slots.
 *
 * The 5-of-5 case short-circuits to the existing fully-completed
 * helper; partial sides enumerate `C(|pool|, kMe)` completions and
 * call `scoreAtCategoryFor5` on each. Pool sizes ≤ ~30 and `kMe` ≤ 4
 * keep this bounded — the worst-case combination count is C(30, 4)
 * ≈ 27 K, with most completions skipped early via the structural
 * gate inside `scoreAtCategoryFor5`.
 */
function worstScoreAtCategoryFor(
  ourCards: Card[],
  pool: Card[],
  kMe: number,
  category: HandCategory,
): number[] | null {
  if (ourCards.length > 5) return null;
  if (kMe === 0) return scoreAtCategoryFor5(ourCards, category);
  if (kMe + ourCards.length !== 5) return null;

  // Structural early-out: outside the late-game enumeration budget,
  // only the rank-count categories can survive worst-case-over-
  // completions for kMe > 0 (Straight / Flush / FullHouse /
  // StraightFlush always have at least one breaking completion when
  // the pool is large). Inside the late-game budget we skip this
  // pre-filter and let the actual enumeration decide — a small pool
  // of all-hearts can guarantee a Flush even on a 0-committed side.
  const lateGame = isLateGameBudgetMet(pool.length, kMe);
  if (!lateGame) {
    if (
      category === 'Straight' ||
      category === 'Flush' ||
      category === 'FullHouse' ||
      category === 'StraightFlush' ||
      category === 'RoyalFlush'
    ) {
      return null;
    }
    if (category !== 'HighCard') {
      const rankCounts = new Map<number, number>();
      for (const c of ourCards) rankCounts.set(c.rank, (rankCounts.get(c.rank) ?? 0) + 1);
      const counts = [...rankCounts.values()].sort((a, b) => b - a);
      const c0 = counts[0] ?? 0;
      const c1 = counts[1] ?? 0;
      if (category === 'OnePair' && c0 < 2) return null;
      if (category === 'TwoPair' && (c0 < 2 || c1 < 2)) return null;
      if (category === 'ThreeOfAKind' && c0 < 3) return null;
      if (category === 'FourOfAKind' && c0 < 4) return null;
    }
  }

  // Late-game mode treats a `null` score on any completion as a
  // disqualifier (the burn isn't guaranteed); pre-filtered mode
  // skips the contribution but doesn't reject the category, since
  // the structural pre-filter already proved every completion can
  // satisfy it.
  const fills = combinations(pool, kMe);
  let worst: number[] | null = null;
  for (const fill of fills) {
    const score = scoreAtCategoryFor5([...ourCards, ...fill], category);
    if (score === null) {
      if (lateGame) return null;
      continue;
    }
    if (worst === null || compareScores(score, worst) < 0) {
      worst = score;
    }
  }
  return worst;
}

/**
 * Single-pass enumeration of partial-side completions: returns the
 * worst-case score map for every *structurally-guaranteeable*
 * category. The structural pre-filter is the key perf optimization:
 *
 *   - With one or more empty slots, Straight / Flush / FullHouse /
 *     StraightFlush can never be guaranteed across all completions
 *     (any opponent-friendly fill breaks the structure), so they
 *     drop out immediately without enumeration.
 *   - HighCard / OnePair / TwoPair / ThreeOfAKind / FourOfAKind are
 *     guaranteed iff the *committed* cards already meet the rank-
 *     count prerequisite (e.g. trips needs c0 ≥ 3 in `ourCards`,
 *     because no completion can subtract from a committed rank
 *     count).
 *
 * After filtering the candidate set we run a single
 * `combinations(pool, kMe)` sweep, fan-out per surviving category,
 * and track the worst-case score. The previous naive variant ran
 * the combinatorics 9× per claim check (one per category) and was
 * the registry datagen perf cliff — this is ~6× faster on the
 * worst case (kMe=2) and turns most early-game claim probes into
 * pure structural rejects.
 *
 * For full sides (kMe === 0) we short-circuit to closed-form
 * `scoreAtCategoryFor5` across every category; no combinatorics.
 */
function worstScoresForPartialSide(
  ourCards: Card[],
  pool: Card[],
  kMe: number,
): Map<HandCategory, number[]> {
  const order: HandCategory[] = [
    'HighCard',
    'OnePair',
    'TwoPair',
    'ThreeOfAKind',
    'Straight',
    'Flush',
    'FullHouse',
    'FourOfAKind',
    'StraightFlush',
  ];
  const out = new Map<HandCategory, number[]>();
  if (kMe === 0) {
    // Closed-form fast path for fully-completed sides. We only call
    // `scoreAtCategoryFor5` for categories whose structural
    // prerequisites are met by the committed cards — running it
    // blindly for all 9 categories is the registry-variant hot path
    // and adds noticeable MCTS overhead. The eligibility logic is
    // the same set the old `possibleCategoriesFor` computed: weaker
    // poker categories are always derivable, stronger ones require
    // the corresponding rank-count or suit/sequence pattern.
    const ev = evaluateHand(ourCards);
    const rankCounts = new Map<number, number>();
    for (const c of ourCards) rankCounts.set(c.rank, (rankCounts.get(c.rank) ?? 0) + 1);
    const counts = [...rankCounts.values()].sort((a, b) => b - a);
    const c0 = counts[0] ?? 0;
    const c1 = counts[1] ?? 0;
    const eligible = new Set<HandCategory>(['HighCard']);
    if (c0 >= 2) eligible.add('OnePair');
    if (c0 >= 3) eligible.add('ThreeOfAKind');
    if (c0 >= 2 && c1 >= 2) eligible.add('TwoPair');
    // Straight / Flush / FullHouse / StraightFlush are structural —
    // either the natural-evaluation says we have them or we don't.
    // Royal collapses into StraightFlush (the registry doesn't track
    // Royal as a separate slot).
    eligible.add(ev.category === 'RoyalFlush' ? 'StraightFlush' : ev.category);
    for (const cat of order) {
      if (!eligible.has(cat)) continue;
      const s = scoreAtCategoryFor5(ourCards, cat);
      if (s !== null) out.set(cat, s);
    }
    return out;
  }

  // Structural pre-filter: in the general case we keep only
  // categories whose face-value is guaranteed by committed cards
  // alone — Straight / Flush / FullHouse / StraightFlush can be
  // defeated by some completion mid-game and therefore can't be a
  // partial-claim burn. Once the late-game budget is met (small
  // pool / few open slots) we relax the filter and probe every
  // category exhaustively, because then the specific *cards* in the
  // pool can force structures like a Flush or Straight even when
  // they wouldn't be guaranteed in the general case (e.g. pool =
  // five hearts → any 5-card fill is all hearts).
  const lateGame = isLateGameBudgetMet(pool.length, kMe);
  let eligible: Set<HandCategory>;
  if (lateGame) {
    eligible = new Set<HandCategory>(order);
  } else {
    const rankCounts = new Map<number, number>();
    for (const c of ourCards) rankCounts.set(c.rank, (rankCounts.get(c.rank) ?? 0) + 1);
    const sortedCounts = [...rankCounts.values()].sort((a, b) => b - a);
    const c0 = sortedCounts[0] ?? 0;
    const c1 = sortedCounts[1] ?? 0;
    eligible = new Set<HandCategory>(['HighCard']);
    if (c0 >= 2) eligible.add('OnePair');
    if (c0 >= 2 && c1 >= 2) eligible.add('TwoPair');
    if (c0 >= 3) eligible.add('ThreeOfAKind');
    if (c0 >= 4) eligible.add('FourOfAKind');
  }

  if (eligible.size === 0) return out;

  // Per-category worst score, rebuilt during the sweep. In late-game
  // mode the eligible set is "everything", and `scoreAtCategoryFor5`
  // returning null for any completion *disqualifies* that category
  // for partial-claim use (the burn must hold for every fill, not
  // just the cheapest). Outside late-game mode the eligible set was
  // structurally pre-filtered so a null is unexpected; we skip the
  // contribution defensively but don't drop the whole category.
  const worst = new Map<HandCategory, number[]>();
  const disqualified = new Set<HandCategory>();
  const fills = combinations(pool, kMe);
  for (const fill of fills) {
    const completed = [...ourCards, ...fill];
    for (const cat of eligible) {
      if (disqualified.has(cat)) continue;
      const score = scoreAtCategoryFor5(completed, cat);
      if (score === null) {
        if (lateGame) {
          disqualified.add(cat);
          worst.delete(cat);
        }
        continue;
      }
      const cur = worst.get(cat);
      if (cur === undefined || compareScores(score, cur) < 0) {
        worst.set(cat, score);
      }
    }
  }
  for (const [cat, s] of worst) out.set(cat, s);
  return out;
}

/** Minimum committed cards before a registry claim is even considered.
 *  Mirrors classic's floor (`< 3`). Partial-claim worst-case scoring
 *  becomes meaningful around 3 committed cards (where a structural
 *  pattern like trips can already be locked); below that the
 *  enumeration is uninformative *and* slow. The late-game branch in
 *  `findValidClaims` overrides this floor when the unseen pool is
 *  small enough that exhaustive enumeration is tractable — see
 *  `LATE_GAME_COMBINATIONS_BUDGET` below.
 */
const MIN_COMMITTED_FOR_CLAIM = 3;

/** Late-game enumeration budget: when `C(pool.length, kMe)` ≤ this
 *  number, partial-claim eligibility becomes *exhaustive*:
 *
 *    - the `MIN_COMMITTED_FOR_CLAIM` floor is dropped (we'll enumerate
 *      claims even on 0-, 1-, and 2-card sides), and
 *    - the structural pre-filter that drops Straight / Flush /
 *      FullHouse / StraightFlush is bypassed (those can become
 *      *guaranteed* late-game when the pool is small enough that
 *      every completion shares the same suit / sequence).
 *
 *  5 000 is roughly the same cost as a full-side closed-form sweep
 *  (9 categories × ~1 ms each), and is reached around `pool ≤ 20`
 *  with `kMe ≤ 4`, or `pool ≤ 30` with `kMe ≤ 2` — i.e. once the
 *  deck is dry and most cards are committed to towers/hands.
 */
const LATE_GAME_COMBINATIONS_BUDGET = 5_000;

/** Cheap closed-form `C(n, k)` without allocating combinations.
 *  Returns `Infinity` if any intermediate exceeds JS safe-int range
 *  so the caller can never accidentally treat an unbounded count as
 *  "small". */
function combinationCount(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  if (k === 0 || k === n) return 1;
  if (k > n - k) k = n - k;
  let acc = 1;
  for (let i = 0; i < k; i++) {
    acc = (acc * (n - i)) / (i + 1);
    if (!Number.isFinite(acc) || acc > Number.MAX_SAFE_INTEGER) return Infinity;
  }
  return Math.round(acc);
}

/** Late-game gate: are we in the regime where exhaustive partial-side
 *  enumeration is worth running over every category, ignoring the
 *  structural pre-filter and the `MIN_COMMITTED_FOR_CLAIM` floor?
 *
 *  `kMe === 0` short-circuits to true because the closed-form path
 *  doesn't enumerate at all. */
function isLateGameBudgetMet(poolSize: number, kMe: number): boolean {
  if (kMe <= 0) return true;
  return combinationCount(poolSize, kMe) <= LATE_GAME_COMBINATIONS_BUDGET;
}

/**
 * Enumerate every valid claim option for `player` on `laneId`, sorted
 * weakest face-value first. Returns `[]` if no claim is possible at
 * any interpretation. Used both to drive the override picker and to
 * pick the auto-claim (just the first entry).
 *
 * Partial-side claims (3+ committed cards on the player's side) are
 * supported by enumerating completions of the player's side from the
 * unseen pool and taking the *worst* score at each candidate
 * category. A category is eligible only if every completion can
 * structurally satisfy it — guaranteeing the burn no matter how the
 * remaining slots resolve. The 5-of-5 case is the same code path
 * with `kMe = 0` (no enumeration; just `scoreAtCategoryFor5`).
 *
 * Lower floor: `MIN_COMMITTED_FOR_CLAIM` (= 3). Below that the
 * enumeration is too generous (almost everything is "possible" with
 * 4+ slots open) and the early-game timing isn't interesting.
 */
function findValidClaims(
  state: GameState,
  player: PlayerId,
  laneId: number,
): RegistryClaimOption[] {
  const lane = state.lanes.find((l) => l.id === laneId);
  if (!lane || lane.owner !== 'None') return [];

  const opponent: PlayerId = player === 'P1' ? 'P2' : 'P1';
  const ourSide = lane.sides[player];
  const oppSide = lane.sides[opponent];

  if (ourSide.cards.length > 5) return [];

  const kMe = 5 - ourSide.cards.length;
  const kOpp = 5 - oppSide.cards.length;
  if (kOpp < 0) return [];

  const onTowers: Card[] = [];
  for (const l of state.lanes) {
    onTowers.push(...l.sides.P1.cards);
    onTowers.push(...l.sides.P2.cards);
  }
  const pool = subtractCardSet(createOrderedDeck(), onTowers);

  // The committed-cards floor is a perf gate, not a rule: in the
  // general case, partial-claim worst-case enumeration on 0-, 1-,
  // or 2-card sides is too expensive and almost never produces a
  // structurally guaranteeable category anyway. But when the unseen
  // pool is small enough that exhaustive enumeration is cheap, we
  // drop the floor — a 1-card side facing an 8-card all-hearts pool
  // can legitimately lock a Flush, and refusing the claim "because
  // we have fewer than 3 cards" would just be wrong. The same
  // budget gates the structural pre-filter in `worstScoresForPartialSide`,
  // so the two relaxations turn on together.
  if (
    ourSide.cards.length < MIN_COMMITTED_FOR_CLAIM &&
    !isLateGameBudgetMet(pool.length, kMe)
  ) {
    return [];
  }

  // Single-pass enumeration: build the worst-case score map across
  // every category from one combinations(pool, kMe) sweep. For
  // 5-of-5 sides this short-circuits to closed-form
  // `scoreAtCategoryFor5` (no enumeration). The `order` mirrors
  // `possibleCategoriesFor` so the weakest-first auto-claim
  // semantics are preserved when we iterate the map.
  const worstByCategory = worstScoresForPartialSide(
    ourSide.cards,
    pool,
    kMe,
  );
  const orderedCategories: HandCategory[] = [
    'HighCard',
    'OnePair',
    'TwoPair',
    'ThreeOfAKind',
    'Straight',
    'Flush',
    'FullHouse',
    'FourOfAKind',
    'StraightFlush',
  ];

  const options: RegistryClaimOption[] = [];

  for (const category of orderedCategories) {
    const myFaceScore = worstByCategory.get(category);
    if (myFaceScore === undefined) continue;

    // Apply our own registry-driven downrank. After this, the lock
    // check uses our *effective* score, not our face-value score.
    const { effective, downrankedScore: myEffectiveScore } = applyPlayerDownrank(
      myFaceScore,
      state,
      player,
      category,
    );

    const lockNoReveal = !canOpponentBeatRegistryAware(
      myEffectiveScore,
      oppSide.cards,
      kOpp,
      pool,
      state,
      opponent,
    );

    if (lockNoReveal) {
      options.push({
        category,
        effectiveCategory: effective,
        needsReveal: false,
        cardsToReveal: [],
      });
      continue;
    }

    // Try reveals to see if telegraphing some of our hand cards lets
    // us lock at this interpretation. Cheapest reveal first. Reveals
    // also tighten the worst-case score for our own side: revealed
    // cards leave the unseen pool, so completions can't pick them up
    // and the worst-case score is recomputed against the reduced
    // pool. (Without this re-tighten, reveals would only help the
    // opponent-cap side of the inequality, and partial-side reveals
    // would never flip a borderline claim.)
    //
    // For full sides (kMe === 0) the per-reveal `myFaceScore`
    // doesn't depend on the pool — the cards are fixed, so we use
    // the same `myFaceScore` for every subset and only the
    // opponent-cap recomputation matters. For partial sides we
    // re-enumerate against the reduced pool, which is expensive but
    // only happens when the no-reveal lock failed at this category.
    const hand = state.players[player].hand;
    let foundReveal: Card[] | null = null;
    if (hand.length > 0) {
      outer: for (let size = 1; size <= hand.length; size++) {
        for (const subset of combinations(hand, size)) {
          const reducedPool = subtractCardSet(pool, subset);
          let myEffectiveWithReveal = myEffectiveScore;
          if (kMe > 0) {
            const myFaceWithReveal = worstScoreAtCategoryFor(
              ourSide.cards,
              reducedPool,
              kMe,
              category,
            );
            if (myFaceWithReveal === null) continue;
            myEffectiveWithReveal = applyPlayerDownrank(
              myFaceWithReveal,
              state,
              player,
              category,
            ).downrankedScore;
          }
          if (
            !canOpponentBeatRegistryAware(
              myEffectiveWithReveal,
              oppSide.cards,
              kOpp,
              reducedPool,
              state,
              opponent,
            )
          ) {
            foundReveal = subset;
            break outer;
          }
        }
      }
    }

    if (foundReveal) {
      options.push({
        category,
        effectiveCategory: effective,
        needsReveal: true,
        cardsToReveal: foundReveal,
      });
    }
  }

  return options;
}

/**
 * The minimum-burning option = the first valid option (weakest
 * face-value first). Players can override but the default is the
 * cheapest claim that still locks.
 */
function pickAutoClaim(options: RegistryClaimOption[]): RegistryClaimOption | null {
  return options[0] ?? null;
}

export function registryCanClaim(
  state: GameState,
  player: PlayerId,
  laneId: number,
): ClaimResult {
  const options = findValidClaims(state, player, laneId);
  const auto = pickAutoClaim(options);
  if (!auto) return NO_CLAIM;

  return {
    canClaim: true,
    needsReveal: auto.needsReveal,
    cardsToReveal: auto.cardsToReveal,
    registryClaim: {
      autoCategory: auto.category,
      effectiveCategory: auto.effectiveCategory,
      alternates: options.slice(1).map((o) => ({
        category: o.category,
        effectiveCategory: o.effectiveCategory,
      })),
    },
  };
}

export function registryApplyClaim(
  state: GameState,
  action: ClaimAction,
): GameState {
  if (state.winner) throw new Error('Game is already over');
  const { player, laneId } = action;

  const options = findValidClaims(state, player, laneId);
  if (options.length === 0) throw new Error('Cannot claim this tower');

  // The intent may carry a `claimCategory` override; if absent or not
  // a valid alternate, fall back to the auto-claim. This matches the
  // server-side validation contract: malformed override values are
  // silently corrected to the safe default rather than rejecting the
  // intent (the player still claims, just with the cheapest burn).
  const chosenFaceValue: HandCategory =
    action.claimCategory && options.some((o) => o.category === action.claimCategory)
      ? action.claimCategory
      : options[0].category;

  const chosen = options.find((o) => o.category === chosenFaceValue) ?? options[0];

  const next = JSON.parse(JSON.stringify(state)) as GameState;
  if (!next.revealedToOpponent) next.revealedToOpponent = { P1: [], P2: [] };
  if (!next.claimedCategories) next.claimedCategories = { P1: [], P2: [] };

  const lane = next.lanes.find((l) => l.id === laneId)!;
  lane.owner = player;
  next.moveLog.push({ type: 'claim', player, laneId, revealed: chosen.cardsToReveal });

  if (chosen.cardsToReveal.length > 0) {
    const existing = next.revealedToOpponent[player] ?? [];
    next.revealedToOpponent[player] = [...existing, ...chosen.cardsToReveal];
  }

  // Burn the face-value category. The effective category is what was
  // *used* for the lock check, but the registry tracks face-value so
  // future downranks compose correctly (a 2nd FH is always trips, a
  // 3rd is always pair, regardless of which towers).
  next.claimedCategories[player].push({
    laneId,
    category: chosen.category,
    effectiveCategory: chosen.effectiveCategory,
    turnNumber: next.turnNumber,
  });

  next.winner = determineWinner(next, player);
  return next;
}

/**
 * Deck-out fallback for the registry variant.
 *
 * Once the deck is empty and neither player has met a regulation win
 * condition, fall back to a tower-points tiebreaker:
 *
 *   - Each lane scores 1 point. Owned lanes score for their owner.
 *     Unclaimed completed lanes score for whoever has the higher
 *     hand on that side. Incomplete lanes don't score.
 *   - Higher total wins; tie → 'Draw'.
 *
 * Returning `null` falls back to the engine's existing
 * `resolveFinalWinner` (which has its own draw-resolution logic).
 */
export function registryDeckOutWinner(
  state: GameState,
): PlayerId | 'Draw' | null {
  let p1 = 0;
  let p2 = 0;
  for (const lane of state.lanes) {
    if (lane.owner === 'P1') {
      p1 += 1;
    } else if (lane.owner === 'P2') {
      p2 += 1;
    } else {
      // Unclaimed: highest hand on completed sides scores. If both
      // sides are incomplete, the lane doesn't score.
      const s1 = lane.sides.P1.cards;
      const s2 = lane.sides.P2.cards;
      if (s1.length === 5 && s2.length === 5) {
        const cmp = compareScores(evaluateHand(s1).score, evaluateHand(s2).score);
        if (cmp > 0) p1 += 1;
        else if (cmp < 0) p2 += 1;
      } else if (s1.length === 5) {
        p1 += 1;
      } else if (s2.length === 5) {
        p2 += 1;
      }
    }
  }
  if (p1 > p2) return 'P1';
  if (p2 > p1) return 'P2';
  return 'Draw';
}
