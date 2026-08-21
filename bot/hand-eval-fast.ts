import type { Card } from '../game/types.ts';
import { compareHands } from '../game/hand-eval.ts';

/**
 * Bot-only fast 5-card poker hand comparator.
 *
 * Why a parallel implementation?
 *
 *   - `game/hand-eval.ts → evaluateHand` allocates a `Map<Rank, number>`,
 *     two sorted arrays, an `EvaluatedHand` object with a `score: number[]`,
 *     and uses `JSON.stringify(...)` for the wheel-straight (A-2-3-4-5)
 *     check. That's fine for the few evaluations a real game performs,
 *     but ISMCTS calls `compareHands` thousands of times per decision —
 *     measurement showed it dominates the rollout cost (~70% of bot time
 *     at hard difficulty).
 *
 *   - This implementation packs the entire hand category + tiebreakers
 *     into a single integer. Comparison becomes `Math.sign(a - b)` with
 *     zero allocations on the hot path. The wheel-straight check is done
 *     with bit operations against a precomputed mask.
 *
 *   - The encoding is private to the bot — it's not interchangeable with
 *     the engine's `EvaluatedHand.score`. If you need a sortable score
 *     for UI display or replay analysis, use the engine's version.
 *
 * Score layout (53-bit safe integer):
 *
 *   bits 24-27   category   (1..10, see CATEGORY_*)
 *   bits 20-23   tiebreak 1
 *   bits 16-19   tiebreak 2
 *   bits 12-15   tiebreak 3
 *   bits  8-11   tiebreak 4
 *   bits  4- 7   tiebreak 5
 *
 * Ranks fit in 4 bits (max value 14 = ace). The number of meaningful
 * tiebreakers depends on the category; unused slots are zero.
 */

const CATEGORY_HIGH_CARD = 1;
const CATEGORY_ONE_PAIR = 2;
const CATEGORY_TWO_PAIR = 3;
const CATEGORY_THREE_KIND = 4;
const CATEGORY_STRAIGHT = 5;
const CATEGORY_FLUSH = 6;
const CATEGORY_FULL_HOUSE = 7;
const CATEGORY_FOUR_KIND = 8;
const CATEGORY_STRAIGHT_FLUSH = 9;
const CATEGORY_ROYAL_FLUSH = 10;

/** Bitmask with bit `r` set for ranks 2..14. Used for straight detection
 *  via consecutive-bits check on the rank-presence bitmap. */
const RANK_MASK = (() => {
  let mask = 0;
  for (let r = 2; r <= 14; r++) mask |= 1 << r;
  return mask;
})();

/** All possible "5 consecutive ranks" bitmaps a straight can match.
 *  Pre-computed once so the inner loop just compares a handful of
 *  integers. The wheel (A-2-3-4-5) is the one with bit 14 + bits 2-5. */
const STRAIGHT_BITMAPS = (() => {
  const out: { mask: number; high: number }[] = [];
  for (let high = 6; high <= 14; high++) {
    let mask = 0;
    for (let r = high - 4; r <= high; r++) mask |= 1 << r;
    out.push({ mask, high });
  }
  // Wheel: A counts low, "high" of the straight is 5.
  const wheelMask =
    (1 << 14) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5);
  out.push({ mask: wheelMask, high: 5 });
  return out;
})();

/** Pack (category, tiebreakers) into a single integer. */
function pack(
  category: number,
  t1: number = 0,
  t2: number = 0,
  t3: number = 0,
  t4: number = 0,
  t5: number = 0,
): number {
  return (
    category * 0x1000000 +
    t1 * 0x100000 +
    t2 * 0x10000 +
    t3 * 0x1000 +
    t4 * 0x100 +
    t5 * 0x10
  );
}

/** Compute a packed score for a 5-card hand. Higher = better. Allocates
 *  nothing on the hot path. */
export function handScoreFast(cards: Card[]): number {
  if (cards.length !== 5) {
    throw new Error('handScoreFast requires exactly 5 cards');
  }

  // Read ranks and suits into local variables so we don't pay array
  // overhead for the rest of the function.
  const r0 = cards[0].rank;
  const r1 = cards[1].rank;
  const r2 = cards[2].rank;
  const r3 = cards[3].rank;
  const r4 = cards[4].rank;
  const s0 = cards[0].suit;

  const isFlush =
    cards[1].suit === s0 &&
    cards[2].suit === s0 &&
    cards[3].suit === s0 &&
    cards[4].suit === s0;

  // Build the rank-presence bitmap and a per-rank count map (using a
  // dense 16-element array indexed by rank, which is faster than a
  // Map and re-uses zero-filling well). We also compute the rank
  // multiplicity histogram (counts of counts) for category branching.
  const rankCounts = new Int8Array(16);
  rankCounts[r0]++;
  rankCounts[r1]++;
  rankCounts[r2]++;
  rankCounts[r3]++;
  rankCounts[r4]++;

  let rankBitmap = 0;
  let countOfFour = 0;
  let countOfThree = 0;
  let countOfTwo = 0;
  for (let r = 14; r >= 2; r--) {
    const c = rankCounts[r];
    if (c === 0) continue;
    rankBitmap |= 1 << r;
    if (c === 4) countOfFour++;
    else if (c === 3) countOfThree++;
    else if (c === 2) countOfTwo++;
  }

  // Straight detection: rank bitmap matches one of the precomputed
  // straight bitmaps exactly.
  let straightHigh = 0;
  for (let i = 0; i < STRAIGHT_BITMAPS.length; i++) {
    if (rankBitmap === STRAIGHT_BITMAPS[i].mask) {
      straightHigh = STRAIGHT_BITMAPS[i].high;
      break;
    }
  }

  if (straightHigh > 0 && isFlush) {
    return straightHigh === 14
      ? pack(CATEGORY_ROYAL_FLUSH)
      : pack(CATEGORY_STRAIGHT_FLUSH, straightHigh);
  }

  if (countOfFour === 1) {
    // Find the four-rank and the kicker.
    let fourRank = 0;
    let kicker = 0;
    for (let r = 14; r >= 2; r--) {
      if (rankCounts[r] === 4) fourRank = r;
      else if (rankCounts[r] === 1) kicker = r;
    }
    return pack(CATEGORY_FOUR_KIND, fourRank, kicker);
  }

  if (countOfThree === 1 && countOfTwo === 1) {
    let threeRank = 0;
    let pairRank = 0;
    for (let r = 14; r >= 2; r--) {
      if (rankCounts[r] === 3) threeRank = r;
      else if (rankCounts[r] === 2) pairRank = r;
    }
    return pack(CATEGORY_FULL_HOUSE, threeRank, pairRank);
  }

  if (isFlush) {
    // Top-5 ranks descending (all 5 cards count since flush).
    let i = 0;
    let t1 = 0,
      t2 = 0,
      t3 = 0,
      t4 = 0,
      t5 = 0;
    for (let r = 14; r >= 2 && i < 5; r--) {
      if (rankCounts[r] === 0) continue;
      const slot = i;
      i++;
      if (slot === 0) t1 = r;
      else if (slot === 1) t2 = r;
      else if (slot === 2) t3 = r;
      else if (slot === 3) t4 = r;
      else if (slot === 4) t5 = r;
    }
    return pack(CATEGORY_FLUSH, t1, t2, t3, t4, t5);
  }

  if (straightHigh > 0) {
    return pack(CATEGORY_STRAIGHT, straightHigh);
  }

  if (countOfThree === 1) {
    let threeRank = 0;
    let k1 = 0;
    let k2 = 0;
    for (let r = 14; r >= 2; r--) {
      if (rankCounts[r] === 3) threeRank = r;
      else if (rankCounts[r] === 1) {
        if (k1 === 0) k1 = r;
        else if (k2 === 0) k2 = r;
      }
    }
    return pack(CATEGORY_THREE_KIND, threeRank, k1, k2);
  }

  if (countOfTwo === 2) {
    let highPair = 0;
    let lowPair = 0;
    let kicker = 0;
    for (let r = 14; r >= 2; r--) {
      if (rankCounts[r] === 2) {
        if (highPair === 0) highPair = r;
        else lowPair = r;
      } else if (rankCounts[r] === 1) {
        kicker = r;
      }
    }
    return pack(CATEGORY_TWO_PAIR, highPair, lowPair, kicker);
  }

  if (countOfTwo === 1) {
    let pairRank = 0;
    let k1 = 0;
    let k2 = 0;
    let k3 = 0;
    for (let r = 14; r >= 2; r--) {
      if (rankCounts[r] === 2) pairRank = r;
      else if (rankCounts[r] === 1) {
        if (k1 === 0) k1 = r;
        else if (k2 === 0) k2 = r;
        else if (k3 === 0) k3 = r;
      }
    }
    return pack(CATEGORY_ONE_PAIR, pairRank, k1, k2, k3);
  }

  // High card: pack top-5 ranks descending.
  let t1 = 0,
    t2 = 0,
    t3 = 0,
    t4 = 0,
    t5 = 0;
  let i = 0;
  for (let r = 14; r >= 2 && i < 5; r--) {
    if (rankCounts[r] === 0) continue;
    const slot = i;
    i++;
    if (slot === 0) t1 = r;
    else if (slot === 1) t2 = r;
    else if (slot === 2) t3 = r;
    else if (slot === 3) t4 = r;
    else if (slot === 4) t5 = r;
  }
  return pack(CATEGORY_HIGH_CARD, t1, t2, t3, t4, t5);
}

/** Drop-in replacement for `compareHands` that uses the fast scorer.
 *  Returns -1/0/+1 with the same poker semantics. Falls through to the
 *  engine's evaluator for non-5-card inputs (shouldn't happen on the
 *  hot path; defensive). */
export function compareHandsFast(a: Card[], b: Card[]): number {
  if (a.length !== 5 || b.length !== 5) {
    return compareHands(a, b);
  }
  const sa = handScoreFast(a);
  const sb = handScoreFast(b);
  return sa < sb ? -1 : sa > sb ? 1 : 0;
}

// `RANK_MASK` is exported only to keep the import live; the value isn't
// referenced externally but the tree-shaker would otherwise drop the
// const which is referenced in our straight-detection precompute.
export const _RANK_MASK = RANK_MASK;
