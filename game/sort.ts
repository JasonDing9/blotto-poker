import type { Card } from './types.ts';

/**
 * Display sort for the cards on one side of a tower.
 *
 * The order returned is "poker-aware": when the side has 5 cards (a fully
 * formed poker hand) we honour the conventions used by every online poker
 * room — the made hand is shown first, kickers descending after it. With
 * fewer than 5 cards we fall back to a partial-hand sort that simply
 * groups identical ranks together, then orders by group size then rank.
 *
 * Examples (rank in `T J Q K A` notation, suits ignored):
 *
 *   one pair  : 2 2 4 5 9       → 2 2 9 5 4
 *   two pair  : 2 2 7 K K       → K K 2 2 7
 *   trips     : 7 7 7 K Q       → 7 7 7 K Q
 *   full house: 9 9 9 K K       → 9 9 9 K K
 *   quads     : 8 8 8 8 A       → 8 8 8 8 A
 *   straight  : 5 6 7 8 9       → 9 8 7 6 5
 *   wheel     : 2 3 4 5 A       → 5 4 3 2 A
 *   flush     : suits all match → ranks descending
 *   high card : no pair/run     → ranks descending
 *
 * The result is a NEW array — the input is left untouched, which matters
 * because callers may want to keep the underlying play-order around for
 * animation source rects or history reasoning.
 */
export function sortTowerSide(cards: Card[]): Card[] {
  if (cards.length === 0) return cards.slice();
  if (cards.length === 5) return sortFullPokerHand(cards);
  return sortPartialHand(cards);
}

/** Group same-rank cards together; group order = (size desc, rank desc). */
function sortPartialHand(cards: Card[]): Card[] {
  const groups = new Map<number, Card[]>();
  for (const c of cards) {
    const bucket = groups.get(c.rank);
    if (bucket) {
      bucket.push(c);
    } else {
      groups.set(c.rank, [c]);
    }
  }
  const orderedGroups = Array.from(groups.entries()).sort((a, b) => {
    if (b[1].length !== a[1].length) return b[1].length - a[1].length;
    return b[0] - a[0];
  });
  return orderedGroups.flatMap(([, gcards]) => gcards);
}

function sortFullPokerHand(cards: Card[]): Card[] {
  const ranksAsc = cards.map((c) => c.rank).sort((a, b) => a - b);
  const uniqueRanks = new Set(ranksAsc);
  const isFlush = cards.every((c) => c.suit === cards[0].suit);
  const isWheel =
    uniqueRanks.size === 5 &&
    ranksAsc[0] === 2 &&
    ranksAsc[1] === 3 &&
    ranksAsc[2] === 4 &&
    ranksAsc[3] === 5 &&
    ranksAsc[4] === 14;
  const isStraight =
    isWheel || (uniqueRanks.size === 5 && ranksAsc[4] - ranksAsc[0] === 4);

  if (isStraight) {
    // Honour straight order rather than rank-grouping. The wheel is the
    // only case where the ace sits at the bottom.
    const orderedRanks = isWheel ? [5, 4, 3, 2, 14] : ranksAsc.slice().reverse();
    return takeByRankOrder(cards, orderedRanks);
  }
  if (isFlush) {
    return takeByRankOrder(cards, ranksAsc.slice().reverse());
  }
  // Pair / two pair / trips / full house / quads / high-card all fall out
  // of "group by rank, count desc then rank desc".
  return sortPartialHand(cards);
}

/** Pull cards out of `cards` in the order given by `rankOrder`. Each rank
 *  in `rankOrder` matches at most one card per pass; duplicates in
 *  `rankOrder` get their own pass (used by partial-hand fallbacks). */
function takeByRankOrder(cards: Card[], rankOrder: number[]): Card[] {
  const remaining = cards.slice();
  const result: Card[] = [];
  for (const r of rankOrder) {
    const idx = remaining.findIndex((c) => c.rank === r);
    if (idx >= 0) {
      result.push(remaining[idx]);
      remaining.splice(idx, 1);
    }
  }
  return result.concat(remaining);
}
