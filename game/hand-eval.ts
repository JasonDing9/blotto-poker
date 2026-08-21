import type { Card, Rank, HandCategory, EvaluatedHand } from './types.ts';

export function evaluateHand(cards: Card[]): EvaluatedHand {
  if (cards.length !== 5) {
    throw new Error('Hand must have exactly 5 cards');
  }

  const ranks = cards.map(c => c.rank).sort((a, b) => a - b);
  const suits = cards.map(c => c.suit);

  const isFlush = suits.every(s => s === suits[0]);

  let isStraight = false;
  let straightHigh = ranks[4];
  const uniqueRanks = Array.from(new Set(ranks));
  if (uniqueRanks.length === 5 && ranks[4] - ranks[0] === 4) {
    isStraight = true;
  } else if (JSON.stringify(ranks) === JSON.stringify([2, 3, 4, 5, 14])) {
    isStraight = true;
    straightHigh = 5;
  }

  const rankCounts = new Map<Rank, number>();
  for (const r of ranks) {
    rankCounts.set(r, (rankCounts.get(r) ?? 0) + 1);
  }
  const countsDesc = Array.from(rankCounts.entries()).sort((a, b) => {
    if (b[1] !== a[1]) return b[1] - a[1];
    return b[0] - a[0];
  });

  const categoryScores: Record<HandCategory, number> = {
    HighCard: 1,
    OnePair: 2,
    TwoPair: 3,
    ThreeOfAKind: 4,
    Straight: 5,
    Flush: 6,
    FullHouse: 7,
    FourOfAKind: 8,
    StraightFlush: 9,
    RoyalFlush: 10,
  };

  let category: HandCategory;
  const score: number[] = [];

  if (isStraight && isFlush && straightHigh === 14) {
    category = 'RoyalFlush';
    score.push(categoryScores[category]);
  } else if (isStraight && isFlush) {
    category = 'StraightFlush';
    score.push(categoryScores[category], straightHigh);
  } else if (countsDesc[0][1] === 4) {
    category = 'FourOfAKind';
    const fourRank = countsDesc[0][0];
    const kicker = countsDesc[1][0];
    score.push(categoryScores[category], fourRank, kicker);
  } else if (countsDesc[0][1] === 3 && countsDesc[1][1] === 2) {
    category = 'FullHouse';
    const threeRank = countsDesc[0][0];
    const pairRank = countsDesc[1][0];
    score.push(categoryScores[category], threeRank, pairRank);
  } else if (isFlush) {
    category = 'Flush';
    const descRanks = ranks.slice().sort((a, b) => b - a);
    score.push(categoryScores[category], ...descRanks);
  } else if (isStraight) {
    category = 'Straight';
    score.push(categoryScores[category], straightHigh);
  } else if (countsDesc[0][1] === 3) {
    category = 'ThreeOfAKind';
    const threeRank = countsDesc[0][0];
    const rest = ranks.filter(r => r !== threeRank).sort((a, b) => b - a);
    score.push(categoryScores[category], threeRank, ...rest);
  } else if (countsDesc[0][1] === 2 && countsDesc[1][1] === 2) {
    category = 'TwoPair';
    const highPair = Math.max(countsDesc[0][0], countsDesc[1][0]);
    const lowPair = Math.min(countsDesc[0][0], countsDesc[1][0]);
    const kickerRank = countsDesc[2][0];
    score.push(categoryScores[category], highPair, lowPair, kickerRank);
  } else if (countsDesc[0][1] === 2) {
    category = 'OnePair';
    const pairRank = countsDesc[0][0];
    const rest = ranks.filter(r => r !== pairRank).sort((a, b) => b - a);
    score.push(categoryScores[category], pairRank, ...rest);
  } else {
    category = 'HighCard';
    const descRanks = ranks.slice().sort((a, b) => b - a);
    score.push(categoryScores[category], ...descRanks);
  }

  return { category, score };
}

export function compareHands(a: Card[], b: Card[]): number {
  const eva = evaluateHand(a);
  const evb = evaluateHand(b);
  return compareScores(eva.score, evb.score);
}

export function compareScores(a: number[], b: number[]): number {
  const len = Math.max(a.length, b.length);
  for (let i = 0; i < len; i++) {
    const av = a[i] ?? 0;
    const bv = b[i] ?? 0;
    if (av > bv) return 1;
    if (av < bv) return -1;
  }
  return 0;
}
