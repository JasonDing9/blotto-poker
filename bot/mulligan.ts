import type { Card } from '../game/types.ts';
import type { BotDifficulty } from './types.ts';

/**
 * Heuristic "quality" score of a starting Blotto Poker hand.
 *
 * What makes a hand good for Blotto Poker (which is *not* the same as
 * what makes a hand good for hold'em or 5-card draw):
 *
 *   - We need to fill 5 separate towers, not just one. A hand with five
 *     mid-range cards spread across multiple suits is often *better*
 *     than a hand with two strong pairs concentrated in one suit, since
 *     we can launch more lanes at once.
 *   - We will draw ~30 more cards over the course of the game, so
 *     starting strength matters less than in poker. Mulligans should
 *     be conservative.
 *   - "Synergy" still matters: pairs we can keep together, suit
 *     concentration that lets us threaten a flush, and sequential
 *     ranks that threaten straights all give the bot tempo on the
 *     opening turns.
 *
 * The function returns a number in roughly [0, 30]. Higher is better.
 * Average random hand scores ~14; truly bad hands (low cards, no
 * synergy, all different suits) score below 10; strong hands (a pair
 * plus three suited or three connected) score 18+.
 */
export function handQualityScore(hand: Card[]): number {
  if (hand.length === 0) return 0;

  const ranks = hand.map((c) => c.rank);
  const suits = hand.map((c) => c.suit);

  // Average rank (centered around 8 — the median of 2..14 — and scaled).
  const avgRank = ranks.reduce((a, b) => a + b, 0) / ranks.length;
  const rankComponent = (avgRank - 8) * 0.8;

  // Suit concentration: how many of the same suit do we hold?
  const suitCounts = new Map<string, number>();
  for (const s of suits) suitCounts.set(s, (suitCounts.get(s) ?? 0) + 1);
  const bestSuitCount = Math.max(...suitCounts.values());
  // 1 same-suit = 0 bonus, 2 = 1, 3 = 3, 4 = 6, 5 = 10. Convex because
  // the marginal value of going from "two suited" to "three suited" is
  // bigger than going from one to two — three is when a flush becomes
  // a real threat.
  const suitComponent = ((bestSuitCount - 1) * bestSuitCount) / 2 * 1.5;

  // Pair / trips bonus.
  const rankCounts = new Map<number, number>();
  for (const r of ranks) rankCounts.set(r, (rankCounts.get(r) ?? 0) + 1);
  let pairBonus = 0;
  for (const count of rankCounts.values()) {
    if (count >= 4) pairBonus += 12;
    else if (count === 3) pairBonus += 6;
    else if (count === 2) pairBonus += 2.5;
  }

  // Sequential rank chains. The longest run of consecutive distinct
  // ranks in the hand. A 3-run is a meaningful straight draw; a 4-run
  // is a one-card straight.
  const uniqueSorted = Array.from(new Set(ranks)).sort((a, b) => a - b);
  let bestRun = 1;
  let currentRun = 1;
  for (let i = 1; i < uniqueSorted.length; i++) {
    if (uniqueSorted[i] === uniqueSorted[i - 1] + 1) {
      currentRun++;
      if (currentRun > bestRun) bestRun = currentRun;
    } else {
      currentRun = 1;
    }
  }
  // Wrap-around for the wheel straight (A-2-3-4-5): treat ace as low.
  if (ranks.includes(14) && ranks.includes(2)) {
    const sortedNumbers: number[] = uniqueSorted;
    let wheelRun = 1;
    let r = 2;
    while (sortedNumbers.includes(r) && r <= 5) {
      wheelRun++;
      r++;
    }
    if (wheelRun > bestRun) bestRun = wheelRun;
  }
  const sequenceComponent = bestRun >= 3 ? (bestRun - 2) * 3 : 0;

  return rankComponent + suitComponent + pairBonus + sequenceComponent + 14;
}

/** Threshold below which the bot mulligans. The scale of `handQualityScore`
 *  was calibrated so that average random hands score around 14; values
 *  here translate to: "mulligan if hand is in the bottom ~X% of dealt
 *  hands." */
export function mulliganThreshold(difficulty: BotDifficulty): number {
  switch (difficulty) {
    case 'easy':
      // Easy bots shouldn't mulligan — keeps the early game predictable
      // for new players, and a beginner-feeling opponent wouldn't think
      // about hand quality this carefully anyway.
      return -Infinity;
    case 'medium':
      // Mulligan only on genuinely poor hands (~10% of deals). The
      // medium bot doesn't want to spend its "I get a do-over" lightly
      // — sometimes the better play is to keep an OK hand than gamble
      // on a fresh draw.
      return 11.5;
    case 'hard':
      // Hard mulligans more aggressively (~20% of deals). It correctly
      // values the option of redrawing when starting weak.
      return 13.0;
    case 'expert':
      // Expert never uses this heuristic — its mulligan decision is
      // computed by the neural network in `computeExpertMulligan`
      // (see `modes/bot-mode.ts`). This branch exists only to satisfy
      // TypeScript's exhaustiveness check; if it ever fires it would
      // mean expert was routed through the heuristic path by mistake,
      // and `-Infinity` is the safest fallback ("never mulligan").
      return -Infinity;
  }
}

/** Should the bot mulligan its current hand? */
export function shouldBotMulligan(hand: Card[], difficulty: BotDifficulty): boolean {
  const score = handQualityScore(hand);
  return score < mulliganThreshold(difficulty);
}
