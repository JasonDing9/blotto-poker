/* eslint-disable no-console */
import type { Card, Suit } from '../game/types.ts';
import { compareHands } from '../game/hand-eval.ts';
import { compareHandsFast } from './hand-eval-fast.ts';
import { createOrderedDeck } from '../game/deck.ts';

/**
 * Cross-check the fast hand evaluator against the engine's reference
 * implementation by comparing thousands of random hand pairs. Run with:
 *   node --import tsx/esm bot/hand-eval-fast.test.ts
 *
 * Exits non-zero on any disagreement.
 */

function shuffled<T>(arr: T[]): T[] {
  const copy = arr.slice();
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

function fixedHand(ranks: number[], suit: Suit = 'Hearts'): Card[] {
  return ranks.map((r) => ({ suit, rank: r as Card['rank'] }));
}

function main(): void {
  const deck = createOrderedDeck();
  const known: { label: string; hand: Card[] }[] = [
    {
      label: 'Royal flush (hearts)',
      hand: fixedHand([14, 13, 12, 11, 10], 'Hearts'),
    },
    {
      label: 'Wheel straight flush (clubs)',
      hand: fixedHand([14, 2, 3, 4, 5], 'Clubs'),
    },
    {
      label: 'Wheel straight (mixed suits)',
      hand: [
        { suit: 'Hearts' as const, rank: 14 },
        { suit: 'Spades' as const, rank: 2 },
        { suit: 'Diamonds' as const, rank: 3 },
        { suit: 'Clubs' as const, rank: 4 },
        { suit: 'Hearts' as const, rank: 5 },
      ],
    },
    {
      label: 'Four kings + ace',
      hand: [
        { suit: 'Hearts' as const, rank: 13 },
        { suit: 'Spades' as const, rank: 13 },
        { suit: 'Diamonds' as const, rank: 13 },
        { suit: 'Clubs' as const, rank: 13 },
        { suit: 'Hearts' as const, rank: 14 },
      ],
    },
    {
      label: 'Aces full of twos',
      hand: [
        { suit: 'Hearts' as const, rank: 14 },
        { suit: 'Spades' as const, rank: 14 },
        { suit: 'Diamonds' as const, rank: 14 },
        { suit: 'Clubs' as const, rank: 2 },
        { suit: 'Hearts' as const, rank: 2 },
      ],
    },
    {
      label: 'Random high card',
      hand: [
        { suit: 'Hearts' as const, rank: 13 },
        { suit: 'Spades' as const, rank: 9 },
        { suit: 'Diamonds' as const, rank: 7 },
        { suit: 'Clubs' as const, rank: 4 },
        { suit: 'Hearts' as const, rank: 2 },
      ],
    },
  ];

  // Cross-check known hand pairs.
  let mismatches = 0;
  for (const a of known) {
    for (const b of known) {
      const expected = compareHands(a.hand, b.hand);
      const actual = compareHandsFast(a.hand, b.hand);
      if (Math.sign(expected) !== Math.sign(actual)) {
        mismatches++;
        console.error(
          `MISMATCH: ${a.label} vs ${b.label}: expected ${expected}, got ${actual}`,
        );
      }
    }
  }
  console.log(
    `Known-hand cross-check: ${known.length * known.length} pairs, ${mismatches} mismatches`,
  );

  // Cross-check on random hand pairs from the full deck.
  const N = 50_000;
  for (let i = 0; i < N; i++) {
    const sh = shuffled(deck);
    const a = sh.slice(0, 5);
    const b = sh.slice(5, 10);
    const expected = Math.sign(compareHands(a, b));
    const actual = Math.sign(compareHandsFast(a, b));
    if (expected !== actual) {
      mismatches++;
      if (mismatches < 5) {
        console.error(`Mismatch on random pair ${i}:`);
        console.error('  A:', a.map((c) => `${c.suit[0]}${c.rank}`).join(' '));
        console.error('  B:', b.map((c) => `${c.suit[0]}${c.rank}`).join(' '));
        console.error(`  expected ${expected}, got ${actual}`);
      }
    }
  }
  console.log(`Random cross-check: ${N} pairs, ${mismatches} mismatches`);

  if (mismatches > 0) {
    console.error(`FAIL: ${mismatches} total mismatches`);
    process.exit(1);
  }
  console.log('PASS');
}

main();
