/* eslint-disable no-console */
import { createNewGame, applyMove } from '../game/engine.ts';
import { compareHands } from '../game/hand-eval.ts';
import { cloneStateForSim, applyMoveInPlace } from './sim.ts';
import { compareHandsFast } from './hand-eval-fast.ts';

/**
 * Micro-benchmark for the bot simulator.
 *
 * Compares:
 *   1. Engine `applyMove` (returns fresh state via JSON.parse(JSON.stringify))
 *   2. `cloneStateForSim` + `applyMoveInPlace` (the bot path)
 *
 * Run with: `node --import tsx/esm bot/bench.ts`
 */

function measure(label: string, fn: () => void, iterations: number): void {
  // Warm up so JIT inlines hot paths.
  for (let i = 0; i < 1000; i++) fn();
  const start = process.hrtime.bigint();
  for (let i = 0; i < iterations; i++) fn();
  const elapsedNs = Number(process.hrtime.bigint() - start);
  const perOpNs = elapsedNs / iterations;
  const opsPerSec = 1e9 / perOpNs;
  console.log(
    `${label.padEnd(36)} ${perOpNs.toFixed(1).padStart(8)} ns/op   ${(opsPerSec / 1000).toFixed(1).padStart(8)}k ops/sec`,
  );
}

function main(): void {
  const state = createNewGame({ startingHandSize: 5, lanes: 5, variant: 'classic' }, 'P1');

  console.log('Hand comparison (the inner loop of equity sampling):');
  console.log('----------------------------------------------------');

  // Use realistic hands: a flush vs trips, a pair vs two-pair, a
  // straight vs full house. Mix of categories so the branch predictor
  // doesn't get to cheat.
  const handA = [
    { suit: 'Hearts' as const, rank: 14 as const },
    { suit: 'Hearts' as const, rank: 12 as const },
    { suit: 'Hearts' as const, rank: 9 as const },
    { suit: 'Hearts' as const, rank: 5 as const },
    { suit: 'Hearts' as const, rank: 2 as const },
  ];
  const handB = [
    { suit: 'Spades' as const, rank: 8 as const },
    { suit: 'Diamonds' as const, rank: 8 as const },
    { suit: 'Clubs' as const, rank: 8 as const },
    { suit: 'Hearts' as const, rank: 13 as const },
    { suit: 'Spades' as const, rank: 4 as const },
  ];

  measure(
    'engine.compareHands (JSON.stringify wheel)',
    () => {
      compareHands(handA, handB);
    },
    50_000,
  );

  measure(
    'bot.compareHandsFast (packed int)',
    () => {
      compareHandsFast(handA, handB);
    },
    100_000,
  );

  console.log('');
  console.log('Single applyMove (or equivalent):');
  console.log('---------------------------------');

  const move = { player: 'P1' as const, cardIndexInHand: 0, laneId: 1 };
  measure(
    'engine.applyMove (JSON clone)',
    () => {
      applyMove(state, move);
    },
    20_000,
  );

  measure(
    'sim.cloneStateForSim only',
    () => {
      cloneStateForSim(state);
    },
    50_000,
  );

  measure(
    'sim.cloneStateForSim + applyMoveInPlace',
    () => {
      const s = cloneStateForSim(state);
      applyMoveInPlace(s, move);
    },
    20_000,
  );

  console.log('');
  console.log('Throughput (representative rollout: 1 clone + 8 moves):');
  console.log('-------------------------------------------------------');
  measure(
    'engine path (8 fresh applyMove calls)',
    () => {
      let s = state;
      for (let i = 0; i < 8; i++) {
        s = applyMove(s, { player: s.currentPlayer, cardIndexInHand: 0, laneId: 1 });
        if (s.phase !== 'play') break;
      }
    },
    2_000,
  );

  measure(
    'sim path (1 clone + 8 in-place mutations)',
    () => {
      const s = cloneStateForSim(state);
      for (let i = 0; i < 8; i++) {
        if (s.phase !== 'play') break;
        applyMoveInPlace(s, { player: s.currentPlayer, cardIndexInHand: 0, laneId: 1 });
      }
    },
    20_000,
  );
}

main();
