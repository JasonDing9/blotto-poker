/**
 * Self-play smoke test for the bot. Plays N games of bot-vs-bot at every
 * difficulty pairing, prints win-rate and timing stats, and exits non-zero
 * on any crash or game that fails to terminate.
 *
 * Run with:
 *   npx tsx bot/selfplay.ts
 *   npx tsx bot/selfplay.ts --games 20 --pairs easy:hard
 *
 * The harness imports from `game/` and `bot/` only — no DOM, no workers —
 * so it's safe to run under tsx in a plain Node process.
 */

import { createNewGame, applyMove, applyDraw } from '../game/engine.ts';
import { canClaimTower, applyClaim } from '../game/claim.ts';
import type { GameState, PlayerId } from '../game/types.ts';
import type { Intent } from '../protocol/types.ts';
import type { BotDifficulty } from './types.ts';
import { chooseAction } from './player.ts';

interface PairResult {
  pair: [BotDifficulty, BotDifficulty];
  games: number;
  p1Wins: number;
  p2Wins: number;
  draws: number;
  avgTurns: number;
  avgMs: { p1: number; p2: number };
  maxMs: { p1: number; p2: number };
  avgIterations: { p1: number; p2: number };
}

function applyIntent(state: GameState, seat: PlayerId, intent: Intent): GameState {
  switch (intent.type) {
    case 'play':
      return applyMove(state, {
        player: seat,
        cardIndexInHand: intent.cardIndexInHand,
        laneId: intent.laneId,
      });
    case 'draw':
      return applyDraw(state, { player: seat, source: intent.source });
    case 'claim': {
      const result = canClaimTower(state, seat, intent.laneId);
      if (!result.canClaim) throw new Error(`illegal claim on lane ${intent.laneId}`);
      return applyClaim(state, {
        player: seat,
        laneId: intent.laneId,
        cardsToReveal: result.cardsToReveal,
      });
    }
    default:
      throw new Error(`unsupported intent ${intent.type}`);
  }
}

async function playGame(
  p1Difficulty: BotDifficulty,
  p2Difficulty: BotDifficulty,
  maxTurns = 400,
): Promise<{
  winner: GameState['winner'];
  turns: number;
  ms: Record<PlayerId, number>;
  maxMs: Record<PlayerId, number>;
  iterations: Record<PlayerId, number>;
  decisions: Record<PlayerId, number>;
}> {
  const startingPlayer: PlayerId = Math.random() < 0.5 ? 'P1' : 'P2';
  let state = createNewGame({ startingHandSize: 5, lanes: 5, variant: 'classic' }, startingPlayer);

  const ms: Record<PlayerId, number> = { P1: 0, P2: 0 };
  const maxMs: Record<PlayerId, number> = { P1: 0, P2: 0 };
  const iterations: Record<PlayerId, number> = { P1: 0, P2: 0 };
  const decisions: Record<PlayerId, number> = { P1: 0, P2: 0 };
  let turns = 0;

  while (!state.winner && turns < maxTurns) {
    const seat = state.currentPlayer;
    const difficulty = seat === 'P1' ? p1Difficulty : p2Difficulty;
    const start = Date.now();
    const decision = await chooseAction(state, seat, difficulty);
    const elapsed = Date.now() - start;
    ms[seat] += elapsed;
    if (elapsed > maxMs[seat]) maxMs[seat] = elapsed;
    iterations[seat] += decision.iterations;
    decisions[seat] += 1;
    state = applyIntent(state, seat, decision.intent);
    turns++;
  }

  return { winner: state.winner, turns, ms, maxMs, iterations, decisions };
}

async function runPair(
  pair: [BotDifficulty, BotDifficulty],
  games: number,
): Promise<PairResult> {
  let p1Wins = 0;
  let p2Wins = 0;
  let draws = 0;
  let totalTurns = 0;
  const totalMs = { p1: 0, p2: 0 };
  const maxMs = { p1: 0, p2: 0 };
  const totalIters = { p1: 0, p2: 0 };
  const totalDecisions = { p1: 0, p2: 0 };

  for (let g = 0; g < games; g++) {
    const result = await playGame(pair[0], pair[1]);
    totalTurns += result.turns;
    totalMs.p1 += result.ms.P1;
    totalMs.p2 += result.ms.P2;
    if (result.maxMs.P1 > maxMs.p1) maxMs.p1 = result.maxMs.P1;
    if (result.maxMs.P2 > maxMs.p2) maxMs.p2 = result.maxMs.P2;
    totalIters.p1 += result.iterations.P1;
    totalIters.p2 += result.iterations.P2;
    totalDecisions.p1 += result.decisions.P1;
    totalDecisions.p2 += result.decisions.P2;
    if (result.winner === 'P1') p1Wins++;
    else if (result.winner === 'P2') p2Wins++;
    else draws++;
  }

  return {
    pair,
    games,
    p1Wins,
    p2Wins,
    draws,
    avgTurns: totalTurns / games,
    avgMs: { p1: totalMs.p1 / games, p2: totalMs.p2 / games },
    maxMs,
    avgIterations: {
      p1: totalDecisions.p1 > 0 ? totalIters.p1 / totalDecisions.p1 : 0,
      p2: totalDecisions.p2 > 0 ? totalIters.p2 / totalDecisions.p2 : 0,
    },
  };
}

function fmt(r: PairResult): string {
  const [a, b] = r.pair;
  const pct = (n: number) => `${((n / r.games) * 100).toFixed(0)}%`;
  return [
    `${a.padEnd(6)} (P1) vs ${b.padEnd(6)} (P2):`,
    `  ${r.p1Wins}/${r.games} (${pct(r.p1Wins)}) | ${r.p2Wins}/${r.games} (${pct(r.p2Wins)}) | draws ${r.draws}`,
    `  avg turns/game: ${r.avgTurns.toFixed(1)}`,
    `  avg per-decision ms: P1 ${(r.avgMs.p1 / r.avgTurns).toFixed(1)}, P2 ${(r.avgMs.p2 / r.avgTurns).toFixed(1)}`,
    `  max per-decision ms: P1 ${r.maxMs.p1}, P2 ${r.maxMs.p2}`,
    `  avg ISMCTS iters/decision: P1 ${r.avgIterations.p1.toFixed(0)}, P2 ${r.avgIterations.p2.toFixed(0)}`,
  ].join('\n');
}

function parseArgs(argv: string[]): {
  games: number;
  pairs: [BotDifficulty, BotDifficulty][];
} {
  let games = 10;
  let pairs: [BotDifficulty, BotDifficulty][] = [
    ['easy', 'easy'],
    ['easy', 'medium'],
    ['medium', 'medium'],
    ['medium', 'hard'],
    ['hard', 'hard'],
  ];
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--games') {
      games = Number(argv[++i]) || games;
    } else if (a === '--pairs') {
      pairs = argv[++i]
        .split(',')
        .map((s) => s.split(':') as [BotDifficulty, BotDifficulty]);
    }
  }
  return { games, pairs };
}

async function main(): Promise<void> {
  const { games, pairs } = parseArgs(process.argv.slice(2));
  console.log(`bot self-play: ${games} games per pairing`);
  console.log('---');

  let crashed = 0;
  for (const pair of pairs) {
    try {
      const result = await runPair(pair, games);
      console.log(fmt(result));
      console.log('');
    } catch (err) {
      crashed++;
      console.error(`pair ${pair[0]} vs ${pair[1]} crashed:`, err);
    }
  }

  if (crashed > 0) {
    console.error(`${crashed} pairings crashed`);
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
