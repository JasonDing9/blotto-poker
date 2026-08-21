import { describe, expect, it } from 'vitest';
import {
  runJobInProcess,
  VARIANT_BASELINE,
  VARIANT_FULL,
  type TournamentJob,
} from '../../bot/tournament-worker.ts';

describe('tournament harness', () => {
  it('runs a small easy-vs-easy job and returns valid winners', async () => {
    const job: TournamentJob = {
      jobId: 0,
      pair: ['easy', 'easy'],
      variants: [VARIANT_FULL, VARIANT_FULL],
      games: 3,
      baseSeed: 1234,
    };
    const result = await runJobInProcess(job);
    expect(result.games.length).toBe(3);
    for (const g of result.games) {
      expect(['P1', 'P2', 'Draw', null]).toContain(g.winner);
      expect(g.turns).toBeGreaterThan(0);
      expect(g.durationMs).toBeGreaterThanOrEqual(0);
    }
    expect(result.totalDecisionMs.P1 + result.totalDecisionMs.P2).toBeLessThan(30_000);
  });

  it('respects baseline vs improved variant — both still produce legal outcomes', async () => {
    const job: TournamentJob = {
      jobId: 0,
      pair: ['easy', 'easy'],
      variants: [VARIANT_BASELINE, VARIANT_FULL],
      games: 2,
      baseSeed: 99,
    };
    const result = await runJobInProcess(job);
    expect(result.games.length).toBe(2);
    for (const g of result.games) {
      expect(g.winner === null || g.winner === 'P1' || g.winner === 'P2' || g.winner === 'Draw').toBe(true);
    }
  });
});
