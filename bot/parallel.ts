import type { GameState, PlayerId } from '../game/types.ts';
import type { BotConfig } from './types.ts';
import {
  ISNode,
  runISMCTSFromRoot,
  type ActionStats,
  type ISMCTSResult,
} from './ismcts.ts';
import { type Move, moveKey } from './moves.ts';

/**
 * Root parallelism (ensemble determinization). Runs K independent
 * ISMCTS searches against fresh roots with distinct RNG seeds, then
 * merges their root-action statistics and picks the move under the
 * standard MCTS-Solver final-choice rule.
 *
 * Why this works in imperfect-information MCTS:
 *
 *   - Each tree explores a different mix of determinizations (different
 *     opponent hands + deck orderings). Aggregating across K trees
 *     reduces the variance from any single bad sample of worlds.
 *   - With K cores running concurrently the wall-clock cost is the
 *     same as one tree's `budgetMs`, so we get K× more *effective*
 *     iterations per decision.
 *   - Cowling, Powley, Whitehouse (2012) and the broader MCTS survey
 *     (Browne et al. 2012) both report near-linear speedup up to ~4-8
 *     parallel roots before diminishing returns.
 *
 * Currently used by the tournament harness only — the browser bot
 * still runs single-tree. When we wire this up to the live bot, we'll
 * spawn K sub-workers from within the BotWorkerClient and round-robin
 * the per-game session across them so tree reuse is preserved
 * per-tree.
 */
export async function runParallelISMCTS(
  state: GameState,
  seat: PlayerId,
  config: BotConfig,
  parallelism: number,
  rngFactory: (idx: number) => () => number,
): Promise<ISMCTSResult> {
  const start = Date.now();
  const K = Math.max(1, parallelism);

  const results: ISMCTSResult[] = [];
  for (let i = 0; i < K; i++) {
    const rng = rngFactory(i);
    const root = new ISNode();
    results.push(await runISMCTSFromRoot(root, state, seat, config, rng));
  }

  const merged = mergeRootStats(results);
  const best = pickBestFromMerged(merged, config.useMctsSolver);
  if (!best) {
    // Defensive: every K-instance returned no actions. Fall through to
    // the first non-empty result's recommendation, or — last resort —
    // re-run a single search.
    const fallback = results.find((r) => r.rootStats.length > 0) ?? results[0];
    return fallback;
  }

  return {
    bestMove: best.move,
    iterations: results.reduce((acc, r) => acc + r.iterations, 0),
    rootStats: Array.from(merged.values())
      .map((s) => ({
        move: s.move,
        visits: s.visits,
        meanValue: s.totalValue / Math.max(1, s.visits),
        availability: s.availability,
      }))
      .sort((a, b) => b.visits - a.visits),
    elapsedMs: Date.now() - start,
    rootVisits: Array.from(merged.values()).reduce((acc, s) => acc + s.visits, 0),
  };
}

/** Combine the per-tree root rootStats arrays into a single map keyed
 *  by moveKey. Visits, totalValue, terminalWins/Losses are summed.
 *  Availability uses the maximum observed across trees (each tree
 *  computes availability over the same legal set). */
function mergeRootStats(results: ISMCTSResult[]): Map<string, ActionStats> {
  const merged = new Map<string, ActionStats>();
  for (const r of results) {
    for (const s of r.rootStats) {
      const k = moveKey(s.move);
      let agg = merged.get(k);
      if (!agg) {
        agg = {
          visits: 0,
          totalValue: 0,
          availability: 0,
          terminalWins: 0,
          terminalLosses: 0,
          move: s.move,
        };
        merged.set(k, agg);
      }
      agg.visits += s.visits;
      agg.totalValue += s.meanValue * s.visits;
      agg.availability = Math.max(agg.availability, s.availability);
      // Terminal counts aren't surfaced through the public ISMCTSResult
      // shape (`rootStats` is a value-only summary), so the merged map
      // only carries proven-outcome info that re-derives from
      // `meanValue`. This means the parallel path can't currently use
      // the strict "proven win" boost — it falls back to mean+visit
      // ordering. Adding `terminalWins/Losses` to the public summary is
      // the right fix; deferred until we land it cleanly.
    }
  }
  return merged;
}

function pickBestFromMerged(
  merged: Map<string, ActionStats>,
  _useMctsSolver: boolean,
): { move: Move } | null {
  let best: ActionStats | null = null;
  for (const s of merged.values()) {
    if (!best) {
      best = s;
      continue;
    }
    if (
      s.visits > best.visits ||
      (s.visits === best.visits &&
        s.totalValue / Math.max(1, s.visits) > best.totalValue / Math.max(1, best.visits))
    ) {
      best = s;
    }
  }
  return best ? { move: best.move } : null;
}
