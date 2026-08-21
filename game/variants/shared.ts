/**
 * Combinatorial / lock-check helpers shared across claim variants.
 *
 * These all live here (rather than in any single variant module)
 * because both the classic and category-registry rulesets — and any
 * future variant that uses poker-style worst-case-vs-best-case lock
 * checks — call into the same primitives:
 *
 *   - `subtractCardSet`: pool subtraction (deck minus visible cards)
 *   - `combinations`: enumerate k-subsets for tower-fill / hand-reveal
 *     branching
 *   - `canOpponentBeatHand`: tight upper-bound test for "could the
 *     opponent's open slots produce a hand that beats `target`?",
 *     branched per poker category to avoid full enumeration
 *   - `computeWorstScore`: tight lower-bound score for "what's the
 *     worst hand my own tower could resolve to?"
 *
 * Variants compose these with their own claim threshold logic. The
 * registry variant in particular reuses `canOpponentBeatHand` against
 * a *bounded* opponent best-case (capped by their burned categories).
 */
import type { Card, Suit, Rank, ClaimResult } from '../types.ts';
import { evaluateHand, compareScores } from '../hand-eval.ts';

function cardMatch(a: Card, b: Card): boolean {
  return a.suit === b.suit && a.rank === b.rank;
}

export const NO_CLAIM: ClaimResult = {
  canClaim: false,
  needsReveal: false,
  cardsToReveal: [],
};

export function subtractCardSet(from: Card[], toRemove: Card[]): Card[] {
  const copy = from.slice();
  for (const r of toRemove) {
    const i = copy.findIndex((c) => cardMatch(c, r));
    if (i >= 0) copy.splice(i, 1);
  }
  return copy;
}

export function combinations<T>(arr: T[], k: number): T[][] {
  if (k === 0) return [[]];
  if (k > arr.length) return [];
  const result: T[][] = [];
  for (let i = 0; i <= arr.length - k; i++) {
    const rest = combinations(arr.slice(i + 1), k - 1);
    for (const r of rest) result.push([arr[i], ...r]);
  }
  return result;
}

/**
 * Returns true iff some completion of `opponentFixed` (with `opponentSlots`
 * cards drawn from `pool`) produces a hand whose score is strictly greater
 * than `targetScore`.
 *
 * Branches per poker category (highest to lowest) and short-circuits the
 * moment a beating hand is found. Avoids the cost of enumerating every
 * `C(|pool|, opponentSlots)` completion.
 */
export function canOpponentBeatHand(
  targetScore: number[],
  opponentFixed: Card[],
  opponentSlots: number,
  pool: Card[],
): boolean {
  if (opponentSlots === 0) {
    return (
      opponentFixed.length === 5 &&
      compareScores(evaluateHand(opponentFixed).score, targetScore) > 0
    );
  }

  const F = opponentFixed;
  const k = opponentSlots;
  const targetCat = targetScore[0];

  const fRankCount: Partial<Record<Rank, number>> = {};
  for (const c of F) fRankCount[c.rank] = (fRankCount[c.rank] ?? 0) + 1;

  const pRankCount: Partial<Record<Rank, number>> = {};
  const pSuitRanks: Record<string, Rank[]> = {};
  const poolSet = new Set<string>();
  for (const c of pool) {
    pRankCount[c.rank] = (pRankCount[c.rank] ?? 0) + 1;
    if (!pSuitRanks[c.suit]) pSuitRanks[c.suit] = [];
    pSuitRanks[c.suit].push(c.rank);
    poolSet.add(`${c.suit}-${c.rank}`);
  }

  const SUITS: Suit[] = ['Clubs', 'Diamonds', 'Hearts', 'Spades'];
  const RANKS: Rank[] = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];

  for (const s of SUITS) {
    if (pSuitRanks[s]) pSuitRanks[s].sort((a, b) => b - a);
    else pSuitRanks[s] = [];
  }

  function canFormExact(required: Card[]): boolean {
    for (const fc of F) {
      if (!required.some((rc) => rc.suit === fc.suit && rc.rank === fc.rank)) return false;
    }
    const missing = required.filter(
      (rc) => !F.some((fc) => fc.suit === rc.suit && fc.rank === rc.rank),
    );
    return missing.length === k && missing.every((mc) => poolSet.has(`${mc.suit}-${mc.rank}`));
  }

  if (targetCat < 10) {
    for (const s of SUITS) {
      if (canFormExact(([10, 11, 12, 13, 14] as Rank[]).map((r) => ({ suit: s, rank: r }))))
        return true;
    }
  }

  if (targetCat <= 9) {
    for (let h = 13; h >= 5; h--) {
      for (const s of SUITS) {
        const sfRanks: Rank[] =
          h === 5
            ? ([14, 2, 3, 4, 5] as Rank[])
            : Array.from({ length: 5 }, (_, i) => (h - 4 + i) as Rank);
        if (canFormExact(sfRanks.map((r) => ({ suit: s, rank: r })))) {
          if (targetCat < 9) return true;
          if (compareScores([9, h], targetScore) > 0) return true;
        }
      }
    }
  }

  if (targetCat <= 8) {
    for (let ri = RANKS.length - 1; ri >= 0; ri--) {
      const r = RANKS[ri];
      const cr = fRankCount[r] ?? 0;
      const pr = pRankCount[r] ?? 0;
      const n = F.length - cr;
      if (n > 1 || cr + pr < 4 || 4 - cr > k) continue;

      let bestKicker: Rank | null = null;
      if (n === 1) {
        bestKicker = F.find((c) => c.rank !== r)!.rank;
      } else {
        for (let ki = RANKS.length - 1; ki >= 0; ki--) {
          if (RANKS[ki] !== r && (pRankCount[RANKS[ki]] ?? 0) > 0) {
            bestKicker = RANKS[ki];
            break;
          }
        }
      }
      if (bestKicker === null) continue;
      if (targetCat < 8) return true;
      if (compareScores([8, r, bestKicker], targetScore) > 0) return true;
    }
  }

  if (targetCat <= 7) {
    for (let ri = RANKS.length - 1; ri >= 0; ri--) {
      for (let si = RANKS.length - 1; si >= 0; si--) {
        if (ri === si) continue;
        const r = RANKS[ri],
          s = RANKS[si];
        const cr = fRankCount[r] ?? 0,
          cs = fRankCount[s] ?? 0;
        if (F.length - cr - cs > 0) continue;
        if (3 - cr < 0 || 2 - cs < 0) continue;
        if ((pRankCount[r] ?? 0) < 3 - cr || (pRankCount[s] ?? 0) < 2 - cs) continue;
        if (targetCat < 7) return true;
        if (compareScores([7, r, s], targetScore) > 0) return true;
      }
    }
  }

  if (targetCat <= 6) {
    for (const s of SUITS) {
      if (!F.every((c) => c.suit === s)) continue;
      const available = pSuitRanks[s];
      if (available.length < k) continue;
      const flushRanks = [...F.map((c) => c.rank), ...available.slice(0, k)].sort(
        (a, b) => b - a,
      );
      if (targetCat < 6) return true;
      if (compareScores([6, ...flushRanks], targetScore) > 0) return true;
    }
  }

  if (targetCat <= 5) {
    const fRanks = F.map((c) => c.rank);
    const fRankSet = new Set<number>(fRanks);
    if (fRankSet.size === F.length) {
      for (let h = 14; h >= 5; h--) {
        const reqRanks: Set<number> =
          h === 5
            ? new Set([14, 2, 3, 4, 5])
            : new Set(Array.from({ length: 5 }, (_, i) => h - 4 + i));
        if (!fRanks.every((r) => reqRanks.has(r))) continue;
        const missing = [...reqRanks].filter((r) => !fRankSet.has(r));
        if (missing.length !== k) continue;
        if (!missing.every((r) => (pRankCount[r as Rank] ?? 0) > 0)) continue;
        if (targetCat < 5) return true;
        if (compareScores([5, h], targetScore) > 0) return true;
      }
    }
  }

  if (targetCat <= 4) {
    for (let ri = RANKS.length - 1; ri >= 0; ri--) {
      const r = RANKS[ri];
      const cr = fRankCount[r] ?? 0;
      if (cr > 3 || cr + (pRankCount[r] ?? 0) < 3 || 3 - cr > k) continue;
      const nonRF = F.filter((c) => c.rank !== r);
      if (nonRF.length > 2) continue;
      const nonRRanks = nonRF.map((c) => c.rank);
      if (new Set(nonRRanks).size !== nonRRanks.length) continue;

      const needed = 2 - nonRF.length;
      const exclude = new Set<number>([r, ...nonRRanks]);
      const poolKickers: Rank[] = [];
      for (let ki = RANKS.length - 1; ki >= 0; ki--) {
        const kr = RANKS[ki];
        if (!exclude.has(kr) && (pRankCount[kr] ?? 0) > 0) {
          poolKickers.push(kr);
          exclude.add(kr);
          if (poolKickers.length >= needed) break;
        }
      }
      if (poolKickers.length < needed) continue;

      const kickers = [...nonRRanks, ...poolKickers].sort((a, b) => b - a);
      if (targetCat < 4) return true;
      if (compareScores([4, r, ...kickers], targetScore) > 0) return true;
    }
  }

  if (targetCat <= 3) {
    for (let ri = RANKS.length - 1; ri >= 0; ri--) {
      for (let si = ri - 1; si >= 0; si--) {
        const r = RANKS[ri],
          s = RANKS[si];
        const cr = fRankCount[r] ?? 0,
          cs = fRankCount[s] ?? 0;
        const nOther = F.length - cr - cs;
        if (nOther > 1 || nOther < 0) continue;
        if (cr > 2 || cs > 2 || 2 - cr < 0 || 2 - cs < 0) continue;
        if ((pRankCount[r] ?? 0) < 2 - cr || (pRankCount[s] ?? 0) < 2 - cs) continue;

        let kicker: Rank | null = null;
        if (nOther === 1) {
          kicker = F.find((c) => c.rank !== r && c.rank !== s)!.rank;
        } else {
          for (let ki = RANKS.length - 1; ki >= 0; ki--) {
            if (RANKS[ki] !== r && RANKS[ki] !== s && (pRankCount[RANKS[ki]] ?? 0) > 0) {
              kicker = RANKS[ki];
              break;
            }
          }
        }
        if (kicker === null) continue;
        if (targetCat < 3) return true;
        if (compareScores([3, r, s, kicker], targetScore) > 0) return true;
      }
    }
  }

  if (targetCat <= 2) {
    for (let ri = RANKS.length - 1; ri >= 0; ri--) {
      const r = RANKS[ri];
      const cr = fRankCount[r] ?? 0;
      if (cr + (pRankCount[r] ?? 0) < 2 || 2 - cr > k) continue;
      const nonRF = F.filter((c) => c.rank !== r);
      if (nonRF.length > 3) continue;
      const nonRRanks = nonRF.map((c) => c.rank);
      if (new Set(nonRRanks).size !== nonRRanks.length) continue;

      const needed = 3 - nonRF.length;
      const exclude = new Set<number>([r, ...nonRRanks]);
      const poolKickers: Rank[] = [];
      for (let ki = RANKS.length - 1; ki >= 0; ki--) {
        const kr = RANKS[ki];
        if (!exclude.has(kr) && (pRankCount[kr] ?? 0) > 0) {
          poolKickers.push(kr);
          exclude.add(kr);
          if (poolKickers.length >= needed) break;
        }
      }
      if (poolKickers.length < needed) continue;

      const kickers = [...nonRRanks, ...poolKickers].sort((a, b) => b - a);
      if (targetCat < 2) return true;
      if (compareScores([2, r, ...kickers], targetScore) > 0) return true;
    }
  }

  if (targetCat <= 1) {
    const usedRanks = new Set<Rank>(F.map((c) => c.rank));
    const allRanks: Rank[] = [...F.map((c) => c.rank)];
    for (let ki = RANKS.length - 1; ki >= 0 && allRanks.length < 5; ki--) {
      const kr = RANKS[ki];
      if (!usedRanks.has(kr) && (pRankCount[kr] ?? 0) > 0) {
        allRanks.push(kr);
        usedRanks.add(kr);
      }
    }
    if (allRanks.length >= 5) {
      allRanks.sort((a, b) => b - a);
      if (compareScores([1, ...allRanks.slice(0, 5)], targetScore) > 0) return true;
    }
  }

  return false;
}

/**
 * Lower-bound score: the lowest-scoring 5-card hand achievable by
 * completing `towerCards` with `kMe` cards drawn from `pool`. Returns
 * `null` if no completion is possible (e.g. pool too small). Used to
 * answer "even in my worst-case fill, what's the floor of my hand?"
 */
export function computeWorstScore(
  towerCards: Card[],
  pool: Card[],
  kMe: number,
): number[] | null {
  if (kMe === 0) return evaluateHand(towerCards).score;
  const fillCombs = combinations(pool, kMe);
  let worstScore: number[] | null = null;
  for (const fill of fillCombs) {
    const ev = evaluateHand([...towerCards, ...fill]);
    if (worstScore === null || compareScores(ev.score, worstScore) < 0) {
      worstScore = ev.score;
    }
  }
  return worstScore;
}
