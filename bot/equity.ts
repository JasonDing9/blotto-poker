import type { Card } from '../game/types.ts';
import { compareHandsFast as compareHands } from './hand-eval-fast.ts';

/** Estimate P(my 5-card hand beats opponent's 5-card hand) when both sides
 *  fill the remaining slots from the same shared pool of unseen cards.
 *
 *  This is the workhorse for per-lane scoring: given what each side already
 *  has on the tower and the cards still in play, how likely is *my* side to
 *  win this lane if it goes to showdown?
 *
 *  - `mySide`, `oppSide`: cards already placed on the tower (each ≤ 5).
 *  - `pool`:               cards available for either side to draw from.
 *  - `samples`:            Monte Carlo iterations.
 *  - `rng`:                injectable for deterministic tests / replay.
 *
 *  Returns a value in [0, 1] where 1 means "I always win," 0.5 means "even,"
 *  and ties contribute 0.5 by convention so the function is centered.
 */
export function estimateSideEquity(
  mySide: Card[],
  oppSide: Card[],
  pool: Card[],
  samples: number,
  rng: () => number = Math.random,
): number {
  const myNeeded = 5 - mySide.length;
  const oppNeeded = 5 - oppSide.length;

  if (myNeeded === 0 && oppNeeded === 0) {
    const cmp = compareHands(mySide, oppSide);
    if (cmp > 0) return 1;
    if (cmp < 0) return 0;
    return 0.5;
  }

  if (pool.length < myNeeded + oppNeeded) {
    // Not enough cards left to fill both sides. Fall back to scoring
    // whatever we have, treating short hands as "high card" placeholders;
    // this branch should be rare in practice (it implies near-deck-out).
    return shortHandFallback(mySide, oppSide);
  }

  let wins = 0;
  let ties = 0;
  for (let i = 0; i < samples; i++) {
    const drawn = sampleWithoutReplacement(pool, myNeeded + oppNeeded, rng);
    const myFill = drawn.slice(0, myNeeded);
    const oppFill = drawn.slice(myNeeded, myNeeded + oppNeeded);
    const cmp = compareHands([...mySide, ...myFill], [...oppSide, ...oppFill]);
    if (cmp > 0) wins++;
    else if (cmp === 0) ties++;
  }
  return (wins + ties * 0.5) / samples;
}

/** Estimate marginal equity gain from adding a single card to my side.
 *
 *  Uses **Common Random Numbers** (CRN): the "before" and "after"
 *  evaluations share the same sequence of random fills, so per-sample
 *  noise cancels in the subtraction. This is critical at the small
 *  sample counts the rollout policy uses (6-16 per evaluation) — with
 *  independent sampling each side has ~0.2 stdev and the *difference*
 *  has ~0.28 stdev, which can easily mask a +0.3 signal (e.g. drawing
 *  the third 5 to complete trips on a tower with a pair already
 *  played). With CRN the noise is highly correlated and cancels, so
 *  the same 6 samples can detect signals as small as ~0.05.
 *
 *  Tiny bias note: in the true "before" scenario the played `card` is
 *  still in the pool and could be randomly drawn into either side. We
 *  exclude it from both pools to keep the random fills identical
 *  between the two scenarios. The bias is at most 1/|pool| per slot
 *  (~3% on a 30-card pool) and is dwarfed by the variance reduction.
 */
export function deltaEquity(
  mySide: Card[],
  oppSide: Card[],
  card: Card,
  pool: Card[],
  samples: number,
  rng: () => number = Math.random,
): number {
  const myNeededBefore = 5 - mySide.length;
  const oppNeeded = 5 - oppSide.length;
  if (myNeededBefore === 0) return 0;

  const reducedPool = pool.filter(
    (c) => !(c.suit === card.suit && c.rank === card.rank),
  );
  const drawCount = myNeededBefore + oppNeeded;

  if (reducedPool.length < drawCount) {
    // Not enough cards to fill both sides under either scenario; fall
    // back to the unconditioned estimator on each side.
    const before = estimateSideEquity(mySide, oppSide, pool, samples, rng);
    const after = estimateSideEquity(
      [...mySide, card],
      oppSide,
      reducedPool,
      samples,
      rng,
    );
    return after - before;
  }

  let totalDelta = 0;
  for (let i = 0; i < samples; i++) {
    const drawn = sampleWithoutReplacement(reducedPool, drawCount, rng);
    const oppFill = drawn.slice(myNeededBefore, drawCount);

    // Before: my side fills entirely from the random sample.
    const myFillBefore = drawn.slice(0, myNeededBefore);
    const beforeCmp = compareHands(
      [...mySide, ...myFillBefore],
      [...oppSide, ...oppFill],
    );
    const beforeWin = beforeCmp > 0 ? 1 : beforeCmp === 0 ? 0.5 : 0;

    // After: my side has `card` + one fewer random fill. Opponent gets
    // exactly the same fill — that's the CRN.
    const myFillAfter = drawn.slice(0, myNeededBefore - 1);
    const afterCmp = compareHands(
      [...mySide, card, ...myFillAfter],
      [...oppSide, ...oppFill],
    );
    const afterWin = afterCmp > 0 ? 1 : afterCmp === 0 ? 0.5 : 0;

    totalDelta += afterWin - beforeWin;
  }
  return totalDelta / samples;
}

function sampleWithoutReplacement<T>(
  source: T[],
  k: number,
  rng: () => number,
): T[] {
  // Partial Fisher-Yates: O(k) swaps over a copy of the source, with no
  // need to shuffle the entire array.
  const arr = source.slice();
  const n = arr.length;
  const taken: T[] = [];
  for (let i = 0; i < k && i < n; i++) {
    const j = i + Math.floor(rng() * (n - i));
    [arr[i], arr[j]] = [arr[j], arr[i]];
    taken.push(arr[i]);
  }
  return taken;
}

function shortHandFallback(mySide: Card[], oppSide: Card[]): number {
  const myMax = mySide.reduce((m, c) => Math.max(m, c.rank), 0);
  const oppMax = oppSide.reduce((m, c) => Math.max(m, c.rank), 0);
  if (myMax > oppMax) return 0.65;
  if (myMax < oppMax) return 0.35;
  return 0.5;
}
