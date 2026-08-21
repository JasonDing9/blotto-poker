import type { Card, GameState, PlayerId } from '../game/types.ts';
import { canClaimTower, applyClaim } from '../game/claim.ts';
import { applyMove, applyDraw } from '../game/engine.ts';
import { cloneStateForSim } from './sim.ts';

/**
 * Exact endgame solver via alpha-beta minimax with memoization.
 *
 * Triggered when both `deck.length === 0` and `faceUpCard === null` —
 * past that point the game is fully observable in this determinization
 * (each seat's hand is concrete, no random elements remain) so a
 * minimax search returns a definite ±1 / 0 value.
 *
 * Why such a tight threshold (`MAX_TOTAL_PLAYS_FOR_EXACT_SOLVE = 6`)?
 * The branching factor at each ply is up to 5 cards × 5 lanes = 25.
 * Even with α-β + transpositions, depths past ~6 plies blow up the
 * tree past the per-rollout time budget. The original design tried 12
 * and a single decision spent 30+ seconds inside the solver. We now
 * additionally enforce a hard wall-clock ceiling (`SOLVE_TIME_BUDGET_MS`)
 * and return `null` on timeout so callers can fall back to the
 * heuristic evaluator.
 *
 * The transposition table is keyed by a canonical string per state
 * (sorted hands + lane state + current player + phase). Two
 * permutations of the same position collapse to one entry, which
 * matters because Blotto Poker has many move-orderings that lead to
 * identical positions.
 */

/** Threshold: only solve when the total remaining plays across both
 *  players is at most this many. */
const MAX_TOTAL_PLAYS_FOR_EXACT_SOLVE = 6;

/** Hard wall-clock ceiling per solve invocation (ms). The solver runs
 *  inside an ISMCTS rollout, so we shouldn't spend more than a small
 *  fraction of the per-decision budget on any single leaf. */
const SOLVE_TIME_BUDGET_MS = 50;

class SolverTimeout extends Error {
  constructor() {
    super('endgame solver timeout');
  }
}

export function isEndgameSolvable(state: GameState): boolean {
  if (state.winner) return true;
  if (state.deck.length > 0) return false;
  if (state.faceUpCard !== null) return false;
  const total = state.players.P1.hand.length + state.players.P2.hand.length;
  return total <= MAX_TOTAL_PLAYS_FOR_EXACT_SOLVE;
}

/**
 * Returns the exact game-theoretic value of `state` from `rootSeat`'s
 * point of view: +1 (win), 0 (draw), -1 (loss). Returns `null` if the
 * solver hit its wall-clock ceiling — callers should fall back to the
 * heuristic evaluator in that case. The state is not mutated.
 */
export function solveEndgame(state: GameState, rootSeat: PlayerId): number | null {
  const memo = new Map<string, number>();
  const deadline = Date.now() + SOLVE_TIME_BUDGET_MS;
  try {
    return solve(state, rootSeat, -1, 1, memo, deadline);
  } catch (err) {
    if (err instanceof SolverTimeout) return null;
    throw err;
  }
}

function solve(
  state: GameState,
  rootSeat: PlayerId,
  alpha: number,
  beta: number,
  memo: Map<string, number>,
  deadline: number,
): number {
  // Cheap timeout check. We only need to consult Date.now once per node
  // (not per child) — the per-call overhead would otherwise dominate
  // the inner loop.
  if (Date.now() >= deadline) throw new SolverTimeout();

  if (state.winner) {
    if (state.winner === rootSeat) return 1;
    if (state.winner === 'Draw') return 0;
    return -1;
  }

  const key = stateKey(state);
  const hit = memo.get(key);
  if (hit !== undefined) return hit;

  const isMaxNode = state.currentPlayer === rootSeat;
  let best = isMaxNode ? -Infinity : Infinity;

  const seat = state.currentPlayer;
  const phase = state.phase;

  if (phase === 'play') {
    const hand = state.players[seat].hand;
    const seen = new Set<string>();
    for (let cIdx = 0; cIdx < hand.length; cIdx++) {
      const card = hand[cIdx];
      const cardKey = `${card.suit}-${card.rank}`;
      if (seen.has(cardKey)) continue;
      seen.add(cardKey);
      for (const lane of state.lanes) {
        if (lane.sides[seat].cards.length >= 5) continue;
        const next = applyMove(state, {
          player: seat,
          cardIndexInHand: cIdx,
          laneId: lane.id,
        });
        const v = solve(next, rootSeat, alpha, beta, memo, deadline);
        if (isMaxNode) {
          if (v > best) best = v;
          if (best > alpha) alpha = best;
        } else {
          if (v < best) best = v;
          if (best < beta) beta = best;
        }
        if (alpha >= beta) {
          memo.set(key, best);
          return best;
        }
      }
    }
    for (const lane of state.lanes) {
      if (lane.owner !== 'None') continue;
      const can = canClaimTower(state, seat, lane.id);
      if (!can.canClaim) continue;
      const next = applyClaim(state, {
        player: seat,
        laneId: lane.id,
        cardsToReveal: can.cardsToReveal,
      });
      const v = solve(next, rootSeat, alpha, beta, memo, deadline);
      if (isMaxNode) {
        if (v > best) best = v;
        if (best > alpha) alpha = best;
      } else {
        if (v < best) best = v;
        if (best < beta) beta = best;
      }
      if (alpha >= beta) {
        memo.set(key, best);
        return best;
      }
    }
  } else if (phase === 'draw') {
    if (state.faceUpCard) {
      const next = applyDraw(state, { source: 'faceUp', player: seat });
      best = solve(next, rootSeat, alpha, beta, memo, deadline);
    } else if (state.deck.length > 0) {
      const next = applyDraw(state, { source: 'deck', player: seat });
      best = solve(next, rootSeat, alpha, beta, memo, deadline);
    }
  }

  if (best === -Infinity || best === Infinity) {
    best = 0;
  }

  memo.set(key, best);
  return best;
}

/**
 * Canonical hash of a state for the transposition table. Hands are
 * sorted (order in hand doesn't matter for outcome). Lane sides are
 * left in card-played order (it does matter — `completedAtTurn`
 * tie-breaks lane ownership) but the lane list itself is in fixed id
 * order. Phase + current player are part of the key.
 */
function stateKey(state: GameState): string {
  const handStr = (h: Card[]) => h.map(cardKey).sort().join(',');
  const laneStr = state.lanes
    .map((l) => {
      const owner = l.owner;
      const p1 = l.sides.P1.cards.map(cardKey).join('+');
      const p2 = l.sides.P2.cards.map(cardKey).join('+');
      const t1 = l.sides.P1.completedAtTurn ?? '';
      const t2 = l.sides.P2.completedAtTurn ?? '';
      return `${l.id}:${owner}:${p1}@${t1}|${p2}@${t2}`;
    })
    .join(';');
  return [
    state.phase,
    state.currentPlayer,
    handStr(state.players.P1.hand),
    handStr(state.players.P2.hand),
    laneStr,
  ].join('#');
}

function cardKey(c: Card): string {
  return `${c.suit[0]}${c.rank}`;
}

/**
 * Sugar: solve the endgame and return both the value and the best
 * action for `rootSeat` to take from this state. Used by ISMCTS to
 * shortcut its rollout when the position is solvable. Mutates a
 * cloned state internally; the caller's state is unchanged.
 */
export function bestActionAtEndgame(
  state: GameState,
  rootSeat: PlayerId,
): { value: number | null } {
  const cloned = cloneStateForSim(state);
  const value = solveEndgame(cloned, rootSeat);
  return { value };
}
