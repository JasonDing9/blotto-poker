/**
 * Unified async interface for the value+policy network, with adapters
 * for both inference backends:
 *
 *   - `BlottoNN`     — pure-TypeScript forward pass (sync internally)
 *   - `BlottoNNOrt`  — onnxruntime-node (genuinely async, ~10x faster)
 *
 * MCTS only ever sees `INNBackend`, so a search loop written once works
 * with either backend. The pure-TS path's "async" cost is just a
 * microtask trip per call (~100-200 ns) — negligible against the
 * thousands of µs the iteration spends elsewhere.
 *
 * The reason we centralize the interface here (rather than letting
 * MCTS branch on `instanceof`) is that `bot/nn-eval-ort.ts` is
 * dynamically imported only on demand — code that never reaches the
 * ORT path mustn't drag the package into the bundle. Defining the
 * shared shape in this file keeps `ismcts.ts` free of any direct ORT
 * import while still exposing a single static type.
 */

import type { Card, GameState, PlayerId } from '../game/types.ts';
import type { Move } from './moves.ts';
import { BlottoNN, type NNEvalResult } from './nn-eval.ts';

export type { NNEvalResult } from './nn-eval.ts';

/** Backend-agnostic NN inference contract. All methods are async so
 *  MCTS can `await` uniformly; the pure-TS adapter resolves
 *  immediately, ORT genuinely defers. */
export interface INNBackend {
  /** Variant the model was trained for ('classic', 'category-registry').
   *  MCTS refuses to use a backend whose variant doesn't match the
   *  game's variant — see `runISMCTSFromRoot`. */
  readonly variant: string;
  readonly inputDim: number;
  readonly actionDim: number;
  /** Diagnostic — exposed for logging "loaded model trained at epoch N
   *  with val_loss V" without re-reading the source file. */
  readonly meta: { trainedAtEpoch?: number | null; valLoss?: number };

  evaluate(
    state: GameState,
    seat: PlayerId,
    knownInOpponentHand: readonly Card[],
    legalMoves: readonly Move[] | null,
  ): Promise<NNEvalResult>;

  forward(x: Float32Array, legalMoves: readonly Move[] | null): Promise<NNEvalResult>;

  policyPriors(
    state: GameState,
    seat: PlayerId,
    knownInOpponentHand: readonly Card[],
    legalMoves: readonly Move[],
  ): Promise<Map<string, number>>;

  /** Optional teardown for backends with native handles (ORT). Pure-TS
   *  is GC-managed and a no-op. */
  dispose?(): Promise<void>;
}

/** Adapt a pure-TS BlottoNN into an INNBackend. The wrapper just
 *  promotes the synchronous return values to resolved Promises so the
 *  async MCTS code path can await uniformly. */
export function backendForBlottoNN(nn: BlottoNN): INNBackend {
  return {
    variant: nn.variant,
    inputDim: nn.inputDim,
    actionDim: nn.actionDim,
    meta: nn.meta,
    async evaluate(state, seat, knownInOpponentHand, legalMoves) {
      return nn.evaluate(state, seat, knownInOpponentHand, legalMoves);
    },
    async forward(x, legalMoves) {
      return nn.forward(x, legalMoves);
    },
    async policyPriors(state, seat, knownInOpponentHand, legalMoves) {
      return nn.policyPriors(state, seat, knownInOpponentHand, legalMoves);
    },
  };
}

/** Type guard so callers can detect whether an object satisfies the
 *  INNBackend contract (used in tournament-worker for runtime
 *  validation of dynamically loaded backends). */
export function isNNBackend(x: unknown): x is INNBackend {
  if (typeof x !== 'object' || x === null) return false;
  const o = x as Record<string, unknown>;
  return (
    typeof o.variant === 'string' &&
    typeof o.inputDim === 'number' &&
    typeof o.evaluate === 'function' &&
    typeof o.forward === 'function' &&
    typeof o.policyPriors === 'function'
  );
}
