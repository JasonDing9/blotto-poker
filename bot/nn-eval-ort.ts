/**
 * ONNX-Runtime-backed inference for the value+policy network.
 *
 * This is an alternative to the pure-TS forward pass in
 * `bot/nn-eval.ts`. Same architecture, same logical I/O — but the
 * forward pass runs through an ONNX graph executed by
 * `onnxruntime-node` (and, in the future, `onnxruntime-web` for
 * browser bundles). On a typical CPU we measured:
 *
 *   pure JS (nn-eval.ts):       ~415 µs / call
 *   onnxruntime-node (native):  ~ 44 µs / call   (~10x speedup)
 *   onnxruntime-web (WASM):     ~ 68 µs / call   (~6x speedup)
 *
 * The ORT path is async — `InferenceSession.run()` returns a Promise.
 * MCTS now awaits backend calls uniformly via the `INNBackend`
 * interface (see `bot/nn-backend.ts`), so this backend is plug-in
 * compatible with the in-tree search loop. Pure-TS resolves
 * immediately; ORT genuinely defers.
 *
 * Usage (Node):
 *
 *   const nn = await loadOrtFromPath('bot/data/models/gen0/model.onnx');
 *   const { value, policy } = await nn.evaluate(state, seat, [], legalMoves);
 *
 * Metadata is read from the ONNX file's `metadata_props` (written by
 * `bot/training/export.py`). If those props are missing, you can pass
 * an explicit `meta` object to the loader.
 *
 * The ORT package is loaded via `await import(...)` so that browser
 * bundlers don't drag `onnxruntime-node` into the client build. Code
 * paths that don't reach `loadFromFile` never trigger the import.
 */

import type { Card, GameState, PlayerId } from '../game/types.ts';
import { type Move, moveKey } from './moves.ts';
import {
  ACTION_DIM,
  ACTION_DIM_REGISTRY,
  INPUT_DIM_BY_VARIANT,
  encodeStateForNN,
  moveToActionIndex,
} from './nn-encode.ts';
import type { NNEvalResult } from './nn-eval.ts';

// `import type` is erased at runtime — we only need the types here.
// The actual runtime module is loaded via dynamic `await import(...)`
// inside `loadFromFile`, which keeps the bundler from including it
// for code paths that never use the ORT backend.
import type * as OrtNode from 'onnxruntime-node';

/** Optional architecture/training info — none of these are required at
 *  inference time (the ONNX file describes everything we need to run
 *  it), but callers may supply them for diagnostic logging or to
 *  override the variant inferred from the input shape. */
export interface BlottoNNOrtMeta {
  variant?: string;
  hidden?: number;
  headHidden?: number;
  trainedAtEpoch?: number | null;
  valLoss?: number;
}

/** Cached ORT module so we don't pay the dynamic-import cost twice. */
let cachedOrt: typeof OrtNode | null = null;
async function loadOrtModule(): Promise<typeof OrtNode> {
  if (cachedOrt === null) {
    cachedOrt = (await import('onnxruntime-node')) as unknown as typeof OrtNode;
  }
  return cachedOrt;
}

/** Reverse-lookup: pick the variant name whose encoder produces the
 *  given input dimension. Used when no explicit variant is supplied —
 *  if a future variant happens to share an input_dim with classic,
 *  the caller MUST pass `meta.variant` to disambiguate. */
function variantFromInputDim(inputDim: number): string | null {
  for (const [name, dim] of Object.entries(INPUT_DIM_BY_VARIANT)) {
    if (dim === inputDim) return name;
  }
  return null;
}

export class BlottoNNOrt {
  readonly variant: string;
  readonly inputDim: number;
  readonly actionDim: number;
  readonly hidden: number | null;
  readonly headHidden: number | null;
  readonly meta: { trainedAtEpoch?: number | null; valLoss?: number };

  private readonly ort: typeof OrtNode;
  private readonly session: OrtNode.InferenceSession;
  private readonly inputName: string;
  private readonly valueOutputName: string;
  private readonly policyOutputName: string;

  private constructor(
    ort: typeof OrtNode,
    session: OrtNode.InferenceSession,
    inputDim: number,
    actionDim: number,
    meta: BlottoNNOrtMeta,
  ) {
    this.ort = ort;
    this.session = session;
    this.inputDim = inputDim;
    this.actionDim = actionDim;
    // `variant` defaults to the unique name in INPUT_DIM_BY_VARIANT
    // matching the inferred input_dim. Callers can override.
    const inferredVariant = meta.variant ?? variantFromInputDim(inputDim);
    if (!inferredVariant) {
      throw new Error(
        `cannot infer variant for input_dim=${inputDim} (no entry in INPUT_DIM_BY_VARIANT). ` +
          `Pass meta.variant explicitly to BlottoNNOrt.loadFromFile.`,
      );
    }
    this.variant = inferredVariant;
    this.hidden = meta.hidden ?? null;
    this.headHidden = meta.headHidden ?? null;
    this.meta = {
      trainedAtEpoch: meta.trainedAtEpoch ?? null,
      valLoss: meta.valLoss,
    };

    this.inputName = session.inputNames[0];
    this.valueOutputName = 'value';
    this.policyOutputName = 'policy';
  }

  /**
   * Load an ONNX file from disk. The model's input/output dimensions
   * are inferred from its tensor metadata; pass `meta` for diagnostic
   * fields like `variant`, `hidden`, etc. (only `variant` is needed
   * if two variants share an input_dim — currently they don't).
   *
   * Node-only: uses `onnxruntime-node` under the hood. For browser
   * use, write a sibling `nn-eval-ort-web.ts` that uses
   * `onnxruntime-web` — the inference logic in this class is
   * runtime-agnostic and could be split into a base class later.
   */
  static async loadFromFile(
    onnxPath: string,
    meta: BlottoNNOrtMeta = {},
  ): Promise<BlottoNNOrt> {
    const ort = await loadOrtModule();
    const session = await ort.InferenceSession.create(onnxPath, {
      executionProviders: ['cpu'],
      graphOptimizationLevel: 'all',
      // One thread per session — callers (tournament workers, datagen
      // workers) run many sessions in parallel and saturate cores at
      // the worker level. ORT's default of cpu_count threads/session
      // creates N_workers × N_cpus runnable threads and the scheduler
      // thrashes. Serial inference per worker is the right shape here.
      intraOpNumThreads: 1,
      interOpNumThreads: 1,
      executionMode: 'sequential',
    });
    return BlottoNNOrt.fromSession(ort, session, meta);
  }

  /** Build from a pre-created InferenceSession. Useful when callers
   *  want to share session creation logic (e.g. in browser code that
   *  loads weights from an ArrayBuffer rather than a file path). */
  private static fromSession(
    ort: typeof OrtNode,
    session: OrtNode.InferenceSession,
    meta: BlottoNNOrtMeta,
  ): BlottoNNOrt {
    if (session.inputNames.length !== 1) {
      throw new Error(
        `expected ONNX model to have exactly 1 input, got ${session.inputNames.length}`,
      );
    }
    if (!session.outputNames.includes('value') || !session.outputNames.includes('policy')) {
      throw new Error(
        `expected ONNX outputs named 'value' and 'policy', got [${session.outputNames.join(', ')}]`,
      );
    }

    // Pull input_dim and action_dim from the model's I/O metadata.
    // Different ORT versions place this on `session.inputMetadata`
    // (1.16+) or `session.handler.inputMetadata` (older). Try both.
    const inMeta = readIOMetadata(session, 'input');
    const outMeta = readIOMetadata(session, 'output');
    const inputEntry = inMeta.find((m) => m.name === session.inputNames[0]);
    const policyEntry = outMeta.find((m) => m.name === 'policy');
    if (!inputEntry || !policyEntry) {
      throw new Error('could not read input/output metadata from ORT session');
    }
    // Shape entries can be string (dynamic axis name) or number; we
    // expect [batchAxis, dim] for both.
    const inputDim = numericTail(inputEntry.shape);
    const actionDim = numericTail(policyEntry.shape);
    if (inputDim === null) {
      throw new Error(`could not determine input_dim from input shape ${inputEntry.shape}`);
    }
    if (actionDim === null) {
      throw new Error(`could not determine action_dim from policy shape ${policyEntry.shape}`);
    }
    const expectedActionDim = meta?.variant === 'category-registry' ? ACTION_DIM_REGISTRY : ACTION_DIM;
    if (actionDim !== expectedActionDim) {
      throw new Error(
        `ONNX policy output has dim ${actionDim}, expected ${expectedActionDim} for variant ${meta?.variant ?? 'classic'}`,
      );
    }

    return new BlottoNNOrt(ort, session, inputDim, actionDim, meta);
  }

  /** State -> {value, policy}. Mirrors `BlottoNN.evaluate`. */
  async evaluate(
    state: GameState,
    seat: PlayerId,
    knownInOpponentHand: readonly Card[],
    legalMoves: readonly Move[] | null,
  ): Promise<NNEvalResult> {
    const x = encodeStateForNN(state, seat, knownInOpponentHand, this.variant);
    return this.forward(x, legalMoves);
  }

  /** Lower-level forward pass on a pre-encoded input vector. */
  async forward(x: Float32Array, legalMoves: readonly Move[] | null): Promise<NNEvalResult> {
    if (x.length !== this.inputDim) {
      throw new Error(
        `input vector has length ${x.length}, expected ${this.inputDim} for variant ${this.variant}`,
      );
    }

    const tensor = new this.ort.Tensor('float32', x, [1, this.inputDim]);
    const outputs = await this.session.run({ [this.inputName]: tensor });
    const valueData = outputs[this.valueOutputName].data as Float32Array;
    const policyData = outputs[this.policyOutputName].data as Float32Array;

    const value = valueData[0];
    // Copy the policy logits into our own Float32Array so we can mutate
    // them in place without affecting ORT's internal buffers.
    const policy = new Float32Array(policyData);

    if (legalMoves !== null) {
      maskAndSoftmaxInPlace(policy, legalMoves, this.variant);
    } else {
      softmaxInPlace(policy);
    }

    return { value, policy };
  }

  /** Build a `moveKey -> prior probability` map. Mirrors `BlottoNN.policyPriors`. */
  async policyPriors(
    state: GameState,
    seat: PlayerId,
    knownInOpponentHand: readonly Card[],
    legalMoves: readonly Move[],
  ): Promise<Map<string, number>> {
    const { policy } = await this.evaluate(state, seat, knownInOpponentHand, legalMoves);
    const out = new Map<string, number>();
    for (const m of legalMoves) {
      out.set(moveKey(m), policy[moveToActionIndex(m, this.variant)]);
    }
    return out;
  }

  /** Release the underlying ORT session. Call before discarding the
   *  instance to free native memory eagerly (otherwise it's reclaimed
   *  on the next GC pass). */
  async dispose(): Promise<void> {
    await this.session.release();
  }
}

/** Convenience loader returning an `INNBackend`-shaped instance. The
 *  class itself already satisfies that contract structurally; this
 *  re-export gives callers a single import for either backend. */
export async function loadOrtFromPath(
  onnxPath: string,
  meta: BlottoNNOrtMeta = {},
): Promise<BlottoNNOrt> {
  return BlottoNNOrt.loadFromFile(onnxPath, meta);
}

// ---------------------------------------------------------------------------
// Tensor metadata reader: handles both modern (`session.inputMetadata`)
// and older (`session.handler.inputMetadata`) layouts. Returns an array of
// `{name, shape}` so the caller can match by name and read dims.
// ---------------------------------------------------------------------------

interface IOMetaEntry { readonly name: string; readonly shape: ReadonlyArray<string | number>; }

function readIOMetadata(session: OrtNode.InferenceSession, kind: 'input' | 'output'): IOMetaEntry[] {
  const anySession = session as unknown as Record<string, unknown>;
  const directKey = kind === 'input' ? 'inputMetadata' : 'outputMetadata';
  const direct = anySession[directKey];
  if (Array.isArray(direct)) return direct as IOMetaEntry[];

  // Fall back to the underlying handler. Earlier ort-node versions
  // (≤ 1.20) only exposed metadata on the napi-bound handler, not on
  // the JS InferenceSession wrapper.
  const handler = anySession['handler'] as Record<string, unknown> | undefined;
  if (handler) {
    const fromHandler = handler[directKey];
    if (Array.isArray(fromHandler)) return fromHandler as IOMetaEntry[];
  }
  return [];
}

/** Return the last numeric dim from a shape array, or null if no
 *  numeric entries exist (only dynamic-axis names). */
function numericTail(shape: ReadonlyArray<string | number>): number | null {
  for (let i = shape.length - 1; i >= 0; i--) {
    const v = shape[i];
    if (typeof v === 'number' && Number.isFinite(v) && v > 0) return v;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Local copies of the masking / softmax kernels from nn-eval.ts. Kept here
// so we don't introduce a public re-export from that module just for sharing
// — the kernels are tiny and isolated from the rest of the forward pass.
// ---------------------------------------------------------------------------

function softmaxInPlace(logits: Float32Array): void {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - max);
    logits[i] = e;
    sum += e;
  }
  const inv = sum > 0 ? 1 / sum : 0;
  for (let i = 0; i < logits.length; i++) logits[i] *= inv;
}

function maskAndSoftmaxInPlace(logits: Float32Array, legalMoves: readonly Move[], variant: string = 'classic'): void {
  const legalIdx: number[] = [];
  for (const m of legalMoves) legalIdx.push(moveToActionIndex(m, variant));

  let max = -Infinity;
  for (const i of legalIdx) if (logits[i] > max) max = logits[i];

  let sum = 0;
  const exps = new Float32Array(legalIdx.length);
  for (let k = 0; k < legalIdx.length; k++) {
    const e = Math.exp(logits[legalIdx[k]] - max);
    exps[k] = e;
    sum += e;
  }
  for (let i = 0; i < logits.length; i++) logits[i] = 0;
  if (sum > 0) {
    const inv = 1 / sum;
    for (let k = 0; k < legalIdx.length; k++) {
      logits[legalIdx[k]] = exps[k] * inv;
    }
  }
}
