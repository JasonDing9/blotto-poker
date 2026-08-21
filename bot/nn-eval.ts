/**
 * Runtime inference for the value+policy network.
 *
 * Loads the JSON bundle produced by `bot/training/export.py` and runs
 * a hand-coded forward pass: Linear → LayerNorm → ReLU (×3 trunk) →
 * value head (Linear → ReLU → Linear → tanh) and policy head (Linear →
 * ReLU → Linear → masked softmax). All math uses Float32Array for
 * cache-friendly access; we deliberately don't pull in any JS-side ML
 * framework — the model is small enough (~270K params, ~270K MAC ops
 * per forward pass) that even pure-TS arithmetic completes in tens of
 * microseconds.
 *
 * Architecture must mirror `bot/training/model.py:BlottoNet` exactly:
 *
 *   trunk   x → fc1 → ln1 → relu → fc2 → ln2 → relu → fc3 → ln3 → relu
 *   value   trunk → Linear(hidden, head_hidden) → relu → Linear(head_hidden, 1) → tanh
 *   policy  trunk → Linear(hidden, head_hidden) → relu → Linear(head_hidden, 267)
 *
 * Weight tensor names in the bundle follow PyTorch's module-state-dict
 * convention (e.g. `value_head.0.weight` for the first Linear inside
 * the value head's `nn.Sequential`). The loader validates that every
 * expected tensor is present and has the right shape; mismatches throw
 * loudly rather than corrupting downstream inference.
 *
 * Concurrency / state: a `BlottoNN` instance is purely functional — the
 * weights are immutable and `evaluate(...)` allocates fresh output
 * buffers, so a single instance can be safely shared across all bot
 * sessions in the process. (We keep one instance per process anyway,
 * since the JSON parse cost dominates the load.)
 */

import type { Card, GameState, PlayerId } from '../game/types.ts';
import { type Move, moveKey } from './moves.ts';
import {
  ACTION_DIM,
  ACTION_DIM_REGISTRY,
  encodeStateForNN,
  inputDimFor,
  moveToActionIndex,
} from './nn-encode.ts';

export interface BlottoNNBundle {
  format_version: number;
  variant: string;
  input_dim: number;
  action_dim: number;
  hidden: number;
  head_hidden: number;
  trained_at_epoch?: number | null;
  val_loss?: number;
  weights: Record<string, number[] | number[][]>;
}

export interface NNEvalResult {
  /** Predicted game value from the seat-to-move's POV in [-1, +1].
   *  +1 = certain win, -1 = certain loss, 0 = even. */
  value: number;
  /** Predicted policy prior over the 267-dim action space. Already
   *  softmax-normalized over the legal actions only — illegal positions
   *  are 0. Indexed by `moveToActionIndex(move)`. */
  policy: Float32Array;
}

const EXPECTED_LAYERS = [
  'fc1.weight', 'fc1.bias',
  'ln1.weight', 'ln1.bias',
  'fc2.weight', 'fc2.bias',
  'ln2.weight', 'ln2.bias',
  'fc3.weight', 'fc3.bias',
  'ln3.weight', 'ln3.bias',
  'value_head.0.weight', 'value_head.0.bias',
  'value_head.2.weight', 'value_head.2.bias',
  'policy_head.0.weight', 'policy_head.0.bias',
  'policy_head.2.weight', 'policy_head.2.bias',
];

/** Materialized weights — Float32Arrays in row-major order, sized to
 *  whatever the bundle declares. Accessed millions of times during a
 *  bot session, so we pre-flatten matrices once at load time rather
 *  than indexing through nested arrays at every call. */
interface MaterializedWeights {
  fc1W: Float32Array; fc1B: Float32Array;
  ln1G: Float32Array; ln1B: Float32Array;
  fc2W: Float32Array; fc2B: Float32Array;
  ln2G: Float32Array; ln2B: Float32Array;
  fc3W: Float32Array; fc3B: Float32Array;
  ln3G: Float32Array; ln3B: Float32Array;
  vh0W: Float32Array; vh0B: Float32Array;
  vh2W: Float32Array; vh2B: Float32Array;
  ph0W: Float32Array; ph0B: Float32Array;
  ph2W: Float32Array; ph2B: Float32Array;
}

export class BlottoNN {
  readonly variant: string;
  readonly inputDim: number;
  readonly hidden: number;
  readonly headHidden: number;
  readonly actionDim: number;
  /** Diagnostic — exposed so callers can log "loaded NN trained at
   *  epoch N with val_loss V" without re-reading the JSON. */
  readonly meta: { trainedAtEpoch?: number | null; valLoss?: number };
  private readonly w: MaterializedWeights;
  /** Reusable scratch buffers — single-threaded TS means we can avoid
   *  per-call allocation. Sized for one forward pass. */
  private readonly h1: Float32Array;
  private readonly h2: Float32Array;
  private readonly h3: Float32Array;
  private readonly vMid: Float32Array;
  private readonly pMid: Float32Array;

  constructor(bundle: BlottoNNBundle) {
    if (bundle.format_version !== 1) {
      throw new Error(
        `unsupported NN bundle format_version=${bundle.format_version} (expected 1)`,
      );
    }
    this.variant = bundle.variant;
    this.inputDim = bundle.input_dim;
    this.hidden = bundle.hidden;
    this.headHidden = bundle.head_hidden;
    this.actionDim = bundle.action_dim;
    this.meta = {
      trainedAtEpoch: bundle.trained_at_epoch ?? null,
      valLoss: bundle.val_loss,
    };

    const expectedInputDim = inputDimFor(this.variant);
    if (this.inputDim !== expectedInputDim) {
      throw new Error(
        `NN bundle input_dim=${this.inputDim} doesn't match variant ${this.variant} ` +
          `(expected ${expectedInputDim}). The encoder + bundle were built for ` +
          `different layouts; refusing to load to avoid silently corrupting ` +
          `inference outputs.`,
      );
    }
    const expectedActionDim = this.variant === 'category-registry' ? ACTION_DIM_REGISTRY : ACTION_DIM;
    if (this.actionDim !== expectedActionDim) {
      throw new Error(
        `NN bundle action_dim=${this.actionDim} doesn't match expected ${expectedActionDim} for variant ${this.variant}`,
      );
    }
    for (const name of EXPECTED_LAYERS) {
      if (!(name in bundle.weights)) {
        throw new Error(`NN bundle missing required tensor: ${name}`);
      }
    }

    const need2D = (name: string, rows: number, cols: number): Float32Array => {
      const t = bundle.weights[name];
      if (!Array.isArray(t) || !Array.isArray(t[0])) {
        throw new Error(`tensor ${name} must be 2D`);
      }
      const m = t as number[][];
      if (m.length !== rows || m[0].length !== cols) {
        throw new Error(
          `tensor ${name} has shape [${m.length}, ${m[0].length}], expected [${rows}, ${cols}]`,
        );
      }
      const out = new Float32Array(rows * cols);
      for (let r = 0; r < rows; r++) {
        const row = m[r];
        const base = r * cols;
        for (let c = 0; c < cols; c++) out[base + c] = row[c];
      }
      return out;
    };

    const need1D = (name: string, n: number): Float32Array => {
      const t = bundle.weights[name];
      if (!Array.isArray(t) || Array.isArray(t[0])) {
        throw new Error(`tensor ${name} must be 1D`);
      }
      const v = t as number[];
      if (v.length !== n) {
        throw new Error(`tensor ${name} has length ${v.length}, expected ${n}`);
      }
      return Float32Array.from(v);
    };

    const H = this.hidden;
    const HH = this.headHidden;
    const D = this.inputDim;
    this.w = {
      fc1W: need2D('fc1.weight', H, D), fc1B: need1D('fc1.bias', H),
      ln1G: need1D('ln1.weight', H),    ln1B: need1D('ln1.bias', H),
      fc2W: need2D('fc2.weight', H, H), fc2B: need1D('fc2.bias', H),
      ln2G: need1D('ln2.weight', H),    ln2B: need1D('ln2.bias', H),
      fc3W: need2D('fc3.weight', H, H), fc3B: need1D('fc3.bias', H),
      ln3G: need1D('ln3.weight', H),    ln3B: need1D('ln3.bias', H),
      vh0W: need2D('value_head.0.weight', HH, H), vh0B: need1D('value_head.0.bias', HH),
      vh2W: need2D('value_head.2.weight', 1, HH), vh2B: need1D('value_head.2.bias', 1),
      ph0W: need2D('policy_head.0.weight', HH, H), ph0B: need1D('policy_head.0.bias', HH),
      ph2W: need2D('policy_head.2.weight', this.actionDim, HH),
      ph2B: need1D('policy_head.2.bias', this.actionDim),
    };

    this.h1 = new Float32Array(H);
    this.h2 = new Float32Array(H);
    this.h3 = new Float32Array(H);
    this.vMid = new Float32Array(HH);
    this.pMid = new Float32Array(HH);
  }

  /** Forward pass on a single state. Returns the value scalar plus a
   *  policy distribution masked to the supplied legal-move set.
   *  `legalMoves` may be the actual move list or null to softmax over
   *  all 267 actions (the latter is mostly useful for parity tests). */
  evaluate(
    state: GameState,
    seat: PlayerId,
    knownInOpponentHand: readonly Card[],
    legalMoves: readonly Move[] | null,
  ): NNEvalResult {
    const x = encodeStateForNN(state, seat, knownInOpponentHand, this.variant);
    return this.forward(x, legalMoves);
  }

  /** Lower-level forward pass on a pre-encoded input vector. Exposed
   *  for tests + parity checks; production callers should prefer
   *  `evaluate(...)`. */
  forward(x: Float32Array, legalMoves: readonly Move[] | null): NNEvalResult {
    if (x.length !== this.inputDim) {
      throw new Error(
        `input vector has length ${x.length}, expected ${this.inputDim} for variant ${this.variant}`,
      );
    }

    const w = this.w;
    const H = this.hidden;
    const HH = this.headHidden;

    linearReluLN(x, w.fc1W, w.fc1B, w.ln1G, w.ln1B, this.h1, this.inputDim, H);
    linearReluLN(this.h1, w.fc2W, w.fc2B, w.ln2G, w.ln2B, this.h2, H, H);
    linearReluLN(this.h2, w.fc3W, w.fc3B, w.ln3G, w.ln3B, this.h3, H, H);

    matVecRelu(w.vh0W, this.h3, w.vh0B, this.vMid, HH, H);
    const vRaw = dotPlusBias(w.vh2W, this.vMid, w.vh2B, 0, HH);
    const value = Math.tanh(vRaw);

    matVecRelu(w.ph0W, this.h3, w.ph0B, this.pMid, HH, H);
    const AD = this.actionDim;
    const policy = new Float32Array(AD);
    for (let i = 0; i < AD; i++) {
      policy[i] = dotPlusBias(w.ph2W, this.pMid, w.ph2B, i, HH);
    }

    if (legalMoves !== null) {
      maskAndSoftmaxInPlace(policy, legalMoves, this.variant);
    } else {
      softmaxInPlace(policy);
    }

    return { value, policy };
  }

  /** Build a `moveKey → prior probability` map suitable for use as the
   *  PUCT prior at the root. Convenience wrapper that handles the
   *  argmax/softmax + key derivation in one step. */
  policyPriors(
    state: GameState,
    seat: PlayerId,
    knownInOpponentHand: readonly Card[],
    legalMoves: readonly Move[],
  ): Map<string, number> {
    const { policy } = this.evaluate(state, seat, knownInOpponentHand, legalMoves);
    const out = new Map<string, number>();
    for (const m of legalMoves) {
      out.set(moveKey(m), policy[moveToActionIndex(m, this.variant)]);
    }
    return out;
  }
}

// ---------------------------------------------------------------------------
// Forward-pass kernels
// ---------------------------------------------------------------------------

/** y = LN(W·x + b) followed by ReLU. Fused for cache locality:
 *  computing the linear-then-LN-then-ReLU as one pass keeps `y` hot
 *  in cache between the three sub-operations.
 *
 *  Weight matrix `W` is row-major [out, in] (PyTorch's
 *  `nn.Linear.weight` layout). Input `x` is `inDim`. Output `y` is
 *  `outDim` and gets overwritten. `gamma` and `beta` are LayerNorm
 *  parameters of length `outDim`. */
function linearReluLN(
  x: Float32Array,
  W: Float32Array,
  b: Float32Array,
  gamma: Float32Array,
  beta: Float32Array,
  y: Float32Array,
  inDim: number,
  outDim: number,
): void {
  // y = W·x + b
  for (let i = 0; i < outDim; i++) {
    const base = i * inDim;
    let s = b[i];
    for (let j = 0; j < inDim; j++) s += W[base + j] * x[j];
    y[i] = s;
  }

  // LayerNorm: normalize across the `outDim` features.
  let mean = 0;
  for (let i = 0; i < outDim; i++) mean += y[i];
  mean /= outDim;
  let varSum = 0;
  for (let i = 0; i < outDim; i++) {
    const d = y[i] - mean;
    varSum += d * d;
  }
  const variance = varSum / outDim;
  // PyTorch's nn.LayerNorm uses eps=1e-5 by default; mirror exactly.
  const invStd = 1 / Math.sqrt(variance + 1e-5);

  // Apply LN affine and ReLU in the same pass.
  for (let i = 0; i < outDim; i++) {
    const v = (y[i] - mean) * invStd * gamma[i] + beta[i];
    y[i] = v > 0 ? v : 0;
  }
}

/** y = ReLU(W·x + b). Used for the head bottlenecks (no LN). */
function matVecRelu(
  W: Float32Array,
  x: Float32Array,
  b: Float32Array,
  y: Float32Array,
  outDim: number,
  inDim: number,
): void {
  for (let i = 0; i < outDim; i++) {
    const base = i * inDim;
    let s = b[i];
    for (let j = 0; j < inDim; j++) s += W[base + j] * x[j];
    y[i] = s > 0 ? s : 0;
  }
}

/** Single output: dot(W[row], x) + b[row]. Used for the value head's
 *  output (one scalar) and for each policy logit. Inlining this in a
 *  loop is simpler than a full matmul when `outDim` varies. */
function dotPlusBias(
  W: Float32Array,
  x: Float32Array,
  b: Float32Array,
  row: number,
  inDim: number,
): number {
  const base = row * inDim;
  let s = b[row];
  for (let j = 0; j < inDim; j++) s += W[base + j] * x[j];
  return s;
}

/** In-place softmax over `logits`. */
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

/** In-place: zero out illegal indices (anything not corresponding to a
 *  move in `legalMoves`), softmax over the legal subset, leave illegal
 *  indices at 0. Equivalent to PyTorch's `masked_fill(~legal, -inf) →
 *  softmax`, but skips materializing a separate mask. */
function maskAndSoftmaxInPlace(logits: Float32Array, legalMoves: readonly Move[], variant: string = 'classic'): void {
  const legalIdx: number[] = [];
  for (const m of legalMoves) legalIdx.push(moveToActionIndex(m, variant));

  // Find max over the legal subset only.
  let max = -Infinity;
  for (const i of legalIdx) if (logits[i] > max) max = logits[i];

  // Zero everything first; then write softmax values into legal slots.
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

// ---------------------------------------------------------------------------
// Loaders
// ---------------------------------------------------------------------------

/** Validate a parsed JSON object as a `BlottoNNBundle`. Throws with a
 *  helpful message on schema violations rather than letting downstream
 *  load fail with a less obvious error. */
export function parseBundle(json: unknown): BlottoNNBundle {
  if (typeof json !== 'object' || json === null) {
    throw new Error('NN bundle must be a JSON object');
  }
  const o = json as Record<string, unknown>;
  for (const k of ['format_version', 'variant', 'input_dim', 'action_dim',
                   'hidden', 'head_hidden', 'weights']) {
    if (!(k in o)) throw new Error(`NN bundle missing field: ${k}`);
  }
  return o as unknown as BlottoNNBundle;
}

/** Browser/Node-agnostic loader: takes a string or already-parsed JSON
 *  and returns a ready-to-use `BlottoNN`. File I/O (fs / fetch) is the
 *  caller's responsibility — this keeps `nn-eval.ts` runtime-neutral
 *  (works in Vite-bundled browser code, Node workers, and tests). */
export function loadFromJson(text: string): BlottoNN {
  const parsed = parseBundle(JSON.parse(text));
  return new BlottoNN(parsed);
}
