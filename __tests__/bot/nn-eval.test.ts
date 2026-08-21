import { describe, expect, it } from 'vitest';
import {
  ACTION_DIM,
  BASE_STATE_DIM,
  moveToActionIndex,
} from '../../bot/nn-encode.ts';
import { BlottoNN, type BlottoNNBundle, loadFromJson } from '../../bot/nn-eval.ts';
import { createNewGame } from '../../game/engine.ts';
import { legalMoves } from '../../bot/moves.ts';

/**
 * Tests for the runtime NN inference module.
 *
 * Real trained weights live under `bot/data/models/...` and aren't
 * checked into the repo, so these tests construct synthetic bundles
 * with deterministic weights. We verify the runtime properties that
 * matter for production use:
 *
 *   1. Bundle parsing rejects mismatched dimensions / variant /
 *      missing tensors loudly rather than silently producing garbage.
 *   2. Forward pass returns a value in [-1, 1] (tanh range) and a
 *      properly normalized policy distribution (legal positions sum
 *      to 1, illegal positions are exactly 0).
 *   3. The masked softmax respects the legal-move list — no
 *      probability mass leaks to actions outside the supplied set.
 *   4. `policyPriors` returns a Map keyed by `moveKey(...)` exactly
 *      matching the input legal-move list, with probabilities that
 *      also sum to 1 (round-trip via the keying mechanism).
 *
 * The synthetic weights below are tiny (`hidden=8, head_hidden=4`) so
 * tests run in milliseconds. The forward-pass kernel is identical to
 * the production path — only the weight magnitudes differ.
 */

const TINY_HIDDEN = 8;
const TINY_HEAD_HIDDEN = 4;

/** Build a minimal `weights.json`-shaped bundle with a small hidden
 *  size. All weights are tiny constants — the goal is to exercise
 *  the forward-pass kernel and validation paths, not to test learned
 *  behaviour. */
function makeTinyBundle(opts?: {
  variant?: string;
  inputDim?: number;
}): BlottoNNBundle {
  const variant = opts?.variant ?? 'classic';
  const inputDim = opts?.inputDim ?? BASE_STATE_DIM;
  const H = TINY_HIDDEN;
  const HH = TINY_HEAD_HIDDEN;

  const fill2D = (rows: number, cols: number, v: number): number[][] =>
    Array.from({ length: rows }, () => Array.from({ length: cols }, () => v));
  const fill1D = (n: number, v: number): number[] =>
    Array.from({ length: n }, () => v);
  const ones1D = (n: number): number[] => fill1D(n, 1);
  const zeros1D = (n: number): number[] => fill1D(n, 0);

  return {
    format_version: 1,
    variant,
    input_dim: inputDim,
    action_dim: ACTION_DIM,
    hidden: H,
    head_hidden: HH,
    weights: {
      'fc1.weight': fill2D(H, inputDim, 0.01),
      'fc1.bias': fill1D(H, 0.1),
      'ln1.weight': ones1D(H),
      'ln1.bias': zeros1D(H),
      'fc2.weight': fill2D(H, H, 0.05),
      'fc2.bias': fill1D(H, 0.0),
      'ln2.weight': ones1D(H),
      'ln2.bias': zeros1D(H),
      'fc3.weight': fill2D(H, H, 0.1),
      'fc3.bias': fill1D(H, 0.0),
      'ln3.weight': ones1D(H),
      'ln3.bias': zeros1D(H),
      'value_head.0.weight': fill2D(HH, H, 0.1),
      'value_head.0.bias': fill1D(HH, 0.0),
      'value_head.2.weight': fill2D(1, HH, 0.1),
      'value_head.2.bias': fill1D(1, 0.0),
      'policy_head.0.weight': fill2D(HH, H, 0.1),
      'policy_head.0.bias': fill1D(HH, 0.0),
      // Vary policy head's last-layer weights so different actions get
      // different logits — otherwise softmax produces a uniform
      // distribution and the masking test loses signal.
      'policy_head.2.weight': Array.from({ length: ACTION_DIM }, (_, i) =>
        Array.from({ length: HH }, (_, j) => 0.05 + 0.001 * (i % 16) + 0.01 * j),
      ),
      'policy_head.2.bias': Array.from({ length: ACTION_DIM }, (_, i) => 0.001 * i),
    },
  };
}

describe('bot/nn-eval bundle validation', () => {
  it('loads a well-formed bundle', () => {
    const nn = new BlottoNN(makeTinyBundle());
    expect(nn.variant).toBe('classic');
    expect(nn.inputDim).toBe(BASE_STATE_DIM);
    expect(nn.hidden).toBe(TINY_HIDDEN);
    expect(nn.headHidden).toBe(TINY_HEAD_HIDDEN);
    expect(nn.actionDim).toBe(ACTION_DIM);
  });

  it('rejects an unsupported format_version', () => {
    const bundle = makeTinyBundle();
    bundle.format_version = 99;
    expect(() => new BlottoNN(bundle)).toThrow(/format_version=99/);
  });

  it('rejects when bundle input_dim does not match its variant', () => {
    const bundle = makeTinyBundle({ variant: 'classic', inputDim: 999 });
    expect(() => new BlottoNN(bundle)).toThrow(/input_dim=999/);
  });

  it('rejects when an expected tensor is missing', () => {
    const bundle = makeTinyBundle();
    delete (bundle.weights as Record<string, unknown>)['fc1.weight'];
    expect(() => new BlottoNN(bundle)).toThrow(/missing required tensor/);
  });

  it('parses a JSON string via loadFromJson', () => {
    const text = JSON.stringify(makeTinyBundle());
    const nn = loadFromJson(text);
    expect(nn.inputDim).toBe(BASE_STATE_DIM);
  });
});

describe('bot/nn-eval forward pass', () => {
  it('returns a value in [-1, +1] after tanh', () => {
    const nn = new BlottoNN(makeTinyBundle());
    const state = createNewGame({ startingHandSize: 5, lanes: 5, variant: 'classic' }, 'P1');
    const result = nn.evaluate(state, 'P1', [], null);
    expect(result.value).toBeGreaterThanOrEqual(-1);
    expect(result.value).toBeLessThanOrEqual(1);
    expect(Number.isFinite(result.value)).toBe(true);
  });

  it('returns a policy of length ACTION_DIM that sums to 1 (no mask)', () => {
    const nn = new BlottoNN(makeTinyBundle());
    const state = createNewGame({ startingHandSize: 5, lanes: 5, variant: 'classic' }, 'P1');
    const { policy } = nn.evaluate(state, 'P1', [], null);
    expect(policy.length).toBe(ACTION_DIM);
    let sum = 0;
    for (let i = 0; i < policy.length; i++) {
      expect(policy[i]).toBeGreaterThanOrEqual(0);
      sum += policy[i];
    }
    expect(sum).toBeCloseTo(1.0, 5);
  });

  it('zeros illegal slots and renormalizes legal slots when masked', () => {
    const nn = new BlottoNN(makeTinyBundle());
    const state = createNewGame({ startingHandSize: 5, lanes: 5, variant: 'classic' }, 'P1');
    const moves = legalMoves(state, 'P1');
    expect(moves.length).toBeGreaterThan(0);
    const { policy } = nn.evaluate(state, 'P1', [], moves);

    const legalIdx = new Set(moves.map((m) => moveToActionIndex(m)));
    let legalSum = 0;
    let illegalLeak = 0;
    for (let i = 0; i < ACTION_DIM; i++) {
      if (legalIdx.has(i)) legalSum += policy[i];
      else if (policy[i] !== 0) illegalLeak++;
    }
    expect(illegalLeak).toBe(0);
    expect(legalSum).toBeCloseTo(1.0, 5);
  });

  it('rejects an input vector of the wrong length', () => {
    const nn = new BlottoNN(makeTinyBundle());
    const wrong = new Float32Array(BASE_STATE_DIM - 10);
    expect(() => nn.forward(wrong, null)).toThrow(/length/);
  });
});

describe('bot/nn-eval policyPriors helper', () => {
  it('returns one entry per legal move with probabilities summing to 1', () => {
    const nn = new BlottoNN(makeTinyBundle());
    const state = createNewGame({ startingHandSize: 5, lanes: 5, variant: 'classic' }, 'P1');
    const moves = legalMoves(state, 'P1');
    const priors = nn.policyPriors(state, 'P1', [], moves);
    expect(priors.size).toBe(moves.length);
    let sum = 0;
    for (const p of priors.values()) sum += p;
    expect(sum).toBeCloseTo(1.0, 5);
  });
});
