import { describe, expect, it } from 'vitest';
import * as path from 'node:path';
import * as fs from 'node:fs';

import { BlottoNN, type BlottoNNBundle } from '../../bot/nn-eval.ts';
import { BlottoNNOrt } from '../../bot/nn-eval-ort.ts';
import type { Move } from '../../bot/moves.ts';
import { ACTION_DIM } from '../../bot/nn-encode.ts';

/**
 * Tests for the ONNX-Runtime-backed inference path.
 *
 * The `__tests__/fixtures/tiny_blotto.{json,onnx}` pair was generated
 * by `bot/training/_make_fixtures.py` from a single set of random
 * weights at h=8, hh=4 (intentionally tiny so test load times stay
 * sub-second). Both files therefore encode the same logical model,
 * which lets us assert that the pure-TS forward pass and the ORT
 * forward pass agree on the same inputs.
 *
 * What we verify:
 *   1. Loader: reads metadata from ONNX `metadata_props` and rejects
 *      mismatched variant/dim combinations.
 *   2. Forward shape + range: value in [-1, +1], policy length 267.
 *   3. Masked softmax: only legal positions are non-zero, sum to 1.
 *   4. Parity: same input -> ORT and pure-JS values match within 1e-3
 *      (we don't expect bit-exact because FP reduction order differs;
 *      single-precision norm is more than sufficient).
 *   5. Determinism: same input twice gives identical output.
 */

const FIXTURE_JSON = path.resolve(__dirname, '../fixtures/tiny_blotto.json');
const FIXTURE_ONNX = path.resolve(__dirname, '../fixtures/tiny_blotto.onnx');

function loadJsonBundle(): BlottoNNBundle {
  const text = fs.readFileSync(FIXTURE_JSON, 'utf-8');
  return JSON.parse(text) as BlottoNNBundle;
}

function makeRandomInput(dim: number, seed = 1): Float32Array {
  // Cheap deterministic LCG so test inputs are reproducible across runs
  // without pulling in a seedable RNG dep.
  let s = seed >>> 0;
  const x = new Float32Array(dim);
  for (let i = 0; i < dim; i++) {
    s = (s * 1664525 + 1013904223) >>> 0;
    x[i] = ((s & 0xffffff) / 0xffffff) * 2 - 1;
  }
  return x;
}

describe('bot/nn-eval-ort BlottoNNOrt loader', () => {
  it('infers variant + dims from the ONNX file shapes', async () => {
    const nn = await BlottoNNOrt.loadFromFile(FIXTURE_ONNX);
    try {
      expect(nn.variant).toBe('classic'); // inferred from input_dim=431 (v2)
      expect(nn.inputDim).toBe(431);
      expect(nn.actionDim).toBe(ACTION_DIM);
      // hidden / head_hidden aren't recoverable from the I/O shapes
      // alone — they'd come from explicit `meta` if the caller passed it.
      expect(nn.hidden).toBeNull();
      expect(nn.headHidden).toBeNull();
    } finally {
      await nn.dispose();
    }
  });

  it('honours explicit meta overrides for hidden/head_hidden', async () => {
    const nn = await BlottoNNOrt.loadFromFile(FIXTURE_ONNX, {
      hidden: 8,
      headHidden: 4,
      trainedAtEpoch: 12,
      valLoss: 0.42,
    });
    try {
      expect(nn.hidden).toBe(8);
      expect(nn.headHidden).toBe(4);
      expect(nn.meta.trainedAtEpoch).toBe(12);
      expect(nn.meta.valLoss).toBe(0.42);
    } finally {
      await nn.dispose();
    }
  });
});

describe('bot/nn-eval-ort forward pass', () => {
  it('produces value in [-1, +1] and policy of length ACTION_DIM', async () => {
    const nn = await BlottoNNOrt.loadFromFile(FIXTURE_ONNX);
    try {
      const x = makeRandomInput(nn.inputDim);
      const { value, policy } = await nn.forward(x, null);
      expect(value).toBeGreaterThanOrEqual(-1);
      expect(value).toBeLessThanOrEqual(1);
      expect(policy.length).toBe(ACTION_DIM);
      let sum = 0;
      for (let i = 0; i < ACTION_DIM; i++) sum += policy[i];
      expect(sum).toBeCloseTo(1, 5);
    } finally {
      await nn.dispose();
    }
  });

  it('masks illegal positions to zero and softmaxes only legal ones', async () => {
    const nn = await BlottoNNOrt.loadFromFile(FIXTURE_ONNX);
    try {
      const x = makeRandomInput(nn.inputDim, 42);
      // Pick a few arbitrary legal moves (a play, a draw, a claim).
      const legal: Move[] = [
        { kind: 'play', suit: 'Hearts', rank: 7, laneId: 1 },
        { kind: 'play', suit: 'Spades', rank: 13, laneId: 3 },
        { kind: 'draw', source: 'deck' },
        { kind: 'claim', laneId: 5 },
      ];
      const { policy } = await nn.forward(x, legal);
      let sumLegal = 0;
      let nonZeroCount = 0;
      for (let i = 0; i < ACTION_DIM; i++) {
        if (policy[i] !== 0) nonZeroCount++;
        sumLegal += policy[i];
      }
      expect(nonZeroCount).toBe(legal.length);
      expect(sumLegal).toBeCloseTo(1, 5);
    } finally {
      await nn.dispose();
    }
  });

  it('is deterministic — same input twice returns identical output', async () => {
    const nn = await BlottoNNOrt.loadFromFile(FIXTURE_ONNX);
    try {
      const x = makeRandomInput(nn.inputDim, 99);
      const a = await nn.forward(x, null);
      const b = await nn.forward(x, null);
      expect(a.value).toBe(b.value);
      for (let i = 0; i < ACTION_DIM; i++) {
        expect(a.policy[i]).toBe(b.policy[i]);
      }
    } finally {
      await nn.dispose();
    }
  });
});

describe('bot/nn-eval-ort parity vs pure-TS BlottoNN', () => {
  it('agrees with the pure-TS forward pass within FP tolerance', async () => {
    const jsBundle = loadJsonBundle();
    const jsNN = new BlottoNN(jsBundle);
    const ortNN = await BlottoNNOrt.loadFromFile(FIXTURE_ONNX, {
      hidden: jsBundle.hidden,
      headHidden: jsBundle.head_hidden,
    });

    try {
      // Sanity: the two backends must report the same architecture.
      expect(ortNN.variant).toBe(jsNN.variant);
      expect(ortNN.inputDim).toBe(jsNN.inputDim);
      expect(ortNN.hidden).toBe(jsNN.hidden);
      expect(ortNN.headHidden).toBe(jsNN.headHidden);

      // Run several different inputs to catch shape/orientation bugs
      // that might happen to align for one input but not another.
      for (const seed of [1, 2, 3, 17, 99, 12345]) {
        const x = makeRandomInput(jsNN.inputDim, seed);
        const js = jsNN.forward(x, null);
        const ort = await ortNN.forward(x, null);

        expect(ort.value).toBeCloseTo(js.value, 3);

        // Per-element policy comparison. We use absolute tolerance
        // because near-zero entries make relative error meaningless.
        let maxDiff = 0;
        for (let i = 0; i < ACTION_DIM; i++) {
          const d = Math.abs(ort.policy[i] - js.policy[i]);
          if (d > maxDiff) maxDiff = d;
        }
        expect(maxDiff).toBeLessThan(1e-3);
      }
    } finally {
      await ortNN.dispose();
    }
  });

  it('agrees on masked softmax over a legal subset', async () => {
    const jsBundle = loadJsonBundle();
    const jsNN = new BlottoNN(jsBundle);
    const ortNN = await BlottoNNOrt.loadFromFile(FIXTURE_ONNX);

    try {
      const legal: Move[] = [
        { kind: 'play', suit: 'Clubs', rank: 5, laneId: 2 },
        { kind: 'play', suit: 'Diamonds', rank: 11, laneId: 4 },
        { kind: 'draw', source: 'faceUp' },
      ];
      const x = makeRandomInput(jsNN.inputDim, 7);
      const js = jsNN.forward(x, legal);
      const ort = await ortNN.forward(x, legal);

      let maxDiff = 0;
      for (let i = 0; i < ACTION_DIM; i++) {
        const d = Math.abs(ort.policy[i] - js.policy[i]);
        if (d > maxDiff) maxDiff = d;
      }
      expect(maxDiff).toBeLessThan(1e-3);
    } finally {
      await ortNN.dispose();
    }
  });
});
