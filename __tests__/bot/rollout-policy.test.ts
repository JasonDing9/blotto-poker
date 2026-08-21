import { describe, expect, it } from 'vitest';

import { computeMaxRolloutPlies } from '../../bot/ismcts.ts';
import { BlottoNN, type BlottoNNBundle } from '../../bot/nn-eval.ts';
import { backendForBlottoNN } from '../../bot/nn-backend.ts';
import { ACTION_DIM, BASE_STATE_DIM } from '../../bot/nn-encode.ts';
import { PRESETS } from '../../bot/types.ts';

/**
 * Tests for the rollout-depth dispatch rule.
 *
 * The interesting transition is the NN-enabled case: when a value head
 * is available and gets a meaningful blend, we skip the heuristic
 * rollout entirely and let the NN estimate the leaf value in O(1).
 * That's where the bot's iteration count (per fixed time budget)
 * jumps 3-5x vs the heuristic-with-rollouts baseline.
 *
 * The rule is small but it dictates the fairness of every NN-vs-
 * heuristic tournament — a regression here would silently un-fair
 * those comparisons by re-introducing the rollout cost. We pin it
 * here so any change is visible in a diff.
 */

const TINY_HIDDEN = 8;
const TINY_HEAD_HIDDEN = 4;

function makeTinyBundle(): BlottoNNBundle {
  const H = TINY_HIDDEN;
  const HH = TINY_HEAD_HIDDEN;
  const D = BASE_STATE_DIM;
  const fill2D = (r: number, c: number, v: number): number[][] =>
    Array.from({ length: r }, () => Array.from({ length: c }, () => v));
  const fill1D = (n: number, v: number): number[] => Array.from({ length: n }, () => v);
  return {
    format_version: 1,
    variant: 'classic',
    input_dim: D,
    action_dim: ACTION_DIM,
    hidden: H,
    head_hidden: HH,
    weights: {
      'fc1.weight': fill2D(H, D, 0.01),
      'fc1.bias': fill1D(H, 0),
      'ln1.weight': fill1D(H, 1),
      'ln1.bias': fill1D(H, 0),
      'fc2.weight': fill2D(H, H, 0.05),
      'fc2.bias': fill1D(H, 0),
      'ln2.weight': fill1D(H, 1),
      'ln2.bias': fill1D(H, 0),
      'fc3.weight': fill2D(H, H, 0.1),
      'fc3.bias': fill1D(H, 0),
      'ln3.weight': fill1D(H, 1),
      'ln3.bias': fill1D(H, 0),
      'value_head.0.weight': fill2D(HH, H, 0.1),
      'value_head.0.bias': fill1D(HH, 0),
      'value_head.2.weight': fill2D(1, HH, 0.1),
      'value_head.2.bias': fill1D(1, 0),
      'policy_head.0.weight': fill2D(HH, H, 0.1),
      'policy_head.0.bias': fill1D(HH, 0),
      'policy_head.2.weight': fill2D(ACTION_DIM, HH, 0.05),
      'policy_head.2.bias': fill1D(ACTION_DIM, 0),
    },
  };
}

describe('computeMaxRolloutPlies', () => {
  it('keeps the 4-ply default for heuristic-only configs', () => {
    expect(computeMaxRolloutPlies(PRESETS.medium, null)).toBe(4);
  });

  it('keeps the 8-ply ceiling when one-step lookahead is enabled', () => {
    expect(computeMaxRolloutPlies(PRESETS.hard, null)).toBe(8);
  });

  it('still runs rollouts when an NN is supplied but blend is zero', () => {
    // useNnPolicy without nnValueBlend means the NN guides root priors
    // only — the heuristic rollout still does the leaf evaluation, so
    // we mustn't skip it.
    const nn = backendForBlottoNN(new BlottoNN(makeTinyBundle()));
    const cfg = { ...PRESETS.medium, useNnPolicy: true, nnValueBlend: 0 };
    expect(computeMaxRolloutPlies(cfg, nn)).toBe(4);
  });

  it('still runs rollouts when blend is below the threshold', () => {
    // A 30% NN contribution isn't enough to trust unilaterally — keep
    // the rollout as a safety net.
    const nn = backendForBlottoNN(new BlottoNN(makeTinyBundle()));
    const cfg = { ...PRESETS.medium, useNnPolicy: false, nnValueBlend: 0.3 };
    expect(computeMaxRolloutPlies(cfg, nn)).toBe(4);
  });

  it('skips rollouts when NN is supplied with blend >= 0.5', () => {
    const nn = backendForBlottoNN(new BlottoNN(makeTinyBundle()));
    const cfgHalf = { ...PRESETS.medium, useNnPolicy: true, nnValueBlend: 0.5 };
    const cfgFull = { ...PRESETS.medium, useNnPolicy: true, nnValueBlend: 1.0 };
    expect(computeMaxRolloutPlies(cfgHalf, nn)).toBe(0);
    expect(computeMaxRolloutPlies(cfgFull, nn)).toBe(0);
  });

  it('skips rollouts on the hard preset too when NN is in charge of the leaf', () => {
    // Hard preset has lookaheadPlies=1, which would normally give an
    // 8-ply ceiling. NN with high blend should still override.
    const nn = backendForBlottoNN(new BlottoNN(makeTinyBundle()));
    const cfg = { ...PRESETS.hard, useNnPolicy: true, nnValueBlend: 0.7 };
    expect(computeMaxRolloutPlies(cfg, nn)).toBe(0);
  });

  it('disableRollouts overrides every other rule', () => {
    // Hardcoded "off" should win regardless of NN settings.
    const nn = backendForBlottoNN(new BlottoNN(makeTinyBundle()));
    const cfgHeur = { ...PRESETS.medium, disableRollouts: true };
    expect(computeMaxRolloutPlies(cfgHeur, null)).toBe(0);
    const cfgNn = {
      ...PRESETS.hard,
      useNnPolicy: true,
      nnValueBlend: 0,
      nnRolloutPolicy: true,
      disableRollouts: true,
    };
    expect(computeMaxRolloutPlies(cfgNn, nn)).toBe(0);
  });

  it('keeps rollouts when NN-policy rollouts are explicitly enabled', () => {
    // The user explicitly opted into NN-policy rollouts — they're
    // cheap (one NN call per ply) and add genuine information that
    // the leaf evaluator alone misses. Don't auto-skip them just
    // because the value blend is high.
    const nn = backendForBlottoNN(new BlottoNN(makeTinyBundle()));
    const cfgFullNn = {
      ...PRESETS.medium,
      useNnPolicy: true,
      nnValueBlend: 0.5,
      nnRolloutPolicy: true,
    };
    expect(computeMaxRolloutPlies(cfgFullNn, nn)).toBe(4);

    const cfgFullNnHard = {
      ...PRESETS.hard,
      useNnPolicy: true,
      nnValueBlend: 0.7,
      nnRolloutPolicy: true,
    };
    expect(computeMaxRolloutPlies(cfgFullNnHard, nn)).toBe(8);
  });
});
