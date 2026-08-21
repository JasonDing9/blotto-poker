"""Generate matched JSON+ONNX fixtures for nn-eval-ort parity tests.

Builds a tiny BlottoNet (hidden=8, head_hidden=4, classic input_dim=431
in the v2 encoding) with deterministic random weights and writes the
SAME weights to both files:

  __tests__/fixtures/tiny_blotto.json   — pure-TS (BlottoNN) format
  __tests__/fixtures/tiny_blotto.onnx   — ONNX (BlottoNNOrt) format

The JSON layout mirrors what bot/training/export.py emits. The ONNX
layout mirrors what torch.onnx.export emits for nn.Linear (Gemm with
transB=1, so weights stay in PyTorch's [out, in] orientation).

Re-run this script (and check in the new fixtures) whenever the
network architecture changes shape — but NOT when only the weights
change, since the random seed is pinned and the fixtures are about
exercising the runtime, not validating any particular trained model.

Usage:
    python -m bot.training._make_fixtures

Requires:  numpy, onnx  (already pulled in by torch but standalone-installable)
"""

from __future__ import annotations

import json
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

D = 431     # classic input dim — matches BASE_STATE_DIM in nn-encode.ts (v2 encoding)
H = 8       # tiny hidden width for fast tests
HH = 4      # tiny head bottleneck
A = 267     # ACTION_DIM (260 play + 2 draw + 5 claim)
EPS = 1e-5  # PyTorch nn.LayerNorm default
SEED = 7
ONNX_OPSET = 17
OUT_DIR = '__tests__/fixtures'


def make_weights() -> dict[str, np.ndarray]:
    """Generate a full set of weights with PyTorch's [out, in] layout.

    Biases initialized to a small non-zero value so we can detect any
    accidental zero-out during conversion. LayerNorm gains start at 1
    (matching torch's default) and biases at 0.
    """
    rng = np.random.default_rng(SEED)
    return {
        'fc1.weight': rng.normal(0, 0.1, (H, D)).astype(np.float32),
        'fc1.bias':   rng.normal(0, 0.01, (H,)).astype(np.float32),
        'ln1.weight': np.ones(H, dtype=np.float32),
        'ln1.bias':   np.zeros(H, dtype=np.float32),
        'fc2.weight': rng.normal(0, 0.1, (H, H)).astype(np.float32),
        'fc2.bias':   rng.normal(0, 0.01, (H,)).astype(np.float32),
        'ln2.weight': np.ones(H, dtype=np.float32),
        'ln2.bias':   np.zeros(H, dtype=np.float32),
        'fc3.weight': rng.normal(0, 0.1, (H, H)).astype(np.float32),
        'fc3.bias':   rng.normal(0, 0.01, (H,)).astype(np.float32),
        'ln3.weight': np.ones(H, dtype=np.float32),
        'ln3.bias':   np.zeros(H, dtype=np.float32),
        'value_head.0.weight':  rng.normal(0, 0.1, (HH, H)).astype(np.float32),
        'value_head.0.bias':    rng.normal(0, 0.01, (HH,)).astype(np.float32),
        'value_head.2.weight':  rng.normal(0, 0.1, (1, HH)).astype(np.float32),
        'value_head.2.bias':    rng.normal(0, 0.01, (1,)).astype(np.float32),
        'policy_head.0.weight': rng.normal(0, 0.1, (HH, H)).astype(np.float32),
        'policy_head.0.bias':   rng.normal(0, 0.01, (HH,)).astype(np.float32),
        'policy_head.2.weight': rng.normal(0, 0.1, (A, HH)).astype(np.float32),
        'policy_head.2.bias':   rng.normal(0, 0.01, (A,)).astype(np.float32),
    }


def write_json_fixture(weights: dict[str, np.ndarray], out_path: str) -> None:
    bundle = {
        'format_version': 1,
        'variant': 'classic',
        'input_dim': D,
        'action_dim': A,
        'hidden': H,
        'head_hidden': HH,
        'trained_at_epoch': None,
        # Don't use float('nan') — JS's JSON.parse can't read it,
        # and the field is purely diagnostic.
        'val_loss': None,
        'weights': {k: v.tolist() for k, v in weights.items()},
    }
    with open(out_path, 'w') as f:
        # allow_nan=False so a forgotten NaN value would fail loudly here
        # rather than producing a JSON file the JS runtime can't parse.
        json.dump(bundle, f, allow_nan=False)
    size_kb = os.path.getsize(out_path) / 1024.0
    print(f'wrote {out_path} ({size_kb:.1f} KB)')


def write_onnx_fixture(weights: dict[str, np.ndarray], out_path: str) -> None:
    """Build the equivalent ONNX graph by hand.

    We mirror what torch.onnx.export produces for our model:
      - Linear -> Gemm with transB=1 (so the weight tensor stays in
        [out, in] PyTorch layout)
      - LayerNorm -> LayerNormalization op (opset 17)
      - ReLU/Tanh -> their direct ONNX counterparts
    """
    initializers = [
        numpy_helper.from_array(weights['fc1.weight'], 'fc1_W'),
        numpy_helper.from_array(weights['fc1.bias'],   'fc1_B'),
        numpy_helper.from_array(weights['ln1.weight'], 'ln1_G'),
        numpy_helper.from_array(weights['ln1.bias'],   'ln1_B'),
        numpy_helper.from_array(weights['fc2.weight'], 'fc2_W'),
        numpy_helper.from_array(weights['fc2.bias'],   'fc2_B'),
        numpy_helper.from_array(weights['ln2.weight'], 'ln2_G'),
        numpy_helper.from_array(weights['ln2.bias'],   'ln2_B'),
        numpy_helper.from_array(weights['fc3.weight'], 'fc3_W'),
        numpy_helper.from_array(weights['fc3.bias'],   'fc3_B'),
        numpy_helper.from_array(weights['ln3.weight'], 'ln3_G'),
        numpy_helper.from_array(weights['ln3.bias'],   'ln3_B'),
        numpy_helper.from_array(weights['value_head.0.weight'],  'vh0_W'),
        numpy_helper.from_array(weights['value_head.0.bias'],    'vh0_B'),
        numpy_helper.from_array(weights['value_head.2.weight'],  'vh2_W'),
        numpy_helper.from_array(weights['value_head.2.bias'],    'vh2_B'),
        numpy_helper.from_array(weights['policy_head.0.weight'], 'ph0_W'),
        numpy_helper.from_array(weights['policy_head.0.bias'],   'ph0_B'),
        numpy_helper.from_array(weights['policy_head.2.weight'], 'ph2_W'),
        numpy_helper.from_array(weights['policy_head.2.bias'],   'ph2_B'),
    ]

    x_in = helper.make_tensor_value_info('input', TensorProto.FLOAT, [None, D])
    v_out = helper.make_tensor_value_info('value', TensorProto.FLOAT, [None, 1])
    p_out = helper.make_tensor_value_info('policy', TensorProto.FLOAT, [None, A])

    def gemm(name: str, X: str, W: str, B: str) -> onnx.NodeProto:
        # transB=1 because our weight matrix is in PyTorch's [out, in] layout.
        return helper.make_node(
            'Gemm', [X, W, B], [name + '_out'], name=name,
            alpha=1.0, beta=1.0, transA=0, transB=1,
        )

    def relu(name: str, X: str) -> onnx.NodeProto:
        return helper.make_node('Relu', [X], [name + '_out'], name=name)

    def layernorm(name: str, X: str, G: str, B: str) -> onnx.NodeProto:
        return helper.make_node(
            'LayerNormalization', [X, G, B], [name + '_out'],
            name=name, axis=-1, epsilon=EPS,
        )

    def tanh(name: str, X: str) -> onnx.NodeProto:
        return helper.make_node('Tanh', [X], [name + '_out'], name=name)

    nodes = [
        gemm('fc1', 'input', 'fc1_W', 'fc1_B'),
        layernorm('ln1', 'fc1_out', 'ln1_G', 'ln1_B'),
        relu('relu1', 'ln1_out'),
        gemm('fc2', 'relu1_out', 'fc2_W', 'fc2_B'),
        layernorm('ln2', 'fc2_out', 'ln2_G', 'ln2_B'),
        relu('relu2', 'ln2_out'),
        gemm('fc3', 'relu2_out', 'fc3_W', 'fc3_B'),
        layernorm('ln3', 'fc3_out', 'ln3_G', 'ln3_B'),
        relu('relu3', 'ln3_out'),
        gemm('vh0', 'relu3_out', 'vh0_W', 'vh0_B'),
        relu('vh_relu', 'vh0_out'),
        gemm('vh2', 'vh_relu_out', 'vh2_W', 'vh2_B'),
        tanh('value_tanh', 'vh2_out'),
        helper.make_node('Identity', ['value_tanh_out'], ['value']),
        gemm('ph0', 'relu3_out', 'ph0_W', 'ph0_B'),
        relu('ph_relu', 'ph0_out'),
        gemm('ph2', 'ph_relu_out', 'ph2_W', 'ph2_B'),
        helper.make_node('Identity', ['ph2_out'], ['policy']),
    ]

    graph = helper.make_graph(
        nodes,
        'BlottoNetTiny',
        [x_in],
        [v_out, p_out],
        initializer=initializers,
    )

    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid('', ONNX_OPSET)],
        ir_version=8,
    )
    model.producer_name = 'blotto-test-fixtures'

    # Embed the same metadata our runtime loader expects, so the ORT
    # backend can self-describe without a sibling JSON.
    meta_props = {
        'format_version': '1',
        'variant': 'classic',
        'input_dim': str(D),
        'action_dim': str(A),
        'hidden': str(H),
        'head_hidden': str(HH),
    }
    del model.metadata_props[:]
    for k, v in meta_props.items():
        entry = model.metadata_props.add()
        entry.key = k
        entry.value = v

    onnx.checker.check_model(model)
    onnx.save(model, out_path)
    size_kb = os.path.getsize(out_path) / 1024.0
    print(f'wrote {out_path} ({size_kb:.1f} KB, opset {ONNX_OPSET})')


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    weights = make_weights()
    write_json_fixture(weights, os.path.join(OUT_DIR, 'tiny_blotto.json'))
    write_onnx_fixture(weights, os.path.join(OUT_DIR, 'tiny_blotto.onnx'))
    print(f'done. seed={SEED}, hidden={H}, head_hidden={HH}, input_dim={D}')


if __name__ == '__main__':
    main()
