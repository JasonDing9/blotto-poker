"""
Export a trained BlottoNet checkpoint to formats the bot can consume
at runtime.

Two artefacts are emitted by default:

  1. weights.json — flat JSON the pure-TS forward pass in
     bot/nn-eval.ts loads. Avoids pulling a JS ML framework into
     the bundle and keeps the runtime self-contained.

  2. model.onnx — the same architecture serialized to ONNX. Loaded
     by onnxruntime-{node,web} for the faster-inference backend
     (~10x for native, ~6x for WASM SIMD vs the pure-TS path).

The JSON looks like:

    {
      "format_version": 1,
      "variant": "classic" | "category-registry",
      "input_dim": 431 | 447,
      "action_dim": 267,
      "hidden": 256,
      "head_hidden": 64,
      "weights": {
        "fc1.weight": [[...], ...],   # shape [hidden, input_dim]
        "fc1.bias":   [...],          # shape [hidden]
        "ln1.weight": [...],          # shape [hidden]   (LayerNorm γ)
        "ln1.bias":   [...],          # shape [hidden]   (LayerNorm β)
        ...
      }
    }

The ONNX file has two outputs (value, policy) and a dynamic batch
dim, so the same file works for B=1 single-leaf inference and for
batched MCTS evaluation.

The TS runtime should read `variant` from the bundle and refuse to
load a registry-trained model into a classic-mode bot (or vice
versa) — the input dimensions differ and silently mismatching them
would corrupt the value/policy outputs. The ONNX file's input shape
is checked similarly.

Usage:
    python -m bot.training.export --ckpt bot/data/models/gen0/best.pt \
        --out bot/data/models/gen0/weights.json

    # ONNX is written next to the JSON (same basename, .onnx ext) by
    # default. Pass --no-onnx to skip, or --onnx-out for a custom path.
"""

from __future__ import annotations

import argparse
import json
import math
import os

import torch

from .encode import ACTION_DIM, input_dim_for
from .model import BlottoNet

# ONNX opset 17 added the native LayerNormalization op, which lets us
# avoid the older mean/var/sqrt decomposition (smaller graph, faster
# runtime). Both onnxruntime-node and onnxruntime-web 1.16+ support it.
ONNX_OPSET = 17


def _default_onnx_path(json_path: str) -> str:
    """Pick a sibling `.onnx` path by stripping the JSON extension."""
    root, _ = os.path.splitext(json_path)
    return root + ".onnx"


class _InferenceWrapper(torch.nn.Module):
    """Wraps a BlottoNet (possibly with aux heads) and only returns
    value + policy for ONNX export."""
    def __init__(self, model: BlottoNet):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.model(x)
        return out[0], out[1]


def export_onnx(model: BlottoNet, input_dim: int, out_path: str) -> None:
    """Serialize the model to ONNX with a dynamic batch dimension.

    The exported graph takes `input` of shape [N, input_dim] and
    produces `value` of shape [N, 1] and `policy` of shape [N, 267]
    (raw logits — masking + softmax stays on the runtime side, since
    legality depends on the live game state).
    """
    model.eval()
    export_model = _InferenceWrapper(model) if (model.aux_heads or model.aux_lanes) else model
    export_model.eval()
    dummy = torch.zeros(1, input_dim, dtype=torch.float32)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.onnx.export(
        export_model,
        dummy,
        out_path,
        input_names=["input"],
        output_names=["value", "policy"],
        # Allow any batch size at inference time without re-exporting.
        dynamic_axes={
            "input": {0: "batch"},
            "value": {0: "batch"},
            "policy": {0: "batch"},
        },
        opset_version=ONNX_OPSET,
        do_constant_folding=True,
    )


def export_checkpoint(
    ckpt_path: str,
    out_path: str,
    onnx_out: str | None = None,
    write_onnx: bool = True,
) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = ckpt.get("args", {})
    hidden = int(args.get("hidden", 256))
    # head_hidden became a CLI flag after we exposed regularization
    # knobs. Older checkpoints predate the flag and were trained at the
    # historic default of 64. Reading from `args` covers both cases.
    head_hidden = int(args.get("head_hidden", 64))

    # Newer checkpoints record both the variant and the resolved
    # input_dim. Fall back to the variant default when missing —
    # checkpoints that pre-date the v2 encoder (input_dim=354) will
    # still hit the classic default but BlottoNet will then fail
    # loudly in the first Linear shape check, which is what we want.
    variant = ckpt.get("variant", "classic")
    input_dim = int(ckpt.get("input_dim", input_dim_for(variant)))

    has_aux = any(k.startswith("aux_td") for k in ckpt["model_state"].keys())
    has_aux_lanes = any(k.startswith("aux_lanes") for k in ckpt["model_state"].keys())
    # Derive action_dim from the actual policy head tensor shape — more
    # reliable than checkpoint metadata which may be stale (early training
    # runs saved ACTION_DIM=267 even for registry models).
    ph2_shape = ckpt["model_state"]["policy_head.2.weight"].shape
    action_dim = int(ph2_shape[0])
    model = BlottoNet(hidden=hidden, head_hidden=head_hidden, input_dim=input_dim, action_dim=action_dim, aux_heads=has_aux, aux_lanes=has_aux_lanes)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    weights = {}
    for name, tensor in model.state_dict().items():
        if name.startswith("aux_"):
            continue
        weights[name] = tensor.detach().cpu().tolist()

    # Latest.pt does not record val_loss at the top level (it stores
    # full optimizer/scheduler state for resume), so coerce missing or
    # NaN values to None — JSON.parse on the bot side rejects literal
    # NaN tokens, which would silently break ORT model loading.
    raw_val_loss = ckpt.get("val_loss")
    val_loss: float | None
    try:
        v = float(raw_val_loss) if raw_val_loss is not None else float("nan")
        val_loss = v if not math.isnan(v) else None
    except (TypeError, ValueError):
        val_loss = None

    bundle = {
        "format_version": 1,
        "variant": variant,
        "input_dim": input_dim,
        "action_dim": action_dim,
        "hidden": hidden,
        "head_hidden": head_hidden,
        "trained_at_epoch": ckpt.get("epoch"),
        "val_loss": val_loss,
        "weights": weights,
    }

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        # allow_nan=False makes any future NaN/Inf in the bundle blow
        # up loudly at export time, instead of producing JSON the bot
        # cannot parse.
        json.dump(bundle, f, allow_nan=False)
    size_kb = os.path.getsize(out_path) / 1024.0
    val_loss_str = f"{val_loss:.4f}" if val_loss is not None else "n/a"
    print(f"wrote {out_path} ({size_kb:.1f} KB)")
    print(
        f"  format=1, variant={variant}, input_dim={input_dim}, hidden={hidden}, "
        f"val_loss={val_loss_str}"
    )

    if write_onnx:
        onnx_path = onnx_out or _default_onnx_path(out_path)
        export_onnx(model, input_dim, onnx_path)
        onnx_kb = os.path.getsize(onnx_path) / 1024.0
        print(f"wrote {onnx_path} ({onnx_kb:.1f} KB, opset {ONNX_OPSET})")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="Path to a `best.pt` produced by train.py.")
    p.add_argument("--out", required=True, help="Path to the output weights.json.")
    p.add_argument(
        "--onnx-out",
        default=None,
        help="Optional explicit path for the .onnx artefact. "
        "Defaults to a sibling of --out with extension changed to .onnx.",
    )
    p.add_argument(
        "--no-onnx",
        action="store_true",
        help="Skip writing the .onnx file (only emit weights.json). "
        "Useful in CI or when torch.onnx export is broken on the host.",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    export_checkpoint(
        args.ckpt,
        args.out,
        onnx_out=args.onnx_out,
        write_onnx=not args.no_onnx,
    )
