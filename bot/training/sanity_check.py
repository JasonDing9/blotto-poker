"""
Quick predictive-power diagnostic for a trained checkpoint.

Loads the checkpoint, reconstructs the val split exactly as `train.py`
does, runs the network on val states, and reports whether each head
has learned anything useful. The output is a "should I bother building
a TS runtime for this model?" gating decision, not a full evaluation.

Usage:
    python -m bot.training.sanity_check \
        --ckpt bot/data/models/gen0_reg/best.pt
    # (data path is inferred from --ckpt's directory by default)

Reads:
    --ckpt path           A best.pt or latest.pt file.
    --data path           Optional path to dataset.npz (default: alongside --ckpt).
    --val-fraction f      Must match the value used during training (default 0.05).

Reports for the value head:
    - MSE on val (should match the val v in training.log)
    - Pearson correlation between predictions and outcomes
    - Calibration buckets: does pred bin predict actual outcome avg?

Reports for the policy head:
    - KL divergence between predicted and MCTS-target distributions
    - Top-1 agreement (does argmax(pred) == argmax(target)?)
    - Top-3 hit rate (is target's top action in pred's top 3?)

Each metric is annotated with thresholds for "untrained baseline",
"useful signal", and "strong signal" so you can interpret the numbers
without prior context.

Exits 0 always; the verdict is human-readable text on stdout.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from .encode import ACTION_DIM, action_dim_for
from .model import BlottoNet
from .train import BlottoDataset, Cache, collate, split_by_game


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax. Handles the masked-illegal -1e9
    logits cleanly: exp(-1e9 - max_legal) underflows to 0."""
    shifted = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=axis, keepdims=True)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--ckpt", required=True, help="Path to .pt checkpoint.")
    p.add_argument(
        "--data", default=None,
        help="Path to dataset.npz cache. Default: <ckpt-dir>/dataset.npz",
    )
    p.add_argument(
        "--val-fraction", type=float, default=0.05,
        help="Must match the value used during training.",
    )
    p.add_argument(
        "--batch-size", type=int, default=4096,
        help="Inference batch size (no backward pass, can be larger than training).",
    )
    p.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    args = p.parse_args()

    # --- Load checkpoint metadata ---
    if not os.path.exists(args.ckpt):
        raise SystemExit(f"checkpoint not found: {args.ckpt}")
    ckpt = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    variant = ckpt.get("variant", "classic")
    input_dim = ckpt.get("input_dim", 431)
    saved_args = ckpt.get("args", {})
    hidden = saved_args.get("hidden", 256)
    head_hidden = saved_args.get("head_hidden", 64)

    print(f"checkpoint: {args.ckpt}")
    print(f"  variant      : {variant}")
    print(f"  input_dim    : {input_dim}")
    print(f"  hidden       : {hidden}")
    print(f"  head_hidden  : {head_hidden}")
    print(f"  epoch saved  : {ckpt.get('epoch', '?')}")
    print(f"  ckpt val_loss: {ckpt.get('val_loss', '?')}")

    # --- Locate and load dataset cache ---
    cache_path = args.data or os.path.join(os.path.dirname(args.ckpt), "dataset.npz")
    if not os.path.exists(cache_path):
        raise SystemExit(
            f"dataset cache not found: {cache_path}\n"
            f"Pass --data explicitly if it lives elsewhere."
        )
    cache = Cache.load(cache_path)
    if cache.variant != variant:
        raise SystemExit(
            f"variant mismatch: ckpt={variant!r} but cache={cache.variant!r}"
        )

    print(f"\ndataset: {cache_path}")
    print(f"  total samples : {cache.states.shape[0]:,}")
    print(f"  state dim     : {cache.states.shape[1]}")

    # Reproduce the split deterministically (split_by_game uses seed=1234)
    train_idx, val_idx = split_by_game(cache, args.val_fraction)
    n_val_games = len(np.unique(cache.game_ids[val_idx]))
    print(f"  val samples   : {len(val_idx):,} (~{n_val_games:,} games)")

    # --- Build model + load weights ---
    device = torch.device(args.device)
    action_dim = int(ckpt.get("action_dim", ACTION_DIM))
    model = BlottoNet(
        hidden=hidden, head_hidden=head_hidden, input_dim=input_dim,
        action_dim=action_dim,
    ).to(device)
    try:
        model.load_state_dict(ckpt["model_state"])
    except RuntimeError as e:
        raise SystemExit(
            f"failed to load model state: {e}\n"
            f"This may indicate the checkpoint was trained with a different\n"
            f"architecture (e.g. before LayerNorm was added)."
        ) from e
    model.eval()

    # --- Forward pass over val ---
    val_ds = BlottoDataset(cache, val_idx)
    loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate,
    )

    print("\nrunning inference on val set...")
    pred_v_acc, pred_p_logits_acc = [], []
    target_v_acc, target_p_acc, legal_acc = [], [], []
    with torch.no_grad():
        for batch in loader:
            state = batch["state"].to(device, non_blocking=True)
            v_pred, p_logits = model(state)
            pred_v_acc.append(v_pred.squeeze(-1).cpu().numpy())
            pred_p_logits_acc.append(p_logits.cpu().numpy())
            target_v_acc.append(batch["value"].numpy())
            target_p_acc.append(batch["policy"].numpy())
            legal_acc.append(batch["legal"].numpy())

    pred_v = np.concatenate(pred_v_acc)
    pred_p_logits = np.concatenate(pred_p_logits_acc)
    target_v = np.concatenate(target_v_acc)
    target_p = np.concatenate(target_p_acc)
    legal = np.concatenate(legal_acc)
    n = len(pred_v)
    print(f"  done: {n:,} samples")

    # ====================================================================
    # VALUE HEAD
    # ====================================================================
    print("\n" + "=" * 64)
    print("VALUE HEAD")
    print("=" * 64)

    mse = float(np.mean((pred_v - target_v) ** 2))
    constant_zero_mse = float(np.mean(target_v ** 2))
    print(f"\nMSE on val            : {mse:.4f}")
    print(f"  Always predict 0    : {constant_zero_mse:.4f}  (random baseline)")
    print(f"  Healthy range       : 0.70 – 0.95  (overfit-free)")
    print(f"  Likely Blotto floor : ~0.65       (irreducible outcome variance)")
    print(f"  Suspicious if       : > 1.0       (worse than random — overfit)")

    if pred_v.std() > 1e-9 and target_v.std() > 1e-9:
        corr = float(np.corrcoef(pred_v, target_v)[0, 1])
    else:
        corr = 0.0
    print(f"\nPearson correlation   : {corr:+.4f}")
    print(f"  Random              : ~0.00")
    print(f"  Useful signal       : > 0.20")
    print(f"  Strong signal       : > 0.40")
    print(f"  Anti-correlated (!) : < 0  (would HURT bot if used as MCTS eval)")

    print(f"\nCalibration buckets (does prediction predict outcome on val?):")
    print(f"  pred range          n        actual avg    sign-correct?")
    bins = [(-1.01, -0.5), (-0.5, -0.1), (-0.1, 0.1), (0.1, 0.5), (0.5, 1.01)]
    bucket_signs = []
    for lo, hi in bins:
        in_bin = (pred_v >= lo) & (pred_v < hi)
        n_bin = int(in_bin.sum())
        if n_bin == 0:
            print(f"  [{lo:+.2f}, {hi:+.2f})    0")
            continue
        actual_avg = float(target_v[in_bin].mean())
        center = (lo + hi) / 2
        # sign-correct when both same-sign or one is near zero
        sign_correct = (
            "✓" if (center >= 0 and actual_avg >= 0) or (center <= 0 and actual_avg <= 0)
            else "✗"
        )
        bucket_signs.append(sign_correct == "✓")
        print(f"  [{lo:+.2f}, {hi:+.2f})  {n_bin:>7,}    {actual_avg:+.4f}      {sign_correct}")

    # ====================================================================
    # POLICY HEAD
    # ====================================================================
    print("\n" + "=" * 64)
    print("POLICY HEAD")
    print("=" * 64)

    # Mask illegal actions, softmax over legal only.
    masked = np.where(legal, pred_p_logits, -1e9).astype(np.float64)
    pred_probs = _softmax(masked, axis=-1)

    # KL(target || pred). Only legal positions have nonzero target so we
    # don't need to exclude illegal ones explicitly — log(0+eps) at zero
    # target multiplied by 0 contributes nothing.
    eps = 1e-10
    kl_per = np.sum(
        target_p * (np.log(target_p + eps) - np.log(pred_probs + eps)),
        axis=-1,
    )
    kl_mean = float(kl_per.mean())

    n_legal_per_sample = legal.sum(axis=-1).astype(np.float32)
    avg_legal = float(n_legal_per_sample.mean())

    print(f"\nKL divergence avg     : {kl_mean:.4f}")
    print(f"  (target → pred; lower is better, 0 = perfect match)")
    print(f"  Random network      : ~1.0 – 2.0  (depends on target entropy)")
    print(f"  Useful signal       : < 1.5")
    print(f"  Strong signal       : < 1.0")

    target_top1 = np.argmax(target_p, axis=-1)
    pred_top1 = np.argmax(pred_probs, axis=-1)
    top1_match = float((target_top1 == pred_top1).mean())
    random_top1 = float((1.0 / np.maximum(n_legal_per_sample, 1)).mean())

    top1_lift = top1_match / max(random_top1, 1e-6)
    print(f"\nTop-1 agreement       : {top1_match:.4f}  ({top1_match * 100:.1f}%)")
    print(f"  (does argmax(pred) match argmax(MCTS visit dist)?)")
    print(f"  Random              : ~{random_top1:.4f}  (1 / N_legal, avg N_legal={avg_legal:.1f})")
    print(f"  Lift over random    : {top1_lift:.2f}×")
    print(f"  Note: top-1 is sensitive to which of two near-tied candidates")
    print(f"        the model picks. Top-3 below is the more informative metric.")

    pred_top3 = np.argsort(-pred_probs, axis=-1)[:, :3]
    top3_match = float(np.mean([t in p_top3 for t, p_top3 in zip(target_top1, pred_top3)]))
    # Random top-3 baseline: per sample, P(target's argmax ∈ random 3 picks) =
    # min(3, N_legal) / N_legal. Average across samples. This is the right
    # baseline; "3 × E[1/N_legal]" overshoots when many samples have N_legal < 3
    # AND can produce nonsensically high values when N_legal is small overall.
    per_sample_random_top3 = np.minimum(3.0, n_legal_per_sample) / np.maximum(n_legal_per_sample, 1)
    random_top3 = float(per_sample_random_top3.mean())
    print(f"\nTop-3 hit rate        : {top3_match:.4f}  ({top3_match * 100:.1f}%)")
    print(f"  (is MCTS's argmax in pred's top 3?)")
    print(f"  Random              : ~{random_top3:.4f}  (mean over samples of min(3,N_legal)/N_legal)")
    print(f"  Useful signal       : > 1.5× random")
    print(f"  Strong signal       : > 2.5× random")

    # ====================================================================
    # VERDICT
    # ====================================================================
    print("\n" + "=" * 64)
    print("VERDICT")
    print("=" * 64)

    # Calibration is monotonic if buckets sorted by predicted center yield
    # monotonically non-decreasing actual averages. This is the right
    # criterion for "useful as MCTS leaf eval" because MCTS only cares about
    # ranking states, not absolute MSE — a model that's directionally correct
    # but conservative in magnitude (predicts ±0.3 when reality is ±0.7) has
    # high MSE but is useful for search.
    monotonic_calibration = all(
        bucket_signs[i] for i in range(len(bucket_signs))
    ) and len(bucket_signs) >= 3

    value_useful = corr > 0.10 and (monotonic_calibration or mse < 0.95)
    value_strong = corr > 0.30 and monotonic_calibration

    # Policy verdict uses KL as the primary signal (it directly measures
    # distribution closeness independent of target sharpness) plus top-3
    # hit rate normalized by random baseline. Top-1 is too sensitive to
    # which of two near-tied candidates the model picks; top-3 is more
    # representative of "useful as MCTS prior."
    top3_lift = top3_match / max(random_top3, 1e-6)
    policy_useful = kl_mean < 1.4 and top3_lift > 1.5
    policy_strong = kl_mean < 0.8 and top3_lift > 2.5

    print(f"\nSummary metrics:")
    print(f"  value:  corr={corr:+.3f}  monotonic_calibration={monotonic_calibration}  mse={mse:.3f}")
    print(f"  policy: KL={kl_mean:.3f}  top-1 lift={top1_lift:.2f}×  top-3 lift={top3_lift:.2f}×")
    print()

    if value_strong and policy_strong:
        print("[STRONG] Both heads have strong signal.")
        print("  → Build the TS NN integration. Tournament should show clear NN-bot gains.")
    elif value_useful and policy_useful:
        print("\n[USEFUL] Both heads have learned signal.")
        print("  → Build the TS NN integration. Expect modest-to-meaningful tournament gains.")
    elif value_useful or policy_useful:
        print("\n[MIXED] One head useful, the other not.")
        if value_useful:
            print("  Value head is informative → use as MCTS leaf eval.")
        else:
            print("  Value head is NOT informative → keep heuristic eval at leaves.")
        if policy_useful:
            print("  Policy head is informative → use as MCTS prior.")
        else:
            print("  Policy head is NOT informative → keep heuristic prior.")
        print("  → TS integration is worth it, but selectively wire only the useful head.")
    else:
        print("\n[NO SIGNAL] Neither head shows clear predictive power on val.")
        print("  → Do NOT build TS integration yet. Diagnose data/training first.")
        print("  Likely culprits, in rough priority order:")
        print("    1. Insufficient regularization (try --weight-decay 1e-2).")
        print("    2. MCTS budget too low during data gen (regenerate at 800ms+).")
        print("    3. Encoding bug (run with smaller dataset, check feature scales).")
        print("    4. Train/val distribution mismatch (verify split_by_game on this data).")

    print()


if __name__ == "__main__":
    main()
