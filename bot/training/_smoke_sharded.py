"""Smoke test for the sharded shuffle dataset.

Two end-to-end checks, no external data needed:

  1. Synthetic JSONL → encode_dataset_sharded → ShardedTrainDataset.
     Verifies encoder produces balanced shards, cache_key works for
     reload, and DataLoader (single-worker) drains a full epoch with
     correct shapes + reproducible ordering.

  2. Hand-built sharded cache → ShardedTrainDataset multi-worker.
     Verifies the IterableDataset's worker-dispatch logic (each shard
     read exactly once across the worker pool, no duplicates, full
     coverage). Skipped on environments where torch's multiprocessing
     shared-memory manager isn't available (e.g. some macOS sandboxes
     where torch_shm_manager fails with "Operation not permitted") —
     the actual training environment is Linux, where the multi-worker
     path Just Works.

Run from the repo root:

    python -m bot.training._smoke_sharded                # full
    python -m bot.training._smoke_sharded --no-mw        # skip multi-worker
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from collections import Counter

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.stdout.reconfigure(line_buffering=True)

from .encode import ACTION_DIM
from .sharded import (
    SHARDED_CACHE_VERSION,
    ShardedTrainDataset,
    _alloc_arrays,
    _flush_arrays,
    _shard_dir,
    _try_load_sharded_cache,
    encode_dataset_sharded,
    load_val_cache,
)
from .train import collate


# ---------------------------------------------------------------------------
# End-to-end test #1: synthetic JSONL → sharded encode → DataLoader
# ---------------------------------------------------------------------------

def _write_synthetic_jsonl(path: str, seed: int, n_games: int, decisions_per_game: int) -> None:
    """Minimal-but-valid JSONL: 1 manifest, then per game N decisions
    + 1 game_end. State / rootVisits use the smallest schema the
    encoder accepts; we don't care about realism here, just that
    encoding produces sane shapes."""
    rng = np.random.default_rng(seed)
    with open(path, "w") as f:
        f.write(json.dumps({"type": "manifest", "variant": "classic"}) + "\n")
        for game_id in range(n_games):
            seat = "P1" if rng.random() < 0.5 else "P2"
            for turn in range(decisions_per_game):
                f.write(json.dumps({
                    "type": "decision",
                    "gameId": game_id,
                    "turn": turn,
                    "seat": seat,
                    "state": {
                        "myHand": [{"r": 2 + (turn % 3), "s": "C"}],
                        "knownInOpponentHand": [],
                        "faceUp": None,
                        "lanes": [
                            {"id": lid, "owner": "None", "me": [], "opp": []}
                            for lid in range(1, 6)
                        ],
                        "deckSize": 35 - turn,
                        "oppHandSize": 12 - turn,
                        "turn": turn,
                    },
                    "rootVisits": [{
                        "m": {"kind": "play", "rank": 2, "suit": "Clubs", "laneId": 1},
                        "v": 1, "q": 0.0,
                    }],
                    "iterations": 100,
                    "played": {"kind": "play", "rank": 2, "suit": "Clubs", "laneId": 1},
                    "sampled": False,
                    "decisionMs": 50,
                }) + "\n")
            f.write(json.dumps({
                "type": "game_end",
                "gameId": game_id,
                "winner": "P1" if rng.random() < 0.5 else "P2",
                "turns": decisions_per_game,
                "durationMs": 1000,
            }) + "\n")


def test_e2e_encode_and_loader() -> None:
    print("\n" + "=" * 64)
    print("TEST 1: encode → ShardedTrainDataset (single-worker)")
    print("=" * 64)

    tmp = tempfile.mkdtemp(prefix="blotto_sharded_smoke1_")
    try:
        # Three "source files" mimicking gen0/gen1/gen2 — different
        # seeds so each contributes distinguishable games.
        srcs = []
        for src_idx in range(3):
            p = os.path.join(tmp, f"src_{src_idx}.jsonl")
            _write_synthetic_jsonl(p, seed=10 + src_idx, n_games=40, decisions_per_game=6)
            srcs.append(p)

        cache_dir = os.path.join(tmp, "sharded_cache")
        meta = encode_dataset_sharded(
            srcs, cache_dir, n_shards=8, val_fraction=0.10, seed=1234, overhead=1.30,
        )
        # 3 sources × 40 games × 6 decisions = 720 total
        assert meta.total_train_samples() + meta.n_val == 720, (
            f"total {meta.total_train_samples() + meta.n_val} != 720"
        )
        # Round-robin per source × balanced sources should produce
        # near-equal shards. Allow some variance from the val-game
        # split happening before round-robin.
        mean = meta.total_train_samples() / meta.n_shards
        assert min(meta.shard_sizes) > mean * 0.5, (
            f"unbalanced shards: {meta.shard_sizes} (mean={mean})"
        )
        print(f"  [OK] encode: {meta.shard_sizes} shards, val={meta.n_val}")

        # Re-encode → cache hit (cache_key matches).
        meta2 = encode_dataset_sharded(
            srcs, cache_dir, n_shards=8, val_fraction=0.10, seed=1234, overhead=1.30,
        )
        assert meta2.cache_key == meta.cache_key
        print(f"  [OK] re-encode: cache hit (cache_key match)")

        # First batch shape sanity
        ds = ShardedTrainDataset(meta, seed=1234)
        ds.set_epoch(0)
        loader = DataLoader(ds, batch_size=64, num_workers=0, collate_fn=collate)
        first = next(iter(loader))
        assert first["state"].shape[1] == meta.input_dim
        assert first["policy"].shape[1] == ACTION_DIM
        assert first["legal"].dtype == torch.bool
        print(
            f"  [OK] batch shapes: state={tuple(first['state'].shape)} "
            f"policy={tuple(first['policy'].shape)} legal_dtype={first['legal'].dtype}"
        )

        # Drain epoch → all train samples covered exactly once
        ds.set_epoch(0)
        n_seen = 0
        for batch in DataLoader(ds, batch_size=64, num_workers=0, collate_fn=collate):
            n_seen += int(batch["state"].shape[0])
        assert n_seen == meta.total_train_samples()
        print(f"  [OK] full epoch drain: {n_seen} samples")

        # Determinism + epoch freshness
        def order_for(epoch: int) -> list[float]:
            ds.set_epoch(epoch)
            seq = []
            for b in DataLoader(ds, batch_size=64, num_workers=0, collate_fn=collate):
                seq.extend(b["state"][:, 351].tolist())  # turn dim, varies per sample
            return seq

        e0 = order_for(0)
        e0_again = order_for(0)
        e1 = order_for(1)
        assert e0 == e0_again, "(seed=1234, epoch=0) not reproducible"
        assert e0 != e1, "epoch 0 and epoch 1 produced identical orders"
        print(f"  [OK] determinism: epoch 0 reproducible; epoch 1 differs from epoch 0")

        # Val cache loads cleanly via the legacy Cache path
        val_cache = load_val_cache(meta)
        assert val_cache.states.shape == (meta.n_val, meta.input_dim)
        assert val_cache.variant == "classic"
        print(f"  [OK] val cache: {val_cache.states.shape}, variant=classic")

    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Test #2: multi-worker shard dispatch (hand-built cache so we don't
# have to wait for encoding when only the worker logic is interesting)
# ---------------------------------------------------------------------------

def _build_hand_cache(
    cache_dir: str, shard_sizes: list[int], n_val: int, input_dim: int,
) -> None:
    """Synthesize a sharded cache by hand. Encodes a unique global ID
    into `state[:, 0]` so we can verify the IterableDataset surfaces
    every sample exactly once."""
    os.makedirs(cache_dir, exist_ok=True)

    val = _alloc_arrays(os.path.join(cache_dir, "val"), max(1, n_val), input_dim)
    for i in range(n_val):
        val["states"][i, 0] = -1.0
        val["values"][i] = 0.0
        val["policies"][i] = 0.0
        val["legal_masks"][i] = False
        val["sampled"][i] = False
        val["game_ids"][i] = -1 - i
        val["seats"][i] = 0
    _flush_arrays(val)

    for shard_idx, size in enumerate(shard_sizes):
        a = _alloc_arrays(_shard_dir(cache_dir, shard_idx), max(1, size), input_dim)
        for i in range(size):
            a["states"][i, 0] = float(shard_idx * 10_000 + i)
            a["values"][i] = 0.0
            a["policies"][i] = 0.0
            a["legal_masks"][i] = False
            a["sampled"][i] = False
            a["game_ids"][i] = shard_idx * 10_000 + i
            a["seats"][i] = 0
        _flush_arrays(a)

    meta = {
        "cache_key": "smoke_hand",
        "variant": "classic",
        "n_shards": len(shard_sizes),
        "n_val": n_val,
        "shard_sizes": list(shard_sizes),
        "input_dim": input_dim,
        "action_dim": ACTION_DIM,
        "encoder_version": "smoke",
        "sharded_version": SHARDED_CACHE_VERSION,
        "n_orphans_dropped": 0,
        "per_shard_max": max(shard_sizes) if shard_sizes else 0,
        "val_max": n_val,
    }
    with open(os.path.join(cache_dir, "meta.json"), "w") as f:
        json.dump(meta, f)


def _drain_ids(loader: DataLoader) -> list[int]:
    out: list[int] = []
    for batch in loader:
        s = batch["state"]
        for i in range(s.shape[0]):
            out.append(int(s[i, 0].item()))
    return out


def test_multi_worker_dispatch() -> None:
    print("\n" + "=" * 64)
    print("TEST 2: multi-worker shard dispatch")
    print("=" * 64)

    tmp = tempfile.mkdtemp(prefix="blotto_sharded_smoke2_")
    try:
        # Four uneven shards so we exercise size variance + the
        # worker-id round-robin slicing on a non-trivial input.
        shard_sizes = [37, 51, 22, 64]
        _build_hand_cache(tmp, shard_sizes=shard_sizes, n_val=11, input_dim=8)

        meta = _try_load_sharded_cache(tmp, "smoke_hand")
        assert meta is not None
        ds = ShardedTrainDataset(meta, seed=42)

        expected = {
            shard_idx * 10_000 + i
            for shard_idx, size in enumerate(shard_sizes)
            for i in range(size)
        }
        for nw in (0, 1, 2, 3):
            ds.set_epoch(0)
            try:
                loader = DataLoader(ds, batch_size=10, num_workers=nw, collate_fn=collate)
                ids = _drain_ids(loader)
            except RuntimeError as e:
                if "torch_shm_manager" in str(e) or "Operation not permitted" in str(e):
                    print(
                        f"  [SKIP] num_workers={nw}: torch shm unavailable in this env "
                        "(expected to work on Linux production VM)"
                    )
                    continue
                raise
            assert len(ids) == sum(shard_sizes), (
                f"num_workers={nw}: yielded {len(ids)}, expected {sum(shard_sizes)}"
            )
            assert set(ids) == expected, f"num_workers={nw}: missing or extra ids"
            dups = [k for k, v in Counter(ids).items() if v > 1]
            assert not dups, f"num_workers={nw}: duplicates {dups[:5]}"
            print(f"  [OK] num_workers={nw}: {len(ids)} samples, no dups, full coverage")

    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--no-mw", action="store_true",
        help="Skip the multi-worker dispatch test (e.g. when running on macOS "
             "where torch_shm_manager fails with 'Operation not permitted')."
    )
    args = p.parse_args()

    test_e2e_encode_and_loader()
    if not args.no_mw:
        test_multi_worker_dispatch()

    print("\n" + "=" * 64)
    print("All sharded smoke tests passed.")
    print("=" * 64)


if __name__ == "__main__":
    main()
