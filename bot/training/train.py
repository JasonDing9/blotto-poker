"""
Train a value + policy network from self-play data.

Usage:
    python -m bot.training.train \
        --data bot/data/gen0/selfplay.jsonl \
        --out bot/data/models/gen0 \
        --epochs 20 --batch-size 512

Outputs:
    bot/data/models/gen0/best.pt          — checkpoint at min joint val_loss
                                              (deployment default)
    bot/data/models/gen0/best_v.pt        — checkpoint at min val_value_loss
                                              (best for nn-value-only mode)
    bot/data/models/gen0/best_p.pt        — checkpoint at min val_policy_loss
                                              (best for policy-prior diagnostics)
    bot/data/models/gen0/latest.pt        — full training state, saved
                                              every epoch (for resume)
    bot/data/models/gen0/training.log     — per-epoch metrics
    bot/data/models/gen0/weights.json     — runtime-loadable weights
                                              for the bot (see export.py)

Resuming after a crash or to train more epochs:

    python -m bot.training.train \
        --data bot/data/gen0/selfplay.jsonl \
        --out bot/data/models/gen0 \
        --resume bot/data/models/gen0/latest.pt \
        --epochs 20

Design choices:

  - **Disk-backed dataset by default.** Encoded samples are written to
    a directory of memory-mapped .npy files (one per array) instead
    of a single in-RAM .npz blob. This lets us train on 600k+ games
    on a 64 GB machine, where the in-RAM layout would need ~140 GB.
    The OS page cache transparently hides recently-touched pages, so
    sequential epoch passes stay fast even when the full dataset is
    larger than RAM. Pass `--cache-format npz` to fall back to the
    legacy compressed .npz layout (smaller on disk, but loaded fully
    into RAM at training time — only suitable when the dataset fits).
    Pass `--cache-format sharded` for datasets that don't fit in the
    cgroup memory limit (e.g. 600k+ games on a 77 GB pod): the
    encoder writes K balanced shards on disk and training streams
    them sequentially via an IterableDataset, so disk I/O stays
    sequential and the page cache never thrashes. See `sharded.py`.

  - **Train / val split** is done on game_id, not on individual
    decisions. Two decisions from the same game are correlated (they
    share the same eventual outcome and similar early states), so
    leaking them across the split would inflate val accuracy.

  - **Weighted exploration moves.** Decisions tagged `sampled: true`
    (taken during the early-game exploration phase) have a less
    representative MCTS visit distribution than committed moves —
    the temperature-1 sampler chose a different move than the
    network's policy target intends. We down-weight those targets
    in the policy loss by `--exploration-policy-weight 0.5`. The
    value loss uses them at full weight (the eventual outcome is
    still real).

  - **Adam, lr=1e-3, cosine decay.** Boring and works.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .encode import (
    ACTION_DIM,
    EncodedSample,
    action_dim_for,
    detect_variant,
    input_dim_for,
    iter_decisions_with_outcome,
)
from .model import BlottoNet, combined_loss, parameter_count
from .sharded import (
    DEFAULT_N_SHARDS,
    ShardedTrainDataset,
    encode_dataset_sharded,
    load_val_cache,
)


# ---------------------------------------------------------------------------
# Data loading + caching
# ---------------------------------------------------------------------------

@dataclass
class Cache:
    """On-disk cache of encoded samples. Stored as a single .npz file
    so repeated training runs avoid re-parsing JSONL. Keyed by a hash
    of the source paths + their mtimes; if any input changes we
    re-encode."""
    states: np.ndarray         # float32[N, input_dim]
    values: np.ndarray         # float32[N]
    policies: np.ndarray       # float32[N, ACTION_DIM]
    legal_masks: np.ndarray    # bool[N, ACTION_DIM]
    sampled: np.ndarray        # bool[N]
    game_ids: np.ndarray       # int32[N]
    seats: np.ndarray          # int8[N]   (0 = P1, 1 = P2)
    cache_key: str
    variant: str               # 'classic' | 'category-registry'
    td5_values: np.ndarray | None = None   # float32[N], optional
    td15_values: np.ndarray | None = None  # float32[N], optional
    lane_targets: np.ndarray | None = None  # float32[N, 5], optional

    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            states=self.states,
            values=self.values,
            policies=self.policies,
            legal_masks=self.legal_masks,
            sampled=self.sampled,
            game_ids=self.game_ids,
            seats=self.seats,
            cache_key=np.array([self.cache_key]),
            variant=np.array([self.variant]),
        )

    @classmethod
    def load(cls, path: str) -> "Cache":
        data = np.load(path, allow_pickle=False)
        # Older caches won't have the `variant` key — default to
        # 'classic' so they still load without a re-encode.
        if "variant" in data.files:
            variant = str(data["variant"][0])
        else:
            variant = "classic"
        return cls(
            states=data["states"],
            values=data["values"],
            policies=data["policies"],
            legal_masks=data["legal_masks"],
            sampled=data["sampled"],
            game_ids=data["game_ids"],
            seats=data["seats"],
            cache_key=str(data["cache_key"][0]),
            variant=variant,
        )


# Bump this whenever the on-disk Cache layout or the state/policy
# encoding changes — old caches are silently re-encoded the next
# time the user runs training, which is the right default. Any
# change to BASE_STATE_DIM or to the action layout MUST also bump
# this; otherwise users will train on stale-encoded inputs.
ENCODER_CACHE_VERSION = "v2-2026-05"  # added derived per-lane + hand histograms


def _cache_key_for(paths: list[str]) -> str:
    parts = [f"_encoder::{ENCODER_CACHE_VERSION}"]
    for p in sorted(paths):
        try:
            st = os.stat(p)
            parts.append(f"{os.path.abspath(p)}::{st.st_size}::{int(st.st_mtime)}")
        except FileNotFoundError:
            parts.append(f"{p}::missing")
    return "|".join(parts)


# Matches a "type":"decision" entry whether the JSON serializer chose
# `"type":"decision"` (no space, what the launcher writes) or
# `"type": "decision"` (with space, what `json.dumps` writes by default
# when a merge step re-serializes a record). Used by _count_decisions
# to size the encode buffers without paying full JSON parse cost.
_DECISION_LINE_RE = re.compile(rb'"type"\s*:\s*"decision"')


def _count_decisions(paths: list[str]) -> int:
    """Cheap substring scan for `"type":"decision"` records. Slightly
    overestimates the eventual sample count by the number of "orphan"
    decisions whose game_end never appeared (typical for cleanly-
    finished runs: zero orphans). The encode pass tracks the actual
    fill count and trims trailing rows, so an overestimate is safe.
    """
    total = 0
    for path in paths:
        with open(path, "rb") as f:
            for line in f:
                if _DECISION_LINE_RE.search(line):
                    total += 1
    return total


_MMAP_ARRAY_NAMES: tuple[str, ...] = (
    "states", "values", "policies", "legal_masks",
    "sampled", "game_ids", "seats",
)


def _try_load_mmap_cache(cache_dir: str, expected_key: str) -> Cache | None:
    """Probe `cache_dir` for a previously-written mmap cache. Returns
    the Cache (with arrays opened in mmap_mode='r') if everything
    matches, else None. Validation is intentionally strict: a missing
    file or a stale cache_key forces a full re-encode rather than
    silently using mismatched data."""
    meta_path = os.path.join(cache_dir, "meta.json")
    if not os.path.exists(meta_path):
        return None
    t_load = time.time()
    try:
        with open(meta_path) as f:
            meta = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"  mmap cache meta.json unreadable ({e}); re-encoding")
        return None
    if meta.get("cache_key") != expected_key:
        print(
            f"  mmap cache key mismatch — re-encoding "
            f"(was {str(meta.get('cache_key', ''))[:60]}…)"
        )
        return None
    n_valid = int(meta["n_valid"])
    arrays: dict[str, np.ndarray] = {}
    for name in _MMAP_ARRAY_NAMES:
        path = os.path.join(cache_dir, f"{name}.npy")
        if not os.path.exists(path):
            print(f"  mmap cache missing {name}.npy; re-encoding")
            return None
        arr = np.load(path, mmap_mode="r")
        if arr.shape[0] < n_valid:
            print(
                f"  mmap cache {name}.npy has {arr.shape[0]} rows < "
                f"n_valid={n_valid}; re-encoding"
            )
            return None
        arrays[name] = arr[:n_valid]
    cache = Cache(
        states=arrays["states"],
        values=arrays["values"],
        policies=arrays["policies"],
        legal_masks=arrays["legal_masks"],
        sampled=arrays["sampled"],
        game_ids=arrays["game_ids"],
        seats=arrays["seats"],
        cache_key=expected_key,
        variant=meta.get("variant", "classic"),
    )
    print(
        f"loaded cached dataset (mmap): {n_valid:,} samples from {cache_dir} "
        f"in {time.time() - t_load:.2f}s "
        f"(variant={cache.variant}, dim={cache.states.shape[1]})"
    )
    return cache


def encode_dataset(paths: list[str], cache_path: str | None = None, value_target_mode: str = "outcome") -> Cache:
    """Read JSONL shards, encode every (state, value, policy) sample,
    and stack into one big numpy bundle. Optionally cache the result
    on disk for re-use across training runs.

    Two cache layouts are supported:

      - **mmap** (default, when `cache_path` does NOT end in `.npz`):
        a directory of memory-mapped .npy files plus a meta.json.
        Encoding writes directly to disk via `np.lib.format.open_memmap`,
        and subsequent runs `mmap_mode='r'` the files. Resident memory
        is bounded by the OS page cache, not the dataset size, so 600k+
        games are trainable on a 64 GB machine. Disk usage is the
        uncompressed array size (~140 GB for 600k).

      - **npz** (legacy, when `cache_path` ends in `.npz`): a single
        compressed .npz file. Encoded fully in RAM and saved with
        `np.savez_compressed`. Smaller on disk (~30-50 GB for 600k),
        but the resident set during both encoding and training equals
        the dataset size.

    Every phase (count / encode / flush / save / load) is timed
    explicitly so first-run wall-clock is auditable.
    """
    t_total = time.time()
    cache_key = _cache_key_for(paths)
    use_mmap = cache_path is not None and not cache_path.endswith(".npz")

    if cache_path:
        if use_mmap and os.path.isdir(cache_path):
            cached_mmap = _try_load_mmap_cache(cache_path, cache_key)
            if cached_mmap is not None:
                return cached_mmap
        elif (not use_mmap) and os.path.exists(cache_path):
            t_load = time.time()
            cached = Cache.load(cache_path)
            if cached.cache_key == cache_key:
                print(
                    f"loaded cached dataset (npz, in-RAM): {cached.states.shape[0]:,} "
                    f"samples from {cache_path} in {time.time() - t_load:.1f}s "
                    f"(variant={cached.variant}, dim={cached.states.shape[1]})"
                )
                return cached
            else:
                print(
                    f"  npz cache key mismatch — re-encoding "
                    f"(was {cached.cache_key[:60]}…)"
                )

    # Detect the variant up front so a) we can fail fast on a mixed
    # dataset and b) the encoder uses the right input layout for
    # every sample.
    variant = detect_variant(paths)
    expected_dim = input_dim_for(variant)
    act_dim = action_dim_for(variant)

    print(f"counting decisions across {len(paths)} shard(s)…")
    t_count = time.time()
    n_max = _count_decisions(paths)
    t_count_elapsed = time.time() - t_count
    print(
        f"  found ~{n_max:,} decision records in {t_count_elapsed:.1f}s "
        f"({n_max / max(t_count_elapsed, 1e-3):.0f} records/s)"
    )
    if n_max == 0:
        raise RuntimeError(
            "no decision records found — are the shard paths correct?"
        )

    bytes_est = (
        n_max * expected_dim * 4   # states float32
        + n_max * act_dim * 4   # policies float32
        + n_max * act_dim       # legal_masks bool
        + n_max * 4                # values float32
        + n_max                    # sampled bool
        + n_max * 4                # game_ids int32
        + n_max                    # seats int8
    )
    storage_kind = "disk-backed mmap" if use_mmap else "in-RAM"
    print(
        f"pre-allocating encode buffers ({storage_kind}): variant={variant}, "
        f"input_dim={expected_dim}, action_dim={act_dim}, n_max={n_max:,}"
    )
    print(
        f"  estimated {'disk' if use_mmap else 'peak resident'} size: "
        f"{bytes_est / 1e9:.1f} GB"
    )

    if use_mmap:
        os.makedirs(cache_path, exist_ok=True)
        states = np.lib.format.open_memmap(
            os.path.join(cache_path, "states.npy"),
            mode="w+", dtype=np.float32, shape=(n_max, expected_dim),
        )
        values = np.lib.format.open_memmap(
            os.path.join(cache_path, "values.npy"),
            mode="w+", dtype=np.float32, shape=(n_max,),
        )
        policies = np.lib.format.open_memmap(
            os.path.join(cache_path, "policies.npy"),
            mode="w+", dtype=np.float32, shape=(n_max, act_dim),
        )
        legal_masks = np.lib.format.open_memmap(
            os.path.join(cache_path, "legal_masks.npy"),
            mode="w+", dtype=bool, shape=(n_max, act_dim),
        )
        sampled = np.lib.format.open_memmap(
            os.path.join(cache_path, "sampled.npy"),
            mode="w+", dtype=bool, shape=(n_max,),
        )
        game_ids = np.lib.format.open_memmap(
            os.path.join(cache_path, "game_ids.npy"),
            mode="w+", dtype=np.int32, shape=(n_max,),
        )
        seats = np.lib.format.open_memmap(
            os.path.join(cache_path, "seats.npy"),
            mode="w+", dtype=np.int8, shape=(n_max,),
        )
    else:
        states = np.empty((n_max, expected_dim), dtype=np.float32)
        values = np.empty(n_max, dtype=np.float32)
        policies = np.empty((n_max, act_dim), dtype=np.float32)
        legal_masks = np.empty((n_max, act_dim), dtype=bool)
        sampled = np.empty(n_max, dtype=bool)
        game_ids = np.empty(n_max, dtype=np.int32)
        seats = np.empty(n_max, dtype=np.int8)
    seat_to_idx = {"P1": 0, "P2": 1}

    print(f"encoding {len(paths)} shard(s)… (variant={variant}, input_dim={expected_dim})")
    t_encode = time.time()
    n = 0
    for sample in iter_decisions_with_outcome(paths, variant=variant, value_target_mode=value_target_mode):
        states[n] = sample.state
        values[n] = sample.value_target
        policies[n] = sample.policy_target
        legal_masks[n] = sample.legal_mask
        sampled[n] = sample.sampled
        game_ids[n] = sample.game_id
        seats[n] = seat_to_idx[sample.seat]
        n += 1
        if n % 50_000 == 0:
            elapsed = time.time() - t_encode
            print(
                f"  encoded {n:,} samples "
                f"({n / max(elapsed, 1e-3):.0f}/s, {elapsed:.0f}s elapsed)"
            )

    if n == 0:
        raise RuntimeError(
            "no samples encoded — are the shard paths correct and do the files contain decisions?"
        )
    t_encode_elapsed = time.time() - t_encode
    print(
        f"encoded {n:,} samples in {t_encode_elapsed:.1f}s "
        f"({n / max(t_encode_elapsed, 1e-3):.0f}/s avg)"
    )

    if use_mmap:
        # Flush every memmap so the on-disk file is consistent with the
        # in-memory view before we record n_valid in meta.json. Without
        # this, a crash between encode and meta.json write would leave
        # a directory cache that meta says is valid but whose .npy
        # files are still partially in the page cache.
        t_flush = time.time()
        for arr in (states, values, policies, legal_masks, sampled, game_ids, seats):
            arr.flush()
        print(f"  flushed mmap arrays to disk in {time.time() - t_flush:.1f}s")
        meta = {
            "cache_key": cache_key,
            "variant": variant,
            "n_valid": int(n),
            "n_max": int(n_max),
            "input_dim": int(expected_dim),
            "action_dim": int(act_dim),
        }
        meta_tmp = os.path.join(cache_path, "meta.json.tmp")
        meta_final = os.path.join(cache_path, "meta.json")
        with open(meta_tmp, "w") as f:
            json.dump(meta, f, indent=2)
        os.replace(meta_tmp, meta_final)
        if n < n_max:
            # Trailing rows are wasted disk but reachable only via
            # explicit indices > n_valid, which the dataset never
            # generates. We could re-write the .npy files at the smaller
            # shape, but that's a 50+ GB rewrite for typically a few
            # dozen orphan slots — not worth it.
            print(f"  note: {n_max - n} orphan slots left on disk (cache uses first {n:,} rows)")
        states_view, values_view = states[:n], values[:n]
        policies_view, legal_masks_view = policies[:n], legal_masks[:n]
        sampled_view, game_ids_view, seats_view = sampled[:n], game_ids[:n], seats[:n]
    else:
        if n < n_max:
            print(f"  trimming {n_max - n:,} orphan slots ({n:,} valid samples)")
            states_view, values_view = states[:n], values[:n]
            policies_view, legal_masks_view = policies[:n], legal_masks[:n]
            sampled_view, game_ids_view, seats_view = sampled[:n], game_ids[:n], seats[:n]
        else:
            states_view, values_view = states, values
            policies_view, legal_masks_view = policies, legal_masks
            sampled_view, game_ids_view, seats_view = sampled, game_ids, seats

    cache = Cache(
        states=states_view,
        values=values_view,
        policies=policies_view,
        legal_masks=legal_masks_view,
        sampled=sampled_view,
        game_ids=game_ids_view,
        seats=seats_view,
        cache_key=cache_key,
        variant=variant,
    )
    assert cache.states.shape[1] == expected_dim, (
        f"encoded states have {cache.states.shape[1]} dims but variant "
        f"{variant!r} expects {expected_dim} — encoder bug"
    )
    if cache_path and not use_mmap:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        t_save = time.time()
        cache.save(cache_path)
        print(
            f"  saved npz cache → {cache_path} in {time.time() - t_save:.1f}s "
            f"(compression is the bulk of this; mmap mode skips it)"
        )
    print(
        f"encode_dataset total: {time.time() - t_total:.1f}s "
        f"({'mmap' if use_mmap else 'in-RAM'} mode, {n:,} samples)"
    )
    return cache


# ---------------------------------------------------------------------------
# torch.utils.data Dataset
# ---------------------------------------------------------------------------

class BlottoDataset(Dataset):
    """Wraps an in-memory cache. Trivial __getitem__ — all the work
    happened during encoding."""

    def __init__(self, cache: Cache, indices: np.ndarray):
        self.cache = cache
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict:
        i = int(self.indices[idx])
        sample = {
            "state": self.cache.states[i],
            "value": self.cache.values[i],
            "policy": self.cache.policies[i],
            "legal": self.cache.legal_masks[i],
            "sampled": bool(self.cache.sampled[i]),
        }
        if self.cache.td5_values is not None:
            sample["td5"] = float(self.cache.td5_values[i])
            sample["td15"] = float(self.cache.td15_values[i])
        if self.cache.lane_targets is not None:
            sample["lane_targets"] = np.asarray(self.cache.lane_targets[i])
        return sample


def split_by_game(
    cache: Cache, val_fraction: float, seed: int = 1234
) -> tuple[np.ndarray, np.ndarray]:
    """Split sample indices into (train, val) such that no game is
    split across the two sets. This avoids data leakage from the fact
    that all decisions in a game share the same value target."""
    rng = np.random.default_rng(seed)
    unique_games = np.unique(cache.game_ids)
    rng.shuffle(unique_games)
    n_val_games = max(1, int(len(unique_games) * val_fraction))
    val_games = set(unique_games[:n_val_games].tolist())
    is_val = np.fromiter((int(g) in val_games for g in cache.game_ids), dtype=bool)
    train_idx = np.flatnonzero(~is_val)
    val_idx = np.flatnonzero(is_val)
    return train_idx, val_idx


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def pick_device(prefer: str | None) -> torch.device:
    if prefer == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def collate(batch: list[dict]) -> dict[str, torch.Tensor]:
    out = {
        "state": torch.from_numpy(np.stack([b["state"] for b in batch])),
        "value": torch.from_numpy(np.array([b["value"] for b in batch], dtype=np.float32)),
        "policy": torch.from_numpy(np.stack([b["policy"] for b in batch])),
        "legal": torch.from_numpy(np.stack([b["legal"] for b in batch])),
        "sampled": torch.from_numpy(np.array([b["sampled"] for b in batch], dtype=bool)),
    }
    if "td5" in batch[0]:
        out["td5"] = torch.from_numpy(np.array([b["td5"] for b in batch], dtype=np.float32))
        out["td15"] = torch.from_numpy(np.array([b["td15"] for b in batch], dtype=np.float32))
    if "lane_targets" in batch[0]:
        out["lane_targets"] = torch.from_numpy(np.stack([b["lane_targets"] for b in batch]))
    return out


def _write_training_config(out_dir: str, args: argparse.Namespace) -> None:
    """Snapshot the training invocation, parsed args, and git SHA into
    `<out_dir>/config.json` so the recipe is recoverable without
    spelunking shell history. Best-effort: failures don't block training."""
    import subprocess
    git_sha: str | None = None
    git_dirty: bool | None = None
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True,
        ).strip()
        git_dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True,
        ).strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    config = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "argv": sys.argv,
        "args": vars(args),
    }
    config_path = os.path.join(out_dir, "config.json")
    try:
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2, default=str)
        print(f"wrote training config: {config_path}")
    except OSError as e:
        print(f"warning: failed to write {config_path}: {e}", file=sys.stderr)


def train(args: argparse.Namespace) -> None:
    paths = []
    for pattern in args.data:
        matches = sorted(glob.glob(pattern))
        if not matches:
            print(f"warning: no files matched pattern {pattern!r}", file=sys.stderr)
        paths.extend(matches)
    if not paths:
        raise SystemExit(f"no data files found from patterns: {args.data}")

    os.makedirs(args.out, exist_ok=True)
    _write_training_config(args.out, args)

    # Three cache layouts:
    #   - sharded: K balanced disk shards + a small RAM-loadable val cache;
    #     the train side uses a streaming IterableDataset with sequential
    #     I/O per shard (the only choice when the dataset > cgroup RAM).
    #   - mmap (legacy default): a single directory of mmap'd .npy files
    #     with random-access shuffling. Fine if the dataset fits in cache.
    #   - npz (legacy): single compressed .npz, fully loaded into RAM.
    is_sharded = args.cache_format == "sharded"
    if not args.cache:
        cache_path = None
    elif args.cache_format == "mmap":
        cache_path = os.path.join(args.out, "dataset_cache")
    elif args.cache_format == "npz":
        cache_path = os.path.join(args.out, "dataset.npz")
    else:  # sharded — handled separately below
        cache_path = None

    if is_sharded:
        if not args.cache:
            raise SystemExit(
                "--cache-format sharded requires --cache (sharded layout "
                "writes its own cache directory; --no-cache is not supported)"
            )
        cache_dir = os.path.join(args.out, "dataset_cache_sharded")
        td_lambdas = [float(x) for x in args.td_lambdas.split(",")] if args.aux_heads else None
        sharded_meta = encode_dataset_sharded(
            paths,
            cache_dir,
            n_shards=args.n_shards,
            val_fraction=args.val_fraction,
            seed=1234,  # matches split_by_game's hardcoded seed for parity
            overhead=args.shard_overhead,
            value_target_mode=args.value_target,
            td_lambdas=td_lambdas,
            aux_lanes=args.aux_lanes,
        )
        # Val is small enough to live as a regular RAM-loaded Cache so the
        # existing BlottoDataset / sanity_check / split_by_game paths Just
        # Work for evaluation. `cache` below stands in as the source of
        # variant + input_dim metadata for downstream code that expects a
        # Cache-shaped object.
        cache = load_val_cache(sharded_meta)
        n_train = sharded_meta.total_train_samples()
        n_val = sharded_meta.n_val
        if n_val == 0:
            raise SystemExit(
                "sharded cache has no val samples — increase --val-fraction "
                "or check that input files contain at least one game per shard"
            )
        print(
            f"split: {n_train:,} train / {n_val:,} val "
            f"(sharded — {sharded_meta.n_shards} shards, "
            f"min={min(sharded_meta.shard_sizes):,}, "
            f"max={max(sharded_meta.shard_sizes):,}, "
            f"mean={int(np.mean(sharded_meta.shard_sizes)):,} per shard)"
        )
    else:
        cache = encode_dataset(paths, cache_path=cache_path, value_target_mode=args.value_target)
        train_idx, val_idx = split_by_game(cache, args.val_fraction)
        print(f"split: {len(train_idx):,} train / {len(val_idx):,} val "
              f"(by game, {len(np.unique(cache.game_ids[train_idx])):,} train games, "
              f"{len(np.unique(cache.game_ids[val_idx])):,} val games)")

    device = pick_device(args.device)
    print(f"device: {device}")

    if is_sharded:
        train_ds: torch.utils.data.Dataset = ShardedTrainDataset(
            sharded_meta, seed=1234,
        )
        val_ds = BlottoDataset(cache, np.arange(n_val))
    else:
        train_ds = BlottoDataset(cache, train_idx)
        val_ds = BlottoDataset(cache, val_idx)

    # IterableDataset handles its own per-epoch shuffle in __iter__;
    # passing shuffle=True to DataLoader would raise. Map-style
    # BlottoDataset still wants shuffle=True (DataLoader generates a
    # fresh permutation per epoch).
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=(not is_sharded),
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
        collate_fn=collate,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size * 2, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
        collate_fn=collate,
    )

    input_dim = cache.states.shape[1]
    act_dim = action_dim_for(cache.variant)
    model = BlottoNet(
        hidden=args.hidden,
        head_hidden=args.head_hidden,
        input_dim=input_dim,
        action_dim=act_dim,
        aux_heads=args.aux_heads,
        aux_lanes=args.aux_lanes,
    ).to(device)

    # Separate parameters into "decay" (weight matrices in Linear layers)
    # and "no decay" (biases + LayerNorm γ/β). Decaying LayerNorm's scale
    # parameters collapses them toward 0, which makes every layer's
    # output → 0 and the whole network → constant. This is the standard
    # split used in every modern training pipeline (BERT, GPT, AlphaZero,
    # Maia, LC0): only decay rank-2+ weight matrices.
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "bias" in name or "ln" in name.lower():
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    print(
        f"model: {parameter_count(model):,} parameters "
        f"(variant={cache.variant}, input_dim={input_dim}, action_dim={act_dim}, "
        f"hidden={args.hidden}, head_hidden={args.head_hidden}, weight_decay={args.weight_decay:g})"
    )
    print(
        f"  decayed params:    {sum(p.numel() for p in decay_params):,} "
        f"({len(decay_params)} tensors, weight matrices only)"
    )
    print(
        f"  no-decay params:   {sum(p.numel() for p in no_decay_params):,} "
        f"({len(no_decay_params)} tensors, biases + LayerNorm γ/β)"
    )

    optimizer = torch.optim.Adam(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * max(1, len(train_loader)),
    )

    # --- Resume from checkpoint (optional). Restores model + optimizer +
    # scheduler + RNG + best-val tracking so a continued run is byte-for-byte
    # equivalent to never having stopped. ---
    start_epoch = 1
    best_val_loss = float("inf")
    best_val_v_loss = float("inf")
    best_val_p_loss = float("inf")
    if args.resume:
        if not os.path.exists(args.resume):
            raise SystemExit(f"--resume path does not exist: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        ckpt_variant = ckpt.get("variant", "classic")
        ckpt_input_dim = ckpt.get("input_dim", input_dim)
        if ckpt_variant != cache.variant:
            raise SystemExit(
                f"checkpoint variant {ckpt_variant!r} does not match dataset "
                f"variant {cache.variant!r}; refusing to resume"
            )
        if ckpt_input_dim != input_dim:
            raise SystemExit(
                f"checkpoint input_dim {ckpt_input_dim} does not match "
                f"dataset input_dim {input_dim}; refusing to resume"
            )
        try:
            model.load_state_dict(ckpt["model_state"], strict=not (args.aux_heads or args.aux_lanes))
        except RuntimeError as e:
            raise SystemExit(
                f"failed to load model state from {args.resume}: {e}\n"
                f"\nThis usually means the checkpoint was trained with a different\n"
                f"model architecture (e.g. before LayerNorm was added). Start a\n"
                f"fresh training run instead of resuming."
            ) from e
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        if "torch_rng_state" in ckpt:
            torch.set_rng_state(ckpt["torch_rng_state"].cpu())
        if "cuda_rng_state" in ckpt and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ckpt["cuda_rng_state"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        best_val_v_loss = float(ckpt.get("best_val_v_loss", float("inf")))
        best_val_p_loss = float(ckpt.get("best_val_p_loss", float("inf")))
        print(
            f"resumed from {args.resume}: starting at epoch {start_epoch}, "
            f"best val loss so far = {best_val_loss:.4f} "
            f"(v={best_val_v_loss:.4f} p={best_val_p_loss:.4f})"
        )
        if start_epoch > args.epochs:
            print(
                f"checkpoint is already at epoch {start_epoch - 1} ≥ --epochs "
                f"{args.epochs}; nothing to do. Pass a larger --epochs to "
                f"continue training."
            )
            return

    # Per-metric checkpoint saver. We track three "best" checkpoints in
    # parallel — best joint val_loss (the deployment default), best value-head
    # loss, and best policy-head loss — because the two heads peak at
    # different epochs (val_v_loss tends to peak early, val_p_loss late).
    # Saving them separately lets downstream tournament/calibration work
    # pick the right checkpoint per mode without retraining tricks.
    def _save_named_ckpt(name: str, epoch: int, val_metrics: dict[str, float]) -> str:
        ckpt_path = os.path.join(args.out, name)
        torch.save(
            {
                "model_state": model.state_dict(),
                "epoch": epoch,
                "val_loss": val_metrics["loss"],
                "val_value_loss": val_metrics["value_loss"],
                "val_policy_loss": val_metrics["policy_loss"],
                "val_corr": val_metrics["value_corr"],
                "val_kl": val_metrics["policy_kl"],
                "args": vars(args),
                "input_dim": input_dim,
                "action_dim": act_dim,
                "variant": cache.variant,
            },
            ckpt_path,
        )
        return ckpt_path

    # Append to the training log if resuming, otherwise create fresh. Either
    # way the per-epoch row appended at the bottom of each iteration is the
    # same format.
    log_path = os.path.join(args.out, "training.log")
    log_mode = "a" if (args.resume and os.path.exists(log_path)) else "w"
    with open(log_path, log_mode) as logf:
        if log_mode == "w":
            header = ("epoch\tphase\tloss\tvalue_loss\tpolicy_loss\t"
                      "policy_kl\ttarget_entropy\tvalue_corr\tepoch_secs")
            if args.aux_heads:
                header += "\taux_td5_loss\taux_td15_loss"
            logf.write(header + "\n")
        for epoch in range(start_epoch, args.epochs + 1):
            # ShardedTrainDataset uses (seed, epoch) to pick the shard
            # order + within-shard permutations for this pass. Skipping
            # this would replay the same shuffle every epoch.
            if is_sharded:
                train_ds.set_epoch(epoch)
            t0 = time.time()
            model.train()
            train_metrics = _run_epoch(
                model, train_loader, optimizer, scheduler, device,
                policy_weight=args.policy_weight,
                exploration_policy_weight=args.exploration_policy_weight,
                desc=f"epoch {epoch} train",
                aux_weight_td5=args.aux_weight_td5 if args.aux_heads else 0.0,
                aux_weight_td15=args.aux_weight_td15 if args.aux_heads else 0.0,
                aux_weight_lanes=args.aux_weight_lanes if args.aux_lanes else 0.0,
            )
            train_secs = time.time() - t0

            t0 = time.time()
            model.eval()
            with torch.no_grad():
                val_metrics = _run_epoch(
                    model, val_loader, None, None, device,
                    policy_weight=args.policy_weight,
                    exploration_policy_weight=args.exploration_policy_weight,
                    desc=f"epoch {epoch} val",
                    aux_weight_td5=args.aux_weight_td5 if args.aux_heads else 0.0,
                    aux_weight_td15=args.aux_weight_td15 if args.aux_heads else 0.0,
                    aux_weight_lanes=args.aux_weight_lanes if args.aux_lanes else 0.0,
                )
            val_secs = time.time() - t0

            # CE = KL + H(target). The KL column shows the *learnable* part;
            # the H column shows the irreducible target entropy floor that
            # makes raw CE look static when KL is actually still moving.
            # value_corr is direction-only and has no noise floor.
            aux_str = ""
            if args.aux_heads:
                aux_str = (f" aux5={train_metrics['aux_td5_loss']:.4f}"
                           f" aux15={train_metrics['aux_td15_loss']:.4f}")
            print(
                f"epoch {epoch:3d} | "
                f"train loss={train_metrics['loss']:.4f} "
                f"(v={train_metrics['value_loss']:.4f} corr={train_metrics['value_corr']:+.3f} "
                f"p={train_metrics['policy_loss']:.4f} KL={train_metrics['policy_kl']:.4f} "
                f"H={train_metrics['target_entropy']:.4f}{aux_str}) {train_secs:.1f}s | "
                f"val loss={val_metrics['loss']:.4f} "
                f"(v={val_metrics['value_loss']:.4f} corr={val_metrics['value_corr']:+.3f} "
                f"p={val_metrics['policy_loss']:.4f} KL={val_metrics['policy_kl']:.4f} "
                f"H={val_metrics['target_entropy']:.4f}) {val_secs:.1f}s"
            )
            for phase, m, secs in (("train", train_metrics, train_secs), ("val", val_metrics, val_secs)):
                row = (f"{epoch}\t{phase}\t{m['loss']:.6f}\t{m['value_loss']:.6f}\t"
                       f"{m['policy_loss']:.6f}\t{m['policy_kl']:.6f}\t"
                       f"{m['target_entropy']:.6f}\t{m['value_corr']:.6f}\t{secs:.1f}")
                if args.aux_heads:
                    row += f"\t{m['aux_td5_loss']:.6f}\t{m['aux_td15_loss']:.6f}"
                logf.write(row + "\n")
            logf.flush()

            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                ckpt_path = _save_named_ckpt("best.pt", epoch, val_metrics)
                print(f"  ↑ new best (val_loss): {best_val_loss:.4f} → {ckpt_path}")
            if val_metrics["value_loss"] < best_val_v_loss:
                best_val_v_loss = val_metrics["value_loss"]
                ckpt_path = _save_named_ckpt("best_v.pt", epoch, val_metrics)
                print(f"  ↑ new best (val_v_loss): {best_val_v_loss:.4f} → {ckpt_path}")
            if val_metrics["policy_loss"] < best_val_p_loss:
                best_val_p_loss = val_metrics["policy_loss"]
                ckpt_path = _save_named_ckpt("best_p.pt", epoch, val_metrics)
                print(f"  ↑ new best (val_p_loss): {best_val_p_loss:.4f} → {ckpt_path}")

            # Save full training state every epoch so `--resume` can pick up
            # exactly where we left off (Adam moments, cosine LR position,
            # RNG, best-val tracking). Written atomically via tmp + rename
            # so a crash mid-write doesn't corrupt the file.
            latest_path = os.path.join(args.out, "latest.pt")
            latest_tmp = latest_path + ".tmp"
            latest_payload = {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "epoch": epoch,
                "best_val_loss": best_val_loss,
                "best_val_v_loss": best_val_v_loss,
                "best_val_p_loss": best_val_p_loss,
                "args": vars(args),
                "input_dim": input_dim,
                "action_dim": act_dim,
                "variant": cache.variant,
                "torch_rng_state": torch.get_rng_state(),
            }
            if torch.cuda.is_available():
                latest_payload["cuda_rng_state"] = torch.cuda.get_rng_state_all()
            torch.save(latest_payload, latest_tmp)
            os.replace(latest_tmp, latest_path)

    print(
        f"\ndone. best val_loss = {best_val_loss:.4f} "
        f"(v={best_val_v_loss:.4f} p={best_val_p_loss:.4f})"
    )
    print(f"  → {os.path.join(args.out, 'best.pt')}    (joint val_loss)")
    print(f"  → {os.path.join(args.out, 'best_v.pt')}  (val_value_loss)")
    print(f"  → {os.path.join(args.out, 'best_p.pt')}  (val_policy_loss)")
    print(f"  → {log_path}")
    print("\nTo export weights for the bot, run (per checkpoint):")
    print(f"  python -m bot.training.export --ckpt {os.path.join(args.out, 'best.pt')} \\")
    print(f"      --out {os.path.join(args.out, 'weights.json')}")


def _run_epoch(
    model: BlottoNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    device: torch.device,
    policy_weight: float,
    exploration_policy_weight: float,
    desc: str,
    aux_weight_td5: float = 0.0,
    aux_weight_td15: float = 0.0,
    aux_weight_lanes: float = 0.0,
) -> dict[str, float]:
    """Run one pass over `loader`. If `optimizer` is None we're in eval
    mode (no backward, no scheduler step).

    Returns aggregate metrics:
        loss, value_loss, policy_loss   — what backprop optimizes
        target_entropy, policy_kl       — diagnostic decomposition
        value_corr_num/den_a/den_b      — running sums for Pearson on value head

    The CE = KL + H(target) decomposition is logged so you can watch the
    *learnable* component of the policy loss (KL) move, separate from the
    irreducible target-entropy floor that inflates raw CE.
    """
    is_train = optimizer is not None
    accum = {"loss": 0.0, "value_loss": 0.0, "policy_loss": 0.0,
             "target_entropy": 0.0, "policy_kl": 0.0,
             "aux_td5_loss": 0.0, "aux_td15_loss": 0.0, "aux_lanes_loss": 0.0}
    n_seen = 0

    sum_pred = 0.0
    sum_target = 0.0
    sum_pred_sq = 0.0
    sum_target_sq = 0.0
    sum_pred_target = 0.0

    iterator = tqdm(loader, desc=desc, leave=False, disable=not sys.stderr.isatty())
    for batch in iterator:
        state = batch["state"].to(device, non_blocking=True)
        value = batch["value"].to(device, non_blocking=True)
        policy = batch["policy"].to(device, non_blocking=True)
        legal = batch["legal"].to(device, non_blocking=True)
        sampled = batch["sampled"].to(device, non_blocking=True)

        model_out = model(state)
        value_pred, policy_logits = model_out[0], model_out[1]
        aux_idx = 2
        aux_td5_pred = aux_td15_pred = aux_lanes_pred = None
        if model.aux_heads:
            aux_td5_pred = model_out[aux_idx]
            aux_td15_pred = model_out[aux_idx + 1]
            aux_idx += 2
        if model.aux_lanes:
            aux_lanes_pred = model_out[aux_idx]

        value_loss = (value_pred.squeeze(-1) - value).pow(2).mean()

        # Per-sample policy loss with weighting. We use -1e9 (not -inf) for
        # masked positions: log_softmax(-1e9) is finite, so (target=0) *
        # (log_prob=finite) = 0, avoiding the IEEE 754 trap that 0 * -inf = NaN.
        masked_logits = policy_logits.masked_fill(~legal, -1e9)
        log_probs = torch.nn.functional.log_softmax(masked_logits, dim=-1)
        per_sample_policy = -(policy * log_probs).sum(dim=-1)
        sample_w = torch.where(
            sampled,
            torch.full_like(per_sample_policy, exploration_policy_weight),
            torch.ones_like(per_sample_policy),
        )
        policy_loss = (per_sample_policy * sample_w).sum() / sample_w.sum().clamp(min=1.0)

        loss = value_loss + policy_weight * policy_loss

        aux_td5_loss_val = 0.0
        aux_td15_loss_val = 0.0
        if aux_td5_pred is not None and "td5" in batch:
            td5_target = batch["td5"].to(device, non_blocking=True)
            td15_target = batch["td15"].to(device, non_blocking=True)
            aux_td5_loss = (aux_td5_pred.squeeze(-1) - td5_target).pow(2).mean()
            aux_td15_loss = (aux_td15_pred.squeeze(-1) - td15_target).pow(2).mean()
            loss = loss + aux_weight_td5 * aux_td5_loss + aux_weight_td15 * aux_td15_loss
            aux_td5_loss_val = float(aux_td5_loss.detach())
            aux_td15_loss_val = float(aux_td15_loss.detach())

        aux_lanes_loss_val = 0.0
        if aux_lanes_pred is not None and "lane_targets" in batch:
            lane_target = batch["lane_targets"].to(device, non_blocking=True)
            aux_lanes_loss = (aux_lanes_pred - lane_target).pow(2).mean()
            loss = loss + aux_weight_lanes * aux_lanes_loss
            aux_lanes_loss_val = float(aux_lanes_loss.detach())

        if is_train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

        # Diagnostics (no_grad — never affect backprop). Computed inside
        # the train loop too because reading the same tensors a second time
        # in eval mode would double our compute. The cost is one extra
        # softmax + sum per batch.
        with torch.no_grad():
            target_entropy_per = -(policy * torch.log(policy.clamp_min(1e-10))).sum(dim=-1)
            target_entropy = target_entropy_per.mean()
            policy_kl = (per_sample_policy - target_entropy_per).mean()

            vp = value_pred.squeeze(-1).double()
            vt = value.double()
            sum_pred += float(vp.sum())
            sum_target += float(vt.sum())
            sum_pred_sq += float((vp * vp).sum())
            sum_target_sq += float((vt * vt).sum())
            sum_pred_target += float((vp * vt).sum())

        bs = state.shape[0]
        accum["loss"] += float(loss.detach()) * bs
        accum["value_loss"] += float(value_loss.detach()) * bs
        accum["policy_loss"] += float(policy_loss.detach()) * bs
        accum["target_entropy"] += float(target_entropy.detach()) * bs
        accum["policy_kl"] += float(policy_kl.detach()) * bs
        accum["aux_td5_loss"] += aux_td5_loss_val * bs
        accum["aux_td15_loss"] += aux_td15_loss_val * bs
        accum["aux_lanes_loss"] += aux_lanes_loss_val * bs
        n_seen += bs

        iterator.set_postfix(loss=f"{accum['loss']/max(1,n_seen):.4f}")

    out = {k: v / max(1, n_seen) for k, v in accum.items()}

    # Pearson correlation between predicted value and target outcome.
    # Direction-only, magnitude-blind — this is what MCTS actually cares
    # about, and unlike MSE it has no irreducible noise floor (correlation
    # of 0 = no signal, 1 = perfect ranking, regardless of outcome variance).
    n = max(1, n_seen)
    mean_p = sum_pred / n
    mean_t = sum_target / n
    var_p = max(1e-12, sum_pred_sq / n - mean_p * mean_p)
    var_t = max(1e-12, sum_target_sq / n - mean_t * mean_t)
    cov = sum_pred_target / n - mean_p * mean_t
    out["value_corr"] = cov / (var_p ** 0.5 * var_t ** 0.5)
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--data", nargs="+", required=True,
        help="One or more JSONL paths or globs (e.g. 'bot/data/gen0/selfplay.jsonl').",
    )
    p.add_argument("--out", required=True, help="Output directory for checkpoints / logs.")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=256, help="Trunk hidden width.")
    p.add_argument("--head-hidden", type=int, default=64,
                   help="Width of the per-head bottleneck. The policy head's "
                        "trunk→head_hidden→267 path is the tightest part of "
                        "the network; bumping to 128 helps if policy seems "
                        "expressively bottlenecked.")
    p.add_argument("--weight-decay", type=float, default=1e-4,
                   help="L2 weight decay (Adam), applied ONLY to weight "
                        "matrices, not to biases or LayerNorm γ/β. 1e-4 "
                        "matches AlphaZero. Setting to 0 turns off all "
                        "explicit regularization.")
    p.add_argument("--val-fraction", type=float, default=0.05, help="Fraction of GAMES held out for validation.")
    p.add_argument("--policy-weight", type=float, default=1.0)
    p.add_argument(
        "--value-target", choices=["outcome", "root-q"], default="outcome",
        help="Value target source. 'outcome' uses game winner {-1,0,+1}. "
             "'root-q' uses the visit-weighted MCTS root-Q at each decision.",
    )
    p.add_argument(
        "--exploration-policy-weight", type=float, default=0.5,
        help="Weight applied to the policy loss for exploration-sampled decisions. "
             "Lower (e.g. 0.0) excludes them from policy training entirely.",
    )
    p.add_argument("--aux-heads", action="store_true", default=False,
                   help="Enable auxiliary TD value heads for training (discarded at inference).")
    p.add_argument("--aux-weight-td5", type=float, default=1.0,
                   help="Loss weight for the short-horizon (lambda=0.83) auxiliary TD head.")
    p.add_argument("--aux-weight-td15", type=float, default=1.0,
                   help="Loss weight for the long-horizon (lambda=0.94) auxiliary TD head.")
    p.add_argument("--td-lambdas", type=str, default="0.83,0.94",
                   help="Comma-separated lambda values for TD auxiliary heads.")
    p.add_argument("--aux-lanes", action="store_true", default=False,
                   help="Enable per-lane outcome auxiliary head (5 outputs, predicts lane winners).")
    p.add_argument("--aux-weight-lanes", type=float, default=1.0,
                   help="Loss weight for the per-lane outcome auxiliary head.")
    p.add_argument("--num-workers", type=int, default=4,
                   help="DataLoader worker count. Bump higher (8-16) when "
                        "using --cache-format mmap on a slow disk to keep "
                        "the GPU fed; disk reads happen in worker processes "
                        "in parallel with the main-thread training step.")
    p.add_argument("--device", choices=["cpu", "cuda", "mps"], default=None)
    p.add_argument("--cache", action="store_true", default=True,
                   help="Cache encoded dataset under --out (on by default; disable with --no-cache).")
    p.add_argument("--no-cache", dest="cache", action="store_false")
    p.add_argument(
        "--cache-format", choices=["mmap", "npz", "sharded"], default="mmap",
        help="Encoded-dataset cache layout. `mmap` (default) writes a "
             "single directory of memory-mapped .npy files; works whenever "
             "the encoded dataset fits in OS page cache. `npz` writes a "
             "compressed in-RAM blob (smaller on disk, but loaded fully "
             "into RAM at training time). `sharded` writes K balanced "
             "disk shards + a small RAM-loadable val cache, and trains via "
             "a streaming IterableDataset that reads one shard at a time "
             "with sequential I/O — required when the dataset is larger "
             "than the cgroup memory limit (e.g. 600k+ games on a 77 GB "
             "pod), where `mmap` thrashes the page cache and `npz` OOMs.",
    )
    p.add_argument(
        "--n-shards", type=int, default=DEFAULT_N_SHARDS,
        help="Number of train shards when --cache-format sharded. Each "
             "shard is read sequentially during training, so larger n "
             "= smaller per-shard buffer (less RAM per worker) but more "
             "file overhead. Default is 64; 128 is reasonable for >600k "
             "games on a tight memory budget.",
    )
    p.add_argument(
        "--shard-overhead", type=float, default=1.20,
        help="Per-shard capacity multiplier when --cache-format sharded. "
             "Each shard is sized to ceil(n_total * (1-val_fraction) / "
             "n_shards * overhead) rows. 1.20 (default) wastes ~20%% of "
             "disk vs. exact sizing but absorbs the variance from "
             "round-robin balancing across files of unequal size. Bump "
             "if encoding fails with 'shard buffer overflow'.",
    )
    p.add_argument(
        "--resume", type=str, default=None,
        help="Path to a latest.pt checkpoint to resume training from. "
             "Restores model, optimizer (Adam moments), scheduler (cosine LR "
             "position), and RNG. The dataset variant + input_dim must match.",
    )
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
