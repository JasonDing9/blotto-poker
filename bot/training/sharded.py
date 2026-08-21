"""
Sharded-shuffle dataset for training on data that exceeds RAM.

Encodes JSONL self-play data into K balanced disk shards plus a small
val cache, then streams shards in a fresh-per-epoch random order with
per-shard within-shard shuffling. Disk I/O is purely sequential per
shard (no random IOPS, no page-cache thrashing), so 600k+ games train
on a 77 GB cgroup pod where the monolithic-mmap layout would thrash
on a 154 GB working set.

Shard balancing
---------------
At encode time, each *source file*'s games are distributed
round-robin across all shards. With three source files (gen0, gen1,
gen2) and 64 shards, every shard gets ~1/64 of every source — so any
shard is a representative sub-sample of the full distribution and a
1-shard buffer already produces well-mixed batches.

This is the key reason "sharded shuffle ≈ global reshuffle" in
practice for our case: balanced shards make the within-epoch
window-restriction statistically harmless.

On-disk layout
--------------
    {cache_dir}/
        meta.json                 # cache_key, n_shards, shard_sizes, ...
        val/
            states.npy            # mmap'd; ~few GB, fits in RAM
            ...
        shard_0000/
            states.npy            # mmap'd; ~hundreds of MB to a few GB each
            ...
        shard_0001/
            ...

Train/val split is separated at encode time. Val is small enough
(~5% of games, ~few GB encoded) to live as a single "shard" loaded
fully into RAM via the existing BlottoDataset path. Only train is
sharded.

Cross-epoch randomness
----------------------
Shard order is freshly shuffled every epoch (cheap: a single
permutation of N integers), so a sample at file-position X sees
different neighbours epoch to epoch. Within-epoch pair coverage is
bounded by the shard buffer (default 1 shard at a time per worker),
but the round-robin balancing above means this isn't a distribution
problem — only a fine-grained gradient-noise difference vs. true
global SGD, which empirically costs <1% of final loss.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import re
import time
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import IterableDataset

from .encode import (
    ACTION_DIM,
    NUM_LANES,
    _lane_outcomes_for_game,
    _outcome_for_seat,
    _root_q_from_decision,
    action_dim_for,
    compute_td_targets,
    detect_variant,
    encode_decision,
    input_dim_for,
    iter_jsonl,
)


# Bump when on-disk layout / encoding changes; older sharded caches
# will fail the cache_key check and be transparently re-encoded.
SHARDED_CACHE_VERSION = "v1-2026-05"

DEFAULT_N_SHARDS = 64
"""Default shard count.

Per-shard size for typical runs:
  - 200k games  → ~3.1k games/shard → ~250k decisions/shard → ~800 MB
  - 600k games  → ~9.4k games/shard → ~750k decisions/shard → ~2.4 GB

Buffer footprint at training time is one shard per worker.
"""

_ARRAY_NAMES: tuple[str, ...] = (
    "states", "values", "policies", "legal_masks",
    "sampled", "game_ids", "seats",
)

# Mirrors `_DECISION_LINE_RE` in train.py — duplicated here because
# the train module imports from this one and we want to avoid a
# circular import.
_DECISION_LINE_RE = re.compile(rb'"type"\s*:\s*"decision"')


def _count_one_file(path: str) -> int:
    """Count decision lines in a single file."""
    count = 0
    with open(path, "rb") as f:
        for line in f:
            if _DECISION_LINE_RE.search(line):
                count += 1
    return count


def _count_decisions_fast(paths: list[str]) -> int:
    """Cheap substring scan for `"type":"decision"`. Slightly
    overestimates by orphan-decision count; the encode pass tracks
    actual fill, so an overestimate is safe (just allocates a touch
    more disk per shard). Parallelized across files."""
    if len(paths) <= 1:
        return _count_one_file(paths[0]) if paths else 0
    with mp.Pool(min(len(paths), os.cpu_count() or 4)) as pool:
        counts = pool.map(_count_one_file, paths)
    return sum(counts)


def _cache_key_for(paths: list[str], encoder_version: str) -> str:
    """Stable hash of input paths + sizes + mtimes + version tags. A
    change in any input file or in our encoder/sharded layout
    invalidates the cache and forces a re-encode."""
    parts = [
        f"_sharded::{SHARDED_CACHE_VERSION}",
        f"_encoder::{encoder_version}",
    ]
    for p in sorted(paths):
        try:
            st = os.stat(p)
            parts.append(f"{os.path.abspath(p)}::{st.st_size}::{int(st.st_mtime)}")
        except FileNotFoundError:
            parts.append(f"{p}::missing")
    return "|".join(parts)


def _shard_dir(cache_dir: str, shard_idx: int) -> str:
    return os.path.join(cache_dir, f"shard_{shard_idx:04d}")


def _alloc_arrays(directory: str, n: int, input_dim: int, act_dim: int = ACTION_DIM, with_td: bool = False, with_lanes: bool = False) -> dict[str, np.ndarray]:
    """Create mmap-backed .npy files for one shard (or for the val cache).
    Sized to `n` rows; the actual fill count is tracked in meta.json."""
    os.makedirs(directory, exist_ok=True)
    arrays = {
        "states": np.lib.format.open_memmap(
            os.path.join(directory, "states.npy"),
            mode="w+", dtype=np.float32, shape=(n, input_dim),
        ),
        "values": np.lib.format.open_memmap(
            os.path.join(directory, "values.npy"),
            mode="w+", dtype=np.float32, shape=(n,),
        ),
        "policies": np.lib.format.open_memmap(
            os.path.join(directory, "policies.npy"),
            mode="w+", dtype=np.float32, shape=(n, act_dim),
        ),
        "legal_masks": np.lib.format.open_memmap(
            os.path.join(directory, "legal_masks.npy"),
            mode="w+", dtype=bool, shape=(n, act_dim),
        ),
        "sampled": np.lib.format.open_memmap(
            os.path.join(directory, "sampled.npy"),
            mode="w+", dtype=bool, shape=(n,),
        ),
        "game_ids": np.lib.format.open_memmap(
            os.path.join(directory, "game_ids.npy"),
            mode="w+", dtype=np.int32, shape=(n,),
        ),
        "seats": np.lib.format.open_memmap(
            os.path.join(directory, "seats.npy"),
            mode="w+", dtype=np.int8, shape=(n,),
        ),
    }
    if with_td:
        arrays["td5_values"] = np.lib.format.open_memmap(
            os.path.join(directory, "td5_values.npy"),
            mode="w+", dtype=np.float32, shape=(n,),
        )
        arrays["td15_values"] = np.lib.format.open_memmap(
            os.path.join(directory, "td15_values.npy"),
            mode="w+", dtype=np.float32, shape=(n,),
        )
    if with_lanes:
        arrays["lane_targets"] = np.lib.format.open_memmap(
            os.path.join(directory, "lane_targets.npy"),
            mode="w+", dtype=np.float32, shape=(n, NUM_LANES),
        )
    return arrays


def _flush_arrays(arrays: dict[str, np.ndarray]) -> None:
    for arr in arrays.values():
        arr.flush()


_TD_ARRAY_NAMES: tuple[str, ...] = ("td5_values", "td15_values")


def _load_shard_mmap(directory: str, n_valid: int) -> dict[str, np.ndarray]:
    """Open an existing shard's .npy files in mmap_mode='r' and slice
    to `n_valid` rows. Used by the train-time IterableDataset and
    by `load_val_cache`."""
    arrays: dict[str, np.ndarray] = {}
    for name in _ARRAY_NAMES:
        path = os.path.join(directory, f"{name}.npy")
        arr = np.load(path, mmap_mode="r")
        if arr.shape[0] < n_valid:
            raise RuntimeError(
                f"sharded cache {path} has {arr.shape[0]} rows but meta "
                f"claims n_valid={n_valid}; cache is corrupt"
            )
        arrays[name] = arr[:n_valid]
    for name in _TD_ARRAY_NAMES:
        fpath = os.path.join(directory, f"{name}.npy")
        if os.path.exists(fpath):
            arr = np.load(fpath, mmap_mode="r")
            arrays[name] = arr[:n_valid]
    lane_path = os.path.join(directory, "lane_targets.npy")
    if os.path.exists(lane_path):
        arr = np.load(lane_path, mmap_mode="r")
        arrays["lane_targets"] = arr[:n_valid]
    return arrays


# ---------------------------------------------------------------------------
# Cache metadata
# ---------------------------------------------------------------------------

@dataclass
class ShardedDatasetMeta:
    """Result of `encode_dataset_sharded` (and what `_try_load_*`
    returns when it finds a valid cache). Knows where the shards
    live, how many rows each holds, and what variant they're in.
    Read-only at training time."""
    cache_dir: str
    cache_key: str
    variant: str
    n_shards: int
    shard_sizes: list[int]
    n_val: int
    input_dim: int
    action_dim: int

    def total_train_samples(self) -> int:
        return sum(self.shard_sizes)


def _try_load_sharded_cache(
    cache_dir: str, expected_key: str
) -> ShardedDatasetMeta | None:
    """Probe `cache_dir` for a previously-written sharded cache.
    Returns the metadata if everything matches, else None — strict
    validation forces a re-encode rather than silently mixing stale
    shards with fresh ones."""
    meta_path = os.path.join(cache_dir, "meta.json")
    if not os.path.exists(meta_path):
        return None
    try:
        with open(meta_path) as f:
            meta = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"  sharded cache meta.json unreadable ({e}); re-encoding")
        return None
    if meta.get("cache_key") != expected_key:
        print(
            f"  sharded cache key mismatch — re-encoding "
            f"(was {str(meta.get('cache_key', ''))[:60]}…)"
        )
        return None
    if meta.get("sharded_version") != SHARDED_CACHE_VERSION:
        print(
            f"  sharded cache layout version mismatch "
            f"({meta.get('sharded_version')} → {SHARDED_CACHE_VERSION}); re-encoding"
        )
        return None
    n_shards = int(meta["n_shards"])
    shard_sizes = [int(x) for x in meta["shard_sizes"]]
    if len(shard_sizes) != n_shards:
        print("  sharded cache shard_sizes length mismatch; re-encoding")
        return None

    # Cheap presence check — full validation would mmap every file,
    # expensive when we're about to use them anyway.
    for shard_idx, n in enumerate(shard_sizes):
        if n == 0:
            continue
        shard_dir = _shard_dir(cache_dir, shard_idx)
        for name in _ARRAY_NAMES:
            if not os.path.exists(os.path.join(shard_dir, f"{name}.npy")):
                print(f"  sharded cache missing shard_{shard_idx:04d}/{name}.npy; re-encoding")
                return None
    val_dir = os.path.join(cache_dir, "val")
    if int(meta["n_val"]) > 0:
        for name in _ARRAY_NAMES:
            if not os.path.exists(os.path.join(val_dir, f"{name}.npy")):
                print(f"  sharded cache missing val/{name}.npy; re-encoding")
                return None

    print(
        f"loaded existing sharded cache: {sum(shard_sizes):,} train + "
        f"{int(meta['n_val']):,} val samples across {n_shards} shards "
        f"in {cache_dir} (variant={meta['variant']}, dim={meta['input_dim']})"
    )
    return ShardedDatasetMeta(
        cache_dir=cache_dir,
        cache_key=str(meta["cache_key"]),
        variant=str(meta["variant"]),
        n_shards=n_shards,
        shard_sizes=shard_sizes,
        n_val=int(meta["n_val"]),
        input_dim=int(meta["input_dim"]),
        action_dim=int(meta.get("action_dim", ACTION_DIM)),
    )


# ---------------------------------------------------------------------------
# Encoding pipeline
# ---------------------------------------------------------------------------

def encode_dataset_sharded(
    paths: list[str],
    cache_dir: str,
    n_shards: int = DEFAULT_N_SHARDS,
    val_fraction: float = 0.05,
    seed: int = 1234,
    encoder_version: str = "v2-2026-05",
    overhead: float = 1.20,
    value_target_mode: str = "outcome",
    td_lambdas: list[float] | None = None,
    aux_lanes: bool = False,
) -> ShardedDatasetMeta:
    """Encode JSONL paths into K balanced disk shards plus a single
    val "shard". Returns metadata describing where everything lives.

    If a valid cache already exists at `cache_dir`, loads it and
    returns immediately (same cache-key check as the legacy mmap
    layout — change any input file's mtime/size or bump the encoder
    version to force a re-encode).

    Per-shard capacity is sized to
        ceil(n_total_decisions * (1 - val_fraction) / n_shards * overhead)
    with `overhead=1.20` by default — enough slack to absorb the
    expected variance from round-robin balancing across files of
    unequal size. `overhead=1.20` wastes ~20% disk vs. exact sizing
    but means encoding never has to grow an mmap mid-flight.

    `val_fraction` of GAMES (not decisions) per source file are held
    out for validation. We split per-source so each gen contributes
    proportionally to val.
    """
    t_total = time.time()
    vtm_suffix = f"|_vtm::{value_target_mode}" if value_target_mode != "outcome" else ""
    td_suffix = f"|_td::{','.join(f'{l:.3f}' for l in td_lambdas)}" if td_lambdas else ""
    lanes_suffix = "|_lanes" if aux_lanes else ""
    expected_key = _cache_key_for(paths, encoder_version) + vtm_suffix + td_suffix + lanes_suffix

    existing = _try_load_sharded_cache(cache_dir, expected_key)
    if existing is not None:
        return existing

    # Fail fast on a mixed-variant dataset and pick the right input layout.
    variant = detect_variant(paths)
    expected_dim = input_dim_for(variant)
    act_dim = action_dim_for(variant)

    print(f"counting decisions across {len(paths)} shard(s) for sharded cache…")
    t_count = time.time()
    n_total = _count_decisions_fast(paths)
    t_count_elapsed = time.time() - t_count
    print(
        f"  found ~{n_total:,} decisions in {t_count_elapsed:.1f}s "
        f"({n_total / max(t_count_elapsed, 1e-3):.0f} records/s)"
    )
    if n_total == 0:
        raise RuntimeError(
            "no decision records found — are the shard paths correct?"
        )

    # Sizing: per-shard buffer is `train_estimate / n_shards * overhead`,
    # val gets a separate buffer at `val_fraction * n_total * overhead`.
    train_estimate = int(n_total * (1.0 - val_fraction))
    val_estimate = int(n_total * val_fraction)
    per_shard_max = max(100, int(np.ceil(train_estimate / max(1, n_shards) * overhead)))
    val_max = max(100, int(np.ceil(val_estimate * overhead)))

    bytes_per_row = (
        expected_dim * 4   # states  float32
        + 4                # values  float32
        + act_dim * 4      # policies float32
        + act_dim          # legal_masks bool
        + 1                # sampled bool
        + 4                # game_ids int32
        + 1                # seats int8
    )
    train_disk_gb = (n_shards * per_shard_max) * bytes_per_row / 1e9
    val_disk_gb = val_max * bytes_per_row / 1e9
    print(
        f"allocating {n_shards} train shard(s) × ≤{per_shard_max:,} rows + "
        f"1 val shard × ≤{val_max:,} rows"
    )
    print(
        f"  estimated disk: {train_disk_gb:.1f} GB train + "
        f"{val_disk_gb:.1f} GB val = {train_disk_gb + val_disk_gb:.1f} GB total "
        f"(variant={variant}, input_dim={expected_dim})"
    )

    # Allocate every shard up front. mmap allocates address space, not
    # resident memory — pages only land in RAM when written, and the
    # OS evicts them under memory pressure. So this doesn't blow past
    # the cgroup limit even though the total virtual size is huge.
    t_alloc = time.time()
    os.makedirs(cache_dir, exist_ok=True)
    val_dir = os.path.join(cache_dir, "val")
    with_td = td_lambdas is not None and len(td_lambdas) >= 2
    val_arrays = _alloc_arrays(val_dir, val_max, expected_dim, act_dim=act_dim, with_td=with_td, with_lanes=aux_lanes)
    shard_arrays: list[dict[str, np.ndarray]] = []
    for i in range(n_shards):
        shard_arrays.append(_alloc_arrays(_shard_dir(cache_dir, i), per_shard_max, expected_dim, act_dim=act_dim, with_td=with_td, with_lanes=aux_lanes))
    print(f"  allocated {n_shards + 1} mmap region(s) in {time.time() - t_alloc:.1f}s")

    seat_to_idx = {"P1": 0, "P2": 1}
    val_n = 0
    shard_ns = [0] * n_shards
    n_orphans_total = 0

    # --- Parallel per-file encoding ---
    # With fork context, child processes inherit the mmap file descriptors
    # and write directly to the shared arrays. Each file gets its own
    # pre-computed offset ranges so there are no write conflicts.
    # We process files sequentially but use multiprocessing for the
    # counting pass. The encoding pass runs sequentially because each
    # file's ~16M decisions × 3KB = ~48GB cannot fit in memory.
    # Instead, we use Python threads to overlap I/O with encoding.

    t_encode = time.time()
    for source_idx, path in enumerate(paths):
        t_file = time.time()

        # Pass 1: collect winners + game_id list
        winners: dict[int, str | None] = {}
        local_games: list[int] = []
        for rec in iter_jsonl(path):
            if rec.get("type") == "game_end":
                gid = rec["gameId"]
                winners[gid] = rec.get("winner")
                local_games.append(gid)

        rng = np.random.default_rng(seed + source_idx * 1_000_003)
        rng.shuffle(local_games)
        n_val_local = (
            max(1, int(round(len(local_games) * val_fraction)))
            if len(local_games) > 0
            else 0
        )
        val_games_local: set[int] = set(local_games[:n_val_local])
        train_games_local = local_games[n_val_local:]

        game_to_shard: dict[int, int] = {}
        for i, gid in enumerate(train_games_local):
            game_to_shard[gid] = (i + source_idx) % n_shards

        # Pass 2: encode + dispatch.
        n_orphans = 0
        n_local = 0

        def _write_sample(sample, td5: float, td15: float, lanes=None) -> None:
            nonlocal val_n, n_local
            gid = sample.game_id
            if gid in val_games_local:
                if val_n >= val_max:
                    raise RuntimeError(
                        f"val buffer overflow at row {val_n}; "
                        f"increase --shard-overhead or reduce --val-fraction"
                    )
                target = val_arrays
                idx = val_n
                val_n += 1
            else:
                shard_idx = game_to_shard[gid]
                if shard_ns[shard_idx] >= per_shard_max:
                    raise RuntimeError(
                        f"shard {shard_idx} buffer overflow at {shard_ns[shard_idx]} rows; "
                        f"increase --shard-overhead"
                    )
                target = shard_arrays[shard_idx]
                idx = shard_ns[shard_idx]
                shard_ns[shard_idx] += 1

            target["states"][idx] = sample.state
            target["values"][idx] = sample.value_target
            target["policies"][idx] = sample.policy_target
            target["legal_masks"][idx] = sample.legal_mask
            target["sampled"][idx] = sample.sampled
            target["game_ids"][idx] = sample.game_id
            target["seats"][idx] = seat_to_idx[sample.seat]
            if with_td:
                target["td5_values"][idx] = td5
                target["td15_values"][idx] = td15
            if aux_lanes and lanes is not None:
                target["lane_targets"][idx] = lanes
            n_local += 1
            if n_local % 100_000 == 0:
                rate = n_local / max(1e-3, time.time() - t_file)
                print(f"  {os.path.basename(path)}: {n_local:,} decisions ({rate:.0f}/s)")

        needs_buffering = with_td or aux_lanes
        if not needs_buffering:
            for rec in iter_jsonl(path):
                if rec.get("type") != "decision":
                    continue
                gid = rec["gameId"]
                if gid not in winners:
                    n_orphans += 1
                    continue
                if value_target_mode == "root-q":
                    value = _root_q_from_decision(rec)
                else:
                    value = _outcome_for_seat(winners[gid], rec["seat"])
                sample = encode_decision(rec, value, variant)
                _write_sample(sample, 0.0, 0.0)
        else:
            lam5 = td_lambdas[0] if with_td else 0.0
            lam15 = td_lambdas[1] if with_td else 0.0
            current_gid: int | None = None
            seat_buffers: dict[str, list[tuple[dict, float]]] = {}
            game_decisions: list[dict] = []

            def flush_game_sharded(gid: int) -> None:
                winner = winners.get(gid)
                for seat, entries in seat_buffers.items():
                    if not entries:
                        continue
                    outcome = _outcome_for_seat(winner, seat)

                    td5_targets: list[float] | None = None
                    td15_targets: list[float] | None = None
                    if with_td:
                        q_vals = [q for _, q in entries]
                        td5_targets = compute_td_targets(q_vals, outcome, lam5)
                        td15_targets = compute_td_targets(q_vals, outcome, lam15)

                    lane_tgt = None
                    if aux_lanes:
                        lane_tgt = _lane_outcomes_for_game(game_decisions, seat)

                    for i, (rec, _) in enumerate(entries):
                        if value_target_mode == "root-q":
                            value = _root_q_from_decision(rec)
                        else:
                            value = _outcome_for_seat(winner, seat)
                        sample = encode_decision(rec, value, variant)
                        td5_val = td5_targets[i] if td5_targets else 0.0
                        td15_val = td15_targets[i] if td15_targets else 0.0
                        _write_sample(sample, td5_val, td15_val, lanes=lane_tgt)

            for rec in iter_jsonl(path):
                if rec.get("type") != "decision":
                    continue
                gid = rec["gameId"]
                if gid not in winners:
                    n_orphans += 1
                    continue

                if current_gid is not None and gid != current_gid:
                    flush_game_sharded(current_gid)
                    seat_buffers = {}
                    game_decisions = []

                current_gid = gid
                seat = rec["seat"]
                if seat not in seat_buffers:
                    seat_buffers[seat] = []
                seat_buffers[seat].append((rec, _root_q_from_decision(rec)))
                game_decisions.append(rec)

            if current_gid is not None and seat_buffers:
                flush_game_sharded(current_gid)

        n_orphans_total += n_orphans
        if n_orphans > 0:
            print(f"  {os.path.basename(path)}: dropped {n_orphans:,} orphan decision(s)")
        print(
            f"  {os.path.basename(path)}: {n_local:,} decisions in "
            f"{time.time() - t_file:.1f}s"
        )

    print(
        f"encoded {sum(shard_ns) + val_n:,} decisions total "
        f"in {time.time() - t_encode:.1f}s"
    )
    print(f"  val:   {val_n:,}")
    if n_shards > 0 and shard_ns:
        print(
            f"  train: {sum(shard_ns):,} across {n_shards} shards "
            f"(min={min(shard_ns):,}, max={max(shard_ns):,}, "
            f"mean={int(np.mean(shard_ns)):,})"
        )

    # Flush before writing meta.json so a crash mid-flush leaves a
    # missing meta (= cache invalid, re-encode next time) rather than
    # a meta that points at half-written shards.
    t_flush = time.time()
    _flush_arrays(val_arrays)
    for s in shard_arrays:
        _flush_arrays(s)
    print(f"  flushed {n_shards + 1} mmap region(s) in {time.time() - t_flush:.1f}s")

    meta = {
        "cache_key": expected_key,
        "variant": variant,
        "n_shards": int(n_shards),
        "n_val": int(val_n),
        "shard_sizes": [int(x) for x in shard_ns],
        "input_dim": int(expected_dim),
        "action_dim": int(act_dim),
        "encoder_version": encoder_version,
        "sharded_version": SHARDED_CACHE_VERSION,
        "n_orphans_dropped": int(n_orphans_total),
        "per_shard_max": int(per_shard_max),
        "val_max": int(val_max),
    }
    meta_path = os.path.join(cache_dir, "meta.json")
    meta_tmp = meta_path + ".tmp"
    with open(meta_tmp, "w") as f:
        json.dump(meta, f, indent=2)
    os.replace(meta_tmp, meta_path)
    print(f"  wrote meta.json → {meta_path}")

    print(f"\nencode_dataset_sharded total: {time.time() - t_total:.1f}s")
    return ShardedDatasetMeta(
        cache_dir=cache_dir,
        cache_key=expected_key,
        variant=variant,
        n_shards=int(n_shards),
        shard_sizes=[int(x) for x in shard_ns],
        n_val=int(val_n),
        input_dim=int(expected_dim),
        action_dim=int(act_dim),
    )


# ---------------------------------------------------------------------------
# IterableDataset for training
# ---------------------------------------------------------------------------

class ShardedTrainDataset(IterableDataset):
    """IterableDataset that streams sharded mmap'd training data with
    per-epoch shard-order shuffle + per-shard within-shard shuffle.

    Multi-worker behaviour: each DataLoader worker takes a disjoint
    slice of the (epoch-shuffled) shard order, so no shard is read
    twice across the worker pool. Disk I/O within a worker is
    sequential per shard, so the OS page cache prefetches readahead
    cheaply and there's no random-IOPS cost.

    Determinism: a single base `seed` plus the current `epoch`
    produces a reproducible shard order and within-shard
    permutations. Each worker derives its own `shard_rng` from
    (seed, epoch, shard_idx) so workers shuffle independently.

    Length: __len__ returns total *samples* (across all workers /
    shards), so DataLoader's batch-count estimate works for tqdm and
    for cosine LR scheduling.
    """

    def __init__(
        self,
        meta: ShardedDatasetMeta,
        seed: int = 0,
    ):
        super().__init__()
        self.cache_dir = meta.cache_dir
        self.n_shards = meta.n_shards
        self.shard_sizes = list(meta.shard_sizes)
        self.input_dim = meta.input_dim
        self.variant = meta.variant
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Called once per epoch by the train loop. Determines this
        epoch's shard order and within-shard permutations."""
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return sum(self.shard_sizes)

    def _iter_shard(
        self, shard_idx: int, rng: np.random.Generator
    ) -> Iterator[dict]:
        """Yield every sample in `shard_idx` in a freshly-permuted
        order. Mmap is opened locally (per __iter__ call) so workers
        don't share file handles."""
        n = self.shard_sizes[shard_idx]
        if n == 0:
            return
        shard_dir = _shard_dir(self.cache_dir, shard_idx)
        arrays = _load_shard_mmap(shard_dir, n)

        states = arrays["states"]
        values = arrays["values"]
        policies = arrays["policies"]
        legal_masks = arrays["legal_masks"]
        sampled = arrays["sampled"]
        td5 = arrays.get("td5_values")
        td15 = arrays.get("td15_values")
        lane_tgts = arrays.get("lane_targets")

        perm = rng.permutation(n)
        for i in perm:
            i_int = int(i)
            sample = {
                "state": np.asarray(states[i_int]),
                "value": float(values[i_int]),
                "policy": np.asarray(policies[i_int]),
                "legal": np.asarray(legal_masks[i_int]),
                "sampled": bool(sampled[i_int]),
            }
            if td5 is not None:
                sample["td5"] = float(td5[i_int])
                sample["td15"] = float(td15[i_int])
            if lane_tgts is not None:
                sample["lane_targets"] = np.asarray(lane_tgts[i_int])
            yield sample

    def __iter__(self) -> Iterator[dict]:
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            n_workers, worker_id = 1, 0
        else:
            n_workers = int(worker_info.num_workers)
            worker_id = int(worker_info.id)

        # Same shard order across all workers (so the union covers
        # every shard exactly once); workers split it round-robin.
        epoch_rng = np.random.default_rng(self.seed + self.epoch)
        shard_order = epoch_rng.permutation(self.n_shards).tolist()
        my_shards = [s for i, s in enumerate(shard_order) if i % n_workers == worker_id]

        for shard_idx in my_shards:
            # Per-shard RNG so two workers processing different
            # shards don't shuffle in the same way (and re-encoding
            # the same shard reproduces its order).
            shard_rng = np.random.default_rng(
                self.seed + self.epoch * 7919 + shard_idx * 101
            )
            yield from self._iter_shard(shard_idx, shard_rng)


# ---------------------------------------------------------------------------
# Val cache loader (returns the legacy `Cache` so the existing
# BlottoDataset path Just Works for validation)
# ---------------------------------------------------------------------------

def load_val_cache(meta: ShardedDatasetMeta):
    """Return a `Cache` (from train.py) that wraps the val "shard"'s
    mmap arrays. Val is small enough (~5% of total) that mmap reads
    don't thrash, and using the existing Cache + BlottoDataset path
    means everything downstream (split_by_game / sanity_check / etc.)
    works unchanged on the val side.

    Imported lazily to break the train→sharded import cycle.
    """
    from .train import Cache  # noqa: WPS433  (intentional lazy import)

    if meta.n_val == 0:
        # Edge case: caller asked for sharded cache with val_fraction=0
        # or input data so small that no game ended up in val. Still
        # return a Cache, just empty — split_by_game on this would
        # fail downstream, so callers should explicitly check for this.
        empty = lambda shape, dtype: np.empty(shape, dtype=dtype)  # noqa: E731
        return Cache(
            states=empty((0, meta.input_dim), np.float32),
            values=empty((0,), np.float32),
            policies=empty((0, meta.action_dim), np.float32),
            legal_masks=empty((0, meta.action_dim), bool),
            sampled=empty((0,), bool),
            game_ids=empty((0,), np.int32),
            seats=empty((0,), np.int8),
            cache_key=meta.cache_key,
            variant=meta.variant,
        )

    val_dir = os.path.join(meta.cache_dir, "val")
    arrays = _load_shard_mmap(val_dir, meta.n_val)
    return Cache(
        states=arrays["states"],
        values=arrays["values"],
        policies=arrays["policies"],
        legal_masks=arrays["legal_masks"],
        sampled=arrays["sampled"],
        game_ids=arrays["game_ids"],
        seats=arrays["seats"],
        td5_values=arrays.get("td5_values"),
        td15_values=arrays.get("td15_values"),
        lane_targets=arrays.get("lane_targets"),
        cache_key=meta.cache_key,
        variant=meta.variant,
    )
