"""
JSONL → tensor encoding for Blotto Poker self-play data.

The data generator (`bot/datagen.ts` and `bot/datagen-launcher.ts`)
writes records like:

    { "type":"manifest", "variant":"classic"|"category-registry", ... }
    { "type":"decision", "gameId":N, "turn":T, "seat":"P1"|"P2",
      "state": { myHand:[{s,r}...], lanes:[{id,owner,me,opp}...],
                 registryBurns?:{me:{HandCategory:int}, opp:{...}} },
      "rootVisits":[{m:Move,v:visits,q:meanValue}...],
      "iterations":N, "played":Move, "sampled":bool, "decisionMs":N }
    { "type":"game_end", "gameId":N, "winner":"P1"|"P2"|"Draw"|null, "turns":T, "durationMs":N }

This module turns those decisions into:

    state_tensor  : float32[INPUT_DIM_FOR_VARIANT]
    value_target  : float32           in {-1, 0, +1} (filled in from
                                       the matching game_end)
    policy_target : float32[ACTION_DIM]   (normalized visit counts;
                                            zero on illegal actions)
    legal_mask    : bool[ACTION_DIM]

The action layout (267 dims) is shared across variants. The state
layout has a variant-specific tail block — see `STATE_LAYOUT_VERSION`
and the per-variant constants below. The TypeScript bot reads weights
produced by this encoding and reproduces the layout exactly, so do
NOT change the offsets without coordinating with the runtime
inference code.

State encoding (431 base dims in v2, all variants):

    [0   :  52)  myHand:                52 binary (one per (suit,rank))
    [52  : 104)  knownInOpponentHand:   52 binary
    [104 : 156)  faceUpCard:            52 binary (all-zero when none)
    [156 : 351)  per-lane v1 block × 5: 195 = 5 lanes × 39 — see below
    [351 : 354)  scalar features:       deckSize/35, oppHandSize/12, turn/100
    [354 : 414)  per-lane v2 derived × 5: 60 = 5 lanes × 12 — see _encode_side_derived
    [414 : 431)  hand histograms:       17 = 13 rank-hist + 4 suit-hist over my hand

  Per-lane v1 block (39 dims, repeated for lanes 1..5):
      [0  : 13)  my-side rank histogram (count of each rank 2..14)
      [13 : 17)  my-side suit histogram (count of each suit C/D/H/S)
      [17 : 18)  my-side card count (normalized /5)
      [18 : 31)  opp-side rank histogram
      [31 : 35)  opp-side suit histogram
      [35 : 36)  opp-side card count (normalized /5)
      [36 : 39)  owner one-hot: [me, opp, none]

  Per-lane v2 derived block (12 dims, repeated for lanes 1..5):
      [0 : 6)   me-side derived  (max-rank, second-max-rank, max-suit,
                                  is-monochrome, is-straight-possible,
                                  straight-high-rank — see _encode_side_derived)
      [6 : 12)  opp-side derived (same 6 features for the opponent's side)

Variant tail blocks (appended after the 431 base dims):

  classic              → no tail. INPUT_DIM = 431.
  category-registry    → 16-dim registry tail at [431 : 447).
                         INPUT_DIM = 447.
                         Layout: 8 floats for me, then 8 for opp.
                         Each float is the count of that
                         HandCategory's burn slot used (registry
                         burn count for that category, normalized to
                         /4 since chains max out around 3-4 entries
                         before hitting HighCard).
                         Categories ordered to match REGISTRY_CATEGORIES:
                         StraightFlush, FourOfAKind, FullHouse,
                         Flush, Straight, ThreeOfAKind, TwoPair,
                         OnePair.
                         HighCard is omitted (it's the unbounded
                         floor — no claim limit — so its count
                         carries no decision-relevant signal).
                         RoyalFlush is omitted: Royal hands burn the
                         StraightFlush slot in the engine, so any
                         RoyalFlush burn count emitted by an older
                         shard is folded into StraightFlush at load
                         time.

The v2 derived per-lane features and hand histograms (added 2026-05)
are pure feature engineering on top of the v1 binary card bits and
rank/suit histograms — no information is added that the model couldn't
in principle learn from the raw v1 features. They exist because at
~100k training games and ~270k params the model has been struggling
to learn pair-/flush-/straight-strength from histograms alone (the
value head correlates poorly with the heuristic it's supposed to
distill). Pre-summing rank/suit counts and pre-computing flush/
straight feasibility removes ~5 layers of arithmetic the model would
otherwise have to memorize.

Action encoding (267 dims total, both variants):

    [0   : 260)  play(rank, suit, lane) — index = ((rank-2)*4 + suit_idx)*5 + (lane-1)
    [260 : 262)  draw(deck), draw(faceUp)
    [262 : 267)  claim(lane 1..5)

The category-registry variant *could* in principle want a wider
action space `(laneId, claimCategory)` for the claim portion. We
deliberately don't widen it: the heuristic + game-rule analysis (see
`bot/heuristic.ts → scoreClaimAction` docstring) shows the optimal
policy claims iff doing so wins the game outright, and when it does
it's always best to take the engine's auto-pick (the cheapest-burning
interpretation that locks). So `(kind: 'claim', laneId)` covers the
full optimal action space for both variants — no policy-head changes
needed.

We rely on the perspective baked in by the generator — every record
already records `state` from the seat-to-move's POV ("myHand" =
current player's hand, "me"/"opp" inside lanes are oriented to that
seat). So the network sees a single canonical orientation and
doesn't need to learn seat invariance.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Iterator

import numpy as np

# --- pinned dimensions ---

# v1 base block, kept as a named constant so we can compute offsets
# clearly. Layout is documented in `encode_state` below; do not edit
# the value without bumping `BASE_STATE_DIM` and the runtime mirror
# in `bot/nn-encode.ts`.
V1_BASE_DIM = 52 + 52 + 52 + 5 * 39 + 3        # 354

# v2 derived per-lane features (added 2026-05) — six per side, two
# sides per lane, five lanes. See `_encode_side_derived` for the
# layout. Pure feature engineering on top of the v1 histograms; no
# information added that the histograms didn't already imply, but
# the model can read them in O(1) instead of having to learn
# multi-dim sums + maxes from scratch.
LANE_DERIVED_BASE = V1_BASE_DIM                  # 354
LANE_DERIVED_DIMS_PER_SIDE = 6                   # max_rank_count, second_max_rank_count,
                                                  # max_suit_count, is_monochrome,
                                                  # is_straight_possible, straight_high_rank
LANE_DERIVED_DIMS_PER_LANE = LANE_DERIVED_DIMS_PER_SIDE * 2  # 12 (me + opp)
LANE_DERIVED_TOTAL = 5 * LANE_DERIVED_DIMS_PER_LANE          # 60

# v2 hand-level histograms — also derived from the v1 binary card
# bits, but pre-summed so "do I have 3 spades?" is a single dim
# read instead of a 13-bit sum the model has to learn.
HAND_HIST_BASE = LANE_DERIVED_BASE + LANE_DERIVED_TOTAL      # 414
HAND_RANK_HIST_DIMS = 13                                      # one per rank 2..A
HAND_SUIT_HIST_DIMS = 4                                       # one per suit C/D/H/S
HAND_HIST_TOTAL = HAND_RANK_HIST_DIMS + HAND_SUIT_HIST_DIMS   # 17

# v2 base block. Variant-specific tails (e.g. registry burns) are
# appended after this.
BASE_STATE_DIM = V1_BASE_DIM + LANE_DERIVED_TOTAL + HAND_HIST_TOTAL  # 431
ACTION_DIM = 260 + 2 + 5                       # 267 (classic)
ACTION_DIM_REGISTRY = 260 + 4 + 5 + 1          # 270 (registry: +3 faceUp slots, +1 mulligan)

# Per-variant input dimensions. Keep these in sync with the bot's
# runtime inference layout.
REGISTRY_BURNS_DIM = 8 * 2  # 8 categories × 2 players (HighCard + Royal omitted)
# Registry-v2 extended features (after burns):
#   face-up slots 1-2: 52×2 = 104
#   face-up timers: 3 (normalized /5)
#   mulligans remaining: 2 (me/opp, normalized /2)
#   unseen pool: 52 binary
#   straight gaps per lane per side: 5×2 = 10
#   towers owned count: 2 (me/opp, normalized /5)
#   first-player flag: 1
REGISTRY_V2_DIM = 104 + 3 + 2 + 52 + 10 + 2 + 1  # 174
REGISTRY_TAIL_DIM = REGISTRY_BURNS_DIM + REGISTRY_V2_DIM  # 190

INPUT_DIM_BY_VARIANT: dict[str, int] = {
    "classic": BASE_STATE_DIM,                                # 431
    "category-registry": BASE_STATE_DIM + REGISTRY_TAIL_DIM,  # 621
}

# Backwards-compatible alias so existing call sites that don't yet
# know about variants still resolve to the classic layout.
INPUT_DIM = INPUT_DIM_BY_VARIANT["classic"]

# Categories tracked in the per-player registry block, in the same
# order as `REGISTRY_CATEGORIES` in
# `game/variants/registry-claim.ts`. Two omissions:
#   - HighCard: the unbounded floor (no claim limit, no downrank
#     slot to track).
#   - RoyalFlush: collapsed into the StraightFlush slot. Royal hands
#     burn StraightFlush in the engine, so the registry only ever
#     surfaces 8 distinct burn counters.
REGISTRY_CATEGORIES = (
    "StraightFlush",
    "FourOfAKind",
    "FullHouse",
    "Flush",
    "Straight",
    "ThreeOfAKind",
    "TwoPair",
    "OnePair",
)
REGISTRY_CATEGORY_IDX = {cat: i for i, cat in enumerate(REGISTRY_CATEGORIES)}
# Used to normalize burn counts into a roughly [0, 1] range so the
# trunk doesn't see a magnitude difference between binary card
# indicators and integer burn counts. Most chains cap at 3-4 entries
# before HighCard, so /4 keeps it tame.
REGISTRY_BURN_NORM = 4.0

SUITS = ["C", "D", "H", "S"]
SUIT_IDX = {s: i for i, s in enumerate(SUITS)}
RANKS = list(range(2, 15))               # 2..14 (Ace = 14)
RANK_IDX = {r: i for i, r in enumerate(RANKS)}

CARD_INDEX_COUNT = len(RANKS) * len(SUITS)  # 52


def input_dim_for(variant: str) -> int:
    """Return the input vector size for the given game variant.
    Defaults to the classic layout if a manifest doesn't carry a
    `variant` field (legacy datasets pre-date the variant flag)."""
    return INPUT_DIM_BY_VARIANT.get(variant, BASE_STATE_DIM)


def _card_index(card: dict) -> int:
    """Turn `{s:'S', r:10}` into a [0, 52) index. Stable across runs."""
    return RANK_IDX[card["r"]] * 4 + SUIT_IDX[card["s"]]


def _set_cards_binary(out: np.ndarray, offset: int, cards: list[dict]) -> None:
    """Set binary indicators for each card in `cards` into out[offset:offset+52]."""
    for c in cards:
        out[offset + _card_index(c)] = 1.0


# --- v2 derived feature helpers ---

def _build_straight_windows() -> list[tuple[frozenset[int], int]]:
    """All 10 possible 5-rank straight windows: 9 standard + 1 wheel.

    Each entry is `(rank_indices_in_window, high_rank_idx)`. Standard
    windows have high rank from index 4 (rank 6) to index 12 (rank A).
    The wheel A-2-3-4-5 uses indices {12, 0, 1, 2, 3} with high
    rank index 3 (rank 5). High-rank index is normalized by /12 in
    `_encode_side_derived` so it lands in [0, 1].
    """
    out: list[tuple[frozenset[int], int]] = []
    for start in range(9):                              # ranks 2..10 as low
        out.append((frozenset(range(start, start + 5)), start + 4))
    out.append((frozenset({12, 0, 1, 2, 3}), 3))        # wheel: A-2-3-4-5
    return out


_STRAIGHT_WINDOWS = _build_straight_windows()


def _encode_side_derived(out: np.ndarray, base: int, cards: list[dict]) -> None:
    """Write the 6 derived features for one side of a lane at [base : base + 6).

    Layout (must match `encodeSideDerived` in `bot/nn-encode.ts`
    exactly — both encoders are tested for parity):

      [0] max_rank_count          — pair (2) / trips (3) / quads (4)
      [1] second_max_rank_count   — disambiguates two-pair (2,2) and
                                    full house (3,2) from pair-with-
                                    kicker / trips-with-kicker
      [2] max_suit_count          — flush strength + flush-draw size
      [3] is_monochrome           — flush still mathematically possible
                                    (1.0 iff all cards same suit)
      [4] is_straight_possible    — straight still mathematically possible
                                    (1.0 iff some 5-window is feasible
                                     in the remaining slots)
      [5] straight_high_rank      — normalized index of the highest
                                    feasible straight's top rank
                                    (in [0, 1]); 0 when no straight
                                    is reachable

    Counts are kept as raw values (0..5) to match the existing rank/
    suit histogram convention. `straight_high_rank` is /12 because
    rank is ordinal — magnitude difference between A-high and 5-high
    matters for tie-breaks.

    Empty-tower edge case: both `is_monochrome` and `is_straight_
    possible` are vacuously true (no cards have constrained anything
    yet), and `straight_high_rank` is 1.0 (highest straight still
    reachable). Counts stay 0.
    """
    n = len(cards)
    if n == 0:
        out[base + 3] = 1.0
        out[base + 4] = 1.0
        out[base + 5] = 1.0
        return

    rank_counts = [0] * 13
    suit_counts = [0] * 4
    for c in cards:
        rank_counts[RANK_IDX[c["r"]]] += 1
        suit_counts[SUIT_IDX[c["s"]]] += 1

    # max_rank + second_max_rank: single pass over the 13-bin histogram.
    max_rank = 0
    second_rank = 0
    for r in rank_counts:
        if r > max_rank:
            second_rank = max_rank
            max_rank = r
        elif r > second_rank:
            second_rank = r
    max_suit = max(suit_counts)

    out[base + 0] = float(max_rank)
    out[base + 1] = float(second_rank)
    out[base + 2] = float(max_suit)
    out[base + 3] = 1.0 if max_suit == n else 0.0

    cards_remaining = 5 - n
    best_high_idx = -1
    for ranks_in_window, high_idx in _STRAIGHT_WINDOWS:
        # Count distinct ranks present in this window (rank_counts > 0).
        count = sum(1 for r in ranks_in_window if rank_counts[r] > 0)
        ranks_needed = 5 - count
        if ranks_needed <= cards_remaining and high_idx > best_high_idx:
            best_high_idx = high_idx

    if best_high_idx >= 0:
        out[base + 4] = 1.0
        out[base + 5] = best_high_idx / 12.0


def _encode_lane_derived(out: np.ndarray, base: int, lane: dict) -> None:
    """Fill the 12-dim derived block for a lane at [base : base + 12)."""
    _encode_side_derived(out, base, lane["me"])
    _encode_side_derived(out, base + LANE_DERIVED_DIMS_PER_SIDE, lane["opp"])


def _encode_hand_histograms(out: np.ndarray, base: int, hand: list[dict]) -> None:
    """Pre-summed rank + suit histograms over my hand at
    [base : base + 17). Strictly redundant with the 52 binary card
    bits at offsets [0, 52), but pre-summing means the model can
    answer "how many spades do I have?" with a single dim read
    instead of a 13-bit sum. Cheap to add, removes one learning hop.
    """
    for c in hand:
        out[base + RANK_IDX[c["r"]]] += 1.0
        out[base + 13 + SUIT_IDX[c["s"]]] += 1.0


def _encode_lane(out: np.ndarray, base: int, lane: dict) -> None:
    """Fill the 39-dim per-lane block at [base:base+39]."""
    me = lane["me"]
    opp = lane["opp"]
    # my-side rank histogram
    for c in me:
        out[base + RANK_IDX[c["r"]]] += 1.0
    # my-side suit histogram
    for c in me:
        out[base + 13 + SUIT_IDX[c["s"]]] += 1.0
    # my-side count (normalized /5)
    out[base + 17] = len(me) / 5.0
    # opp-side rank histogram
    for c in opp:
        out[base + 18 + RANK_IDX[c["r"]]] += 1.0
    # opp-side suit histogram
    for c in opp:
        out[base + 31 + SUIT_IDX[c["s"]]] += 1.0
    # opp-side count (normalized /5)
    out[base + 35] = len(opp) / 5.0
    # owner one-hot — the generator emits "P1"/"P2"/"None"; we
    # remap to "me"/"opp"/"none" using the seat field on the
    # decision record. That mapping happens in encode_decision below;
    # here we just emit none/owner status if pre-mapped.
    owner = lane["_owner_relative"]   # injected by encode_decision
    if owner == "me":
        out[base + 36] = 1.0
    elif owner == "opp":
        out[base + 37] = 1.0
    else:
        out[base + 38] = 1.0


def _encode_registry_tail(out: np.ndarray, base: int, registry_burns: dict) -> None:
    """Fill the 16-dim registry tail at [base : base + 16).

    Layout: 8 floats for `me`, then 8 for `opp`. Each entry is the
    burn count for that category (per `REGISTRY_CATEGORIES` order),
    normalized by `REGISTRY_BURN_NORM` to keep magnitudes ~[0, 1].

    HighCard is intentionally not represented — it's the unbounded
    floor under the registry's downrank chain, so its count carries
    no decision-relevant information.

    Royal Flush is folded into the StraightFlush slot: the engine
    burns SF for any T-J-Q-K-A-suited hand, so a `RoyalFlush` key in
    `registry_burns` (only emitted by older shards predating the
    merge) is added to the StraightFlush counter on the way in
    rather than producing its own dimension.

    `registry_burns` is `{me: {cat: count}, opp: {cat: count}}`.
    Missing entries are treated as 0 (not yet burned).
    """
    me_burns = registry_burns.get("me", {})
    opp_burns = registry_burns.get("opp", {})
    n = len(REGISTRY_CATEGORIES)
    for cat, idx in REGISTRY_CATEGORY_IDX.items():
        me_count = me_burns.get(cat, 0)
        opp_count = opp_burns.get(cat, 0)
        if cat == "StraightFlush":
            me_count += me_burns.get("RoyalFlush", 0)
            opp_count += opp_burns.get("RoyalFlush", 0)
        out[base + idx] = me_count / REGISTRY_BURN_NORM
        out[base + n + idx] = opp_count / REGISTRY_BURN_NORM


def _compute_straight_gaps(cards: list[dict]) -> float:
    """Count the minimum number of gaps in the best straight window.
    Normalized to [0, 1] by dividing by 5. 0 = complete straight."""
    n = len(cards)
    if n == 0:
        return 1.0
    rank_counts = [0] * 13
    for c in cards:
        rank_counts[RANK_IDX[c["r"]]] += 1
    cards_remaining = 5 - n
    min_gaps = 5
    for ranks_in_window, _ in _STRAIGHT_WINDOWS:
        count = sum(1 for r in ranks_in_window if rank_counts[r] > 0)
        gaps = 5 - count
        if gaps <= cards_remaining and gaps < min_gaps:
            min_gaps = gaps
    return min_gaps / 5.0


def _encode_registry_v2_with_seat(out: np.ndarray, base: int, state: dict, seat: str) -> None:
    """Fill the 174-dim registry-v2 extended features at [base : base + 174).

    Layout (mirrors `encodeRegistryV2` in `bot/nn-encode.ts`):
      [0   : 52)   face-up slot 1 (52 binary)
      [52  : 104)  face-up slot 2 (52 binary)
      [104 : 107)  face-up timers (3 floats, normalized /5)
      [107 : 109)  mulligans remaining (me, opp, normalized /2)
      [109 : 161)  unseen pool (52 binary)
      [161 : 171)  straight gaps per lane per side (5 lanes × 2 sides)
      [171 : 173)  towers owned count (me/5, opp/5)
      [173 : 174)  first-player flag
    """
    # Face-up slots 1 and 2 (slot 0 is already in base faceUp block)
    face_up_cards = state.get("faceUpCards", [])
    if len(face_up_cards) > 1 and face_up_cards[1] is not None:
        out[base + _card_index(face_up_cards[1])] = 1.0
    if len(face_up_cards) > 2 and face_up_cards[2] is not None:
        out[base + 52 + _card_index(face_up_cards[2])] = 1.0

    # Face-up timers (all 3 slots)
    timers = state.get("faceUpTimers", [])
    for i in range(min(3, len(timers))):
        out[base + 104 + i] = timers[i] / 5.0

    # Mulligans remaining (already seat-relative in JSONL record)
    mulligans = state.get("mulligansLeft", {})
    out[base + 107] = mulligans.get("me", 0) / 2.0
    out[base + 108] = mulligans.get("opp", 0) / 2.0

    # Unseen pool: 52 binary for cards not visible anywhere
    seen = [False] * 52
    for c in state["myHand"]:
        seen[_card_index(c)] = True
    for c in state.get("knownInOpponentHand", []):
        seen[_card_index(c)] = True
    for lane in state["lanes"]:
        for c in lane["me"]:
            seen[_card_index(c)] = True
        for c in lane["opp"]:
            seen[_card_index(c)] = True
    if state.get("faceUp") is not None:
        seen[_card_index(state["faceUp"])] = True
    for fc in face_up_cards:
        if fc is not None:
            seen[_card_index(fc)] = True
    for i in range(52):
        if not seen[i]:
            out[base + 109 + i] = 1.0

    # Straight gaps per lane per side
    gap_offset = base + 161
    for lane in state["lanes"]:
        out[gap_offset] = _compute_straight_gaps(lane["me"])
        out[gap_offset + 1] = _compute_straight_gaps(lane["opp"])
        gap_offset += 2

    # Towers owned count (owner is absolute P1/P2/None in the record)
    my_towers = 0
    opp_towers = 0
    for lane in state["lanes"]:
        owner = lane["owner"]
        if owner == seat:
            my_towers += 1
        elif owner != "None":
            opp_towers += 1
    out[base + 171] = my_towers / 5.0
    out[base + 172] = opp_towers / 5.0

    # First-player flag: turn % 2 == 0 means seat-to-move is the first player
    turn = state.get("turn", 0)
    out[base + 173] = 1.0 if turn % 2 == 0 else 0.0


def encode_state(state: dict, seat: str, variant: str = "classic") -> np.ndarray:
    """Build the flat float32 input vector for a single decision record.

    `seat` is "P1" or "P2" (the side to move). We use it only to
    rewrite each lane's owner from absolute (P1/P2/None) to seat-
    relative (me/opp/none).

    `variant` selects the input layout. For 'category-registry' we
    append the full 190-dim registry block after the base 431 dims.

    Layout (must mirror `encodeStateForNN` in `bot/nn-encode.ts`):

      [0   :  52)  myHand                     — 52 binary, one per (suit, rank)
      [52  : 104)  knownInOpponentHand        — 52 binary
      [104 : 156)  faceUpCard                 — 52 binary, all-zero when none
      [156 : 351)  per-lane v1 block × 5      — 5 × 39 (rank/suit hists, owner)
      [351 : 354)  scalar features            — deckSize/35, oppHandSize/12, turn/100
      [354 : 414)  per-lane v2 derived × 5    — 5 × 12 (max-rank, is-monochrome, ...)
      [414 : 431)  hand histograms            — 13 rank-hist + 4 suit-hist
      [431 : 447)  registry burns (variant)   — 16 dims (8 cats × 2 players)
      [447 : 621)  registry v2 (variant)      — 174 dims (see _encode_registry_v2)
    """
    dim = input_dim_for(variant)
    x = np.zeros(dim, dtype=np.float32)

    _set_cards_binary(x, 0, state["myHand"])
    _set_cards_binary(x, 52, state["knownInOpponentHand"])
    if state.get("faceUp") is not None:
        _set_cards_binary(x, 104, [state["faceUp"]])

    for lane in state["lanes"]:
        owner = lane["owner"]
        if owner == seat:
            lane["_owner_relative"] = "me"
        elif owner == "None":
            lane["_owner_relative"] = "none"
        else:
            lane["_owner_relative"] = "opp"
        base = 156 + (lane["id"] - 1) * 39
        _encode_lane(x, base, lane)
        derived_base = LANE_DERIVED_BASE + (lane["id"] - 1) * LANE_DERIVED_DIMS_PER_LANE
        _encode_lane_derived(x, derived_base, lane)
        del lane["_owner_relative"]

    x[351] = state.get("deckSize", 0) / 35.0
    x[352] = state.get("oppHandSize", 0) / 12.0
    x[353] = state.get("turn", 0) / 100.0

    _encode_hand_histograms(x, HAND_HIST_BASE, state["myHand"])

    if variant == "category-registry":
        burns = state.get("registryBurns")
        if burns is not None:
            _encode_registry_tail(x, BASE_STATE_DIM, burns)
        _encode_registry_v2_with_seat(x, BASE_STATE_DIM + REGISTRY_BURNS_DIM, state, seat)

    return x


# --- action encoding ---

def action_dim_for(variant: str) -> int:
    """Return the action dimension for the given variant."""
    if variant == "category-registry":
        return ACTION_DIM_REGISTRY
    return ACTION_DIM


def _move_to_action_index(move: dict, variant: str = "classic") -> int:
    """Convert a Move into an action index. Variant-aware layout:
    Classic:  [0:260) play, [260:262) draw(deck/faceUp), [262:267) claim
    Registry: [0:260) play, 260 draw(deck), [261:264) draw(faceUp slot 0-2),
              [264:269) claim, 269 mulligan
    """
    kind = move["kind"]
    if kind == "play":
        rank_i = RANK_IDX[move["rank"]]
        suit_i = SUIT_IDX[move["suit"][0]]   # full suit name → first letter
        lane_i = move["laneId"] - 1
        return (rank_i * 4 + suit_i) * 5 + lane_i
    if kind == "draw":
        if move["source"] == "deck":
            return 260
        if variant == "category-registry":
            return 261 + (move.get("slot", 0))
        return 261
    if kind == "claim":
        if variant == "category-registry":
            return 264 + (move["laneId"] - 1)
        return 262 + (move["laneId"] - 1)
    if kind == "mulligan":
        return 269
    raise ValueError(f"unknown move kind: {kind}")


def _move_short_to_long(m: dict) -> dict:
    """The datagen rootVisits list uses {m: Move, v: ..., q: ...}, where the
    inner Move uses full names ('Clubs', 'Hearts'...). Our move encoder
    uses suit[0]; pass through, but encoding accepts both styles via
    `_move_to_action_index` reading `move["suit"][0]`. So this helper
    is a no-op today, kept for documentation."""
    return m


# --- per-decision encoding ---

@dataclass
class EncodedSample:
    state: np.ndarray            # float32[input_dim_for(variant)]
    value_target: float          # +1 / 0 / -1 from the seat's POV
    policy_target: np.ndarray    # float32[action_dim_for(variant)]
    legal_mask: np.ndarray       # bool[action_dim_for(variant)]
    sampled: bool                # whether this decision was an exploration sample
    game_id: int
    seat: str
    turn: int
    td5_target: float = 0.0     # TD(λ=0.83) auxiliary target
    td15_target: float = 0.0    # TD(λ=0.94) auxiliary target
    lane_targets: np.ndarray | None = None  # float32[5], per-lane outcome from seat's POV


def encode_decision(
    decision: dict,
    value_target: float,
    variant: str = "classic",
) -> EncodedSample:
    state_vec = encode_state(decision["state"], decision["seat"], variant)

    act_dim = action_dim_for(variant)
    visits = np.zeros(act_dim, dtype=np.float32)
    legal = np.zeros(act_dim, dtype=bool)
    total_visits = 0
    for entry in decision["rootVisits"]:
        idx = _move_to_action_index(entry["m"], variant)
        visits[idx] = entry["v"]
        legal[idx] = True
        total_visits += entry["v"]
    if total_visits > 0:
        visits /= total_visits

    return EncodedSample(
        state=state_vec,
        value_target=value_target,
        policy_target=visits,
        legal_mask=legal,
        sampled=decision.get("sampled", False),
        game_id=decision["gameId"],
        seat=decision["seat"],
        turn=decision["turn"],
    )


# --- file iteration ---

def iter_jsonl(path: str) -> Iterator[dict]:
    """Stream JSONL records from one file. Skips truncated / unparseable
    tail lines with a warning, mirroring datagen.ts's resume policy."""
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.rstrip("\n")
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                print(f"  warn: {os.path.basename(path)}:{line_num} skipped (JSON decode: {e})")


def detect_variant(paths: list[str]) -> str:
    """Look at the first manifest record across the given shard files
    and return its `variant` field. Defaults to 'classic' for legacy
    files that pre-date the variant flag.

    Raises `ValueError` if files disagree on variant — mixing classic
    and registry decisions in one training set would produce
    inconsistent labels (the input dim differs and the registry
    burn-state isn't observable in the classic feature block).
    """
    found: str | None = None
    found_path: str | None = None
    for path in paths:
        for rec in iter_jsonl(path):
            if rec.get("type") != "manifest":
                continue
            v = rec.get("variant", "classic")
            if found is None:
                found = v
                found_path = path
            elif v != found:
                raise ValueError(
                    f"Variant mismatch across shards: "
                    f"{os.path.basename(found_path or '?')} is '{found}' but "
                    f"{os.path.basename(path)} is '{v}'. Train them separately."
                )
            break  # one manifest per file is enough
    return found or "classic"


def _root_q_from_decision(rec: dict) -> float:
    """Compute visit-weighted root-Q from a decision record's rootVisits.
    Returns a value in [-1, +1] from the current seat's perspective."""
    total_visits = 0
    weighted_q = 0.0
    for entry in rec.get("rootVisits", []):
        v = entry.get("v", 0)
        q = entry.get("q", 0.0)
        weighted_q += v * q
        total_visits += v
    if total_visits == 0:
        return 0.0
    return weighted_q / total_visits


def compute_td_targets(q_values: list[float], outcome: float, lam: float) -> list[float]:
    """Compute TD(λ) targets for a sequence of decisions within one game/seat.

    Uses the recursive form:
      target(T-1) = outcome
      target(t) = (1-λ) * Q(t+1) + λ * target(t+1)

    Args:
        q_values: root-Q at each decision, in chronological order
        outcome: terminal game outcome (+1/-1/0) from this seat's perspective
        lam: lambda parameter (0.83 for short horizon, 0.94 for long)

    Returns:
        list of TD targets, same length as q_values
    """
    T = len(q_values)
    if T == 0:
        return []
    targets = [0.0] * T
    targets[T - 1] = outcome
    for t in range(T - 2, -1, -1):
        targets[t] = (1 - lam) * q_values[t + 1] + lam * targets[t + 1]
    return targets


NUM_LANES = 5


def _lane_outcomes_for_game(decisions: list[dict], seat: str) -> np.ndarray:
    """Extract final per-lane outcomes for a game from its decision records.

    Scans all decisions to find the last observed owner for each lane.
    Returns float32[5] with +1 (seat wins lane), -1 (opponent wins), 0 (unclaimed).
    """
    lane_owners: list[str] = ["None"] * NUM_LANES
    for rec in decisions:
        state = rec.get("state", {})
        for lane in state.get("lanes", []):
            lane_id = lane.get("id", 0)
            owner = lane.get("owner", "None")
            if 1 <= lane_id <= NUM_LANES and owner != "None":
                lane_owners[lane_id - 1] = owner

    targets = np.zeros(NUM_LANES, dtype=np.float32)
    for i, owner in enumerate(lane_owners):
        if owner == seat:
            targets[i] = 1.0
        elif owner != "None":
            targets[i] = -1.0
    return targets


def _outcome_for_seat(winner: str | None, seat: str) -> float:
    if winner is None or winner == "Draw":
        return 0.0
    elif winner == seat:
        return 1.0
    else:
        return -1.0


def iter_decisions_with_outcome(
    paths: list[str],
    variant: str | None = None,
    value_target_mode: str = "outcome",
    td_lambdas: list[float] | None = None,
    aux_lanes: bool = False,
) -> Iterator[EncodedSample]:
    """Stream EncodedSample objects across one or more JSONL shard files.

    `variant` selects the input layout. If None, it's auto-detected
    from the manifest record(s) in `paths`.

    `value_target_mode` selects how the value target is derived:
      - "outcome": game winner mapped to {-1, 0, +1} (default)
      - "root-q": visit-weighted root-Q from MCTS at decision time

    `td_lambdas`: if provided (e.g. [0.83, 0.94]), compute TD(λ)
    auxiliary targets for each lambda. Requires buffering decisions
    per-game to look ahead at future Q-values. The first lambda
    populates td5_target, the second td15_target.

    First pass per file: collect game_id → winner mapping.
    Second pass per file: yield encoded decisions, joined to the
    winner via game_id. Decisions whose game_end never appears
    (orphan from a crashed run) are silently dropped — they're
    invalid training data.
    """
    if variant is None:
        variant = detect_variant(paths)

    compute_td = td_lambdas is not None and len(td_lambdas) >= 2
    needs_buffering = compute_td or aux_lanes

    for path in paths:
        winners: dict[int, str | None] = {}
        for rec in iter_jsonl(path):
            if rec.get("type") == "game_end":
                winners[rec["gameId"]] = rec.get("winner")

        n_orphans = 0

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
                yield encode_decision(rec, value, variant)
        else:
            # Buffer decisions per game to compute TD targets and/or lane outcomes.
            lam5 = td_lambdas[0] if compute_td else 0.0
            lam15 = td_lambdas[1] if compute_td else 0.0
            current_gid: int | None = None
            # Per-seat buffers: seat -> list of (rec, q_value)
            seat_buffers: dict[str, list[tuple[dict, float]]] = {}
            # All decisions for this game (both seats) for lane outcome extraction
            game_decisions: list[dict] = []

            def flush_game(gid: int) -> Iterator[EncodedSample]:
                winner = winners.get(gid)
                for seat, entries in seat_buffers.items():
                    if not entries:
                        continue
                    outcome = _outcome_for_seat(winner, seat)

                    td5_targets: list[float] | None = None
                    td15_targets: list[float] | None = None
                    if compute_td:
                        q_vals = [q for _, q in entries]
                        td5_targets = compute_td_targets(q_vals, outcome, lam5)
                        td15_targets = compute_td_targets(q_vals, outcome, lam15)

                    lane_tgt: np.ndarray | None = None
                    if aux_lanes:
                        lane_tgt = _lane_outcomes_for_game(game_decisions, seat)

                    for i, (rec, _) in enumerate(entries):
                        if value_target_mode == "root-q":
                            value = _root_q_from_decision(rec)
                        else:
                            value = _outcome_for_seat(winner, seat)
                        sample = encode_decision(rec, value, variant)
                        if td5_targets is not None:
                            sample.td5_target = td5_targets[i]
                            sample.td15_target = td15_targets[i]
                        if lane_tgt is not None:
                            sample.lane_targets = lane_tgt
                        yield sample

            for rec in iter_jsonl(path):
                if rec.get("type") != "decision":
                    continue
                gid = rec["gameId"]
                if gid not in winners:
                    n_orphans += 1
                    continue

                if current_gid is not None and gid != current_gid:
                    yield from flush_game(current_gid)
                    seat_buffers = {}
                    game_decisions = []

                current_gid = gid
                seat = rec["seat"]
                if seat not in seat_buffers:
                    seat_buffers[seat] = []
                seat_buffers[seat].append((rec, _root_q_from_decision(rec)))
                game_decisions.append(rec)

            # Flush last game
            if current_gid is not None and seat_buffers:
                yield from flush_game(current_gid)

        if n_orphans > 0:
            print(f"  note: {os.path.basename(path)} dropped {n_orphans} orphan decision(s)")
