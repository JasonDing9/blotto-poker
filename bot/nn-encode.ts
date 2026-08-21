/**
 * Runtime state → Float32Array encoder for the value+policy network.
 *
 * This is the TypeScript twin of `bot/training/encode.py:encode_state`.
 * The Python encoder runs once at training time on the JSONL self-play
 * records; this one runs at inference time on live `GameState`s. Both
 * MUST emit byte-identical vectors for a given `(state, seat, variant)`,
 * otherwise the network sees garbage at inference and the policy/value
 * outputs are meaningless.
 *
 * The parity test in `__tests__/bot/nn-encode.test.ts` builds a JSONL
 * record exactly as `datagen-core.ts` does, runs the Python encoder via
 * a snapshot of expected indices, and asserts the TS encoder produces
 * the same vector. If you change either side, run the parity test.
 *
 * Layout (mirrors encode.py docstring exactly):
 *
 *   [0   :  52)  myHand                    (52 binary, one per (suit, rank))
 *   [52  : 104)  knownInOpponentHand       (52 binary)
 *   [104 : 156)  faceUpCard                (52 binary, all-zero when none)
 *   [156 : 351)  per-lane v1 block × 5     (5 lanes × 39 dims = 195)
 *   [351 : 354)  scalar features           (deckSize/35, oppHandSize/12, turn/100)
 *   [354 : 414)  per-lane v2 derived × 5   (5 lanes × 12 dims — see encodeSideDerived)
 *   [414 : 431)  hand histograms           (13 rank-hist + 4 suit-hist)
 *   --- registry variant tail (190 dims) ---
 *   [431 : 447)  registry burns            (16 dims = 8 cats × 2 players)
 *   [447 : 499)  face-up slot 1            (52 binary)
 *   [499 : 551)  face-up slot 2            (52 binary)
 *   [551 : 554)  face-up timers            (3 floats, normalized /5)
 *   [554 : 556)  mulligans remaining       (me/opp, normalized /2)
 *   [556 : 608)  unseen pool               (52 binary)
 *   [608 : 618)  straight gaps             (5 lanes × 2 sides)
 *   [618 : 620)  towers owned count        (me/opp, normalized /5)
 *   [620 : 621)  first-player flag         (1 dim)
 *
 * Per-lane v1 block (39 dims, one per lane):
 *   [0  : 13)  my-side rank histogram     (count of each rank 2..14)
 *   [13 : 17)  my-side suit histogram     (count of each suit C/D/H/S)
 *   [17 : 18)  my-side card count          (normalized /5)
 *   [18 : 31)  opp-side rank histogram
 *   [31 : 35)  opp-side suit histogram
 *   [35 : 36)  opp-side card count        (normalized /5)
 *   [36 : 39)  owner one-hot               (me / opp / none)
 *
 * Per-lane v2 derived block (12 dims, one per lane):
 *   [0  :  6)  me-side derived            (see encodeSideDerived)
 *   [6  : 12)  opp-side derived
 */

import type { Card, GameState, HandCategory, PlayerId, Rank, Suit } from '../game/types.ts';
import { buildPublicView } from './observer.ts';
import type { BotConfig } from './types.ts';
import type { Move } from './moves.ts';

const V1_BASE_DIM = 52 + 52 + 52 + 5 * 39 + 3; // 354
const LANE_DERIVED_BASE = V1_BASE_DIM; // 354
const LANE_DERIVED_DIMS_PER_SIDE = 6;
const LANE_DERIVED_DIMS_PER_LANE = LANE_DERIVED_DIMS_PER_SIDE * 2; // 12
const LANE_DERIVED_TOTAL = 5 * LANE_DERIVED_DIMS_PER_LANE; // 60
const HAND_HIST_BASE = LANE_DERIVED_BASE + LANE_DERIVED_TOTAL; // 414
const HAND_RANK_HIST_DIMS = 13;
const HAND_SUIT_HIST_DIMS = 4;
const HAND_HIST_TOTAL = HAND_RANK_HIST_DIMS + HAND_SUIT_HIST_DIMS; // 17

export const BASE_STATE_DIM = V1_BASE_DIM + LANE_DERIVED_TOTAL + HAND_HIST_TOTAL; // 431
export const REGISTRY_BURNS_DIM = 8 * 2; // 16
// Registry-v2 extended tail (after burns):
//   face-up slots 1-2: 52×2 = 104
//   face-up timers: 3 (normalized /5)
//   mulligans remaining: 2 (me/opp, normalized /2)
//   unseen pool: 52 binary
//   straight gaps per lane per side: 5×2 = 10
//   towers owned count: 2 (me/opp, normalized /5)
//   first-player flag: 1
const REGISTRY_V2_DIM = 104 + 3 + 2 + 52 + 10 + 2 + 1; // 174
export const REGISTRY_TAIL_DIM = REGISTRY_BURNS_DIM + REGISTRY_V2_DIM; // 190
// Classic: 260 play + 2 draw (deck + faceUp) + 5 claim = 267
// Registry: 260 play + 4 draw (deck + 3 faceUp slots) + 5 claim + 1 mulligan = 270
export const ACTION_DIM = 260 + 2 + 5; // 267 (classic)
export const ACTION_DIM_REGISTRY = 260 + 4 + 5 + 1; // 270

export const INPUT_DIM_BY_VARIANT: Readonly<Record<string, number>> = Object.freeze({
  classic: BASE_STATE_DIM,
  'category-registry': BASE_STATE_DIM + REGISTRY_TAIL_DIM, // 621
});

export function inputDimFor(variant: string): number {
  return INPUT_DIM_BY_VARIANT[variant] ?? BASE_STATE_DIM;
}

const SUITS: Suit[] = ['Clubs', 'Diamonds', 'Hearts', 'Spades'];
const SUIT_IDX: Record<Suit, number> = { Clubs: 0, Diamonds: 1, Hearts: 2, Spades: 3 };
const RANKS: Rank[] = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];
const RANK_IDX: Record<Rank, number> = (() => {
  const out = {} as Record<Rank, number>;
  RANKS.forEach((r, i) => {
    out[r] = i;
  });
  return out;
})();

/** Categories tracked in the registry tail. Order matches
 *  `REGISTRY_CATEGORIES` in `bot/training/encode.py`. HighCard is
 *  omitted (unbounded floor — no decision-relevant information).
 *  RoyalFlush is folded into StraightFlush (the engine burns SF for
 *  any T-J-Q-K-A-suited hand). */
const REGISTRY_CATEGORIES: HandCategory[] = [
  'StraightFlush',
  'FourOfAKind',
  'FullHouse',
  'Flush',
  'Straight',
  'ThreeOfAKind',
  'TwoPair',
  'OnePair',
];
const REGISTRY_CATEGORY_IDX: Partial<Record<HandCategory, number>> = (() => {
  const out: Partial<Record<HandCategory, number>> = {};
  REGISTRY_CATEGORIES.forEach((cat, i) => {
    out[cat] = i;
  });
  return out;
})();
/** Normalize burn counts into roughly [0, 1]. Most chains cap at 3-4
 *  before HighCard, so /4 keeps it in range. Mirrors
 *  `REGISTRY_BURN_NORM` in encode.py. */
const REGISTRY_BURN_NORM = 4.0;

function cardIndex(card: Card): number {
  return RANK_IDX[card.rank] * 4 + SUIT_IDX[card.suit];
}

function setCardsBinary(out: Float32Array, offset: number, cards: readonly Card[]): void {
  for (const c of cards) {
    out[offset + cardIndex(c)] = 1.0;
  }
}

/** All 10 possible 5-rank straight windows: 9 standard + the wheel.
 *  Each entry is `[ranks_in_window, high_rank_idx]`. Standard windows
 *  have high rank from index 4 (rank 6) to index 12 (rank A). The
 *  wheel A-2-3-4-5 uses indices {12, 0, 1, 2, 3} with high rank index
 *  3 (rank 5). Mirrors `_STRAIGHT_WINDOWS` in `bot/training/encode.py`. */
const STRAIGHT_WINDOWS: ReadonlyArray<readonly [ReadonlyArray<number>, number]> = (() => {
  const out: Array<[number[], number]> = [];
  for (let start = 0; start <= 8; start++) {
    const ranks: number[] = [];
    for (let i = 0; i < 5; i++) ranks.push(start + i);
    out.push([ranks, start + 4]);
  }
  out.push([[12, 0, 1, 2, 3], 3]); // wheel
  return out;
})();

/** Write the 6 derived features for one side of a lane at
 *  [base : base + 6). Layout MUST match `_encode_side_derived` in
 *  `bot/training/encode.py` exactly — both encoders are tested for
 *  parity and any drift here corrupts inference outputs.
 *
 *    [0] max_rank_count          — pair (2) / trips (3) / quads (4)
 *    [1] second_max_rank_count   — disambiguates two-pair (2,2) and
 *                                  full house (3,2) from pair-with-
 *                                  kicker / trips-with-kicker
 *    [2] max_suit_count          — flush strength + flush-draw size
 *    [3] is_monochrome           — flush still mathematically possible
 *    [4] is_straight_possible    — straight still mathematically possible
 *                                  (some 5-window has count + cards_remaining ≥ 5)
 *    [5] straight_high_rank      — normalized high rank (idx/12) of
 *                                  the highest feasible straight; 0
 *                                  when no straight is reachable
 *
 *  Empty-tower edge case: monochrome and straight_possible are both
 *  vacuously true (no card has constrained anything), and high_rank
 *  is 1.0 (A-high straight still reachable). Counts stay 0.
 */
function encodeSideDerived(
  out: Float32Array,
  base: number,
  cards: readonly Card[],
): void {
  const n = cards.length;
  if (n === 0) {
    out[base + 3] = 1.0;
    out[base + 4] = 1.0;
    out[base + 5] = 1.0;
    return;
  }

  const rankCounts = new Array<number>(13).fill(0);
  const suitCounts = new Array<number>(4).fill(0);
  for (const c of cards) {
    rankCounts[RANK_IDX[c.rank]]++;
    suitCounts[SUIT_IDX[c.suit]]++;
  }

  let maxRank = 0;
  let secondRank = 0;
  for (const r of rankCounts) {
    if (r > maxRank) {
      secondRank = maxRank;
      maxRank = r;
    } else if (r > secondRank) {
      secondRank = r;
    }
  }
  let maxSuit = 0;
  for (const s of suitCounts) if (s > maxSuit) maxSuit = s;

  out[base + 0] = maxRank;
  out[base + 1] = secondRank;
  out[base + 2] = maxSuit;
  out[base + 3] = maxSuit === n ? 1.0 : 0.0;

  const cardsRemaining = 5 - n;
  let bestHighIdx = -1;
  for (const [ranksInWindow, highIdx] of STRAIGHT_WINDOWS) {
    let count = 0;
    for (const r of ranksInWindow) {
      if (rankCounts[r] > 0) count++;
    }
    const ranksNeeded = 5 - count;
    if (ranksNeeded <= cardsRemaining && highIdx > bestHighIdx) {
      bestHighIdx = highIdx;
    }
  }

  if (bestHighIdx >= 0) {
    out[base + 4] = 1.0;
    out[base + 5] = bestHighIdx / 12.0;
  }
}

function encodeLaneDerived(
  out: Float32Array,
  base: number,
  me: readonly Card[],
  opp: readonly Card[],
): void {
  encodeSideDerived(out, base, me);
  encodeSideDerived(out, base + LANE_DERIVED_DIMS_PER_SIDE, opp);
}

/** Pre-summed rank + suit histograms over my hand at
 *  [base : base + 17). Strictly redundant with the 52 binary card
 *  bits at [0, 52), but pre-summing means the model can answer
 *  "how many spades do I have?" with a single dim read instead of
 *  a 13-bit sum. Mirrors `_encode_hand_histograms` in encode.py. */
function encodeHandHistograms(
  out: Float32Array,
  base: number,
  hand: readonly Card[],
): void {
  for (const c of hand) {
    out[base + RANK_IDX[c.rank]] += 1.0;
    out[base + 13 + SUIT_IDX[c.suit]] += 1.0;
  }
}

function encodeLane(
  out: Float32Array,
  base: number,
  me: readonly Card[],
  opp: readonly Card[],
  ownerRelative: 'me' | 'opp' | 'none',
): void {
  for (const c of me) {
    out[base + RANK_IDX[c.rank]] += 1.0;
    out[base + 13 + SUIT_IDX[c.suit]] += 1.0;
  }
  out[base + 17] = me.length / 5.0;
  for (const c of opp) {
    out[base + 18 + RANK_IDX[c.rank]] += 1.0;
    out[base + 31 + SUIT_IDX[c.suit]] += 1.0;
  }
  out[base + 35] = opp.length / 5.0;
  if (ownerRelative === 'me') out[base + 36] = 1.0;
  else if (ownerRelative === 'opp') out[base + 37] = 1.0;
  else out[base + 38] = 1.0;
}

/** Per-player burn counts. Mirrors `countBurns` in datagen-core.ts. */
function countBurns(
  entries: ReadonlyArray<{ category: HandCategory }> | undefined,
): Partial<Record<HandCategory, number>> {
  const out: Partial<Record<HandCategory, number>> = {};
  if (!entries) return out;
  for (const e of entries) {
    out[e.category] = (out[e.category] ?? 0) + 1;
  }
  return out;
}

function encodeRegistryTail(
  out: Float32Array,
  base: number,
  meBurns: Partial<Record<HandCategory, number>>,
  oppBurns: Partial<Record<HandCategory, number>>,
): void {
  const n = REGISTRY_CATEGORIES.length;
  for (const cat of REGISTRY_CATEGORIES) {
    const idx = REGISTRY_CATEGORY_IDX[cat]!;
    let me = meBurns[cat] ?? 0;
    let opp = oppBurns[cat] ?? 0;
    if (cat === 'StraightFlush') {
      me += meBurns['RoyalFlush' as HandCategory] ?? 0;
      opp += oppBurns['RoyalFlush' as HandCategory] ?? 0;
    }
    out[base + idx] = me / REGISTRY_BURN_NORM;
    out[base + n + idx] = opp / REGISTRY_BURN_NORM;
  }
}

/** Encode the registry-v2 extended features at [base : base + 174).
 *
 *  Layout:
 *    [0   : 52)   face-up slot 1 (52 binary)
 *    [52  : 104)  face-up slot 2 (52 binary)
 *    [104 : 107)  face-up timers (3 floats, normalized /5)
 *    [107 : 109)  mulligans remaining (me, opp, normalized /2)
 *    [109 : 161)  unseen pool (52 binary — cards not visible anywhere)
 *    [161 : 171)  straight gaps per lane per side (5 lanes × 2 sides)
 *    [171 : 173)  towers owned count (me/5, opp/5)
 *    [173 : 174)  first-player flag (1.0 if seat-to-move went first)
 */
function encodeRegistryV2(
  out: Float32Array,
  base: number,
  state: GameState,
  seat: PlayerId,
  opponent: PlayerId,
): void {
  // Face-up slots 1 and 2 (slot 0 is already in the base faceUp block at offset 104)
  const faceUpCards = state.faceUpCards ?? [];
  if (faceUpCards[1]) {
    out[base + cardIndex(faceUpCards[1])] = 1.0;
  }
  if (faceUpCards[2]) {
    out[base + 52 + cardIndex(faceUpCards[2])] = 1.0;
  }

  // Face-up timers (all 3 slots)
  const timers = state.faceUpTimers ?? [];
  for (let i = 0; i < 3; i++) {
    out[base + 104 + i] = (timers[i] ?? 0) / 5.0;
  }

  // Mulligans remaining
  out[base + 107] = (state.mulligansLeft?.[seat] ?? 0) / 2.0;
  out[base + 108] = (state.mulligansLeft?.[opponent] ?? 0) / 2.0;

  // Unseen pool: 52 binary for cards not visible anywhere
  const seen = new Uint8Array(52);
  for (const c of state.players[seat].hand) seen[cardIndex(c)] = 1;
  for (const c of knownCards(state, seat, opponent)) seen[cardIndex(c)] = 1;
  for (const lane of state.lanes) {
    for (const c of lane.sides[seat].cards) seen[cardIndex(c)] = 1;
    for (const c of lane.sides[opponent].cards) seen[cardIndex(c)] = 1;
  }
  for (const fc of faceUpCards) {
    if (fc) seen[cardIndex(fc)] = 1;
  }
  for (let i = 0; i < 52; i++) {
    if (!seen[i]) out[base + 109 + i] = 1.0;
  }

  // Straight gaps per lane per side
  let gapOffset = base + 161;
  for (const lane of state.lanes) {
    out[gapOffset] = computeStraightGaps(lane.sides[seat].cards);
    out[gapOffset + 1] = computeStraightGaps(lane.sides[opponent].cards);
    gapOffset += 2;
  }

  // Towers owned count
  let myTowers = 0;
  let oppTowers = 0;
  for (const lane of state.lanes) {
    if (lane.owner === seat) myTowers++;
    else if (lane.owner !== 'None') oppTowers++;
  }
  out[base + 171] = myTowers / 5.0;
  out[base + 172] = oppTowers / 5.0;

  // First-player flag: 1.0 if the seat-to-move is the player who started
  out[base + 173] = state.turnNumber % 2 === 0 ? 1.0 : 0.0;
}

/** Cards revealed from opponent's hand (face-up grabs they took). */
function knownCards(state: GameState, _seat: PlayerId, opponent: PlayerId): readonly Card[] {
  return state.revealedToOpponent?.[opponent] ?? [];
}

/** Count the number of "gaps" in the best straight window for a lane side.
 *  A gap is a rank slot in the best window that has no card yet.
 *  Normalized to [0, 1] by dividing by 5. 0 = complete straight. */
function computeStraightGaps(cards: readonly Card[]): number {
  if (cards.length === 0) return 1.0; // all 5 slots are gaps
  const rankCounts = new Array<number>(13).fill(0);
  for (const c of cards) rankCounts[RANK_IDX[c.rank]]++;
  const cardsRemaining = 5 - cards.length;
  let minGaps = 5;
  for (const [ranksInWindow] of STRAIGHT_WINDOWS) {
    let count = 0;
    for (const r of ranksInWindow) {
      if (rankCounts[r] > 0) count++;
    }
    const gaps = 5 - count;
    if (gaps <= cardsRemaining && gaps < minGaps) {
      minGaps = gaps;
    }
  }
  return minGaps / 5.0;
}

/** Encode a live runtime state for the value/policy network.
 *
 *  `seat` is the side to move (the bot's own seat at decision time);
 *  the encoder rewrites lane owners to seat-relative ("me" / "opp" /
 *  "none") so the network sees a single canonical orientation.
 *
 *  `knownInOpponentHand` should be the same view-derived list the bot
 *  already builds via `buildPublicView` — passing it in (rather than
 *  re-deriving) lets callers respect the bot's `cardCounting` setting,
 *  which is the source of truth for what the bot is allowed to "see."
 *
 *  `variant` controls whether the 16-dim registry tail is appended.
 *  Pass the same value that was active when the model was trained;
 *  loading a model trained on one variant into a different-variant
 *  game produces silently wrong outputs (which is why nn-eval cross-
 *  checks the manifest's variant and bails on mismatch).
 */
export function encodeStateForNN(
  state: GameState,
  seat: PlayerId,
  knownInOpponentHand: readonly Card[],
  variant: string,
): Float32Array {
  const dim = inputDimFor(variant);
  const x = new Float32Array(dim);
  const opponent: PlayerId = seat === 'P1' ? 'P2' : 'P1';

  setCardsBinary(x, 0, state.players[seat].hand);
  setCardsBinary(x, 52, knownInOpponentHand);
  if (state.faceUpCard !== null) {
    setCardsBinary(x, 104, [state.faceUpCard]);
  }

  for (const lane of state.lanes) {
    const ownerRelative: 'me' | 'opp' | 'none' =
      lane.owner === seat ? 'me' : lane.owner === 'None' ? 'none' : 'opp';
    const base = 156 + (lane.id - 1) * 39;
    encodeLane(x, base, lane.sides[seat].cards, lane.sides[opponent].cards, ownerRelative);
    const derivedBase = LANE_DERIVED_BASE + (lane.id - 1) * LANE_DERIVED_DIMS_PER_LANE;
    encodeLaneDerived(x, derivedBase, lane.sides[seat].cards, lane.sides[opponent].cards);
  }

  x[351] = state.deck.length / 35.0;
  x[352] = state.players[opponent].hand.length / 12.0;
  x[353] = state.turnNumber / 100.0;

  encodeHandHistograms(x, HAND_HIST_BASE, state.players[seat].hand);

  if (variant === 'category-registry') {
    const meBurns = countBurns(state.claimedCategories?.[seat]);
    const oppBurns = countBurns(state.claimedCategories?.[opponent]);
    encodeRegistryTail(x, BASE_STATE_DIM, meBurns, oppBurns);
    encodeRegistryV2(x, BASE_STATE_DIM + REGISTRY_BURNS_DIM, state, seat, opponent);
  }

  return x;
}

/** Convenience wrapper for callers that have a `BotConfig` but haven't
 *  pre-built a public view. Builds the view internally so card-counting
 *  rules are respected. */
export function encodeStateFromConfig(
  state: GameState,
  seat: PlayerId,
  config: BotConfig,
  variant: string,
): Float32Array {
  const view = buildPublicView(state, seat, config);
  return encodeStateForNN(state, seat, view.knownInOpponentHand, variant);
}

// ---------------------------------------------------------------------------
// Action ↔ index mapping (267-dim action space, both variants)
// ---------------------------------------------------------------------------

/**
 * Action layout (267 dims):
 *   [0   : 260)  play(rank, suit, lane)  — index = ((rank-2)*4 + suit_idx)*5 + (lane-1)
 *   [260 : 262)  draw(deck), draw(faceUp)
 *   [262 : 267)  claim(lane 1..5)
 *
 * Mirrors `_move_to_action_index` in encode.py exactly.
 */
export function moveToActionIndex(move: Move, variant: string = 'classic'): number {
  const maxDim = variant === 'category-registry' ? ACTION_DIM_REGISTRY : ACTION_DIM;
  const idx = _moveToActionIndexUnchecked(move, variant);
  if (idx < 0 || idx >= maxDim) {
    throw new Error(
      `moveToActionIndex: index ${idx} out of range [0, ${maxDim}) for variant ${variant}, move ${JSON.stringify(move)}`,
    );
  }
  return idx;
}

function _moveToActionIndexUnchecked(move: Move, variant: string): number {
  switch (move.kind) {
    case 'play': {
      const rankI = RANK_IDX[move.rank];
      const suitI = SUIT_IDX[move.suit];
      return (rankI * 4 + suitI) * 5 + (move.laneId - 1);
    }
    case 'draw':
      if (move.source === 'deck') return 260;
      if (variant === 'category-registry') return 261 + (move.slot ?? 0);
      return 261; // classic: single face-up at index 261
    case 'claim':
      if (variant === 'category-registry') return 264 + (move.laneId - 1);
      return 262 + (move.laneId - 1); // classic: claims at 262-266
    case 'mulligan':
      return 269; // only valid in registry
  }
}

/** Inverse of `moveToActionIndex`. Useful for tests + debugging when
 *  the policy head's argmax index needs to map back to a Move
 *  descriptor for sanity-printing. */
export function actionIndexToMove(idx: number): Move {
  if (idx < 0 || idx >= ACTION_DIM) {
    throw new Error(`action index ${idx} out of range [0, ${ACTION_DIM})`);
  }
  if (idx >= 262) {
    return { kind: 'claim', laneId: idx - 262 + 1 };
  }
  if (idx >= 260) {
    return { kind: 'draw', source: idx === 260 ? 'deck' : 'faceUp' };
  }
  const lane = (idx % 5) + 1;
  const rankSuit = Math.floor(idx / 5);
  const suit = SUITS[rankSuit % 4];
  const rank = RANKS[Math.floor(rankSuit / 4)];
  return { kind: 'play', suit, rank, laneId: lane };
}
