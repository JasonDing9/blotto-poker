export type Suit = 'Clubs' | 'Diamonds' | 'Hearts' | 'Spades';

export type Rank = 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14;

export interface Card {
  suit: Suit;
  rank: Rank;
}

export type PlayerId = 'P1' | 'P2';

export interface LaneSideState {
  cards: Card[];
  completedAtTurn?: number;
}

export type TowerOwner = PlayerId | 'None';

export interface LaneState {
  id: number;
  sides: Record<PlayerId, LaneSideState>;
  owner: TowerOwner;
}

export interface PlayerState {
  id: PlayerId;
  hand: Card[];
}

/**
 * Match rule variant. Selected at match-creation time and immutable for
 * the life of the match (lives on `GameConfig`, which is captured in the
 * initial state and persisted with replays).
 *
 *   - `'classic'`: The original ruleset. Each tower is an independent
 *     poker problem; you claim by proving your worst-case completion
 *     beats the opponent's best-case completion.
 *   - `'category-registry'`: Each player has a 9-slot registry of poker
 *     categories (Royal..Pair). Claiming a tower burns the face-value
 *     category of the hand. Repeat claims of the same category cascade
 *     down the per-category downrank chain (e.g. 2nd full house claims
 *     as trips, 3rd as pair, 4th+ as high card). High card is the
 *     unbounded floor. The opponent's registry constrains *their*
 *     best-case completion in the lock check, which makes weak hands
 *     progressively more lockable as the game burns down high
 *     categories.
 *
 * Adding a new variant: add the string to the union, drop a new file in
 * `game/variants/`, and register it in `game/variants/index.ts`'s
 * dispatch table. No other engine call sites need to change — every
 * variant-sensitive code path goes through the dispatch.
 */
export type GameVariant = 'classic' | 'category-registry';

/**
 * One entry in a player's claim registry. Recorded at the *face value*
 * of the played hand (i.e. before any registry-driven downrank), so the
 * downrank chain stays stable across multiple claims. Empty list for
 * the classic variant (which doesn't read this field).
 */
export interface ClaimedCategoryEntry {
  laneId: number;
  /** The face-value category of the 5-card hand at claim time. */
  category: HandCategory;
  /** The strength the hand was scored at *for the lock check*, after
   *  the registry-aware downrank was applied. Equal to `category` on
   *  the first claim of a given category; on repeats it's the chain
   *  endpoint. Stored so the UI can show "Claim with Trips (was Full
   *  House)" without recomputing. */
  effectiveCategory: HandCategory;
  turnNumber: number;
}

export interface GameConfig {
  startingHandSize: number;
  lanes: number;
  variant: GameVariant;
}

export interface GameState {
  config: GameConfig;
  deck: Card[];
  discard: Card[];
  /**
   * Legacy single face-up card — kept as the canonical source of truth
   * for classic mode (1 slot) and as a *synced mirror* of `faceUpCards[0]`
   * for registry mode (3 slots). Engine writes maintain the invariant
   * `faceUpCard === faceUpCards[0] ?? null` so the broad set of pre-pool
   * callers (bot heuristic, nn-encoder, server protocol filter,
   * training data, older replays, etc.) keep reading the "primary"
   * slot exactly as before. New slot-aware callers (UI overlay,
   * `applyDraw` with explicit `slot`) read directly from `faceUpCards`.
   *
   * If you find yourself adding *new* state reads against `faceUpCard`,
   * prefer `faceUpCards[i]` instead — the alias exists for backward
   * compatibility, not as the preferred API going forward.
   */
  faceUpCard: Card | null;
  /**
   * Multi-slot draft pool of revealed cards beside the deck. Size is
   * controlled by `VariantRules.faceUpPoolSize` (1 for classic, 3 for
   * category-registry). Each slot is either a face-up card or `null`
   * when the deck ran dry before the slot could be replenished. Slot
   * 0 is always mirrored on the legacy `faceUpCard` field — see its
   * docstring for the rationale.
   */
  faceUpCards: (Card | null)[];
  /**
   * Per-slot turn counter for the rotating face-up pool. Indices match
   * `faceUpCards`. Decremented at the end of every player's turn (so a
   * card with timer 5 lasts ~5 turns and a slot's expiry alternates
   * between players' turns — neither side hogs the "this card just
   * appeared, take it" advantage). When a timer hits 0 the card is
   * shuffled back into the deck and the slot is replenished with a
   * fresh card + fresh timer (`VariantRules.faceUpTimerTurns`).
   * Variants with `faceUpTimerTurns: null` (today: classic) leave the
   * timers untouched — engine treats them as inert.
   */
  faceUpTimers: number[];
  lanes: LaneState[];
  players: Record<PlayerId, PlayerState>;
  currentPlayer: PlayerId;
  phase: 'play' | 'draw';
  turnNumber: number;
  winner: PlayerId | 'Draw' | null;
  revealedToOpponent: Record<PlayerId, Card[]>;
  moveLog: MoveLogEntry[];
  /** Per-player claim registry. Always present in the state shape (so
   *  the engine can read it without null-checks), but only mutated by
   *  variants that care; classic-mode matches keep both lists empty. */
  claimedCategories: Record<PlayerId, ClaimedCategoryEntry[]>;
  /** Per-player remaining mid-game-mulligan budget. Always present in
   *  the state shape so the engine and UI can read it without
   *  null-checks; initialized from `VariantRules.mulligansPerPlayer`
   *  at `createNewGame` time. Classic-mode matches start at 0 (the
   *  variant rejects the action), category-registry starts at 2.
   *  Decrements by 1 each time `applyMulligan` runs successfully. */
  mulligansLeft: Record<PlayerId, number>;
}

export interface Move {
  player: PlayerId;
  cardIndexInHand: number;
  laneId: number;
}

export type HandCategory =
  | 'HighCard'
  | 'OnePair'
  | 'TwoPair'
  | 'ThreeOfAKind'
  | 'Straight'
  | 'Flush'
  | 'FullHouse'
  | 'FourOfAKind'
  | 'StraightFlush'
  | 'RoyalFlush';

export interface EvaluatedHand {
  category: HandCategory;
  score: number[];
}

/**
 * The shape returned by `canClaimTower` and consumed by both the UI's
 * claim button and the bot's lookahead. Populated identically for
 * every variant; variant-specific extras live on `registryClaim`.
 */
export interface ClaimResult {
  canClaim: boolean;
  needsReveal: boolean;
  cardsToReveal: Card[];
  /**
   * Registry-variant only. Undefined in classic mode. When present:
   *
   *   - `autoCategory`: the face-value category the auto-claim picks
   *     (the lowest-burning interpretation that still locks).
   *   - `effectiveCategory`: that category's effective strength after
   *     the registry-driven downrank. Equal to `autoCategory` on
   *     first use, lower on repeats.
   *   - `alternates`: every other valid (face-value, effective) pair
   *     the player could click instead. UI shows them in the override
   *     picker. Auto-claim is always the cheapest entry that locks.
   */
  registryClaim?: {
    autoCategory: HandCategory;
    effectiveCategory: HandCategory;
    alternates: Array<{
      category: HandCategory;
      effectiveCategory: HandCategory;
    }>;
  };
}

export interface ClaimAction {
  player: PlayerId;
  laneId: number;
  cardsToReveal: Card[];
  /** Registry-variant only. The face-value category the player chose
   *  to claim with — defaults to `autoCategory` when omitted. Classic
   *  variant ignores this field. */
  claimCategory?: HandCategory;
}

export interface DrawChoice {
  player: PlayerId;
  source: 'deck' | 'faceUp';
  /**
   * Which face-up pool slot the player is taking from when
   * `source === 'faceUp'`. Defaults to `0` so all pre-pool callers
   * (bot, single-slot classic) keep working unchanged. Ignored when
   * `source === 'deck'`.
   */
  slot?: number;
}

/**
 * Mid-game mulligan action. Runs as a free step at the start of the
 * player's `'play'` phase (before the play/claim choice). The engine
 * reshuffles the player's entire hand back into the deck and redeals
 * `config.startingHandSize` cards. The mulligan does *not* consume the
 * turn — after a successful mulligan the same player is still in
 * `'play'` phase and may then play a card or claim a tower.
 *
 * Gated by `VariantRules.mulligansPerPlayer`: variants with `0` reject
 * the action outright; variants with `>0` (today: `category-registry`
 * with 3) check the per-player budget on `GameState.mulligansLeft`.
 * The engine also enforces "at most one mulligan per turn" by checking
 * whether the most recent move-log entry is a mulligan by the same
 * player (mulligans stay in `'play'` phase, so an unbroken
 * mulligan-then-mulligan sequence is the same turn).
 */
export interface MulliganAction {
  player: PlayerId;
}

export type MoveLogEntry =
  | { type: 'play'; player: PlayerId; card: Card; laneId: number }
  /**
   * `slot` carries which face-up pool slot the player drew from when
   * `source === 'faceUp'`. Optional for backward compat with replays /
   * matches generated before the multi-slot pool landed (those have
   * exactly one face-up slot, and the renderer can fall back to slot
   * 0). Always populated for new draws by the engine.
   */
  | { type: 'draw'; player: PlayerId; source: 'deck' | 'faceUp'; card: Card | null; slot?: number }
  | { type: 'claim'; player: PlayerId; laneId: number; revealed: Card[] }
  /**
   * Face-up slot expired (its turn counter hit 0). The card is
   * shuffled back into the deck and a replacement is drawn from the
   * top — those two events are logged as a *pair* (`expired` then
   * `replenished`) so the history renderer can show them as one row
   * with both cards visible: "↺ slot 2: K♦ expired, replaced by 7♣".
   * `expiredCard` is the card that just went back into the deck.
   */
  | { type: 'face_up_expired'; slot: number; expiredCard: Card }
  /**
   * Face-up slot was refilled — either right after an `expired` (when
   * the timer ran out) or right after a player drew from that slot.
   * `card` is the new card showing in the slot; `null` if the deck
   * was empty and the slot stays empty. `cause` lets the renderer
   * disambiguate the two surfacing paths (timer expiry vs human
   * draw); the latter is implicit context from the preceding draw
   * entry, but recording the cause is cheaper than re-deriving it.
   */
  | { type: 'face_up_replenished'; slot: number; card: Card | null; cause: 'expired' | 'drawn' }
  /**
   * Mid-game mulligan. `discarded` is the hand cards that went back
   * into the deck (in their pre-shuffle order, for replay/debug);
   * `drawn` is the fresh cards dealt back. Both are stored unredacted
   * in the engine log — the renderer is responsible for hiding
   * opponent cards while the game is live (same pattern as the
   * `draw` entry's `card` field). `remaining` is the player's
   * mulligan budget AFTER this mulligan (so the UI can show
   * "(2 left)" without recomputing).
   */
  | { type: 'mulligan'; player: PlayerId; discarded: Card[]; drawn: Card[]; remaining: number };

/**
 * Type guard for log entries that are attributable to a specific
 * player. The system-level entries (`face_up_expired`,
 * `face_up_replenished`) describe state changes the engine does on
 * its own — no seat is responsible — and therefore intentionally lack
 * a `player` field. Use this when grouping/filtering the log by
 * acting seat so non-player entries don't trip the access.
 */
export function isPlayerLogEntry(
  e: MoveLogEntry,
): e is Extract<MoveLogEntry, { player: PlayerId }> {
  return (
    e.type === 'play' ||
    e.type === 'draw' ||
    e.type === 'claim' ||
    e.type === 'mulligan'
  );
}
