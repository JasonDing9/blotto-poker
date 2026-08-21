import type { GameState, PlayerId } from '../game/types.ts';
import type {
  ChatMessage,
  Intent,
  MatchPhase,
  PhaseSeatState,
  PlayerProfileView,
  RatingChange,
} from '../protocol/types.ts';

export type Selection = {
  selectedCardIndex: number | null;
  selectedLaneId: number | null;
};

export type TimeControl = { totalMs: number; incrementMs: number } | null;

export interface GameSnapshot {
  state: GameState;
  stateHistory: ReadonlyArray<GameState>;
  timerHistory: ReadonlyArray<Record<PlayerId, number>>;
  playerTimers: Record<PlayerId, number>;
  turnStartTime: number;
  timeControl: TimeControl;
  wonByTimeout: boolean;
  /** True iff the active player's clock is currently ticking. False before
   *  the first move of a timed online match, or while no time control is
   *  configured. The renderer / interpolation tick uses this to suppress
   *  the local "elapsed since turn start" subtraction. */
  clockRunning: boolean;
  /** Wall-clock time (ms) the opponent was last seen disconnected. `null`
   *  when they are currently connected (or in local mode where there is
   *  no opponent socket). Used by the disconnect-adjudication countdown. */
  opponentDisconnectedAt: number | null;
  /** Public profile per seat — username, avatar, current rating + RD. `null`
   *  for guest seats and for local mode (no real account behind the seat).
   *  The renderer falls back to the generic "P1" / "P2" labels when both
   *  entries are null. */
  playerProfiles: Record<PlayerId, PlayerProfileView | null>;
  /** Per-seat "is this seat actually held by a player yet" flag. Distinguishes
   *  "lobby seat is still empty" (host has created the match, P2 hasn't
   *  joined) from "guest opponent has seated". Online mode populates this
   *  from the server's `PlayerView.seatFilled`; local + bot modes report
   *  both seats as filled since the synthetic opponent is always present. */
  seatFilled: Record<PlayerId, boolean>;
  /** How the current game ended (or `null` while still in progress). Local
   *  mode derives this from state + last intent; online mode takes it from
   *  the server's `PlayerView`. The game-over banner reads this to pick
   *  its copy. */
  resultKind: 'regulation' | 'timeout' | 'resign' | 'adjudicated' | null;
  /** Regulation win structure, when applicable. See `PlayerView.winCondition`
   *  for the full shape. */
  winCondition: {
    kind: 'adjacent' | 'odds' | 'deck-out';
    towers: number[];
  } | null;
  /** Full chat history for this match in display order. Empty for local
   *  mode (no peer to chat with) and for guest online matches before any
   *  message has been sent. Server-authoritative: every entry is already
   *  sanitized + length-capped and system events arrive as `seat: null`. */
  chat: ReadonlyArray<ChatMessage>;
  /** Whether the current match counts for Glicko-2. False for local mode,
   *  for unrated online matches, and for rated matches that silently
   *  downgraded because one seat is a guest. Drives the "Rated" chip on
   *  the game-over banner and the outcome subline copy. */
  rated: boolean;
  /** Per-seat rating delta from the just-completed rated game, broadcast
   *  by the server immediately after `recordFinishedMatch` resolves.
   *  Null while the game is still in progress and for unrated games.
   *  The game-over banner reads this to render "+12 → 1612" copy. */
  ratingChanges: Record<PlayerId, RatingChange | null> | null;
  /** Pre-game lifecycle phase. Local mode is always `'playing'`. Online
   *  mode mirrors the server's `PlayerView.matchPhase`; the renderer
   *  swaps the live board for the ready / mulligan UI when this is
   *  `'awaiting_ready'` or `'mulligan_window'`. */
  matchPhase: MatchPhase;
  /** Per-seat ready / mulligan state. Local mode reports both seats as
   *  `{ ready: true, mulligan: null }` so the renderer's "everyone is
   *  ready" check trivially passes. */
  phaseState: Record<PlayerId, PhaseSeatState>;
  /** Wall-clock deadline for the active mulligan window (ms since epoch),
   *  or `null` outside the window. The renderer interpolates against
   *  `Date.now()` to drive the visible countdown. */
  mulliganDeadline: number | null;
  /** Post-game rematch handshake state. `offerBy` names the seat that
   *  has currently extended an offer (or `null` if no pending offer);
   *  the renderer maps this to "Rematch" / "alice wants a rematch" /
   *  "Waiting for opponent" copy on the game-over banner. `declined`
   *  flips true exactly once when the recipient declines, so the UI
   *  can flash a one-shot "rematch declined" line and clear back to
   *  null on the next render. Local + bot modes leave both at
   *  `null` / `false` since there's no peer to negotiate with. */
  rematchOfferBy: PlayerId | null;
  rematchDeclined: boolean;
  /** Bot evaluation info from the last bot decision. Only populated in
   *  bot mode for the expert difficulty. Shows the bot's self-assessment
   *  and search depth for the most recent move. */
  botEval?: {
    rootValue: number;
    iterations: number;
  } | null;
  /** True when the bot is taking extra time beyond its normal budget
   *  to ensure minimum iteration quality. */
  botThinkingLong?: boolean;
  /** Per-state eval history for replay. Index matches stateHistory. */
  evalHistory?: ReadonlyArray<{ rootValue: number; iterations: number } | null>;
  /** Pre-mulligan hands (before redraw). Null if neither player mulliganed. */
  preMulliganHands?: Record<string, readonly any[]> | null;
  /**
   * Pre-mulligan ("as dealt") full game state. Populated whenever at
   * least one player mulliganed their starting hand, so the renderer
   * can display the *original* cards in the deal row and let the user
   * navigate back to "what was actually dealt" via a sentinel index
   * (see main.ts; viewingIndex === -1).
   *
   * `null` when no mulligan happened — the regular `stateHistory[0]`
   * is the only "deal" state and the existing deal row navigates to
   * it normally.
   *
   * Synthesised from the post-mulligan `stateHistory[0]` by swapping
   * in the pre-mulligan hands; the board / lanes / face-up / deck
   * size are identical between pre- and post-mulligan (no moves
   * happened, mulligan only shuffles inside the deck), so we don't
   * need to keep a separate full pre-mulligan snapshot around.
   */
  dealState?: GameState | null;
}

export interface GameModeCallbacks {
  /** Major state changed: a move was committed, the game was reset, or a clock expired. */
  onChange(): void;
  /** Per-tick clock update (high frequency, DOM-patch only — no full re-render). */
  onTimerTick(): void;
  /** Fired whenever the chat buffer grows (live message or system event).
   *  Renderer wires this to the chat panel so new messages appear without
   *  a full board re-render. Optional — local mode never fires it. */
  onChatChange?(): void;
  /** Fired when the server reports a (non-fatal) validation error that
   *  the user should know about — e.g. "Not your turn" after lag. The
   *  renderer is expected to surface this as a non-blocking inline
   *  toast rather than the browser's native `alert()`. Optional —
   *  local mode never fires it. */
  onErrorToast?(message: string): void;
}

/**
 * Abstraction over the source of truth for a Blotto match.
 *
 * The local pass-and-play implementation owns the engine state directly. A
 * future online implementation will wrap a network connection and keep the
 * same shape so the rendering / input layer can stay mode-agnostic.
 */
export interface GameMode {
  /** Read the current game-engine snapshot (state + timers + history). */
  getSnapshot(): GameSnapshot;

  /**
   * Player seat controlled by this client.
   *
   * For pass-and-play this rotates with the active turn (whoever is sitting
   * in front of the device is "the local player" right now). For online play
   * it will be fixed for the duration of the match.
   */
  getLocalPlayer(): PlayerId;

  /**
   * Commit a player intent.
   *
   * The local mode applies `nextState` directly and updates clocks/history,
   * ignoring `intent`. The online mode discards `nextState` and forwards
   * `intent` to the server, which is the sole source of truth — the snapshot
   * is replaced when the server broadcasts the authoritative result.
   *
   * Both arguments are required so the call site doesn't have to know which
   * mode it is talking to: every state-changing action has both a predicted
   * next state and the intent that produced it.
   */
  commit(nextState: GameState, intent: Intent): void;

  /** Reset to a fresh game with the given time control. */
  reset(opts: { timeControl: TimeControl }): void;

  /**
   * Concede the current game for `seat`. Online mode forwards this to the
   * server as a `resign` intent; local mode applies it directly. Illegal
   * (and silently no-ops) if the game is already over or pre-move-1 — the
   * caller should show an "Abort" affordance instead in that case.
   */
  resign(seat: PlayerId): void;

  /**
   * Claim victory against a disconnected opponent (online only — no-op in
   * local mode). The server enforces the grace period and validates the
   * request, so this may silently fail if the opponent reconnects before
   * the intent arrives.
   */
  claimVictory(): void;

  /** Stop accruing time (used while a turn-handoff modal is showing). */
  pauseTimer(): void;

  /** Resume accruing time and reset the turn-start timestamp. */
  resumeTimer(): void;

  /** Send a chat message. Online mode forwards to the server (which
   *  validates + rate-limits + broadcasts). Local mode is a no-op — there
   *  is no peer to receive it. Returns `true` if we actually dispatched. */
  sendChat(text: string): boolean;

  /** Submit the pre-deal Ready intent. Online mode forwards to the
   *  server; local mode is a no-op (local always starts in 'playing').
   *  Pass `false` to un-ready before the mulligan window opens. */
  sendReady(ready?: boolean): void;

  /** Submit a mulligan choice during the simultaneous mulligan window.
   *  `accept = true` reshuffles your hand back into the deck and
   *  re-deals; `accept = false` keeps your current hand. Local mode is
   *  a no-op. */
  sendMulligan(accept: boolean): void;

  /** Stop timers / clean up resources. */
  dispose(): void;
}
