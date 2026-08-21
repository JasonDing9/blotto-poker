import { applyDraw, applyMove, createNewGame } from '../game/engine.ts';
import { applyClaim, canClaimTower } from '../game/claim.ts';
import { shuffleDeck } from '../game/deck.ts';
import { VARIANT_RULES } from '../game/variants/index.ts';
import { filterStateForPlayer } from '../protocol/filter.ts';
import type { GameState, GameVariant, PlayerId } from '../game/types.ts';
import type {
  ChatMessage,
  HistoryEntry,
  Intent,
  MatchPhase,
  PhaseSeatState,
  PlayerProfileView,
  PlayerView,
  RatingChange,
  TimeControlConfig,
} from '../protocol/types.ts';
import {
  CHAT_BUFFER_MAX,
  CHAT_RATE_LIMIT_MSGS,
  CHAT_RATE_LIMIT_WINDOW_MS,
  CHAT_TEXT_MAX_LEN,
  MULLIGAN_WINDOW_MS,
} from '../protocol/types.ts';
import { projectRatingDeltas, type GlickoState } from './rating/glicko2.ts';
import { getGlickoState } from './users.ts';

/**
 * How long a player has to be offline before their opponent is allowed to
 * claim victory via disconnect adjudication. Matches the UX copy ("claim
 * victory in 60 s"); the server enforces it regardless of what the client
 * shows.
 */
export const DISCONNECT_ADJUDICATION_MS = 60_000;

/** Hard caps on clock values we accept from the wire. 24h is already
 *  absurd for this game; 1h of increment is beyond generous. The upper
 *  bounds exist specifically to keep a malicious client from handing us
 *  e.g. `Number.MAX_SAFE_INTEGER` and making the flag-fall timer pointless. */
const MAX_CLOCK_MS = 24 * 60 * 60 * 1_000;
const MAX_INCREMENT_MS = 60 * 60 * 1_000;

/**
 * Coerce an untrusted `timeControl` payload into a valid
 * {@link TimeControlConfig} or return an `error` string. `null` / missing /
 * the explicit "untimed" preset (`totalMs === 0`) all collapse to `null`;
 * anything else must be a plain object with finite, non-negative, integer-ish
 * `totalMs` > 0 and `incrementMs` >= 0 inside the caps above.
 *
 * Exposed so {@link handleCreateMatch} and the `reset` intent validator can
 * share one source of truth — dropping in a second call site is the whole
 * point of keeping this pure.
 */
export function validateTimeControl(
  raw: unknown,
): { ok: true; timeControl: TimeControlConfig } | { ok: false; error: string } {
  if (raw == null) return { ok: true, timeControl: null };
  if (typeof raw !== 'object') {
    return { ok: false, error: 'timeControl must be an object or null' };
  }
  const tc = raw as { totalMs?: unknown; incrementMs?: unknown };
  const total = tc.totalMs;
  const inc = tc.incrementMs;
  if (total === 0 && (inc === 0 || inc == null)) {
    // UI's "Untimed" preset is `{totalMs: 0, incMs: 0}` — normalise to null.
    return { ok: true, timeControl: null };
  }
  if (!Number.isFinite(total) || (total as number) <= 0 || (total as number) > MAX_CLOCK_MS) {
    return { ok: false, error: 'timeControl.totalMs must be a positive number of ms' };
  }
  if (!Number.isFinite(inc) || (inc as number) < 0 || (inc as number) > MAX_INCREMENT_MS) {
    return { ok: false, error: 'timeControl.incrementMs must be a non-negative number of ms' };
  }
  return {
    ok: true,
    timeControl: {
      totalMs: Math.floor(total as number),
      incrementMs: Math.floor(inc as number),
    },
  };
}

/** Fired once per *game* (not per Match object — a reset re-arms the hook
 *  so rematches fire it too). `resultKind` reflects how the game ended. */
export interface GameEndedEvent {
  winnerSeat: PlayerId | 'Draw';
  resultKind: 'regulation' | 'timeout' | 'resign' | 'adjudicated';
  timeControl: TimeControlConfig;
  users: Record<PlayerId, string | null>;
  startedAt: number;
  endedAt: number;
  rated: boolean;
  /** Engine state at the moment the deal was committed (deck order +
   *  both starting hands + face-up slot + starting player). Persisted
   *  so the replay viewer can rerun the engine over the moves and
   *  reconstruct every intermediate position. */
  initialState: GameState;
  intents: Array<{ seat: PlayerId; intent: Intent; timestamp: number }>;
}

/**
 * Server-side authoritative match: owns the engine state, the player clocks,
 * and a flag-fall timer. Sockets subscribe via {@link Match.subscribe} and
 * receive a fresh {@link PlayerView} every time the state changes.
 *
 * The class is deliberately stateful and event-emitting: a single `Match`
 * outlives any number of socket connections, so reconnects "just work" — a
 * new socket grabs the latest view via {@link Match.viewFor}.
 */
export class Match {
  readonly matchId: string;
  readonly code: string;
  readonly tokens: Record<PlayerId, string>;
  readonly createdAt: number;
  /** When `true`, the match is eligible for lobby listing once its grace
   *  period elapses. Invite-only matches stay hidden forever. */
  readonly isPublic: boolean;

  private state: GameState;
  private clocks: Record<PlayerId, number>;
  private turnStartedAt: number;
  private timeControl: TimeControlConfig;
  private wonByTimeout = false;
  /** How the current game ended, or `null` while still in progress.
   *  Reset to `null` on `reset` so rematches track their own result.
   *  Mirrored into {@link PlayerView} so clients can pick the right
   *  game-over-banner copy. */
  private resultKind: GameEndedEvent['resultKind'] | null = null;
  /** Regulation win structure (adjacent / odds / deck-out). Computed lazily
   *  from `state.lanes` the first time the game ends and cached so we don't
   *  recompute on every `viewFor`. Reset on `reset`. Null for non-regulation
   *  finishes and for in-progress matches. */
  private winCondition: {
    kind: 'adjacent' | 'odds' | 'deck-out';
    towers: number[];
  } | null = null;
  private version = 0;
  private connected: Record<PlayerId, boolean> = { P1: false, P2: false };
  /** Wall-clock time (ms) the seat last dropped from connected → disconnected,
   *  or `null` if the seat has never connected or is currently connected.
   *  Used by the disconnect-adjudication grace check. */
  private disconnectedAt: Record<PlayerId, number | null> = {
    P1: null,
    P2: null,
  };
  private flagFallTimer: ReturnType<typeof setTimeout> | null = null;
  private listeners = new Set<
    (opts: {
      resetHistory: boolean;
      aborted: boolean;
      chatMessage: ChatMessage | null;
      rematchStatus: { offerBy: PlayerId | null; declined: boolean } | null;
      rematchReady: Record<
        PlayerId,
        { code: string; seat: PlayerId; token: string }
      > | null;
    }) => void
  >();
  /** Rematch handshake state. `rematchOfferBy` names the seat that has
   *  currently extended an offer (null = no pending offer). When the
   *  OTHER seat sends a rematch-offer, we treat it as acceptance and
   *  fire `rematchAcceptedCallback` so server.ts can spin up the new
   *  Match. Guard: rematch is only valid post-game. */
  private rematchOfferBy: PlayerId | null = null;
  private rematchAcceptedCallback: (() => void) | null = null;
  /** Ring buffer of chat messages (including system events). Capped at
   *  {@link CHAT_BUFFER_MAX}; oldest dropped first. Replayed as part of
   *  {@link chatHistory} on socket attach so a reconnecting tab rejoins
   *  with the visible conversation intact. */
  private chatBuffer: ChatMessage[] = [];
  private nextChatId = 1;
  /** Per-seat sliding-window timestamps (ms) of recent chat sends, used
   *  to rate-limit. Entries older than the window are lazily pruned on
   *  each incoming chat. */
  private chatRecentSends: Record<PlayerId, number[]> = { P1: [], P2: [] };
  /** Set to true when {@link applyIntent} processes an `abort`. Terminal
   *  state — no further intents are accepted, and the server drops the
   *  match from its registry once listeners have been notified. */
  private aborted = false;
  /** True once P2 has been issued a token. We don't gate on P2's WS being
   *  connected, because the join is the ratification moment — after that
   *  the lobby entry disappears even if P2 is still on the loading screen. */
  private p2Joined = false;
  /** Authenticated user id per seat (null = guest). Populated by server.ts
   *  when an authenticated WS upgrade attaches, keyed off the session
   *  cookie. Guest mode leaves both at `null` and rating updates are
   *  skipped. */
  private users: Record<PlayerId, string | null> = { P1: null, P2: null };
  /** Public profile snapshot per seat — username, avatar, current Glicko
   *  rating + RD. Stamped at attach time (and refreshed by the caller after
   *  rated games), then served verbatim in {@link viewFor} so the in-game
   *  player bar can render real account info instead of "P1 / P2"
   *  placeholders. `null` for guest seats. */
  private profiles: Record<PlayerId, PlayerProfileView | null> = {
    P1: null,
    P2: null,
  };
  /** Per-game intent trail, reset on `reset()`. Persisted to SQLite on game
   *  end so profile pages can reconstruct the match as a replay. */
  private intents: Array<{ seat: PlayerId; intent: Intent; timestamp: number }> =
    [];
  /** Wall-clock time the current game (this deal) started. Reset on `reset`. */
  private gameStartedAt: number;
  /** One-shot so the `gameEnded` listener only fires once per game, even if
   *  notifications for the terminal state re-broadcast. Re-armed on `reset`. */
  private gameEndFired = false;
  private gameEndedListeners = new Set<(ev: GameEndedEvent) => void>();
  /** Full per-commit history of unfiltered states. Filtered per-seat at
   *  send time via {@link historyFor}. A fresh client connecting mid-game
   *  receives this once as a `snapshot` so its local history lines up with
   *  every move ever played. */
  private stateHistory: GameState[];
  /** Timers as they stood immediately after each committed state. Indices
   *  align with {@link stateHistory}. */
  private timerHistory: Record<PlayerId, number>[];
  /** True once *any* move (play / draw / claim) has been committed. Until
   *  then we hold the clock at its starting time so the first mover isn't
   *  penalized for the gap between match creation and their opponent
   *  joining the lobby. Mirrors how chess servers wait for white's first
   *  move before clocks start. */
  private hasFirstMove = false;

  /** One-shot flag so the "rating preview" system chat message is only
   *  emitted once per game, the first time both rated seats are seated.
   *  Reset on `reset()` so a rematch produces a fresh preview against
   *  whatever the post-game ratings are. */
  private ratingPreviewEmitted = false;

  /** Per-seat rating change from the most recently completed rated game.
   *  Stamped by `setRatingChanges` after `recordFinishedMatch` resolves;
   *  served verbatim in `viewFor` so the banner can show the delta. Null
   *  for in-progress / unrated / pre-record matches. */
  private ratingChanges: Record<PlayerId, RatingChange | null> | null = null;

  /** Snapshot of the engine state at the moment of the deal. Captured
   *  in the constructor and refreshed on `reset` so each game's replay
   *  references its own starting position. Persisted at game-end
   *  through {@link GameEndedEvent}. We restamp it after a successful
   *  mulligan so the replay references the post-mulligan deal — that's
   *  the position the players actually played from. */
  private initialState: GameState;

  /** Pre-game lifecycle phase. Created matches start in `awaiting_ready`
   *  so the deal stays redacted; both seats must submit a `ready`
   *  intent to advance to `mulligan_window`, which auto-closes after
   *  MULLIGAN_WINDOW_MS or once both seats decide. Reset to
   *  `awaiting_ready` on `reset()` so rematches go through the same
   *  flow. Local sockets reattaching mid-match see the actual current
   *  phase, so a reload can rejoin the ready/mulligan UI rather than
   *  silently skipping it. */
  private matchPhase: MatchPhase = 'awaiting_ready';

  /** Per-seat ready+mulligan state. Defaults: ready=false, mulligan=null
   *  in awaiting_ready; mulligan flips to 'pending' the moment both
   *  seats are ready and the window opens. */
  private phaseState: Record<PlayerId, PhaseSeatState> = {
    P1: { ready: false, mulligan: null },
    P2: { ready: false, mulligan: null },
  };

  /** Wall-clock deadline for the current mulligan window, or `null`
   *  outside the window. Broadcast verbatim so clients can interpolate
   *  the visible countdown. */
  private mulliganDeadline: number | null = null;

  /** Pending auto-close timer for the mulligan window. Cleared and
   *  re-armed on each reset, on each early "both decided" close, and
   *  on dispose so abandoned matches don't fire stray timers. */
  private mulliganTimer: ReturnType<typeof setTimeout> | null = null;

  /** Host-level opt-in for ratings. `isRated()` AND-s this with the strict
   *  eligibility check (both logged in + time control present) so the host
   *  can't force a rated game against a guest. Defaults true so matches
   *  created by pre-rated-toggle clients still mirror the old behaviour. */
  private ratedRequested: boolean;

  /** Variant the match was created with. Locked at construction and
   *  preserved across `reset` (rematches keep the variant the host
   *  originally chose). Persisted with the replay via the captured
   *  `initialState.config`. */
  readonly variant: GameVariant;

  /** Per-session display tag for a logged-out host (e.g. "Guest-7Q2K").
   *  Surfaced in the lobby so guests are distinguishable. Null for
   *  logged-in hosts (their username is shown instead). */
  private hostGuestName: string | null;

  constructor(opts: {
    matchId: string;
    code: string;
    tokens: Record<PlayerId, string>;
    timeControl: TimeControlConfig;
    isPublic?: boolean;
    /** Host asked for a rated match. Ignored if the eligibility floor isn't
     *  met (see {@link isRated}). */
    ratedRequested?: boolean;
    /** Rule variant. Defaults to classic for backward compatibility
     *  with HTTP callers that haven't been updated yet. */
    variant?: GameVariant;
    /** Display tag for a logged-out host, surfaced in the lobby so guests
     *  are distinguishable. Ignored once/if the host is a logged-in user. */
    hostGuestName?: string | null;
  }) {
    this.matchId = opts.matchId;
    this.code = opts.code;
    this.tokens = opts.tokens;
    const tc = validateTimeControl(opts.timeControl);
    if (!tc.ok) {
      // The HTTP layer validates too; this is belt-and-braces so a
      // mis-wired caller (tests, future scripts) can't create a Match
      // whose clocks will silently serialize as `{}`.
      throw new Error(`Invalid time control: ${tc.error}`);
    }
    this.timeControl = tc.timeControl;
    this.isPublic = !!opts.isPublic;
    this.ratedRequested = opts.ratedRequested ?? true;
    this.variant = opts.variant ?? 'classic';
    this.hostGuestName = opts.hostGuestName ?? null;
    this.createdAt = Date.now();
    this.state = createNewGame(
      {
        startingHandSize: VARIANT_RULES[this.variant].startingHandSize,
        lanes: 5,
        variant: this.variant,
      },
      randomStartingPlayer(),
    );
    this.initialState = this.state;
    this.clocks = this.timeControl
      ? { P1: this.timeControl.totalMs, P2: this.timeControl.totalMs }
      : { P1: 0, P2: 0 };
    // `turnStartedAt` is meaningless until the first move is played; we
    // still seed it for the wire payload (`turnStartedAt` field of
    // `PlayerView`) so the client doesn't see a stale 0.
    this.turnStartedAt = Date.now();
    this.stateHistory = [this.state];
    this.timerHistory = [{ ...this.clocks }];
    this.gameStartedAt = Date.now();
  }

  /** Associate a seat with an authenticated user id. Safe to call multiple
   *  times (reconnect re-attaches the same user); clearing to `null`
   *  downgrades the seat back to guest, which we use when a logged-out
   *  client takes the seat via a raw match-code token. */
  setSeatUser(seat: PlayerId, userId: string | null): void {
    this.users[seat] = userId;
    if (userId === null) this.profiles[seat] = null;
  }

  /** Read-only accessor for the user bound to a seat. Used by the lobby
   *  summariser to expose the host's rating in open-match listings, and
   *  by the matches-db to resolve persisted match rows. Guests return
   *  `null`. */
  getSeatUser(seat: PlayerId): string | null {
    return this.users[seat];
  }

  /** Read-only accessor for the cached profile snapshot for a seat.
   *  Mirrors the per-seat `playerProfiles` field on `PlayerView`; the
   *  lobby summary reuses this so we don't double-look-up the row. */
  getSeatProfile(seat: PlayerId): PlayerProfileView | null {
    return this.profiles[seat];
  }

  /** Stamp the public-profile snapshot for a seat. Caller (server.ts) looks
   *  up `users.username` + `ratings.rating/rd` once at attach time and
   *  feeds it in here. The snapshot is then served verbatim in `viewFor`
   *  until the next attach or until a rated game ends; either of those
   *  call sites refreshes it. */
  setSeatProfile(seat: PlayerId, profile: PlayerProfileView | null): void {
    this.profiles[seat] = profile;
  }

  /** Register a listener for game-end events. Returns an unsubscribe fn. */
  onGameEnded(fn: (ev: GameEndedEvent) => void): () => void {
    this.gameEndedListeners.add(fn);
    return () => {
      this.gameEndedListeners.delete(fn);
    };
  }

  /** True iff the host opted in AND both seats are logged in AND a time
   *  control is configured. Untimed games never affect ratings (player can
   *  walk away for hours); guest games don't map to a rating row; and the
   *  host explicitly opting out forces "casual" even for eligible seats. */
  isRated(): boolean {
    return (
      this.ratedRequested &&
      this.timeControl !== null &&
      this.users.P1 !== null &&
      this.users.P2 !== null
    );
  }

  /** Whether this seek is set up to be rated once an eligible opponent joins:
   *  host opted in, a clock is configured, and the host is a logged-in user.
   *  The lobby shows this because {@link isRated} can't be true until P2
   *  joins (so an open rated seek would otherwise always read "casual"). */
  wouldBeRated(): boolean {
    return (
      this.ratedRequested &&
      this.timeControl !== null &&
      this.users.P1 !== null
    );
  }

  /** Per-session display tag for a logged-out host, or null. */
  getHostGuestName(): string | null {
    return this.hostGuestName;
  }

  /** Validate `intent` against the current state and apply it. Returns
   *  `{ok:false}` with a human-readable error if the move is illegal. */
  applyIntent(seat: PlayerId, intent: Intent): { ok: true } | { ok: false; error: string } {
    if (this.aborted) return { ok: false, error: 'Match has been aborted' };
    if (intent.type === 'chat') {
      // Chat is orthogonal to game state: we validate + rate-limit and
      // emit via `notify({chatMessage})` but don't touch state/version/
      // stateHistory. That keeps animations / history replay untouched
      // and lets chat flow freely while someone is mid-turn.
      const text = sanitizeChatText(intent.text);
      if (text === null) {
        return { ok: false, error: 'Empty message' };
      }
      if (!this.checkChatRateLimit(seat)) {
        return {
          ok: false,
          error: 'You’re sending messages too quickly. Slow down a moment.',
        };
      }
      this.emitChat(seat, text);
      return { ok: true };
    }
    if (intent.type === 'abort') {
      // Abort is the "this match never really started" escape hatch.
      // Allowed only while the match is still in `awaiting_ready` —
      // i.e. before the second seat has clicked Ready and we've
      // revealed the deal. Once both seats are ready we've crossed
      // into mulligan_window: hands are visible, the players have
      // committed to the game, and any exit has to go through Resign
      // with its rating / history consequences.
      //
      // This closes a loophole where a seat could ready up to peek at
      // their hand and then abort if they didn't like it. The previous
      // per-seat-played gate let the second mover do exactly that
      // because their `hasSeatPlayed` was still false during the gap
      // between the deal reveal and their first card.
      //
      // The check is on phase, not on per-seat ready: a seat that has
      // already personally readied may still abort as long as the
      // OTHER seat hasn't readied yet ("changed my mind, opponent
      // hasn't committed either, no harm done").
      if (this.state.winner) return { ok: false, error: 'Game is over' };
      if (this.matchPhase !== 'awaiting_ready') {
        return {
          ok: false,
          error: 'Both players have readied up. Resign to leave the match.',
        };
      }
      this.aborted = true;
      // We intentionally skip `recordFinishedMatch` / rating updates here:
      // aborts leave no trace in match history. The server.ts subscribe
      // callback detects the flag and tears the match down.
      this.notify({ aborted: true });
      return { ok: true };
    }
    if (intent.type === 'reset') {
      // Reset is gated so a griefer can't wipe an in-progress match:
      //   - Any seat may reset once the game is over ("rematch").
      //   - Either seat may reset pre-move-1 — the lobby-facing "Abort"
      //     button. No moves have been committed so nobody has anything
      //     to lose, and both seats need a way to call off a stale match.
      //   - Mid-game (after move 1), only the host (P1) may reset. A
      //     future iteration can upgrade this to a mutual-consent
      //     "rematch" flow; for now the asymmetry matches the lobby
      //     (P1 is the match creator). Mid-game players who want out
      //     should use the `resign` intent instead.
      const preMoveOne = this.state.moveLog.length === 0;
      if (!this.state.winner && !preMoveOne && seat !== 'P1') {
        return { ok: false, error: 'Only the host can restart mid-game' };
      }
      const tc = validateTimeControl(intent.timeControl);
      if (!tc.ok) return { ok: false, error: tc.error };
      this.reset(tc.timeControl);
      return { ok: true };
    }
    if (intent.type === 'claim-victory') {
      // Disconnect adjudication: the requester claims the win because the
      // opponent has been offline for at least the grace period. We key on
      // `disconnectedAt` — the Match stamps this the moment a seat's WS
      // closes — instead of "is currently disconnected", because we also
      // want to refuse claims where the opponent has already reconnected
      // by the time the click propagates.
      if (this.state.winner) return { ok: false, error: 'Game is over' };
      if (this.state.moveLog.length === 0) {
        return { ok: false, error: 'No moves yet. Abort the match instead.' };
      }
      const opp: PlayerId = seat === 'P1' ? 'P2' : 'P1';
      if (this.connected[opp]) {
        return { ok: false, error: 'Opponent is connected. Cannot claim yet.' };
      }
      const disconnectedAt = this.disconnectedAt[opp];
      if (disconnectedAt === null) {
        return { ok: false, error: 'No disconnect recorded yet.' };
      }
      const elapsed = Date.now() - disconnectedAt;
      if (elapsed < DISCONNECT_ADJUDICATION_MS) {
        const remaining = Math.ceil((DISCONNECT_ADJUDICATION_MS - elapsed) / 1000);
        return {
          ok: false,
          error: `Wait ${remaining}s more before claiming victory.`,
        };
      }
      this.intents.push({ seat, intent, timestamp: Date.now() });
      return this.adjudicateVictory(seat);
    }
    if (intent.type === 'ready') {
      // Pre-game readiness handshake. Idempotent re-clicks are accepted
      // (toggling ready->ready, ready->not ready, etc.) so a flaky
      // network re-sending doesn't surprise the user. Once both seats
      // are ready we transition to the mulligan_window phase, which
      // reveals the deal and starts the auto-close timer. Players can
      // un-ready (`ready: false`) any time before the window opens in
      // case they need to wait.
      if (this.matchPhase !== 'awaiting_ready') {
        return { ok: false, error: 'Already past the ready phase' };
      }
      const ready = intent.ready !== false;
      this.phaseState[seat] = { ready, mulligan: null };
      if (ready && this.phaseState.P1.ready && this.phaseState.P2.ready) {
        this.openMulliganWindow();
      }
      this.version += 1;
      this.notify();
      return { ok: true };
    }
    if (intent.type === 'mulligan') {
      // Per-seat mulligan choice during the simultaneous window. Either
      // accept (reshuffle hand back into the deck and re-deal) or
      // decline. We let a seat re-submit before the other seat decides
      // (changed-my-mind UX) but lock in the moment both have spoken
      // or the deadline fires.
      if (this.matchPhase !== 'mulligan_window') {
        return { ok: false, error: 'Mulligan window is not open' };
      }
      this.phaseState[seat] = {
        ready: true,
        mulligan: intent.accept ? 'accept' : 'decline',
      };
      this.version += 1;
      // If both seats have decided, close the window early so the game
      // can start ASAP. Otherwise just notify and wait for the timer.
      if (
        this.phaseState.P1.mulligan !== 'pending' &&
        this.phaseState.P1.mulligan !== null &&
        this.phaseState.P2.mulligan !== 'pending' &&
        this.phaseState.P2.mulligan !== null
      ) {
        this.closeMulliganWindow();
      } else {
        this.notify();
      }
      return { ok: true };
    }
    if (intent.type === 'rematch-offer') {
      // Lichess-style post-game rematch handshake. Two states:
      //   1. No pending offer: store this seat's offer and broadcast
      //      so the other seat sees an "accept / decline" prompt.
      //   2. Other seat has already offered: this is acceptance —
      //      fire the registered callback so server.ts spins up the
      //      new match and broadcasts a `rematch-ready`. We also
      //      clear the pending offer at that point so a stale
      //      pointer can't trigger anything later.
      if (!this.state.winner) {
        return { ok: false, error: 'Game is not over yet' };
      }
      if (this.rematchOfferBy === seat) {
        return { ok: false, error: 'Already offered' };
      }
      if (this.rematchOfferBy === null) {
        this.rematchOfferBy = seat;
        this.notify({ rematchStatus: { offerBy: seat, declined: false } });
        return { ok: true };
      }
      this.rematchOfferBy = null;
      this.rematchAcceptedCallback?.();
      return { ok: true };
    }
    if (intent.type === 'rematch-decline') {
      // Decline only matters when there's an outstanding offer FROM
      // the OTHER seat — declining your own pending offer is the
      // same as withdrawing it.
      if (this.rematchOfferBy === null) {
        return { ok: false, error: 'No rematch offer to decline' };
      }
      this.rematchOfferBy = null;
      this.notify({ rematchStatus: { offerBy: null, declined: true } });
      return { ok: true };
    }
    if (intent.type === 'resign') {
      // Resign is only a valid action *during* a game. Pre-move-1 players
      // should use `reset` (labelled "Abort" in the UI) — free, no rating
      // impact. Post-winner resigns are noise.
      if (this.state.winner) return { ok: false, error: 'Game is over' };
      if (this.state.moveLog.length === 0) {
        return { ok: false, error: 'Cannot resign before the first move' };
      }
      const winner: PlayerId = seat === 'P1' ? 'P2' : 'P1';
      // Resign bypasses the normal commitNext path: a resign during the
      // opponent's turn shouldn't deduct elapsed time from *their* clock
      // (their turn didn't complete; the game just ended). We freeze the
      // clocks at their pre-resign values, stop any pending flag-fall,
      // and broadcast.
      if (this.flagFallTimer) {
        clearTimeout(this.flagFallTimer);
        this.flagFallTimer = null;
      }
      this.intents.push({ seat, intent, timestamp: Date.now() });
      this.state = { ...this.state, winner };
      this.version += 1;
      this.stateHistory.push(this.state);
      this.timerHistory.push({ ...this.clocks });
      this.fireGameEndIfNeeded('resign');
      this.notify();
      return { ok: true };
    }
    if (this.state.winner) return { ok: false, error: 'Game is over' };
    if (this.matchPhase !== 'playing') {
      // play / draw / claim are blocked while the pre-game flow is
      // still running. The client guards against this too (Ready /
      // Mulligan buttons replace the live board), but the server is
      // the authority and a stale or buggy client could still try to
      // submit a play before the deal is locked in.
      return {
        ok: false,
        error:
          this.matchPhase === 'awaiting_ready'
            ? 'Both players must ready up before the deal is revealed.'
            : 'Mulligan window is open. Make your choice first.',
      };
    }
    if (this.state.currentPlayer !== seat) return { ok: false, error: 'Not your turn' };

    let next: GameState;
    try {
      if (intent.type === 'play') {
        // Defensive shape-check: `applyMove`'s internal bounds guard uses
        // `< 0 || >= hand.length`, which silently accepts NaN/Infinity
        // (all comparisons with NaN are false) and then `Array.splice`
        // coerces them to 0 — a malicious client could say "play card
        // NaN" and have the server happily play card 0 instead. Reject
        // non-integer payloads up front so the intent has to match what
        // the client actually meant.
        if (!Number.isInteger(intent.cardIndexInHand) || intent.cardIndexInHand < 0) {
          return { ok: false, error: 'Invalid card index' };
        }
        if (!Number.isInteger(intent.laneId) || intent.laneId < 1) {
          return { ok: false, error: 'Invalid lane' };
        }
        next = applyMove(this.state, {
          player: seat,
          cardIndexInHand: intent.cardIndexInHand,
          laneId: intent.laneId,
        });
      } else if (intent.type === 'draw') {
        if (intent.source !== 'deck' && intent.source !== 'faceUp') {
          return { ok: false, error: 'Invalid draw source' };
        }
        // Plumb the optional slot through for multi-faceup pool draws.
        // Engine validates the range; we only do a shallow type-guard
        // here so a malformed wire payload can't crash the dispatch.
        const slot = intent.source === 'faceUp' ? intent.slot : undefined;
        if (slot !== undefined && (!Number.isInteger(slot) || slot < 0)) {
          return { ok: false, error: 'Invalid face-up slot' };
        }
        next = applyDraw(this.state, {
          player: seat,
          source: intent.source,
          ...(slot !== undefined ? { slot } : {}),
        });
      } else if (intent.type === 'claim') {
        if (!Number.isInteger(intent.laneId) || intent.laneId < 1) {
          return { ok: false, error: 'Invalid lane' };
        }
        // Server is authoritative for which cards the claimer must reveal:
        // we rerun `canClaimTower` and use its `cardsToReveal` verbatim.
        // Previously the intent carried a client-supplied reveal list that
        // was written straight into `moveLog` / `revealedToOpponent`,
        // letting a tampered client announce "reveals" containing cards
        // it didn't actually hold. The optional `claimCategory` is
        // passed through to the variant's `applyClaim`, which validates
        // it against the legal alternates from the lock check before
        // recording it in the registry — invalid values silently fall
        // back to the auto-min, matching the dispatch contract.
        const claimCheck = canClaimTower(this.state, seat, intent.laneId);
        if (!claimCheck.canClaim) {
          return { ok: false, error: 'Cannot claim this tower' };
        }
        next = applyClaim(this.state, {
          player: seat,
          laneId: intent.laneId,
          cardsToReveal: claimCheck.cardsToReveal,
          claimCategory: intent.claimCategory,
        });
      } else {
        return { ok: false, error: 'Unknown intent' };
      }
    } catch (err) {
      return { ok: false, error: err instanceof Error ? err.message : String(err) };
    }

    this.intents.push({ seat, intent, timestamp: Date.now() });
    this.commitNext(next);
    return { ok: true };
  }

  /** Throw away the current game and start a new one. Used by the host
   *  player's "New game" button via the `reset` intent. */
  reset(tc: TimeControlConfig): void {
    if (this.flagFallTimer) {
      clearTimeout(this.flagFallTimer);
      this.flagFallTimer = null;
    }
    this.timeControl = tc;
    this.state = createNewGame(
      {
        startingHandSize: VARIANT_RULES[this.variant].startingHandSize,
        lanes: 5,
        variant: this.variant,
      },
      randomStartingPlayer(),
    );
    this.initialState = this.state;
    this.clocks = tc ? { P1: tc.totalMs, P2: tc.totalMs } : { P1: 0, P2: 0 };
    this.turnStartedAt = Date.now();
    this.wonByTimeout = false;
    this.hasFirstMove = false;
    this.stateHistory = [this.state];
    this.timerHistory = [{ ...this.clocks }];
    this.intents = [];
    this.gameStartedAt = Date.now();
    this.gameEndFired = false;
    this.resultKind = null;
    this.winCondition = null;
    // The new deal needs its own rating preview (different starting
    // ratings if the previous game was rated). Re-arm the one-shot.
    this.ratingPreviewEmitted = false;
    // Clear the previous game's rating delta so the rematch's banner
    // doesn't briefly show stale "+12" copy on the new game's snapshot.
    this.ratingChanges = null;
    // A rematch goes through the same pre-game ready+mulligan flow as
    // a fresh match: both seats see card backs, both must press Ready,
    // both then get the optional mulligan. Anything left over from the
    // previous deal would leak the result into the new game's UI.
    this.matchPhase = 'awaiting_ready';
    this.phaseState = {
      P1: { ready: false, mulligan: null },
      P2: { ready: false, mulligan: null },
    };
    if (this.mulliganTimer) {
      clearTimeout(this.mulliganTimer);
      this.mulliganTimer = null;
    }
    this.mulliganDeadline = null;
    // Clear any lingering disconnect-adjudication countdowns from the
    // previous game so the new one starts without a spurious "claim
    // victory" banner on the connected client. Live connected-state
    // already reflects reality so we don't touch `this.connected`.
    this.disconnectedAt = {
      P1: this.connected.P1 ? null : Date.now(),
      P2: this.connected.P2 ? null : Date.now(),
    };
    this.version += 1;
    this.notify({ resetHistory: true });
  }

  setConnected(seat: PlayerId, connected: boolean): void {
    if (this.connected[seat] === connected) return;
    const wasEverConnected =
      this.disconnectedAt[seat] !== null || this.connected[seat];
    this.connected[seat] = connected;
    // Track the transition time for disconnect adjudication. A reconnect
    // clears the stamp so the grace period restarts from zero the next
    // time they disappear.
    this.disconnectedAt[seat] = connected ? null : Date.now();
    // Bump version so clients that already had a stale `opponentConnected`
    // see a fresh view. State itself didn't change, so clients dedupe by
    // comparing `state.moveLog.length` against their last appended entry.
    this.version += 1;
    this.notify();
    // Chat system events: announce join / disconnect / reconnect so both
    // players can tell what the other side is doing without leaving the
    // match. We emit AFTER the state notify so existing subscribers see
    // the `opponentConnected` flip first and render the connection dot
    // before the chat line appears. Only meaningful once the match has
    // had at least one connection from this seat.
    // Guest seats have no profile; rather than emitting a raw "P2 joined."
    // (which reads like a debug string), fall back to "Guest" so the chat
    // line matches the in-game banner copy for unauthed players.
    const seatLabel = this.profiles[seat]?.username ?? 'Guest';
    if (connected) {
      const text = wasEverConnected
        ? `${seatLabel} reconnected.`
        : `${seatLabel} joined the match.`;
      this.emitSystemChat(text);
      // Now that the new arrival is seated, see if the room is ready for
      // a rating preview (rated + both seats logged in + first time
      // we've had everyone present this game). The check is cheap and
      // gated by `ratingPreviewEmitted`, so it's safe to run on every
      // connect/reconnect.
      this.maybeEmitRatingPreview();
    } else {
      this.emitSystemChat(`${seatLabel} disconnected.`);
    }
  }

  /** Emit a one-shot system chat message that previews the rating swing
   *  for the current rated match. Skipped for casual matches, guest
   *  seats, or matches whose ratings would be undefined (no rating row
   *  yet). Driven by `setConnected` so it appears the moment both
   *  players are seated, regardless of which side joined first. */
  private maybeEmitRatingPreview(): void {
    if (this.ratingPreviewEmitted) return;
    if (!this.isRated()) return;
    const p1 = this.profiles.P1;
    const p2 = this.profiles.P2;
    if (!p1 || !p2) return;
    if (!this.connected.P1 || !this.connected.P2) return;
    // Rebuild a Glicko state from each profile snapshot. Volatility
    // isn't on the wire profile (the lobby doesn't need it), so we
    // refetch it from the ratings table for accuracy. Falling back to
    // the default σ keeps the projection sensible even if the row is
    // missing for some reason — the preview is just informational.
    const stateFor = (userId: string | null): GlickoState | null => {
      if (!userId) return null;
      return getGlickoState(userId, this.variant);
    };
    const p1State = stateFor(this.users.P1);
    const p2State = stateFor(this.users.P2);
    if (!p1State || !p2State) return;
    const p1Delta = projectRatingDeltas(p1State, p2State);
    const fmt = (n: number) => (n >= 0 ? `+${n}` : `${n}`);
    // P1's gain is symmetric with P2's loss (and vice versa). We only
    // need to compute one side and flip signs for the other in copy,
    // which keeps the message tight. Drawing is computed off P1.
    const text =
      `Rated match. Rating swing for ${p1.username}: ` +
      `win ${fmt(p1Delta.win)}, lose ${fmt(p1Delta.loss)}, draw ${fmt(p1Delta.draw)}. ` +
      `For ${p2.username}: win ${fmt(-p1Delta.loss)}, lose ${fmt(-p1Delta.win)}, draw ${fmt(-p1Delta.draw)}.`;
    this.emitSystemChat(text);
    this.ratingPreviewEmitted = true;
  }

  /** Transition awaiting_ready -> mulligan_window. Marks both seats as
   *  having a `pending` mulligan choice, arms the auto-close timer, and
   *  notifies. Idempotent in the sense that `applyIntent('ready')`
   *  guards against re-entry, but this method itself doesn't (it's
   *  always called from a single code path). */
  private openMulliganWindow(): void {
    this.matchPhase = 'mulligan_window';
    this.phaseState = {
      P1: { ready: true, mulligan: 'pending' },
      P2: { ready: true, mulligan: 'pending' },
    };
    this.mulliganDeadline = Date.now() + MULLIGAN_WINDOW_MS;
    if (this.mulliganTimer) clearTimeout(this.mulliganTimer);
    this.mulliganTimer = setTimeout(() => {
      this.mulliganTimer = null;
      if (this.matchPhase !== 'mulligan_window') return;
      this.closeMulliganWindow();
    }, MULLIGAN_WINDOW_MS + 50);
    this.emitSystemChat(
      'Both players ready. Mulligan window: 15 seconds to choose.',
    );
  }

  /** Close the mulligan window and start the live game. Pending choices
   *  default to "decline" (the only safe default if a player ghosted
   *  the prompt). If at least one seat accepted, we shuffle their
   *  hand back into the deck and re-deal a fresh hand of the same
   *  size. The face-up card stays as-is (it's part of the open
   *  information from the start of the match). */
  private closeMulliganWindow(): void {
    if (this.mulliganTimer) {
      clearTimeout(this.mulliganTimer);
      this.mulliganTimer = null;
    }
    this.mulliganDeadline = null;

    const decisions: Record<PlayerId, boolean> = {
      P1: this.phaseState.P1.mulligan === 'accept',
      P2: this.phaseState.P2.mulligan === 'accept',
    };

    if (decisions.P1 || decisions.P2) {
      const reshuffled = this.applyMulligan(decisions);
      this.state = reshuffled;
      this.initialState = reshuffled;
      this.stateHistory = [reshuffled];
      this.timerHistory = [{ ...this.clocks }];
      this.emitSystemChat(
        decisions.P1 && decisions.P2
          ? 'Both players mulliganed. Hands re-dealt.'
          : decisions.P1
            ? `${this.profiles.P1?.username ?? 'P1'} mulliganed. Hand re-dealt.`
            : `${this.profiles.P2?.username ?? 'P2'} mulliganed. Hand re-dealt.`,
      );
    } else {
      this.emitSystemChat('Both players kept their hand. Game on.');
    }

    this.matchPhase = 'playing';
    this.phaseState = {
      P1: { ready: true, mulligan: decisions.P1 ? 'accept' : 'decline' },
      P2: { ready: true, mulligan: decisions.P2 ? 'accept' : 'decline' },
    };
    this.turnStartedAt = Date.now();
    this.version += 1;

    // Announce the first mover so neither side has to scan the player
    // bars to figure out whose turn it is. The "Moves first" pill
    // appears at the same moment via the renderer; this chat line is
    // belt-and-suspenders, and also gives spectators / chat-only
    // viewers the same cue.
    const firstSeat = this.state.currentPlayer;
    const firstName = this.profiles[firstSeat]?.username ?? firstSeat;
    this.emitSystemChat(`${firstName} plays first.`);

    this.notify({ resetHistory: true });
  }

  /** Reshuffle each accepting seat's hand back into the deck and deal
   *  a fresh hand of the same size. The face-up card and lanes are
   *  untouched (they're public information from move zero). Pure
   *  function over `this.state`; returns the new state. */
  private applyMulligan(decisions: Record<PlayerId, boolean>): GameState {
    const next: GameState = {
      ...this.state,
      players: {
        P1: { ...this.state.players.P1, hand: [...this.state.players.P1.hand] },
        P2: { ...this.state.players.P2, hand: [...this.state.players.P2.hand] },
      },
      deck: [...this.state.deck],
    };
    for (const seat of ['P1', 'P2'] as PlayerId[]) {
      if (!decisions[seat]) continue;
      const oldHand = next.players[seat].hand;
      next.deck.push(...oldHand);
      next.players[seat].hand = [];
    }
    next.deck = shuffleDeck(next.deck);
    for (const seat of ['P1', 'P2'] as PlayerId[]) {
      if (!decisions[seat]) continue;
      const handSize = next.config.startingHandSize;
      const newHand = next.deck.splice(0, handSize);
      next.players[seat].hand = newHand;
    }
    return next;
  }

  /** Ms since the given seat's socket dropped, or `null` if they're
   *  currently connected (or have never connected). Used by `PlayerView`
   *  so clients know how long the opponent has been gone without having
   *  to track it themselves. */
  disconnectedAgeMs(seat: PlayerId): number | null {
    const at = this.disconnectedAt[seat];
    return at === null ? null : Math.max(0, Date.now() - at);
  }

  isAnyoneConnected(): boolean {
    return this.connected.P1 || this.connected.P2;
  }

  isSeatConnected(seat: PlayerId): boolean {
    return this.connected[seat];
  }

  getTimeControl(): TimeControlConfig {
    return this.timeControl;
  }

  /**
   * Mark P2 as having completed `POST /api/match/:code/join`. Used by the
   * lobby listing logic to drop this match from the open-match list once
   * someone has claimed the seat, regardless of whether their WS has
   * actually connected yet.
   */
  markP2Joined(): void {
    this.p2Joined = true;
  }

  hasP2Joined(): boolean {
    return this.p2Joined;
  }

  /** True while the match is still accepting a P2 from the lobby browser. */
  isOpenForJoin(): boolean {
    return !this.p2Joined && !this.state.winner;
  }

  viewFor(seat: PlayerId): PlayerView {
    const opp: PlayerId = seat === 'P1' ? 'P2' : 'P1';
    // Pre-deal phase keeps both hands hidden so the host can't keep
    // re-creating matches until they like the deal. Once both seats
    // submit `ready` we transition to mulligan_window and unredact.
    const redactOwnHand = this.matchPhase === 'awaiting_ready';
    return {
      seat,
      state: filterStateForPlayer(this.state, seat, { redactOwnHand }),
      clocks: { ...this.clocks },
      turnStartedAt: this.turnStartedAt,
      timeControl: this.timeControl,
      wonByTimeout: this.wonByTimeout,
      resultKind: this.resultKind,
      winCondition: this.winCondition,
      seatFilled: { P1: true, P2: this.p2Joined },
      opponentConnected: this.connected[opp],
      opponentDisconnectedAt: this.disconnectedAt[opp],
      clockRunning: this.hasFirstMove && !!this.timeControl && !this.state.winner,
      version: this.version,
      rated: this.isRated(),
      playerProfiles: { P1: this.profiles.P1, P2: this.profiles.P2 },
      ratingChanges: this.ratingChanges,
      matchPhase: this.matchPhase,
      phaseState: { P1: { ...this.phaseState.P1 }, P2: { ...this.phaseState.P2 } },
      mulliganDeadline: this.mulliganDeadline,
    };
  }

  /** Stamp the per-seat rating delta from the just-finished rated game.
   *  Called by the server after `recordFinishedMatch`. The next broadcast
   *  carries this in `viewFor` so the game-over banner can render
   *  "+12 → 1612 (was 1600)" without a second round-trip. Cleared on
   *  `reset` so a rematch starts with the slate clean. */
  setRatingChanges(
    changes: Record<PlayerId, RatingChange | null> | null,
  ): void {
    this.ratingChanges = changes;
    this.version += 1;
    this.notify();
  }

  /** Current chat backlog, in display order (oldest first). Safe to expose
   *  directly — the server has already trimmed and length-capped each
   *  entry, and system events are scoped per match. Passed through as the
   *  `chat` payload on `snapshot` messages. */
  chatHistory(): ChatMessage[] {
    return this.chatBuffer.slice();
  }

  /** Full history filtered for `seat`, one entry per committed state
   *  (including the initial deal). Indices match the client's
   *  `stateHistory`, so `entry[i].state.moveLog.length === i`. */
  historyFor(seat: PlayerId): HistoryEntry[] {
    const entries: HistoryEntry[] = [];
    const last = this.stateHistory.length - 1;
    const redactLast = this.matchPhase === 'awaiting_ready';
    for (let i = 0; i < this.stateHistory.length; i++) {
      entries.push({
        state: filterStateForPlayer(this.stateHistory[i], seat, {
          redactOwnHand: redactLast && i === last,
        }),
        clocks: { ...this.timerHistory[i] },
      });
    }
    return entries;
  }

  /** Subscribe to state-changed broadcasts. Returns an unsubscribe fn.
   *  Callers dispatch on the payload flags:
   *    - `resetHistory`: send a fresh `snapshot` (hard reset);
   *    - `aborted`: broadcast `match-aborted` and close the socket;
   *    - `chatMessage`: forward as a `chat-message` delta, ignore state;
   *    - otherwise: normal `state` delta. */
  subscribe(
    fn: (opts: {
      resetHistory: boolean;
      aborted: boolean;
      chatMessage: ChatMessage | null;
      /** Per-seat post-game rematch handshake update. `offerBy === null`
       *  means the offer was withdrawn / declined. Subscribers map this
       *  to a `rematch-status` server message. */
      rematchStatus: { offerBy: PlayerId | null; declined: boolean } | null;
      /** Fires once both seats have offered a rematch and the server
       *  has spun up the new match. Subscribers read their own seat
       *  out of `perSeat[oldSeat]` to decide which token / new seat to
       *  forward to their socket. */
      rematchReady: Record<
        PlayerId,
        { code: string; seat: PlayerId; token: string }
      > | null;
    }) => void,
  ): () => void {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  }

  isAborted(): boolean {
    return this.aborted;
  }

  /** Register a callback that fires when both seats have offered a
   *  rematch. server.ts handles the actual new-match construction
   *  (validating settings, allocating tokens, registering in
   *  matchesByCode); the Match itself stays out of that wiring. */
  onRematchAccepted(fn: () => void): () => void {
    this.rematchAcceptedCallback = fn;
    return () => {
      this.rematchAcceptedCallback = null;
    };
  }

  /** Broadcast the new-match coordinates to both seats once server.ts
   *  has spun it up. Each subscriber routes its own seat out of
   *  `perSeat` to its socket as a `rematch-ready` message. */
  broadcastRematchReady(
    perSeat: Record<PlayerId, { code: string; seat: PlayerId; token: string }>,
  ): void {
    this.notify({ rematchReady: perSeat });
  }

  /** Per-seat snapshot used to mirror this match's settings into the
   *  rematch. Bundles the bits server.ts needs to call `new Match(...)`
   *  with the same config. */
  getRematchSettings(): {
    timeControl: TimeControlConfig;
    isPublic: boolean;
    ratedRequested: boolean;
    users: Record<PlayerId, string | null>;
    variant: GameVariant;
  } {
    return {
      timeControl: this.timeControl,
      isPublic: this.isPublic,
      ratedRequested: this.ratedRequested,
      users: { ...this.users },
      variant: this.variant,
    };
  }

  /** True iff the game has ended in a winner / draw. Used by the active-match
   *  guard to distinguish "in progress" matches (which we refuse to silently
   *  abandon) from "finished" matches still hanging around in the registry
   *  for review. */
  hasWinner(): boolean {
    return !!this.state.winner;
  }

  /** True for matches that are still in the pre-deal handshake AND have
   *  not yet seen a play. Used by the "single active match" guard so a
   *  player creating or joining a new match auto-aborts a stale one
   *  they had open in another tab without disturbing in-progress
   *  games. */
  isPreStart(): boolean {
    return (
      !this.aborted &&
      !this.state.winner &&
      this.matchPhase === 'awaiting_ready' &&
      this.state.moveLog.length === 0
    );
  }

  /** Server-driven abort. Same terminal effect as the player-initiated
   *  `abort` intent: notify listeners with `aborted: true` so the
   *  server tears the match down and the seated client(s) navigate
   *  home with a `match-aborted` close. Optional `reason` is sent as
   *  a chat system message right before abort so seated players see
   *  why their match disappeared. */
  forceAbort(reason?: string): void {
    if (this.aborted) return;
    if (reason) this.emitSystemChat(reason);
    this.aborted = true;
    this.notify({ aborted: true });
  }

  /** True iff `seat` has committed at least one `play` action in the
   *  current game. Drives the abort gate (per-seat) and the client's
   *  Abort/Resign button copy. We deliberately check `play` only — the
   *  auto-`draw` that follows a play isn't a strategic commitment, and
   *  it can't happen before the play anyway, so checking plays is
   *  sufficient and reads more honestly. */
  hasSeatPlayed(seat: PlayerId): boolean {
    return this.state.moveLog.some(
      (entry) => entry.type === 'play' && entry.player === seat,
    );
  }

  dispose(): void {
    if (this.flagFallTimer) {
      clearTimeout(this.flagFallTimer);
      this.flagFallTimer = null;
    }
    if (this.mulliganTimer) {
      clearTimeout(this.mulliganTimer);
      this.mulliganTimer = null;
    }
    this.listeners.clear();
  }

  private commitNext(next: GameState): void {
    // Skip the elapsed-time deduction on the very first move of the match —
    // the first mover shouldn't be penalised for time spent waiting for the
    // opponent to join. We *do* flip `hasFirstMove` so the next commit
    // (the opponent's reply) starts running their clock normally.
    if (this.timeControl && !this.state.winner && this.hasFirstMove) {
      const elapsed = Date.now() - this.turnStartedAt;
      const mover = this.state.currentPlayer;
      const turnEnding = next.currentPlayer !== this.state.currentPlayer;
      const increment = turnEnding ? this.timeControl.incrementMs : 0;
      this.clocks[mover] = Math.max(0, this.clocks[mover] - elapsed + increment);
    }
    this.state = next;
    this.turnStartedAt = Date.now();
    this.hasFirstMove = true;
    this.version += 1;
    this.stateHistory.push(next);
    this.timerHistory.push({ ...this.clocks });
    this.scheduleFlagFall();
    this.fireGameEndIfNeeded('regulation');
    this.notify();
  }

  private scheduleFlagFall(): void {
    if (this.flagFallTimer) {
      clearTimeout(this.flagFallTimer);
      this.flagFallTimer = null;
    }
    // Don't arm the flag-fall timer until the first move has been played —
    // before that, the clock isn't running, so no one can lose on time.
    if (!this.timeControl || this.state.winner || !this.hasFirstMove) return;
    const mover = this.state.currentPlayer;
    const remaining = Math.max(0, this.clocks[mover] - (Date.now() - this.turnStartedAt));
    this.flagFallTimer = setTimeout(() => {
      this.flagFallTimer = null;
      if (this.state.winner) return;
      const m = this.state.currentPlayer;
      const elapsed = Date.now() - this.turnStartedAt;
      this.clocks[m] = Math.max(0, this.clocks[m] - elapsed);
      const winner: PlayerId = m === 'P1' ? 'P2' : 'P1';
      this.state = { ...this.state, winner };
      this.wonByTimeout = true;
      this.version += 1;
      this.stateHistory.push(this.state);
      this.timerHistory.push({ ...this.clocks });
      this.fireGameEndIfNeeded('timeout');
      this.notify();
    }, remaining + 50);
  }

  /**
   * Fire the `gameEnded` listener exactly once per game. The caller passes
   * the kind of ending it's about to commit; we snapshot all the context
   * the downstream persistence layer needs so it doesn't have to chase
   * private fields.
   */
  private fireGameEndIfNeeded(
    resultKind: 'regulation' | 'timeout' | 'resign' | 'adjudicated',
  ) {
    if (this.gameEndFired) return;
    if (!this.state.winner) return;
    this.gameEndFired = true;
    // Stash the result kind + regulation reason on the match so every
    // subsequent viewFor includes it for the client's game-over banner.
    // Non-regulation finishes leave winCondition null on purpose — the
    // "Opponent resigned" / "Won on time" copy doesn't need per-tower
    // detail.
    this.resultKind = resultKind;
    this.winCondition =
      resultKind === 'regulation'
        ? deriveWinCondition(this.state, this.state.winner)
        : null;
    const ev: GameEndedEvent = {
      winnerSeat: this.state.winner,
      resultKind,
      timeControl: this.timeControl,
      users: { ...this.users },
      startedAt: this.gameStartedAt,
      endedAt: Date.now(),
      rated: this.isRated(),
      initialState: this.initialState,
      intents: this.intents.slice(),
    };
    // Listener errors shouldn't break the broadcast — we run each in a
    // try/catch so a broken persistence path can't take down the server.
    for (const fn of this.gameEndedListeners) {
      try {
        fn(ev);
      } catch (err) {
        console.error('[blotto-match] gameEnded listener threw', err);
      }
    }
  }

  /**
   * Ends the current game by adjudicating the connected player as the winner.
   * Used by the disconnect-adjudication flow: opponent is offline, connected
   * player has waited past the grace period and clicked "Claim victory".
   * The effect mirrors a resign, but the `resultKind` is recorded as
   * `adjudicated` for match-history clarity (and to keep rating adjustments
   * identifiable if we ever want to sanity-check them).
   */
  adjudicateVictory(seat: PlayerId): { ok: true } | { ok: false; error: string } {
    if (this.state.winner) return { ok: false, error: 'Game is over' };
    if (this.state.moveLog.length === 0) {
      return { ok: false, error: 'Cannot claim victory before the first move' };
    }
    if (this.flagFallTimer) {
      clearTimeout(this.flagFallTimer);
      this.flagFallTimer = null;
    }
    this.state = { ...this.state, winner: seat };
    this.version += 1;
    this.stateHistory.push(this.state);
    this.timerHistory.push({ ...this.clocks });
    this.fireGameEndIfNeeded('adjudicated');
    this.notify();
    return { ok: true };
  }

  private notify(
    opts: {
      resetHistory?: boolean;
      aborted?: boolean;
      chatMessage?: ChatMessage;
      rematchStatus?: { offerBy: PlayerId | null; declined: boolean };
      rematchReady?: Record<
        PlayerId,
        { code: string; seat: PlayerId; token: string }
      >;
    } = {},
  ): void {
    const payload = {
      resetHistory: !!opts.resetHistory,
      aborted: !!opts.aborted,
      chatMessage: opts.chatMessage ?? null,
      rematchStatus: opts.rematchStatus ?? null,
      rematchReady: opts.rematchReady ?? null,
    };
    for (const fn of this.listeners) fn(payload);
  }

  /** Append a player-authored message to the buffer and broadcast. Assumes
   *  `text` is already sanitized + rate-limit checked. */
  private emitChat(seat: PlayerId, text: string): void {
    const msg: ChatMessage = {
      id: this.nextChatId++,
      seat,
      text,
      ts: Date.now(),
    };
    this.appendChat(msg);
    this.notify({ chatMessage: msg });
  }

  /** Emit a `seat: null` system line (join / reconnect / disconnect) into
   *  the chat feed. Doesn't rate-limit — these are server-generated. */
  private emitSystemChat(text: string): void {
    const msg: ChatMessage = {
      id: this.nextChatId++,
      seat: null,
      text,
      ts: Date.now(),
    };
    this.appendChat(msg);
    this.notify({ chatMessage: msg });
  }

  private appendChat(msg: ChatMessage): void {
    this.chatBuffer.push(msg);
    if (this.chatBuffer.length > CHAT_BUFFER_MAX) {
      this.chatBuffer.splice(0, this.chatBuffer.length - CHAT_BUFFER_MAX);
    }
  }

  /** Sliding-window rate limit: allow up to CHAT_RATE_LIMIT_MSGS per
   *  CHAT_RATE_LIMIT_WINDOW_MS, pruning stale timestamps lazily. Returns
   *  true when the send is allowed (and records it). */
  private checkChatRateLimit(seat: PlayerId): boolean {
    const now = Date.now();
    const cutoff = now - CHAT_RATE_LIMIT_WINDOW_MS;
    const recent = this.chatRecentSends[seat].filter((t) => t > cutoff);
    if (recent.length >= CHAT_RATE_LIMIT_MSGS) {
      this.chatRecentSends[seat] = recent;
      return false;
    }
    recent.push(now);
    this.chatRecentSends[seat] = recent;
    return true;
  }
}

/**
 * Coerce an untrusted chat payload into a display-ready string, or `null`
 * if the input is unusable (empty / non-string / only whitespace). The
 * server is authoritative for visible content, so we:
 *   - reject non-string input outright (can't happen through `Intent`, but
 *     we guard in case a future intent shape widens the type);
 *   - strip control characters that would break rendering or log lines;
 *   - collapse runs of whitespace to a single space so the buffer can't
 *     be padded with blank lines;
 *   - cap visible length at {@link CHAT_TEXT_MAX_LEN} (truncating rather
 *     than rejecting — long copy-pasted lines still deliver something).
 */
function sanitizeChatText(raw: unknown): string | null {
  if (typeof raw !== 'string') return null;
  const noCtrl = raw.replace(/[\u0000-\u001f\u007f]/g, ' ');
  const collapsed = noCtrl.replace(/\s+/g, ' ').trim();
  if (collapsed.length === 0) return null;
  return collapsed.length > CHAT_TEXT_MAX_LEN
    ? collapsed.slice(0, CHAT_TEXT_MAX_LEN)
    : collapsed;
}

function randomStartingPlayer(): PlayerId {
  return Math.random() < 0.5 ? 'P1' : 'P2';
}

/**
 * Pick the strongest regulation win reason to report on the game-over banner.
 *
 * Priority (high → low): `adjacent` (gives concrete "towers X & Y" copy),
 * `odds` (the classic Blotto majority), then `deck-out` as a fallback when
 * the deck ran dry without either instant-win condition firing.
 * We return the first match so the banner can say "Claimed towers 1 & 2"
 * rather than the more abstract "more towers overall".
 *
 * `winner === 'Draw'` (deck-out tie) returns null — no celebratory copy.
 */
function deriveWinCondition(
  state: GameState,
  winner: PlayerId | 'Draw' | null,
): { kind: 'adjacent' | 'odds' | 'deck-out'; towers: number[] } | null {
  if (winner !== 'P1' && winner !== 'P2') return null;
  const towers = state.lanes
    .filter((l) => l.owner === winner)
    .map((l) => l.id)
    .sort((a, b) => a - b);
  const towerSet = new Set(towers);
  for (const pair of [
    [1, 2],
    [2, 3],
    [3, 4],
    [4, 5],
  ]) {
    if (towerSet.has(pair[0]) && towerSet.has(pair[1])) {
      return { kind: 'adjacent', towers: pair };
    }
  }
  if (towerSet.has(1) && towerSet.has(3) && towerSet.has(5)) {
    return { kind: 'odds', towers: [1, 3, 5] };
  }
  return { kind: 'deck-out', towers };
}
