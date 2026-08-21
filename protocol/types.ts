import type { GameState, GameVariant, HandCategory, PlayerId } from '../game/types.ts';

/**
 * A player-initiated action. The server is the only entity that turns an
 * `Intent` into a new `GameState`; clients use it as a typed wire payload.
 *
 * `LocalGameMode` accepts one too so the orchestrator can build a single
 * value per move regardless of whether the match is local or online.
 */
export type Intent =
  | { type: 'play'; cardIndexInHand: number; laneId: number }
  /**
   * `slot` identifies which face-up pool slot to take from when
   * `source === 'faceUp'`. Optional + defaults to `0` so all pre-pool
   * callers (bot policy, single-slot classic UIs) keep working
   * unchanged. The server / engine validates that the slot index is
   * in range for the active variant — out-of-range or null-slot
   * draws are rejected.
   */
  | { type: 'draw'; source: 'deck' | 'faceUp'; slot?: number }
  // A `claim` intent identifies the target lane and (in registry-variant
  // matches) the face-value hand category the player wants to claim with.
  // The server still recomputes which cards must be revealed via
  // `canClaimTower`, and validates that the chosen `claimCategory` is one
  // of the legal alternates returned by the lock check — so a malicious
  // client cannot announce reveals or registry-burn choices that the
  // engine wouldn't accept. Classic-variant matches ignore `claimCategory`.
  | { type: 'claim'; laneId: number; claimCategory?: HandCategory }
  | { type: 'reset'; timeControl: TimeControlConfig }
  // End the match entirely before any move has been committed. Either seat
  // may send this pre-move-1. The server removes the match from the lobby,
  // notifies both sides with a `match-aborted` broadcast, and disposes the
  // Match — there is no rating impact and no record is persisted. Post-move
  // abort is rejected; use `resign` instead.
  | { type: 'abort' }
  // Concede the current match. Valid once any move has been played and no
  // winner exists yet. Sets winner to the opponent; later will trigger a
  // rated loss once rating ships. Pre-move-1 players should use `abort`
  // instead — it tears the match down for both sides with no penalty.
  | { type: 'resign' }
  // Claim victory against a disconnected opponent. Server enforces that
  // the opponent has been offline for at least the adjudication grace
  // period (60 s) AND that at least one move has been committed. Rated
  // matches count this as a regular win for the claimant.
  | { type: 'claim-victory' }
  // In-match chat. Server is authoritative for the seat tag and timestamp
  // (ignores anything the client puts in those slots) and rate-limits per
  // seat. Text is trimmed + length-capped server-side; see
  // `CHAT_TEXT_MAX_LEN`.
  | { type: 'chat'; text: string }
  // Pre-game readiness handshake. Sent by each seat once they've decided
  // to proceed; the deal stays hidden (card backs everywhere) until both
  // seats have submitted a `ready`. Stops the "create-match-and-eyeball-
  // the-deal-then-abort" pattern by ensuring no information is leaked
  // before commitment.
  // Pre-game readiness handshake. `ready: true` (or omitted) marks this
  // seat as ready and, once both seats are ready, transitions the match
  // to the mulligan window. `ready: false` un-readies before the
  // window opens, in case the player wants to wait. The intent is
  // a no-op once the deal has been revealed.
  | { type: 'ready'; ready?: boolean }
  // Per-seat mulligan choice during the simultaneous mulligan window.
  // `accept: true` reshuffles the seat's hand back into the deck and
  // re-deals; `false` (or timeout) keeps the original hand. The window
  // closes once both seats have submitted, with auto-decline on
  // timeout.
  | { type: 'mulligan'; accept: boolean }
  // Mid-game mulligan: the actor's free pre-action step in variants
  // that opt in (`VariantRules.mulligansPerPlayer > 0`; today only
  // category-registry). Engine reshuffles the actor's entire hand back
  // into the deck and redeals to `startingHandSize`, stays in the
  // `'play'` phase. After this lands the same seat must still play a
  // card or claim a tower to end the turn. Distinct intent variant
  // from `mulligan` (which is gated to the pre-deal mulligan window)
  // so the orchestrator / server can dispatch by `intent.type`
  // without an additional flag.
  | { type: 'mid-mulligan' }
  // Post-game rematch handshake (lichess pattern). Either seat may
  // send `rematch-offer` once the match is over. The server tracks
  // a single offer at a time:
  //   - first `rematch-offer` arrives -> server stores it and
  //     broadcasts `rematch-status { offerBy: <seat> }` so the
  //     other seat sees an "accept / decline" prompt.
  //   - second `rematch-offer` arrives from the OTHER seat -> server
  //     interprets it as acceptance, creates a new match (seats
  //     swapped, same time control / rated), and sends a
  //     `rematch-ready` to each seat with their per-seat token.
  //   - `rematch-decline` from the OTHER seat tears the offer down
  //     and broadcasts `rematch-status { declined: true }`.
  // Only valid once `state.winner` is set; rejected otherwise. No
  // rating impact (the new match is its own rated event).
  | { type: 'rematch-offer' }
  | { type: 'rematch-decline' };

/** Time-control config (mirrors the orchestrator's TimeControl). */
export type TimeControlConfig = { totalMs: number; incrementMs: number } | null;

/** Server -> client messages over the gameplay WebSocket. */
export type ServerMsg =
  | { type: 'state'; view: PlayerView }
  | {
      type: 'snapshot';
      history: HistoryEntry[];
      view: PlayerView;
      // Replay the per-match chat ring buffer (last `CHAT_BUFFER_MAX`
      // messages) on connect / reset so a reloading tab rejoins with the
      // full visible conversation. System events (join / disconnect /
      // reconnect) are mixed in as `seat: null` entries.
      chat: ChatMessage[];
    }
  // Live chat delta — one message per broadcast. Attribution (`seat`),
  // timestamp, and trimmed text are all stamped server-side; clients
  // display verbatim.
  | { type: 'chat-message'; message: ChatMessage }
  // Terminal broadcast: the match has been aborted pre-move-1 and will be
  // disposed server-side. Both seats receive this and should return the
  // player to the lobby. Carries no payload because the match is effectively
  // non-existent after this point; clients just navigate home.
  | { type: 'match-aborted' }
  // Post-game rematch handshake updates. `offerBy` names the seat
  // that has currently extended an offer (or `null` if the offer was
  // withdrawn / declined). `declined` is true exactly once when the
  // other seat declines; clients should clear any "waiting" UI and
  // surface a "rematch declined" line. The match-creation side of
  // acceptance flows through `rematch-ready` instead.
  | { type: 'rematch-status'; offerBy: PlayerId | null; declined: boolean }
  // Sent only once both seats have offered a rematch. Carries the
  // per-seat connection details for the freshly created match;
  // clients route to /play with these values to resume play
  // immediately. Seats are swapped relative to the previous match
  // (P1 there is now P2 here, and vice-versa), mirroring the
  // lichess "rematch" semantics.
  | {
      type: 'rematch-ready';
      code: string;
      seat: PlayerId;
      token: string;
    }
  | { type: 'error'; message: string };

/**
 * Single chat message in a match's ring buffer. `seat === null` indicates a
 * system event (join / disconnect / reconnect) rather than a player-authored
 * line; the client renders these in a muted style with no username prefix.
 */
export interface ChatMessage {
  /** Monotonically increasing id within the match, assigned by the server.
   *  Used for client-side dedupe across reconnect snapshots. */
  id: number;
  seat: PlayerId | null;
  /** Display text. Already trimmed + length-capped by the server. */
  text: string;
  /** Server wall-clock ms when the message was accepted. */
  ts: number;
}

/** Hard cap on chat text (client-visible characters) the server will keep.
 *  Longer inputs are truncated before broadcast. */
export const CHAT_TEXT_MAX_LEN = 200;

/** Per-seat chat rate limit window: `CHAT_RATE_LIMIT_MSGS` messages per
 *  `CHAT_RATE_LIMIT_WINDOW_MS`. Exceeding the limit surfaces a soft error
 *  to the sender; the ring buffer is unaffected. */
export const CHAT_RATE_LIMIT_MSGS = 4;
export const CHAT_RATE_LIMIT_WINDOW_MS = 4_000;

/** Number of chat messages retained per match (oldest dropped first).
 *  Replayed on snapshot / reconnect. Sized so reloading mid-match doesn't
 *  lose conversational context but keeps per-match memory bounded. */
export const CHAT_BUFFER_MAX = 50;

/**
 * A single step in the server-side state history, filtered for one seat.
 * Sent as part of a `snapshot` message so a reconnecting client can rebuild
 * its `stateHistory` / `timerHistory` arrays and navigate moves that
 * happened before the current socket was attached.
 */
export interface HistoryEntry {
  /** Filtered game state after the corresponding number of moves. Same
   *  redaction rules as {@link PlayerView.state}. */
  state: GameState;
  /** Authoritative clocks at the moment this state was committed. */
  clocks: Record<PlayerId, number>;
}

/** Client -> server messages over the gameplay WebSocket. */
export type ClientMsg =
  | { type: 'intent'; intent: Intent }
  | { type: 'ping' };

/**
 * Redacted GameState that is safe to broadcast to a single seat.
 *
 * The shape is the same as the engine's `GameState` — that lets the existing
 * renderer stay completely mode-agnostic — but hidden information is replaced
 * with placeholder cards on the server BEFORE serialization. Specifically:
 *   - `deck` is filled with placeholder cards (only `.length` is meaningful).
 *   - `players[opponent].hand` is filled with placeholder cards.
 *   - `moveLog` redacts opponent deck-draws to `card: null` while the game
 *     is in progress.
 */
export interface PlayerView {
  /** Which seat the recipient controls. */
  seat: PlayerId;
  /** Filtered engine state. Same shape as `GameState`; opponent's hand and
   *  deck are placeholder cards (length-only). */
  state: GameState;
  /** Authoritative clocks at the moment of broadcast. */
  clocks: Record<PlayerId, number>;
  /** Server timestamp (ms since epoch) when the active player's clock began
   *  ticking. Clients interpolate against `Date.now()` for smooth display. */
  turnStartedAt: number;
  /** Time control (or `null` for no-clock). */
  timeControl: TimeControlConfig;
  /** True if the active winner reached that state via a flag-fall. Kept
   *  alongside `resultKind` for backwards compat with existing copy; new
   *  surfaces should prefer `resultKind` since it also distinguishes
   *  resign vs adjudicated vs regulation finishes. */
  wonByTimeout: boolean;
  /**
   * How the game ended — null while still in progress, one of:
   *   - 'regulation': a player hit a win condition normally
   *     (two adjacent towers, 1+3+5, or more towers at deck-out).
   *   - 'timeout': the loser flagged in a timed match.
   *   - 'resign': the loser sent a `resign` intent.
   *   - 'adjudicated': the winner claimed victory after the opponent was
   *     offline past the adjudication grace period.
   * The game-over banner uses this to pick its copy ("Opponent resigned."
   * vs "Won on time." vs the regulation reason).
   */
  resultKind: 'regulation' | 'timeout' | 'resign' | 'adjudicated' | null;
  /**
   * For a regulation win, describes which condition fired so the banner
   * can say "Claimed towers 1, 3 & 5" vs "Held adjacent towers 2 & 3".
   *   - 'adjacent': the winner owns two adjacent towers; `towers` names them.
   *   - 'odds': the winner owns towers 1, 3, and 5.
   *   - 'deck-out': the deck ran dry and the winner had more towers overall;
   *     `towers` names the winner's claimed towers.
   * Null for non-regulation results and for the in-progress state.
   */
  winCondition: {
    kind: 'adjacent' | 'odds' | 'deck-out';
    towers: number[];
  } | null;
  /** Per-seat "has someone claimed this seat" flag. P1 is always true once
   *  the match exists (the host owns it). P2 flips to true when the joiner
   *  hits `POST /api/match/:code/join` (lobby flow) or when a rematch
   *  pre-fills both seats. We expose this so the client can distinguish
   *  "waiting for opponent to join" from "guest opponent is seated" — the
   *  two states would otherwise be indistinguishable since both produce a
   *  `null` profile. */
  seatFilled: Record<PlayerId, boolean>;
  /** Whether the opponent socket is currently connected. */
  opponentConnected: boolean;
  /** When the opponent's socket most recently dropped, or `null` if they
   *  are currently connected (or have never connected). Clients compare
   *  against `Date.now()` to drive the disconnect-adjudication countdown
   *  without polling the server. */
  opponentDisconnectedAt: number | null;
  /** Whether the active player's clock is currently running. False before
   *  the first move of a timed match (clock is held until move 1) and after
   *  the game ends. The client uses this to suppress timer interpolation
   *  during those windows. */
  clockRunning: boolean;
  /** Monotonic version, incremented on every state-changing broadcast. */
  version: number;
  /**
   * Whether the current match is counting for Glicko-2. Derived server-side
   * from the host's `rated` flag AND both seats being logged in — a rated
   * request from a guest host silently downgrades to unrated, and the
   * broadcast reflects the real (post-downgrade) state. Clients use this to
   * decorate the game-over banner with a "Rated" chip and to pick the right
   * copy in the outcome subline.
   */
  rated: boolean;
  /**
   * Public profile snapshot for each seat at the moment the view was built.
   * `null` for guest seats (no logged-in user). The client renders this in
   * the in-game player bar; absent fields fall back to the generic
   * "P1" / "P2" placeholder labels.
   *
   * Snapshot semantics: ratings here are point-in-time copies, NOT live —
   * they update whenever the seat is (re)attached or a rated game ends.
   * The provisional flag is derived from `rd > 110` so the in-game bar and
   * the profile page agree on when to show the `?`.
   */
  playerProfiles: Record<PlayerId, PlayerProfileView | null>;
  /**
   * Per-seat rating delta from the just-completed rated game. Populated
   * by the server after `recordFinishedMatch` runs, broadcast in the
   * very next view, and rendered by the client in the game-over banner
   * (and remembered for any subsequent reload of the same finished
   * match). `null` while the game is in progress, for unrated games,
   * or for guest seats that don't have a rating row.
   */
  ratingChanges: Record<PlayerId, RatingChange | null> | null;
  /**
   * Pre-game lifecycle phase. The match goes through a small state
   * machine before the first card can be played:
   *
   *   awaiting_ready   - hands are dealt server-side but redacted on
   *                      the wire so neither player can scout the deal.
   *                      Both seats must submit a `ready` intent before
   *                      cards are revealed.
   *   mulligan_window  - hands are revealed and a 15s countdown starts
   *                      during which either seat may choose to mulligan
   *                      (reshuffles their hand into the deck and
   *                      re-deals). Plays / draws / claims are blocked.
   *   playing          - normal turn order. The clock starts on the
   *                      first move, exactly as before.
   *
   * Local mode lands in `playing` immediately; the pre-game UI is only
   * shown when the server explicitly reports the earlier phases.
   */
  matchPhase: MatchPhase;
  /** Per-seat phase state. The renderer reads this to decide whether
   *  to show the Ready button, "waiting for opponent", or the mulligan
   *  modal. */
  phaseState: Record<PlayerId, PhaseSeatState>;
  /** Wall-clock timestamp (ms) at which the mulligan window auto-closes,
   *  or `null` when no window is active. The client interpolates
   *  against `Date.now()` for the visible countdown. */
  mulliganDeadline: number | null;
}

export type MatchPhase = 'awaiting_ready' | 'mulligan_window' | 'playing';

/** Per-seat slice of pre-game state. `ready` reflects whether the seat
 *  has clicked the Ready button; `mulligan` tracks their decision in
 *  the mulligan window (`'pending'` until they choose, `null` outside
 *  the window). */
export interface PhaseSeatState {
  ready: boolean;
  mulligan: 'pending' | 'accept' | 'decline' | null;
}

/** Total length of the simultaneous mulligan window. Server and client
 *  both reference this so the countdown UI agrees with the actual
 *  cutoff. 15 s is short enough that it doesn't drag out match starts
 *  but long enough to make the choice deliberate. */
export const MULLIGAN_WINDOW_MS = 15_000;

/** Compact rating-change payload for the post-game banner. The integer
 *  rounding matches what the rest of the UI shows, so the deltas
 *  always add up exactly. */
export interface RatingChange {
  before: number;
  after: number;
  delta: number;
}

/**
 * Compact public profile sent inside {@link PlayerView}. Kept lean so we don't
 * inflate the broadcast payload — anything richer (recent matches, etc.)
 * lives at `/api/users/:username` and the client fetches it lazily.
 */
export interface PlayerProfileView {
  /** Stable user id; durable across username changes so client-side caches
   *  can deduplicate by id rather than by display name. */
  userId: string;
  username: string;
  avatarUrl: string | null;
  /** Glicko-2 rating. Always present for logged-in seats; defaults to 1500
   *  if the rating row is missing for some reason. */
  rating: number;
  /** Glicko-2 rating deviation. The client compares this against the
   *  provisional threshold (110) to decide whether to render the `?` suffix.
   *  Sent raw rather than as a boolean so a future tweak to the threshold
   *  doesn't require a server change. */
  rd: number;
  gamesPlayed: number;
}

/** Helper guards used by both ends of the wire. */
export function isPlayerId(x: unknown): x is PlayerId {
  return x === 'P1' || x === 'P2';
}

/** ----- HTTP responses for the lobby ----- */

export interface CreateMatchRequest {
  timeControl: TimeControlConfig;
  /**
   * When `true`, the match is advertised in the public lobby browser after a
   * short grace period (see `LOBBY_LISTING_GRACE_MS`). Invite-only matches
   * (`false`) never appear in the lobby list and can only be joined via the
   * shareable code.
   */
  isPublic?: boolean;
  /**
   * Host opt-in for rated play. Only takes effect when BOTH seats are
   * logged-in accounts AND the match has a non-null time control; in all
   * other cases the server downgrades to casual automatically. Defaults to
   * `true` for backwards compatibility with pre-toggle clients.
   */
  rated?: boolean;
  /**
   * Rule variant. Defaults to `'classic'` if omitted so pre-variant
   * clients keep working unchanged. Only the host's selection here
   * matters; once the match is created, the variant is locked into
   * the engine state and persisted with the replay.
   */
  variant?: GameVariant;
  /**
   * Optional per-session display tag for a logged-out host (e.g.
   * `"Guest-7Q2K"`), so multiple guests are distinguishable in the lobby.
   * Ignored when the host is a logged-in user (their username is shown).
   */
  guestName?: string;
}

/**
 * Compact summary of an open (P2-not-yet-joined) public match. Returned from
 * `GET /api/lobby` and streamed over `/ws/lobby` so the lobby browser stays
 * live without polling.
 *
 * `host` exposes just enough public profile to let challengers gauge who
 * they're up against (username, current rating, provisional flag) before
 * clicking Join. `null` when the host is a logged-out guest. `rated`
 * mirrors the post-eligibility-check value already broadcast in the
 * in-game `PlayerView` so the lobby badge agrees with what the players
 * will see at game start.
 */
export interface LobbySummary {
  code: string;
  timeControl: TimeControlConfig;
  createdAt: number;
  rated: boolean;
  /** Rule variant of this seek. Ratings are per-variant, so the lobby list
   *  shows which ladder a challenger would be playing on. */
  variant: GameVariant;
  host: LobbyHostSummary | null;
  /** Display tag for a logged-out host (e.g. `"Guest-7Q2K"`). Present only
   *  when `host` is null (guest host); lets the lobby distinguish guests
   *  instead of showing a bare "Guest" for every one. */
  hostGuestName?: string | null;
}

/** Reduced profile view exposed to the lobby browser. We deliberately
 *  keep this narrower than {@link PlayerProfileView} so we don't leak
 *  things like avatar URLs that aren't relevant in the listing. */
export interface LobbyHostSummary {
  userId: string;
  username: string;
  rating: number;
  /** True while RD is wide enough that the rating is still settling.
   *  Mirrors the `?` suffix UX used elsewhere in the app. */
  provisional: boolean;
}

/** ----- Leaderboard ----- */

/** One ranked player in a variant's leaderboard. */
export interface LeaderboardEntry {
  rank: number;
  userId: string;
  username: string;
  avatarUrl: string | null;
  rating: number;
  gamesPlayed: number;
  wins: number;
}

/** The viewer's own standing in a variant, for the "find yourself" row. */
export interface LeaderboardSelf {
  /** True when the viewer qualifies for the board (signed in, settled
   *  rating, at least one rated game). When false, the other fields still
   *  carry their current rating/games so the client can nudge them. */
  ranked: boolean;
  rank: number | null;
  rating: number;
  gamesPlayed: number;
  wins: number;
}

export interface LeaderboardResponse {
  variant: GameVariant;
  entries: LeaderboardEntry[];
  /** Total ranked players in this variant (for pagination). */
  total: number;
  page: number;
  pageSize: number;
  /** Viewer's standing, or `null` if not signed in. */
  you: LeaderboardSelf | null;
}

/** Server -> client messages for the lobby browser WebSocket. */
export type LobbyServerMsg =
  | { type: 'lobby:init'; matches: LobbySummary[] }
  | { type: 'lobby:added'; match: LobbySummary }
  | { type: 'lobby:removed'; code: string };

/**
 * Grace period between match creation and lobby listing. Gives the host a
 * head-start to share the code privately if they want to keep it
 * unlisted — matches the "host can back out of listing" UX of bigger
 * platforms.
 */
export const LOBBY_LISTING_GRACE_MS = 5_000;

/**
 * How long the opponent has to be offline before the connected player can
 * claim victory. Mirrors `DISCONNECT_ADJUDICATION_MS` on the server — kept
 * here so the client can show a countdown without requesting it. Server is
 * the final authority; the client's timer is UX only.
 */
export const DISCONNECT_ADJUDICATION_MS = 60_000;

export interface CreateMatchResponse {
  matchId: string;
  code: string;
  seat: 'P1';
  token: string;
}

export interface JoinMatchResponse {
  matchId: string;
  code: string;
  seat: 'P2';
  token: string;
}

export interface ApiErrorResponse {
  error: string;
  /** Populated by the active-match guard on /api/match/create and
   *  /api/match/:code/join when the request is rejected because the user
   *  already has another live game. The lobby renders this as a deep-link
   *  back to the existing match. */
  activeMatch?: { code: string; seat: 'P1' | 'P2' } | null;
}

/** GET /api/me/active-match. `null` for guests / users with nothing in
 *  flight; otherwise the match the lobby should offer to resume. */
export interface ActiveMatchResponse {
  active: { code: string; seat: 'P1' | 'P2' } | null;
}

/** GET /api/match/:code/seat. Identity-resolved seat lookup that
 *  underpins the canonical share URL `/play?match=ABC` (no seat in
 *  the URL — the server figures out who you are from your session
 *  cookie / sessionStorage token and tells the client which seat to
 *  occupy).
 *
 *  Variants of the response:
 *    - `role: 'player'` → you're seated. `seat` and `token` are
 *      populated. Either you were already a known participant (logged-
 *      in user matches `match.users[seat]`, or your sessionStorage
 *      token matches `match.tokens[seat]`) or P2 was open and you
 *      just took it.
 *    - `role: 'spectator'` → both seats are filled and you're neither
 *      participant. Reserved for future spectator support; for now the
 *      client refuses with a clear message.
 *    - `error` populated → request rejected. Shape mirrors
 *      `ApiErrorResponse` so the existing in-other-match banner flow
 *      keeps working without a new code path.
 */
export type ResolveSeatResponse =
  | {
      role: 'player';
      matchId: string;
      code: string;
      seat: 'P1' | 'P2';
      token: string;
    }
  | { role: 'spectator'; matchId: string; code: string };

/** Default port the local match server listens on. */
export const DEFAULT_SERVER_PORT = 8787;
