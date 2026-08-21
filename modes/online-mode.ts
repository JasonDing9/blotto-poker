import { createNewGame } from '../game/engine.ts';
import type { GameState, PlayerId } from '../game/types.ts';
import { isPlayerLogEntry } from '../game/types.ts';
import type {
  ChatMessage,
  ClientMsg,
  HistoryEntry,
  Intent,
  PlayerView,
  ServerMsg,
} from '../protocol/types.ts';
import type {
  GameMode,
  GameModeCallbacks,
  GameSnapshot,
  TimeControl,
} from './game-mode.ts';

/**
 * Server-authoritative implementation of {@link GameMode}.
 *
 * The client never mutates game state itself: every action flows over the
 * WebSocket as an {@link Intent}, the server validates + applies it, and
 * broadcasts a fresh {@link PlayerView} to both seats. This class translates
 * those views back into the existing {@link GameSnapshot} shape so the
 * rendering layer stays mode-agnostic.
 *
 * History: on connect the server sends a `snapshot` message with the full
 * per-move history filtered for this seat, so our `stateHistory` always
 * matches the match from the initial deal through "now" — the client can
 * reload or reconnect mid-game without losing history. Subsequent commits
 * arrive as `state` deltas and are appended (or replace the optimistic
 * last entry when we predicted the same move locally).
 */
// Server-issued WS close code that means "another tab is already attached
// to this seat". Mirrors `CLOSE_SEAT_OCCUPIED` in `server/server.ts`.
const CLOSE_SEAT_OCCUPIED = 4001;
// Server-issued WS close code that follows a `match-aborted` broadcast.
// Tells us the match is terminally gone, so don't run the reconnect loop.
// Mirrors `CLOSE_MATCH_ABORTED` in `server/server.ts`.
const CLOSE_MATCH_ABORTED = 4003;

/** Are the last moveLog entries of two game states the same action? Used to
 *  detect when a server broadcast is merely confirming our own optimistic
 *  update so we can skip a redundant re-render that would otherwise blow
 *  away in-flight animations. */
function moveLogTailEqual(a: GameState, b: GameState): boolean {
  const ae = a.moveLog[a.moveLog.length - 1];
  const be = b.moveLog[b.moveLog.length - 1];
  if (!ae || !be) return false;
  if (ae.type !== be.type) return false;
  // Non-player-attributed entries (face-up expiry / replenishment) have
  // no `player` field; compare them on their own keys before falling
  // through to the per-player tail diff below.
  if (!isPlayerLogEntry(ae) || !isPlayerLogEntry(be)) {
    // Both must be the same non-player variant at this point (the
    // type check above guaranteed a.type === b.type); rely on the
    // structural payload checks in the variant branches below.
    if (ae.type === 'face_up_expired' && be.type === 'face_up_expired') {
      return ae.slot === be.slot;
    }
    if (ae.type === 'face_up_replenished' && be.type === 'face_up_replenished') {
      return ae.slot === be.slot && ae.cause === be.cause;
    }
    return false;
  }
  if (ae.player !== be.player) return false;
  if (ae.type === 'play' && be.type === 'play') {
    return (
      ae.laneId === be.laneId &&
      ae.card.suit === be.card.suit &&
      ae.card.rank === be.card.rank
    );
  }
  if (ae.type === 'draw' && be.type === 'draw') {
    if (ae.source !== be.source) return false;
    // `card` is populated on visible draws (face-up, or own deck draw after
    // the server reveals it) and absent on redacted opponent deck draws.
    if (ae.card && be.card) {
      return ae.card.suit === be.card.suit && ae.card.rank === be.card.rank;
    }
    return !ae.card && !be.card;
  }
  if (ae.type === 'claim' && be.type === 'claim') {
    return ae.laneId === be.laneId;
  }
  return false;
}

// Reconnect backoff schedule (ms). The first three retries fire fast
// because most "disconnects" we see are sub-second blips — TLS renegotiation,
// a brief WiFi drop, or the local dev server restarting — and waiting a
// full second before even *trying* makes a healthy network feel like a
// flaky one. Past attempt #3 we ramp into the slower curve so a phone that
// wakes from sleep into bad signal doesn't burn its battery on a tight
// retry loop. Capped at the last value — we keep retrying forever so a
// long sleep eventually reconnects when the network comes back.
const RECONNECT_BACKOFF_MS = [250, 500, 1_000, 2_000, 4_000, 8_000, 10_000];

export class OnlineGameMode implements GameMode {
  private snapshot: GameSnapshot;
  private readonly localPlayer: PlayerId;
  private readonly callbacks: GameModeCallbacks;
  private readonly wsUrl: string;
  private socket: WebSocket;
  private readonly outbox: ClientMsg[] = [];
  private timerInterval: ReturnType<typeof setInterval> | null = null;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private reconnectAttempt = 0;
  private opponentConnected = false;
  private latestVersion = -1;
  private receivedFirstView = false;
  /** Set by {@link commit} after an optimistic paint; cleared by the very
   *  next {@link applyView}. Lets us distinguish "server is confirming the
   *  move we just painted" (skip re-render to avoid blowing up in-flight
   *  FLIP animations) from "server broadcast with the same moveLog but
   *  different meta" — e.g. an `opponentConnected` flip — which still
   *  needs to drive a repaint. */
  private pendingOptimisticAck = false;
  private disposed = false;
  private statusListener: ((status: ConnectionStatus) => void) | null = null;
  private rematchReadyListener:
    | ((info: { code: string; seat: PlayerId; token: string }) => void)
    | null = null;
  private connectionStatus: ConnectionStatus = 'connecting';

  constructor(opts: {
    callbacks: GameModeCallbacks;
    wsUrl: string;
    seat: PlayerId;
  }) {
    this.localPlayer = opts.seat;
    this.callbacks = opts.callbacks;
    this.wsUrl = opts.wsUrl;

    // Empty placeholder until the first server view arrives. The renderer
    // tolerates this (no moves, no winner) so we can paint the shell while
    // the WS handshake completes.
    const placeholderState = createNewGame({ startingHandSize: 5, lanes: 5, variant: 'classic' }, opts.seat);
    this.snapshot = {
      state: placeholderState,
      stateHistory: [placeholderState],
      timerHistory: [{ P1: 0, P2: 0 }],
      playerTimers: { P1: 0, P2: 0 },
      turnStartTime: Date.now(),
      timeControl: null,
      wonByTimeout: false,
      clockRunning: false,
      opponentDisconnectedAt: null,
      playerProfiles: { P1: null, P2: null },
      // Until the first server view lands we don't know if the joiner has
      // seated yet. Default the local seat to filled (we're obviously
      // present) and the opponent to empty so the banner shows the
      // "Waiting for opponent" state on the loading shell rather than
      // flashing a misleading "Guest" placeholder.
      seatFilled: opts.seat === 'P1'
        ? { P1: true, P2: false }
        : { P1: true, P2: true },
      resultKind: null,
      winCondition: null,
      chat: [],
      // Placeholder: we don't know the match's rated flag until the server
      // sends its first snapshot. Defaulting to `false` is the safe read:
      // the banner won't promise a rating change we can't deliver, and the
      // real value lands on the first applyView().
      rated: false,
      ratingChanges: null,
      matchPhase: 'awaiting_ready',
      phaseState: {
        P1: { ready: false, mulligan: null },
        P2: { ready: false, mulligan: null },
      },
      mulliganDeadline: null,
      rematchOfferBy: null,
      rematchDeclined: false,
    };

    this.socket = this.openSocket();
  }

  /** Open a fresh WebSocket and wire its event handlers. Used both on
   *  initial construction and on every reconnect attempt. */
  private openSocket(): WebSocket {
    const socket = new WebSocket(this.wsUrl);
    socket.addEventListener('open', () => {
      this.reconnectAttempt = 0;
      this.setStatus('connected');
      this.flushOutbox();
    });
    socket.addEventListener('message', (e: MessageEvent) => {
      try {
        const msg = JSON.parse(typeof e.data === 'string' ? e.data : '') as ServerMsg;
        this.onServerMsg(msg);
      } catch (err) {
        console.error('blotto: bad server msg', err);
      }
    });
    socket.addEventListener('close', (e: CloseEvent) => {
      this.stopTickInterval();
      if (this.disposed || e.code === 1000) {
        // Either we're tearing down (Leave / unload) or the server closed
        // cleanly. Don't try to reconnect.
        this.setStatus('closed');
        return;
      }
      if (e.code === CLOSE_SEAT_OCCUPIED) {
        // Another tab/device is holding our seat. Don't fight it — the
        // user has to deal with that other session first. The UI shows a
        // dedicated placeholder for this status.
        this.setStatus('seat-occupied');
        return;
      }
      if (e.code === CLOSE_MATCH_ABORTED) {
        // The server already told us why via the `match-aborted` message
        // handler; the setStatus call there is authoritative and this
        // socket close is just the cleanup. Don't schedule a reconnect.
        this.setStatus('aborted');
        return;
      }
      // Anything else (network blip, server restart, heartbeat timeout)
      // → keep trying with exponential backoff.
      this.setStatus('reconnecting');
      this.scheduleReconnect();
    });
    socket.addEventListener('error', () => {
      // `error` is always followed by a `close`, so let the close handler
      // decide whether to reconnect. We just surface 'error' if we haven't
      // already moved past 'connecting'.
      if (this.connectionStatus === 'connecting') this.setStatus('error');
    });
    return socket;
  }

  private scheduleReconnect() {
    if (this.disposed) return;
    if (this.reconnectTimer) return;
    const delay =
      RECONNECT_BACKOFF_MS[Math.min(this.reconnectAttempt, RECONNECT_BACKOFF_MS.length - 1)];
    this.reconnectAttempt += 1;
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      if (this.disposed) return;
      this.setStatus('connecting');
      this.socket = this.openSocket();
    }, delay);
  }

  // ----- GameMode contract -----

  getSnapshot(): GameSnapshot {
    return this.snapshot;
  }

  getLocalPlayer(): PlayerId {
    return this.localPlayer;
  }

  commit(next: GameState, intent: Intent): void {
    // Deck draws are the one intent we *can't* predict locally: the wire
    // view replaces face-down deck cards with a 2♠ redaction placeholder,
    // so applying the optimistic state would briefly render that fake 2♠
    // in the local player's hand. We just send the intent and let the
    // server's broadcast supply both the real card and the visual — the
    // orchestrator's planOpponentMoveAnimations runs the fly once it
    // arrives.
    if (intent.type === 'draw' && intent.source === 'deck') {
      this.send({ type: 'intent', intent });
      // Re-paint with the unchanged snapshot so orchestrator-side bits
      // like cleared selection are reflected immediately. The hand still
      // shows N cards; the new card lands on the next broadcast.
      this.callbacks.onChange();
      return;
    }

    // Optimistic local update for everything else: paint the predicted
    // state immediately so the fly-card animation can find its destination
    // element (the renderer marks newly-placed cards with
    // `data-just-placed="me"`). The server's broadcast that follows will
    // REPLACE this entry — see `applyView`, which dedupes by moveLog
    // length so we never end up with both the optimistic and the
    // authoritative copy in history.
    //
    // Face-up draw exception: the engine's `applyDraw` ends with
    // `next.faceUpCard = next.deck.shift()`, which on the client side
    // pulls a 2♠ redaction sentinel off the redacted deck (we never
    // see the real top card). Letting that leak into the optimistic
    // state shows the WRONG card in the face-up slot until the server
    // broadcast lands — the actor sees a phantom 2♠ while the
    // spectator still sees the previous face-up. Null the slot
    // instead; the slot stays empty for the few ms until the real
    // server view arrives, then the new card flips in via
    // `planOpponentMoveAnimations`.
    const isFaceUpDraw = intent.type === 'draw' && intent.source === 'faceUp';
    const optimisticState = isFaceUpDraw ? { ...next, faceUpCard: null } : next;
    const prev = this.snapshot;
    this.snapshot = {
      ...prev,
      state: optimisticState,
      stateHistory: [...prev.stateHistory, optimisticState],
      timerHistory: [...prev.timerHistory, { ...prev.playerTimers }],
    };
    // Optimistic-ack fast-path skips the next re-render when the server
    // confirms a moveLog tail we already predicted. That's safe ONLY when
    // the authoritative state agrees with our paint. Face-up draws are
    // the exception: we deliberately optimistically painted
    // `faceUpCard = null` because we can't see the deck's next card, but
    // the server's broadcast WILL contain the new face-up. Skipping the
    // re-render in that case leaves the face-up slot empty until the
    // *next* broadcast (e.g. the opponent's move), which is the bug
    // we're fixing here. Only flag for ack when the optimistic state
    // is genuinely identical to what the server will send.
    this.pendingOptimisticAck = !isFaceUpDraw;
    this.callbacks.onChange();
    this.send({ type: 'intent', intent });
  }

  reset(opts: { timeControl: TimeControl }): void {
    this.send({ type: 'intent', intent: { type: 'reset', timeControl: opts.timeControl } });
  }

  /** Pre-move-1 "Abort": tear the match down for both sides. The server
   *  validates (no moves committed, no winner), broadcasts `match-aborted`
   *  to every connected socket, then disposes the Match. Both clients
   *  flip to the `aborted` status and return to the lobby. No rating
   *  impact, no history record. */
  abort(): void {
    this.send({ type: 'intent', intent: { type: 'abort' } });
  }

  resign(_seat: PlayerId): void {
    // The server is authoritative for who resigned — it derives the losing
    // seat from the socket's authenticated token, so we don't need to send
    // the seat here. Local state waits for the broadcast; no optimistic
    // paint, which keeps the "Winner: X" copy honest if the server rejects
    // the intent for any reason.
    this.send({ type: 'intent', intent: { type: 'resign' } });
  }

  claimVictory(): void {
    // Send the intent and wait for the authoritative state broadcast. The
    // server enforces the grace period + disconnect check, so there's no
    // local prediction to run — the winner flip arrives via `applyView`
    // if the claim is accepted.
    this.send({ type: 'intent', intent: { type: 'claim-victory' } });
  }

  sendReady(ready: boolean = true): void {
    this.send({ type: 'intent', intent: { type: 'ready', ready } });
  }

  sendMulligan(accept: boolean): void {
    this.send({ type: 'intent', intent: { type: 'mulligan', accept } });
  }

  /** Send a `rematch-offer`. Server tracks the single pending offer
   *  and broadcasts the resulting `rematch-status` to both seats. */
  sendRematchOffer(): void {
    this.send({ type: 'intent', intent: { type: 'rematch-offer' } });
  }

  /** Decline a pending rematch offer from the OTHER seat. The server
   *  rejects this with an error if there's no offer to decline. */
  sendRematchDecline(): void {
    this.send({ type: 'intent', intent: { type: 'rematch-decline' } });
  }

  /** One-shot listener for the `rematch-ready` message. The
   *  orchestrator registers this to handle navigation + seat
   *  hand-off (writing the new match's token to sessionStorage so
   *  the next /play page can claim the seat without an HTTP join).
   *  Multiple registrations REPLACE — last writer wins, mirroring
   *  `onStatusChange`. */
  onRematchReady(
    fn: (info: { code: string; seat: PlayerId; token: string }) => void,
  ): () => void {
    this.rematchReadyListener = fn;
    return () => {
      if (this.rematchReadyListener === fn) this.rematchReadyListener = null;
    };
  }

  /** Clear a one-shot `rematchDeclined` flag once the renderer has
   *  acknowledged it (e.g. by showing the toast). Without this the
   *  flag would stick around and re-render every time onChange fires
   *  for unrelated reasons. */
  clearRematchDeclined(): void {
    if (!this.snapshot.rematchDeclined) return;
    this.snapshot = { ...this.snapshot, rematchDeclined: false };
  }

  sendChat(text: string): boolean {
    // Server re-sanitizes + rate-limits; a bad payload bounces as an
    // `error` ServerMsg which we surface via the existing handler. We
    // still do a trivial client-side guard so the obvious cases (empty
    // input) don't eat outbound-rate-limit budget.
    if (typeof text !== 'string') return false;
    const trimmed = text.trim();
    if (trimmed.length === 0) return false;
    this.send({ type: 'intent', intent: { type: 'chat', text: trimmed } });
    return true;
  }

  // The server is authoritative for clocks; pause/resume are no-ops here so
  // the orchestrator's pause-during-handoff logic doesn't accidentally stop
  // the local interpolation tick.
  pauseTimer(): void {}
  resumeTimer(): void {}

  dispose(): void {
    this.disposed = true;
    this.stopTickInterval();
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (
      this.socket.readyState === WebSocket.OPEN ||
      this.socket.readyState === WebSocket.CONNECTING
    ) {
      // Code 1000 marks this as an intentional close so the server doesn't
      // log it as a drop and we don't trigger our own reconnect logic.
      this.socket.close(1000, 'client disposed');
    }
  }

  // ----- Online-specific helpers -----

  isOpponentConnected(): boolean {
    return this.opponentConnected;
  }

  hasReceivedFirstView(): boolean {
    return this.receivedFirstView;
  }

  getConnectionStatus(): ConnectionStatus {
    return this.connectionStatus;
  }

  /** Subscribe to connection-status changes (for the "connecting…" / "lost
   *  connection" banners). */
  onStatusChange(fn: (status: ConnectionStatus) => void): () => void {
    this.statusListener = fn;
    return () => {
      if (this.statusListener === fn) this.statusListener = null;
    };
  }

  // ----- internals -----

  private send(msg: ClientMsg) {
    if (this.disposed) return;
    if (this.socket.readyState === WebSocket.OPEN) {
      this.socket.send(JSON.stringify(msg));
    } else {
      this.outbox.push(msg);
    }
  }

  private flushOutbox() {
    while (this.outbox.length > 0 && this.socket.readyState === WebSocket.OPEN) {
      const msg = this.outbox.shift()!;
      this.socket.send(JSON.stringify(msg));
    }
  }

  private onServerMsg(msg: ServerMsg) {
    if (msg.type === 'snapshot') {
      this.applySnapshot(msg.history, msg.view, msg.chat);
    } else if (msg.type === 'state') {
      this.applyView(msg.view);
    } else if (msg.type === 'chat-message') {
      // Dedupe by id in case a reconnect snapshot already inlined this
      // message (the subsequent `chat-message` delta still arrives — the
      // server can't suppress it cheaply).
      const existing = this.snapshot.chat;
      if (existing.some((m) => m.id === msg.message.id)) return;
      this.snapshot = {
        ...this.snapshot,
        chat: [...existing, msg.message],
      };
      // Chat doesn't touch game state so the board-level `onChange`
      // would be overkill (and blow away in-flight animations). Fire the
      // dedicated chat callback instead; if nobody's listening (older
      // mounts), the message still lives in `getSnapshot().chat`.
      this.callbacks.onChatChange?.();
    } else if (msg.type === 'match-aborted') {
      // Flip status immediately so the app can react before the socket
      // close event fires (CLOSE_MATCH_ABORTED follows this message).
      // Stop the clock tick so it doesn't keep interpolating on a match
      // that no longer exists.
      this.stopTickInterval();
      this.setStatus('aborted');
    } else if (msg.type === 'rematch-status') {
      // Update the snapshot's rematch state so the renderer can swap
      // the post-game banner copy ("Rematch" / "alice wants a rematch"
      // / "Waiting for opponent" / "Rematch declined"). `declined` is
      // a one-shot flag — the renderer flashes the line and we clear
      // it on the next user action.
      this.snapshot = {
        ...this.snapshot,
        rematchOfferBy: msg.offerBy,
        rematchDeclined: msg.declined,
      };
      this.callbacks.onChange();
    } else if (msg.type === 'rematch-ready') {
      // Both seats agreed to a rematch and the server has spun up the
      // new match. Hand the new-match coordinates to the orchestrator
      // (via the dedicated callback if registered, otherwise navigate
      // directly) so it can route to /play with our new seat. The
      // dispose-on-navigation logic in main.ts will tear down this
      // mode automatically.
      this.stopTickInterval();
      const handler = this.rematchReadyListener;
      if (handler) {
        handler({ code: msg.code, seat: msg.seat, token: msg.token });
      } else {
        // Fallback: route directly. Skips the orchestrator's session-
        // store hand-off, which means the new match's WS will need an
        // HTTP join() to claim the seat. The orchestrator-aware path
        // is the expected one; this is purely a defensive last resort.
        const url = `/play?match=${encodeURIComponent(msg.code)}`;
        window.history.pushState({}, '', url);
        window.dispatchEvent(new PopStateEvent('popstate'));
      }
    } else if (msg.type === 'error') {
      // Surface server-side validation errors. The local client predicted
      // nothing, so there's no rollback to do — just tell the user.
      console.error('blotto: server error:', msg.message);
      // Race-condition errors that are immediately followed by a
      // dedicated user-visible event are noise: the user clicked Abort
      // twice in quick succession, the second intent loses, and the
      // first one is going to navigate them out anyway. The flash-toast
      // on the lobby tells them the match is gone — surfacing a second
      // error here is just shouting at them.
      const isPostAbortNoise =
        this.connectionStatus === 'aborted' ||
        msg.message === 'Match has been aborted';
      if (isPostAbortNoise) return;
      this.callbacks.onErrorToast?.(msg.message);
    }
  }

  /** Hydrate our local history from a server-sent snapshot. Called on
   *  initial connect and after a match reset so the client's
   *  `stateHistory` always spans the full game — reloading or reconnecting
   *  mid-match no longer loses earlier rounds. */
  private applySnapshot(
    history: HistoryEntry[],
    view: PlayerView,
    chat: ChatMessage[],
  ) {
    this.opponentConnected = view.opponentConnected;
    if (view.version > this.latestVersion) this.latestVersion = view.version;
    // Any optimistic commit in flight is invalidated by a full rehydrate.
    // (A reset wipes it; a mid-game reconnect sends authoritative history
    // in which our optimistic paint either already appears or doesn't.)
    this.pendingOptimisticAck = false;

    // Defensive: a snapshot always contains at least the initial state.
    // If it somehow didn't, fall back to the view so we still render
    // something sane.
    const states =
      history.length > 0 ? history.map((h) => h.state) : [view.state];
    const clocks =
      history.length > 0
        ? history.map((h) => ({ ...h.clocks }))
        : [{ ...view.clocks }];

    this.snapshot = {
      state: view.state,
      stateHistory: states,
      timerHistory: clocks,
      playerTimers: { ...view.clocks },
      turnStartTime: view.turnStartedAt,
      timeControl: view.timeControl,
      wonByTimeout: view.wonByTimeout,
      resultKind: view.resultKind,
      winCondition: view.winCondition,
      clockRunning: view.clockRunning,
      opponentDisconnectedAt: view.opponentDisconnectedAt,
      playerProfiles: view.playerProfiles ?? { P1: null, P2: null },
      seatFilled: view.seatFilled ?? { P1: true, P2: true },
      // Server-supplied chat backlog wins — snapshots are the re-sync
      // point, so we drop any stale local chat from before a reconnect.
      chat,
      rated: view.rated,
      ratingChanges: view.ratingChanges ?? null,
      matchPhase: view.matchPhase,
      phaseState: {
        P1: { ...view.phaseState.P1 },
        P2: { ...view.phaseState.P2 },
      },
      mulliganDeadline: view.mulliganDeadline,
      // Snapshots come from a fresh server hydrate, which doesn't
      // include rematch state (it's an out-of-band ServerMsg event).
      // Carry forward the previous snapshot's value so a snapshot
      // arriving DURING a pending rematch offer doesn't silently
      // wipe the offer indicator.
      rematchOfferBy: this.snapshot.rematchOfferBy,
      rematchDeclined: this.snapshot.rematchDeclined,
    };
    this.receivedFirstView = true;

    if (view.clockRunning) {
      this.startTickInterval();
    } else {
      this.stopTickInterval();
    }

    this.callbacks.onChange();
  }

  private applyView(view: PlayerView) {
    this.opponentConnected = view.opponentConnected;
    if (view.version > this.latestVersion) this.latestVersion = view.version;

    // History reconciliation (state deltas only — initial hydrate comes
    // through `applySnapshot`):
    //   - moveLog grew vs our last history entry: append (e.g., opponent moved).
    //   - moveLog same length: REPLACE last entry. This handles two cases:
    //       (a) we made an optimistic local update and the server is acking it
    //       (b) state didn't change at all (connection bump) — the replace
    //           is a structural no-op aside from refreshing object refs.
    //   - moveLog shorter: server rolled back our optimistic move. Replace.
    const prevHistory = this.snapshot.stateHistory;
    const prevTimerHistory = this.snapshot.timerHistory;
    const lastHistEntry = prevHistory[prevHistory.length - 1];

    let nextHistory: GameState[];
    let nextTimerHistory: Record<PlayerId, number>[];
    // Optimistic-ack fast path: if the server is confirming a moveLog we
    // already predicted (same length AND identical latest entry), the
    // paint we did in `commit()` is still valid. A full re-render here
    // would rebuild the DOM out from under any in-flight FLIP animation
    // (e.g. the tower re-sort cascade), detaching the pinned slot
    // elements and making the existing cards appear to snap to their
    // sorted spots. Refresh our snapshot silently and skip `onChange`
    // in that case; clocks still tick via the separate timer interval.
    //
    // We gate this on an explicit `pendingOptimisticAck` flag set by
    // `commit` so unrelated broadcasts that happen to share the same
    // moveLog tail — e.g. an `opponentConnected` update or a post-reset
    // state — still drive a re-render.
    const isOptimisticAck =
      this.pendingOptimisticAck &&
      view.state.moveLog.length === lastHistEntry.moveLog.length &&
      view.state.moveLog.length > 0 &&
      moveLogTailEqual(view.state, lastHistEntry);
    this.pendingOptimisticAck = false;

    if (view.state.moveLog.length > lastHistEntry.moveLog.length) {
      nextHistory = [...prevHistory, view.state];
      nextTimerHistory = [...prevTimerHistory, { ...view.clocks }];
    } else {
      nextHistory = prevHistory.slice(0, -1).concat([view.state]);
      nextTimerHistory = prevTimerHistory.slice(0, -1).concat([{ ...view.clocks }]);
    }

    this.snapshot = {
      state: view.state,
      stateHistory: nextHistory,
      timerHistory: nextTimerHistory,
      playerTimers: { ...view.clocks },
      turnStartTime: view.turnStartedAt,
      timeControl: view.timeControl,
      wonByTimeout: view.wonByTimeout,
      resultKind: view.resultKind,
      winCondition: view.winCondition,
      clockRunning: view.clockRunning,
      opponentDisconnectedAt: view.opponentDisconnectedAt,
      playerProfiles: view.playerProfiles ?? { P1: null, P2: null },
      seatFilled: view.seatFilled ?? { P1: true, P2: true },
      chat: this.snapshot.chat,
      rated: view.rated,
      ratingChanges: view.ratingChanges ?? null,
      matchPhase: view.matchPhase,
      phaseState: {
        P1: { ...view.phaseState.P1 },
        P2: { ...view.phaseState.P2 },
      },
      mulliganDeadline: view.mulliganDeadline,
      rematchOfferBy: this.snapshot.rematchOfferBy,
      rematchDeclined: this.snapshot.rematchDeclined,
    };

    if (view.clockRunning) {
      this.startTickInterval();
    } else {
      this.stopTickInterval();
    }

    if (!isOptimisticAck) {
      this.callbacks.onChange();
    }
  }

  private startTickInterval() {
    if (this.timerInterval) return;
    this.timerInterval = setInterval(() => {
      if (this.disposed) return;
      if (this.snapshot.state.winner) return;
      this.callbacks.onTimerTick();
    }, 100);
  }

  private stopTickInterval() {
    if (this.timerInterval) {
      clearInterval(this.timerInterval);
      this.timerInterval = null;
    }
  }

  private setStatus(status: ConnectionStatus) {
    if (this.connectionStatus === status) return;
    this.connectionStatus = status;
    if (this.statusListener) this.statusListener(status);
  }
}

export type ConnectionStatus =
  | 'connecting'
  | 'connected'
  | 'reconnecting'
  | 'closed'
  | 'error'
  | 'seat-occupied'
  // The match was aborted pre-move-1 by one of the players. The socket is
  // closed permanently; the app should navigate the user back to the lobby.
  | 'aborted';
