import { createNewGame } from '../game/engine.ts';
import { applyStartingMulligan } from '../game/starting-mulligan.ts';
import { VARIANT_RULES } from '../game/variants/index.ts';
import type { Card, GameState, GameVariant, PlayerId } from '../game/types.ts';
import type { Intent, MatchPhase } from '../protocol/types.ts';
import type {
  GameMode,
  GameModeCallbacks,
  GameSnapshot,
  TimeControl,
} from './game-mode.ts';

/**
 * Sequential starting-mulligan flow for pass-and-play. Unlike the
 * bot/online flow (simultaneous decision behind a private window),
 * pass-and-play has only one screen — so we collect P1's decision
 * first, then a hand-off transition, then P2's decision, then apply
 * both at once via `applyStartingMulligan`.
 *
 *   p1_deciding    → renderer shows P1's hand + Keep/Mulligan buttons
 *   handoff_to_p2  → renderer shows the pass-device transition screen
 *   p2_deciding    → renderer shows P2's hand + Keep/Mulligan buttons
 *   done           → both decisions collected, mulligans applied to
 *                    the state. Stays in `matchPhase: 'playing'`.
 *
 * Applying both decisions simultaneously (rather than letting P1's
 * mulligan reshuffle the deck before P2 looks at it) preserves the
 * fairness guarantee from bot/online: neither seat's mulligan can
 * affect what the other seat draws. The pass-and-play flow only
 * differs in the *UI* — sequential prompt vs blind simultaneous —
 * not in the engine semantics.
 *
 * Only used for variants with `mulligansPerPlayer > 0` AND a separate
 * starting-mulligan budget. Today that's exactly the
 * category-registry variant; classic stays at `phase: 'done'` from
 * construction.
 */
interface StartingMulliganState {
  phase: 'p1_deciding' | 'handoff_to_p2' | 'p2_deciding' | 'handoff_to_p1' | 'done';
  decisions: { P1: boolean | null; P2: boolean | null };
  /** Snapshot of each seat's pre-mulligan hand. Captured at game
   *  construction (before any mulligan applies) so we can synthesise
   *  the `dealState` after both decisions land, and so the history
   *  sidebar can show "as dealt" cards even if a seat mulliganed. */
  preMulliganHands: Record<PlayerId, Card[]>;
  /** Synthesised pre-mulligan full state for the renderer's
   *  `dealState` field. Populated after both decisions land iff at
   *  least one seat accepted; null otherwise (no mulligan happened,
   *  no separate "as dealt" view needed — `stateHistory[0]` is it). */
  dealState: GameState | null;
}

/**
 * Local pass-and-play implementation of {@link GameMode}.
 *
 * Owns the authoritative game state, history log, timer snapshots, and the
 * setInterval that ticks the active clock. The orchestrator (main.ts) drives
 * UI-only state separately and treats this object as the source of truth for
 * everything that would live on the server in an online match.
 */
export class LocalGameMode implements GameMode {
  private state: GameState;
  private stateHistory: GameState[];
  private timerHistory: Record<PlayerId, number>[];
  private playerTimers: Record<PlayerId, number>;
  private turnStartTime: number;
  private timerInterval: ReturnType<typeof setInterval> | null;
  private timeControl: TimeControl;
  private wonByTimeout: boolean;
  private frozen: boolean;
  private readonly variant: GameVariant;
  private readonly callbacks: GameModeCallbacks;
  /** Starting-mulligan sequential flow state. Always populated, but
   *  `phase: 'done'` from construction for variants that don't opt
   *  in (today: classic). The renderer reads `matchPhase` +
   *  `phaseState[currentPlayer].mulligan` off the snapshot to decide
   *  whether to show the prompt vs the live game. */
  private startingMulligan: StartingMulliganState;

  constructor(
    callbacks: GameModeCallbacks,
    opts: { timeControl?: TimeControl; variant?: GameVariant } = {},
  ) {
    this.callbacks = callbacks;
    this.timeControl = opts.timeControl ?? null;
    this.variant = opts.variant ?? 'classic';
    this.state = createNewGame(
      {
        startingHandSize: VARIANT_RULES[this.variant].startingHandSize,
        lanes: 5,
        variant: this.variant,
      },
      'P1',
    );
    this.stateHistory = [this.state];
    this.playerTimers = this.timeControl
      ? { P1: this.timeControl.totalMs, P2: this.timeControl.totalMs }
      : { P1: 0, P2: 0 };
    this.timerHistory = [{ ...this.playerTimers }];
    this.turnStartTime = Date.now();
    this.timerInterval = null;
    this.wonByTimeout = false;
    this.frozen = false;
    this.startingMulligan = this.initStartingMulligan();
    // Only start the clock once the starting-mulligan flow (if any)
    // completes. If we're already at `'done'` (classic), start
    // immediately as before.
    if (this.timeControl && this.startingMulligan.phase === 'done') {
      this.startTimer();
    }
  }

  /** Build the initial starting-mulligan state for the current
   *  variant. Variants whose ruleset doesn't enable mulligans
   *  short-circuit to `phase: 'done'` so the renderer treats them
   *  exactly as before this flow existed (no prompt, no handoff). */
  private initStartingMulligan(): StartingMulliganState {
    const rules = VARIANT_RULES[this.variant];
    // Every variant gets one blind starting-hand mulligan, matching online /
    // bot play. Classic has no MID-game mulligan (that button stays
    // registry-only), but it still gets the pre-game redraw via the
    // sequential pass-and-play handoff flow.
    const enabled = !!rules;
    return {
      phase: enabled ? 'p1_deciding' : 'done',
      decisions: { P1: null, P2: null },
      preMulliganHands: {
        P1: [...this.state.players.P1.hand],
        P2: [...this.state.players.P2.hand],
      },
      dealState: null,
    };
  }

  getSnapshot(): GameSnapshot {
    // Map the sequential starting-mulligan flow onto the existing
    // matchPhase / phaseState contract so the renderer can branch on
    // the same fields it already uses for bot/online:
    //   - `'mulligan_window'` while EITHER seat hasn't decided yet
    //     (incl. the handoff hold between P1 and P2 deciding).
    //   - phaseState.{P1,P2}.mulligan reflects whichever decisions
    //     have already landed; `null` means "still pending".
    // Renderer dispatches additionally on `opts.kind === 'local'` so
    // the simultaneous-window UI doesn't fire for the sequential
    // pass-and-play flow.
    const sm = this.startingMulligan;
    const matchPhase: MatchPhase =
      sm.phase === 'done' ? 'playing' : 'mulligan_window';
    const phaseState = {
      P1: {
        ready: true as const,
        mulligan: this.mulliganLabel('P1'),
      },
      P2: {
        ready: true as const,
        mulligan: this.mulliganLabel('P2'),
      },
    };
    return {
      state: this.state,
      stateHistory: this.stateHistory,
      timerHistory: this.timerHistory,
      playerTimers: this.playerTimers,
      turnStartTime: this.turnStartTime,
      timeControl: this.timeControl,
      wonByTimeout: this.wonByTimeout,
      resultKind: this.deriveResultKind(),
      winCondition: this.wonByTimeout ? null : deriveWinConditionFromState(this.state),
      // Pass-and-play has no "first move not yet played" pre-game window
      // for OPPONENT, but the starting-mulligan flow is its own pre-game
      // pause where the clock shouldn't tick. The flag is `timeControl
      // + still going + not paused mid-handoff + past the starting
      // mulligan`.
      clockRunning:
        !!this.timeControl &&
        !this.state.winner &&
        !this.frozen &&
        sm.phase === 'done',
      // There is no networked opponent in pass-and-play — both seats are
      // on the same device — so the adjudication countdown is never
      // applicable. Reporting `null` is what the UI treats as "opponent
      // is present, nothing to claim".
      opponentDisconnectedAt: null,
      // Pass-and-play has no real account on either seat. Returning nulls
      // here makes the renderer fall through to its generic P1 / P2
      // placeholder labels — the same UX as before this field existed.
      playerProfiles: { P1: null, P2: null },
      seatFilled: { P1: true, P2: true },
      // Chat is online-only: there's no peer to receive messages from in
      // pass-and-play. Keeping this empty lets the chat UI stay out of the
      // DOM entirely for local matches.
      chat: [],
      // Rating is online-only. A local hot-seat game between two humans on
      // one keyboard has no notion of "winner/loser for Glicko", so the
      // banner never shows the "Rated" chip or the rating-delta copy.
      rated: false,
      ratingChanges: null,
      matchPhase,
      phaseState,
      mulliganDeadline: null,
      rematchOfferBy: null,
      rematchDeclined: false,
      preMulliganHands:
        sm.phase === 'done' && sm.dealState
          ? { P1: sm.preMulliganHands.P1, P2: sm.preMulliganHands.P2 }
          : null,
      dealState: sm.dealState,
    };
  }

  /** Map per-seat decision state onto the bot/online `phaseState`
   *  mulligan field. `null` = still pending; the renderer uses that
   *  to render the Keep/Mulligan prompt for the matching seat. */
  private mulliganLabel(
    seat: PlayerId,
  ): 'accept' | 'decline' | null {
    const d = this.startingMulligan.decisions[seat];
    if (d === null) return null;
    return d ? 'accept' : 'decline';
  }

  /**
   * Sub-phase getter for the renderer — the only difference between
   * "P1 is making their decision" and "device should be passed to P2"
   * is one click, but they map to different UIs (prompt vs handoff
   * screen). Returns null when no starting-mulligan flow is active
   * (classic, or already past it).
   */
  getStartingMulliganPhase(): StartingMulliganState['phase'] | null {
    return this.startingMulligan.phase === 'done'
      ? null
      : this.startingMulligan.phase;
  }

  /** Record the current seat's starting-mulligan decision and advance
   *  the flow. Sequential: P1 first → handoff → P2 → apply both. */
  decideStartingMulligan(seat: PlayerId, accept: boolean): void {
    const sm = this.startingMulligan;
    if (sm.phase === 'done') return;
    // Enforce seat-vs-phase pairing so a stale click from a stale
    // render can't accidentally write the wrong seat's decision.
    if (sm.phase === 'p1_deciding' && seat !== 'P1') return;
    if (sm.phase === 'p2_deciding' && seat !== 'P2') return;
    if (sm.phase === 'handoff_to_p2') return;

    sm.decisions[seat] = accept;
    if (sm.phase === 'p1_deciding') {
      sm.phase = 'handoff_to_p2';
    } else if (sm.phase === 'p2_deciding') {
      // Both decisions are in. Apply the mulligan now so hands are final,
      // then hold on a "pass to P1" screen before the first turn: P2 has
      // been holding the device to decide, but the first move is P1's.
      sm.phase = 'handoff_to_p1';
      const decisions: Record<PlayerId, boolean> = {
        P1: !!sm.decisions.P1,
        P2: !!sm.decisions.P2,
      };
      if (decisions.P1 || decisions.P2) {
        this.state = applyStartingMulligan(this.state, decisions);
        // Synthesise the "as dealt" view by swapping the original
        // hands back into a copy of the post-mulligan state. Mulligan
        // only touches hands + deck contents (not face-ups or lanes),
        // so the only fields that need un-mulliganing are the player
        // hands. The renderer uses this for the deal-row card display
        // and the viewingIndex === -1 scrub-back-to-original
        // navigation target.
        sm.dealState = {
          ...this.state,
          players: {
            P1: {
              ...this.state.players.P1,
              hand: [...sm.preMulliganHands.P1],
            },
            P2: {
              ...this.state.players.P2,
              hand: [...sm.preMulliganHands.P2],
            },
          },
        };
        // The stateHistory baseline must match the post-mulligan
        // state — that's the new "move 0" the renderer scrubs back
        // to for live play. The dealState is the pre-mulligan view
        // available behind viewingIndex === -1.
        this.stateHistory = [this.state];
      } else {
        sm.dealState = null;
      }
      // Clock stays paused until P1 takes the device back (the pass-to-P1
      // hand-off is confirmed) so P2's decision time isn't charged to P1.
    }
    this.callbacks.onChange();
  }

  /** Renderer calls this when the user confirms a pass-device hand-off.
   *  Two hand-offs bracket the starting mulligan:
   *    - `handoff_to_p2`: after P1 decides, before P2 decides.
   *    - `handoff_to_p1`: after P2 decides, before P1's first turn (P2 has
   *      been holding the device, so the device passes back to the first
   *      mover). Confirming this one actually starts the game/clock. */
  confirmStartingMulliganHandoff(): void {
    const sm = this.startingMulligan;
    if (sm.phase === 'handoff_to_p2') {
      sm.phase = 'p2_deciding';
      this.callbacks.onChange();
      return;
    }
    if (sm.phase === 'handoff_to_p1') {
      sm.phase = 'done';
      this.turnStartTime = Date.now();
      if (this.timeControl) this.startTimer();
      this.callbacks.onChange();
    }
  }

  /** Infer result kind from state + the timeout flag. We don't track
   *  resign explicitly here — the local `resign()` path already sets a
   *  winner, and the banner just reads "Opponent resigned" without the
   *  extra bookkeeping a future rematch button would want. */
  private deriveResultKind(): GameSnapshot['resultKind'] {
    if (!this.state.winner) return null;
    if (this.wonByTimeout) return 'timeout';
    return 'regulation';
  }

  getLocalPlayer(): PlayerId {
    return this.state.currentPlayer;
  }

  commit(next: GameState, _intent: Intent): void {
    if (this.timeControl && !this.state.winner) {
      const elapsed = Date.now() - this.turnStartTime;
      const mover = this.state.currentPlayer;
      const turnEnding = next.currentPlayer !== this.state.currentPlayer;
      const increment = turnEnding ? this.timeControl.incrementMs : 0;
      this.playerTimers[mover] = Math.max(0, this.playerTimers[mover] - elapsed + increment);
      this.turnStartTime = Date.now();
    }
    this.state = next;
    this.stateHistory.push(next);
    this.timerHistory.push({ ...this.playerTimers });
    if (next.winner) this.stopTimer();
    this.callbacks.onChange();
  }

  reset(opts: { timeControl: TimeControl }): void {
    this.stopTimer();
    this.frozen = false;
    this.wonByTimeout = false;
    this.timeControl = opts.timeControl;
    this.state = createNewGame(
      {
        startingHandSize: VARIANT_RULES[this.variant].startingHandSize,
        lanes: 5,
        variant: this.variant,
      },
      'P1',
    );
    this.stateHistory = [this.state];
    this.playerTimers = this.timeControl
      ? { P1: this.timeControl.totalMs, P2: this.timeControl.totalMs }
      : { P1: 0, P2: 0 };
    this.timerHistory = [{ ...this.playerTimers }];
    this.turnStartTime = Date.now();
    this.startingMulligan = this.initStartingMulligan();
    // Same delay-the-clock semantics as the constructor: don't tick
    // during the starting-mulligan flow.
    if (this.timeControl && this.startingMulligan.phase === 'done') {
      this.startTimer();
    }
    this.callbacks.onChange();
  }

  resign(seat: PlayerId): void {
    if (this.state.winner) return;
    if (this.state.moveLog.length === 0) return;
    const winner: PlayerId = seat === 'P1' ? 'P2' : 'P1';
    const next: GameState = { ...this.state, winner };
    this.state = next;
    this.stateHistory.push(next);
    this.timerHistory.push({ ...this.playerTimers });
    this.stopTimer();
    this.callbacks.onChange();
  }

  claimVictory(): void {
    // Local mode has no network so this is a no-op by design; both seats
    // are in front of the same screen. The interface requirement is only
    // there so the orchestrator can call it without a per-mode branch.
  }

  sendChat(_text: string): boolean {
    // No peer in pass-and-play: there's nobody to talk to. The interface
    // lets callers branch-free-ly call sendChat; we just ignore it here.
    return false;
  }

  sendReady(_ready?: boolean): void {
    // Local mode skips the pre-deal ready handshake; both seats are in
    // front of the same device so there's no scout-the-deal concern.
  }

  sendMulligan(_accept: boolean): void {
    // Mulligan is online-only: it requires the simultaneous-decision
    // mechanic, which doesn't translate to pass-and-play.
  }

  pauseTimer(): void {
    this.frozen = true;
  }

  resumeTimer(): void {
    if (!this.frozen) return;
    this.frozen = false;
    this.turnStartTime = Date.now();
  }

  dispose(): void {
    this.stopTimer();
  }

  private startTimer(): void {
    this.stopTimer();
    this.turnStartTime = Date.now();
    this.timerInterval = setInterval(() => {
      if (this.frozen || this.state.winner) return;
      const elapsed = Date.now() - this.turnStartTime;
      const mover = this.state.currentPlayer;
      const remaining = this.playerTimers[mover] - elapsed;
      if (remaining <= 0) {
        this.playerTimers[mover] = 0;
        const winner: PlayerId = mover === 'P1' ? 'P2' : 'P1';
        this.state = { ...this.state, winner };
        this.wonByTimeout = true;
        this.stateHistory.push(this.state);
        this.timerHistory.push({ ...this.playerTimers });
        this.stopTimer();
        this.callbacks.onChange();
        return;
      }
      this.callbacks.onTimerTick();
    }, 100);
  }

  private stopTimer(): void {
    if (this.timerInterval !== null) {
      clearInterval(this.timerInterval);
      this.timerInterval = null;
    }
  }
}

/**
 * Mirror of the server's `deriveWinCondition` for local/pass-and-play
 * matches: read the winner's claimed towers off the GameState and report
 * the strongest reason (adjacent > 1+3+5 > deck-out fallback). Kept as a
 * module-local helper instead of a shared util because the server's
 * copy imports server-only types; duplicating ~20 lines keeps the
 * protocol / game / server / client boundaries clean.
 */
function deriveWinConditionFromState(
  state: GameState,
): GameSnapshot['winCondition'] {
  const winner = state.winner;
  if (winner !== 'P1' && winner !== 'P2') return null;
  const towers = state.lanes
    .filter((l) => l.owner === winner)
    .map((l) => l.id)
    .sort((a, b) => a - b);
  const set = new Set(towers);
  for (const pair of [
    [1, 2],
    [2, 3],
    [3, 4],
    [4, 5],
  ]) {
    if (set.has(pair[0]) && set.has(pair[1])) {
      return { kind: 'adjacent', towers: pair };
    }
  }
  if (set.has(1) && set.has(3) && set.has(5)) {
    return { kind: 'odds', towers: [1, 3, 5] };
  }
  return { kind: 'deck-out', towers };
}
