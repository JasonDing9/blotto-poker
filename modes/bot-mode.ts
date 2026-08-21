import { applyMove, applyDraw, applyMulligan, createNewGame } from '../game/engine.ts';
import { VARIANT_RULES } from '../game/variants/index.ts';
import { applyClaim, canClaimTower } from '../game/claim.ts';
import { applyStartingMulligan } from '../game/starting-mulligan.ts';
import type { Card, GameState, GameVariant, PlayerId } from '../game/types.ts';
import type { Intent, MatchPhase, PhaseSeatState } from '../protocol/types.ts';
import { MULLIGAN_WINDOW_MS } from '../protocol/types.ts';
import type {
  GameMode,
  GameModeCallbacks,
  GameSnapshot,
  TimeControl,
} from './game-mode.ts';
import { BotWorkerClient } from '../bot/worker-client.ts';
import type { BotDifficulty } from '../bot/types.ts';
import { shouldBotMulligan } from '../bot/mulligan.ts';
import { HIDDEN_PLACEHOLDER } from '../protocol/filter.ts';
import { getCachedUser, onAuthChange } from '../ui/auth-client.ts';
import { avatarSpecFor } from '../ui/avatar.ts';

/** Minimum perceived "thinking" time before the bot's move actually lands.
 *  Without this floor, easy-difficulty moves resolve in a handful of
 *  milliseconds, which feels jarring — players miss what the bot did and
 *  the animation flashes by before they can read it. */
const MIN_THINK_MS = 450;

/** Hard ceiling on perceived thinking time for a single bot decision. The
 *  bot's own compute budget is much shorter than this — the cap is here so
 *  that if a worker stalls (e.g. scheduling jank on a slow phone), the
 *  game doesn't appear frozen. */
const MAX_THINK_MS = 30000;

const HUMAN_SEAT: PlayerId = 'P1';
const BOT_SEAT: PlayerId = 'P2';

/**
 * Single-player implementation of {@link GameMode}: the human plays P1
 * locally, an in-browser bot plays P2.
 *
 * The mode keeps an authoritative *full-info* state internally (so the
 * bot can read the deck order and won't be lobotomized by client-side
 * filtering), and exposes a partially-redacted view through `getSnapshot`
 * — the bot's hand is hidden from the renderer so the human can't peek
 * at what the bot is holding (which would defeat the mulligan mechanic
 * entirely, among other things).
 *
 * Because the snapshot is filtered, the orchestrator's optimistic
 * "compute next state from snapshot.state" produces a state with
 * sentinel placeholders in the bot's hand. `commit()` therefore ignores
 * the orchestrator's nextState and re-applies the intent against the
 * full internal state, exactly the way `OnlineGameMode` defers to the
 * server's authoritative broadcast.
 *
 * The match server never sees these games. They cost the host nothing.
 */
export class BotGameMode implements GameMode {
  /** Authoritative full-info state. The bot reads this when deciding;
   *  `getSnapshot()` returns a filtered projection of it. */
  private fullState: GameState;
  /** History of *filtered* states, suitable for the renderer's history
   *  panel and replay scrubbing. We persist the redaction so a player
   *  can't glean opponent hand info by navigating backward. */
  private stateHistory: GameState[];
  /** Parallel history of full-info states. Used internally if we need
   *  to recompute from a past position; the renderer never sees this. */
  private fullStateHistory: GameState[];
  private timerHistory: Record<PlayerId, number>[];
  private playerTimers: Record<PlayerId, number>;
  private turnStartTime: number;
  private timerInterval: ReturnType<typeof setInterval> | null;
  private timeControl: TimeControl;
  private wonByTimeout: boolean;
  private frozen: boolean;
  private disposed: boolean;
  private readonly callbacks: GameModeCallbacks;
  private readonly difficulty: BotDifficulty;
  private readonly mulliganEnabled: boolean;
  private readonly worker: BotWorkerClient;
  private lastBotEval: { rootValue: number; iterations: number } | null = { rootValue: 0, iterations: 0 };
  private evalHistory: Array<{ rootValue: number; iterations: number } | null> = [null];
  private preMulliganHands: Record<PlayerId, readonly import('../game/types.ts').Card[]> | null = null;
  /** Pre-mulligan "as dealt" state, synthesised once at mulligan close
   *  by swapping {@link preMulliganHands} into the post-mulligan state.
   *  See {@link GameSnapshot.dealState} for the full contract. `null`
   *  when no mulligan happened. */
  private dealState: GameState | null = null;
  private botThinkingLong = false;
  private thinkingLongTimer: ReturnType<typeof setTimeout> | null = null;
  /** Monotonic id incremented every reset(); pending bot decisions check it
   *  on completion so a stale reply from the worker can't clobber a fresh
   *  game. */
  private generation = 0;

  // ── Pre-deal lifecycle ──
  private matchPhase: MatchPhase;
  private phaseState: Record<PlayerId, PhaseSeatState>;
  private mulliganDeadline: number | null = null;
  private mulliganTimer: ReturnType<typeof setTimeout> | null = null;
  /** Cache of the bot's mulligan choice so a re-render doesn't re-roll the
   *  decision (which would let the human discover bot's hand quality by
   *  observing decision flips). */
  private botMulliganDecision: 'accept' | 'decline' | null = null;

  /** Seat-assignment policy: who moves first. `random` rolls per game,
   *  `human` always gives P1 the first turn, `bot` always gives P2. */
  private readonly firstMover: 'random' | 'human' | 'bot';
  /** Rule variant for this match. Fixed at construction; `reset()` reuses
   *  it (re-rolling variant mid-session would invalidate the bot's
   *  ISMCTS prior and confuse the player). */
  private readonly variant: GameVariant;
  /** Unsubscribe for the auth listener. We build the human's player-bar
   *  profile from the cached `/api/me` result, which may not have resolved
   *  yet when the game mounts (bot games start instantly, before the boot
   *  fetch lands). While it's pending the bar shows a default token hashed
   *  from the synthetic `local-human` id; when auth resolves we re-render so
   *  the "You" avatar snaps to the user's real suit/color. `null` once the
   *  user is already known at construction, or after we've unsubscribed. */
  private authUnsub: (() => void) | null = null;

  constructor(
    callbacks: GameModeCallbacks,
    opts: {
      timeControl: TimeControl;
      difficulty: BotDifficulty;
      mulligan?: boolean;
      first?: 'random' | 'human' | 'bot';
      variant?: GameVariant;
    },
  ) {
    this.callbacks = callbacks;
    this.timeControl = opts.timeControl;
    this.difficulty = opts.difficulty;
    this.mulliganEnabled = opts.mulligan ?? true;
    this.firstMover = opts.first ?? 'random';
    this.variant = opts.variant ?? 'classic';
    this.worker = new BotWorkerClient();

    const startingPlayer = this.pickStartingPlayer();
    this.fullState = createNewGame(
      {
        startingHandSize: VARIANT_RULES[this.variant].startingHandSize,
        lanes: 5,
        variant: this.variant,
      },
      startingPlayer,
    );
    const filtered = filterBotState(this.fullState);
    this.stateHistory = [filtered];
    this.fullStateHistory = [this.fullState];
    this.playerTimers = this.timeControl
      ? { P1: this.timeControl.totalMs, P2: this.timeControl.totalMs }
      : { P1: 0, P2: 0 };
    this.timerHistory = [{ ...this.playerTimers }];
    this.turnStartTime = Date.now();
    this.timerInterval = null;
    this.wonByTimeout = false;
    this.frozen = false;
    this.disposed = false;

    // Pre-deal lifecycle: mirrors online play so the same UI components
    // and the same mental model apply. The bot is always implicitly
    // ready (no "waiting for opponent" suspense), but we still gate
    // the deal reveal behind the human's ready click. That gives the
    // human a moment to mentally prepare before their hand is shown
    // and the mulligan timer starts ticking.
    this.matchPhase = 'awaiting_ready';
    this.phaseState = {
      P1: { ready: false, mulligan: null },
      P2: { ready: true, mulligan: null },
    };

    // If `/api/me` hasn't resolved yet, the human's avatar in the player bar
    // would render as the wrong default until the next snapshot. Re-render
    // once auth lands so it corrects itself without waiting for a game event
    // (e.g. the "I'm ready" click). Only needed while the user is unknown.
    if (getCachedUser() === undefined) {
      this.authUnsub = onAuthChange(() => {
        this.authUnsub?.();
        this.authUnsub = null;
        if (!this.disposed) this.callbacks.onChange();
      });
    }
  }

  getSnapshot(): GameSnapshot {
    // Once the game ends there's no information left to protect — the
    // human is now reviewing a finished match and seeing the bot's old
    // hand at each historical position is *correct* (and matches what
    // the engine reveals via the move log on the right). While the
    // game is live we still serve the filtered projection so scrubbing
    // backward can't leak the bot's *current* hand by showing past
    // positions where the bot still held cards it hasn't played yet.
    const gameOver = !!this.fullState.winner;
    const live = gameOver
      ? this.fullState
      : filterBotState(this.fullState, {
          hidePlayerHand: this.matchPhase === 'awaiting_ready',
        });
    const history = gameOver ? this.fullStateHistory : this.stateHistory;
    return {
      state: live,
      stateHistory: history,
      timerHistory: this.timerHistory,
      playerTimers: this.playerTimers,
      turnStartTime: this.turnStartTime,
      timeControl: this.timeControl,
      wonByTimeout: this.wonByTimeout,
      resultKind: this.deriveResultKind(),
      winCondition: this.wonByTimeout ? null : deriveWinConditionFromState(this.fullState),
      clockRunning:
        this.matchPhase === 'playing' &&
        !!this.timeControl &&
        !this.fullState.winner &&
        !this.frozen,
      opponentDisconnectedAt: null,
      playerProfiles: this.buildPlayerProfiles(),
      seatFilled: { P1: true, P2: true },
      chat: [],
      rated: false,
      ratingChanges: null,
      matchPhase: this.matchPhase,
      phaseState: this.phaseState,
      mulliganDeadline: this.mulliganDeadline,
      rematchOfferBy: null,
      rematchDeclined: false,
      botEval: this.lastBotEval,
      botThinkingLong: this.botThinkingLong,
      evalHistory: this.evalHistory,
      preMulliganHands: this.preMulliganHands,
      dealState: this.dealState,
    };
  }

  /** Synthesize player-bar profiles so the bars read "You" / "Bot
   *  (Hard)" instead of the bare seat ids "P1" / "P2" the renderer
   *  falls back to when a profile is missing. We use synthetic stable
   *  user-ids so the renderer's avatar/initial logic produces a stable
   *  letter rather than the seat number. The rating fields are zeroed
   *  out and the renderer handles "no rating" by collapsing the row. */
  private buildPlayerProfiles(): GameSnapshot['playerProfiles'] {
    // If the human is signed in, reuse their real avatar (suit + color) so the
    // in-game "You" token matches their header/profile avatar. We keep the
    // synthetic 'local-human' id + "You" label, and just pin the avatar via a
    // concrete spec so it resolves identically regardless of the seed.
    const user = getCachedUser();
    const humanAvatar = user ? avatarSpecFor(user.id, user.avatarUrl) : null;
    return {
      P1: {
        userId: 'local-human',
        username: 'You',
        avatarUrl: humanAvatar,
        // Marking RD as "provisional-ish" (>110) makes the renderer hide
        // the rating digit; we don't want a rating displayed for a
        // local solo session.
        rating: 0,
        rd: 999,
        gamesPlayed: 0,
      },
      P2: {
        userId: `bot-${this.difficulty}`,
        username: this.botDisplayName(),
        // Reserved bot graphite token: "α" for AlphaBlotto, difficulty initial
        // (E/M/H) for the heuristic bots, so bots read as machines, distinct
        // from any human's colorful suit token.
        avatarUrl: `bot:${this.difficulty === 'expert' ? 'α' : this.difficulty.charAt(0).toUpperCase()}`,
        rating: 0,
        rd: 999,
        gamesPlayed: 0,
      },
    };
  }

  private botDisplayName(): string {
    switch (this.difficulty) {
      case 'easy':
        return 'Bot · Easy';
      case 'medium':
        return 'Bot · Medium';
      case 'hard':
        return 'Bot · Hard';
      case 'expert':
        return 'AlphaBlotto';
    }
  }

  private deriveResultKind(): GameSnapshot['resultKind'] {
    if (!this.fullState.winner) return null;
    if (this.wonByTimeout) return 'timeout';
    return 'regulation';
  }

  /** The renderer always shows the human as the local player so the hand,
   *  controls, and "your turn" copy stay anchored at the bottom of the
   *  screen regardless of whose turn it actually is. */
  getLocalPlayer(): PlayerId {
    return HUMAN_SEAT;
  }

  /**
   * The orchestrator's `nextState` argument was computed off the filtered
   * snapshot, so it has sentinel placeholders where the bot's hand and
   * the deck used to be. We re-apply the intent against the authoritative
   * full-info state to avoid corrupting our own bookkeeping — exactly the
   * pattern OnlineGameMode uses (it ignores the optimistic state and
   * waits for the server's authoritative broadcast).
   */
  commit(_next: GameState, intent: Intent): void {
    if (this.fullState.winner) return;
    let nextFull: GameState;
    try {
      nextFull = applyIntent(this.fullState, this.fullState.currentPlayer, intent);
    } catch (err) {
      console.error('[bot-mode] failed to re-apply human intent', err);
      return;
    }

    if (this.timeControl && this.matchPhase === 'playing') {
      const elapsed = Date.now() - this.turnStartTime;
      const mover = this.fullState.currentPlayer;
      const turnEnding = nextFull.currentPlayer !== this.fullState.currentPlayer;
      const increment = turnEnding ? this.timeControl.incrementMs : 0;
      this.playerTimers[mover] = Math.max(
        0,
        this.playerTimers[mover] - elapsed + increment,
      );
      this.turnStartTime = Date.now();
    }
    this.fullState = nextFull;
    this.fullStateHistory.push(nextFull);
    this.stateHistory.push(filterBotState(nextFull));
    this.evalHistory.push(this.lastBotEval);
    this.timerHistory.push({ ...this.playerTimers });
    if (nextFull.winner) this.stopTimer();
    this.callbacks.onChange();

    if (!this.fullState.winner && this.fullState.currentPlayer === BOT_SEAT) {
      void this.scheduleBotTurn();
    }
  }

  reset(opts: { timeControl: TimeControl }): void {
    this.stopTimer();
    this.clearMulliganTimer();
    this.frozen = false;
    this.wonByTimeout = false;
    this.timeControl = opts.timeControl;
    this.generation += 1;
    this.botMulliganDecision = null;
    this.preMulliganHands = null;
    this.dealState = null;
    // Drop the worker's persistent ISMCTS tree — its priors are about
    // the *prior* game's positions, not a fresh deal. The session also
    // auto-resets on moveLog regression, but being explicit here makes
    // the lifecycle obvious.
    this.worker.reset();

    const startingPlayer = this.pickStartingPlayer();
    // Hand size is variant-driven (registry uses 4, classic uses 5)
    // so the engineering buffer matches the variant's intended balance.
    this.fullState = createNewGame(
      {
        startingHandSize: VARIANT_RULES[this.variant].startingHandSize,
        lanes: 5,
        variant: this.variant,
      },
      startingPlayer,
    );
    this.fullStateHistory = [this.fullState];
    this.stateHistory = [filterBotState(this.fullState)];
    this.playerTimers = this.timeControl
      ? { P1: this.timeControl.totalMs, P2: this.timeControl.totalMs }
      : { P1: 0, P2: 0 };
    this.timerHistory = [{ ...this.playerTimers }];
    this.turnStartTime = Date.now();

    this.matchPhase = 'awaiting_ready';
    this.phaseState = {
      P1: { ready: false, mulligan: null },
      P2: { ready: true, mulligan: null },
    };
    this.callbacks.onChange();
  }

  resign(seat: PlayerId): void {
    if (this.fullState.winner) return;
    if (this.fullState.moveLog.length === 0 && this.matchPhase === 'playing') return;
    const winner: PlayerId = seat === 'P1' ? 'P2' : 'P1';
    const next: GameState = { ...this.fullState, winner };
    this.fullState = next;
    this.fullStateHistory.push(next);
    this.stateHistory.push(filterBotState(next));
    this.evalHistory.push(this.lastBotEval);
    this.timerHistory.push({ ...this.playerTimers });
    this.stopTimer();
    this.clearMulliganTimer();
    this.callbacks.onChange();
  }

  claimVictory(): void {
    // No network in a bot match — there is nothing to claim against.
  }

  sendChat(_text: string): boolean {
    return false;
  }

  sendReady(ready: boolean = true): void {
    if (this.matchPhase !== 'awaiting_ready') return;
    this.phaseState = {
      ...this.phaseState,
      P1: { ready, mulligan: null },
    };
    this.callbacks.onChange();
    if (!ready) return;
    // Both seats ready (the bot is always ready in solo play). Advance
    // the lifecycle: open the mulligan window if enabled, otherwise
    // start the game directly.
    if (this.mulliganEnabled) {
      this.matchPhase = 'mulligan_window';
      this.phaseState = {
        P1: { ready: true, mulligan: 'pending' },
        P2: { ready: true, mulligan: 'pending' },
      };
      this.openBotMulliganWindow();
      this.callbacks.onChange();
    } else {
      this.startPlaying({ P1: false, P2: false });
    }
  }

  sendMulligan(accept: boolean): void {
    if (this.matchPhase !== 'mulligan_window') return;
    // Reveal both decisions atomically: the human's just-submitted choice
    // and the bot's pre-computed one. This matches the simultaneous
    // semantics online uses (server holds both until both arrive).
    this.phaseState = {
      P1: { ready: true, mulligan: accept ? 'accept' : 'decline' },
      P2: { ready: true, mulligan: this.botMulliganDecision ?? 'decline' },
    };
    this.callbacks.onChange();
    this.closeMulliganWindow();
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
    this.disposed = true;
    this.authUnsub?.();
    this.authUnsub = null;
    this.stopTimer();
    this.clearMulliganTimer();
    this.worker.dispose();
  }

  private openBotMulliganWindow(): void {
    // Human gets the standard deadline; we still set a hard ceiling so an
    // abandoned tab doesn't sit in the mulligan phase forever.
    this.mulliganDeadline = Date.now() + MULLIGAN_WINDOW_MS;
    // Pre-compute the bot's decision but DON'T expose it via phaseState
    // yet — revealing it before the human submits would let the player
    // gauge whether the bot likes its hand and react accordingly.
    // Online play hides this via simultaneous server-side decisions; we
    // emulate the same by holding the decision in `botMulliganDecision`
    // until the human also commits.
    if (this.difficulty === 'expert') {
      this.botMulliganDecision = null;
      void this.computeExpertMulligan();
    } else {
      this.botMulliganDecision = shouldBotMulligan(
        this.fullState.players[BOT_SEAT].hand,
        this.difficulty,
      )
        ? 'accept'
        : 'decline';
    }
    this.phaseState = {
      ...this.phaseState,
      P2: { ready: true, mulligan: 'pending' },
    };
    this.clearMulliganTimer();
    this.mulliganTimer = setTimeout(
      () => {
        if (this.matchPhase !== 'mulligan_window') return;
        // Window expired with no human decision — auto-decline P1 and
        // reveal P2's pre-computed choice as we close.
        this.phaseState = {
          P1: {
            ready: true,
            mulligan:
              this.phaseState.P1.mulligan === 'accept' ? 'accept' : 'decline',
          },
          P2: {
            ready: true,
            mulligan: this.botMulliganDecision ?? 'decline',
          },
        };
        this.closeMulliganWindow();
      },
      MULLIGAN_WINDOW_MS + 50,
    );
  }

  private closeMulliganWindow(): void {
    this.clearMulliganTimer();
    this.mulliganDeadline = null;

    const decisions: Record<PlayerId, boolean> = {
      P1: this.phaseState.P1.mulligan === 'accept',
      P2: this.phaseState.P2.mulligan === 'accept',
    };

    if (decisions.P1 || decisions.P2) {
      this.preMulliganHands = {
        P1: [...this.fullState.players.P1.hand],
        P2: [...this.fullState.players.P2.hand],
      };
      this.fullState = applyMulliganLocally(this.fullState, decisions);
      // Synthesize the pre-mulligan "as dealt" view by swapping the
      // original hands back into a copy of the post-mulligan state.
      // Lanes / face-up / deck-size are identical between pre and
      // post (mulligan only reshuffles inside the deck), so the only
      // change is the players' hands. The renderer uses this for the
      // deal row's card display and the viewingIndex === -1 navigation
      // target so the user can scrub back to "what was actually dealt".
      this.dealState = {
        ...this.fullState,
        players: {
          P1: {
            ...this.fullState.players.P1,
            hand: [...this.preMulliganHands.P1],
          },
          P2: {
            ...this.fullState.players.P2,
            hand: [...this.preMulliganHands.P2],
          },
        },
      };
    } else {
      this.preMulliganHands = null;
      this.dealState = null;
    }
    this.startPlaying(decisions);
  }

  /** Final transition into the live game. Resets history baseline (so
   *  the post-mulligan deal is the new "move zero" the renderer can
   *  navigate back to) and arms the timer / first-mover bot turn. */
  private startPlaying(mulliganDecisions: Record<PlayerId, boolean>): void {
    this.matchPhase = 'playing';
    this.phaseState = {
      P1: { ready: true, mulligan: mulliganDecisions.P1 ? 'accept' : 'decline' },
      P2: { ready: true, mulligan: mulliganDecisions.P2 ? 'accept' : 'decline' },
    };
    this.fullStateHistory = [this.fullState];
    this.stateHistory = [filterBotState(this.fullState)];
    this.evalHistory = [null];
    this.timerHistory = [{ ...this.playerTimers }];
    this.turnStartTime = Date.now();
    if (this.timeControl) this.startTimer();
    this.callbacks.onChange();

    if (this.fullState.currentPlayer === BOT_SEAT && !this.fullState.winner) {
      void this.scheduleBotTurn();
    }
  }

  private mulliganNn: { evaluate: (state: any, seat: any, known: any, moves: any) => { value: number } } | null = null;

  private async computeExpertMulligan(): Promise<void> {
    try {
      if (!this.mulliganNn) {
        const { loadFromJson } = await import('../bot/nn-eval.ts');
        const resp = await fetch('/models/gen3/weights.json');
        const text = await resp.text();
        this.mulliganNn = loadFromJson(text);
      }
      // Raw NN value head (single forward pass, instant).
      // Threshold 0.087 = median hand value for gen3 model → ~50% mulligan rate.
      const { value } = this.mulliganNn.evaluate(this.fullState, BOT_SEAT, [], null);
      this.botMulliganDecision = value < 0.087 ? 'accept' : 'decline';
    } catch {
      this.botMulliganDecision = 'decline';
    }
  }

  private clearMulliganTimer(): void {
    if (this.mulliganTimer !== null) {
      clearTimeout(this.mulliganTimer);
      this.mulliganTimer = null;
    }
  }

  private pickStartingPlayer(): PlayerId {
    if (this.firstMover === 'human') return HUMAN_SEAT;
    if (this.firstMover === 'bot') return BOT_SEAT;
    return Math.random() < 0.5 ? HUMAN_SEAT : BOT_SEAT;
  }

  private async scheduleBotTurn(): Promise<void> {
    const myGen = this.generation;
    if (this.disposed || this.fullState.winner) return;
    if (this.matchPhase !== 'playing') return;
    if (this.fullState.currentPlayer !== BOT_SEAT) return;

    try {
      // Hand the worker the bot's current clock + increment so it can size
      // its own budget proportionally (`bot/budget.ts`). Untimed games
      // pass `undefined`, which falls back to the difficulty preset's
      // static budget — capped to keep the bot from thinking forever.
      const decisionCtx = this.timeControl
        ? {
            clockMs: Math.max(0, this.playerTimers[BOT_SEAT]),
            incrementMs: this.timeControl.incrementMs,
          }
        : {};
      // Show "taking extra time" message if bot exceeds its normal budget
      this.botThinkingLong = false;
      this.thinkingLongTimer = setTimeout(() => {
        this.botThinkingLong = true;
        this.callbacks.onChange();
      }, 11000);

      const decision = await raceWithTimeout(
        this.worker.decide(this.fullState, BOT_SEAT, this.difficulty, decisionCtx),
        MAX_THINK_MS,
      );

      if (this.thinkingLongTimer) {
        clearTimeout(this.thinkingLongTimer);
        this.thinkingLongTimer = null;
      }
      this.botThinkingLong = false;

      await sleep(MIN_THINK_MS);

      if (this.disposed || this.generation !== myGen) return;
      if (this.fullState.winner || this.fullState.currentPlayer !== BOT_SEAT) return;
      if (this.matchPhase !== 'playing') return;

      if (decision.iterations != null && decision.rootValue != null && decision.iterations > 3000) {
        this.lastBotEval = { rootValue: decision.rootValue, iterations: decision.iterations };
      }

      // The bot's decision was computed against the full-info state and we
      // hand-apply it here (rather than going through the orchestrator's
      // optimistic-compute path), so we install the result directly.
      this.applyBotDecision(decision.intent);
    } catch (err) {
      if (this.disposed || this.generation !== myGen) return;
      console.error('[bot] decision failed, falling back', err);
      const fallback = pickAnyLegalIntent(this.fullState);
      if (fallback) {
        this.applyBotDecision(fallback);
      }
    }
  }

  private applyBotDecision(intent: Intent): void {
    let nextFull: GameState;
    try {
      nextFull = applyIntent(this.fullState, BOT_SEAT, intent);
    } catch (err) {
      // The bot's chosen intent failed engine validation. Most likely
      // causes: heuristic / search picked a `mid-mulligan` after
      // already mulliganing this turn, or a stale claim that no longer
      // satisfies `canClaimTower`. Don't leave the game stuck — fall
      // through to `pickAnyLegalIntent` which guarantees a legal play
      // / draw / pass-equivalent move. This makes the bot resilient
      // to any future heuristic drift vs engine rules.
      console.error('[bot] failed to apply own decision, falling back to a guaranteed-legal intent', err);
      const fallback = pickAnyLegalIntent(this.fullState);
      if (!fallback) {
        console.error('[bot] no legal intent available either — bot is stuck, awaiting game-end check');
        return;
      }
      try {
        nextFull = applyIntent(this.fullState, BOT_SEAT, fallback);
      } catch (fallbackErr) {
        console.error('[bot] fallback intent also failed (this should be impossible)', fallbackErr);
        return;
      }
    }
    if (this.timeControl && this.matchPhase === 'playing') {
      const elapsed = Date.now() - this.turnStartTime;
      const turnEnding = nextFull.currentPlayer !== this.fullState.currentPlayer;
      const increment = turnEnding ? this.timeControl.incrementMs : 0;
      this.playerTimers[BOT_SEAT] = Math.max(
        0,
        this.playerTimers[BOT_SEAT] - elapsed + increment,
      );
      this.turnStartTime = Date.now();
    }
    this.fullState = nextFull;
    this.fullStateHistory.push(nextFull);
    this.stateHistory.push(filterBotState(nextFull));
    this.evalHistory.push(this.lastBotEval);
    this.timerHistory.push({ ...this.playerTimers });
    if (nextFull.winner) this.stopTimer();
    this.callbacks.onChange();

    if (!this.fullState.winner && this.fullState.currentPlayer === BOT_SEAT) {
      void this.scheduleBotTurn();
    }
  }

  private startTimer(): void {
    this.stopTimer();
    this.turnStartTime = Date.now();
    this.timerInterval = setInterval(() => {
      if (this.frozen || this.fullState.winner) return;
      if (this.matchPhase !== 'playing') return;
      const elapsed = Date.now() - this.turnStartTime;
      const mover = this.fullState.currentPlayer;
      const remaining = this.playerTimers[mover] - elapsed;
      if (remaining <= 0) {
        this.playerTimers[mover] = 0;
        const winner: PlayerId = mover === 'P1' ? 'P2' : 'P1';
        this.fullState = { ...this.fullState, winner };
        this.wonByTimeout = true;
        this.fullStateHistory.push(this.fullState);
        this.stateHistory.push(filterBotState(this.fullState));
        this.evalHistory.push(this.lastBotEval);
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

/** Sentinel placeholder card used to redact the bot's hand in the
 *  snapshot. We re-use the canonical sentinel from `protocol/filter.ts`
 *  (`rank: 0`, structurally invalid) so it can never collide with a real
 *  card the bot might actually hold — in particular the real 2♠, which
 *  caused a visible "all hidden cards become 2♠" bug as soon as the bot
 *  grabbed the face-up 2♠. The renderer detects placeholders via
 *  `isPlaceholderCard` and draws a card back. */
const HIDDEN_CARD: Card = HIDDEN_PLACEHOLDER;

/** Build the renderer-facing projection of the bot match state.
 *
 *  We always hide the bot's hand (so the human can't peek at it during
 *  the mulligan window or while playing), but we DON'T hide the deck —
 *  the orchestrator's deck-peek animation reads `state.deck[0]` to flip
 *  the next face-up after a face-up draw, and we want that animation to
 *  work the same way it does in pass-and-play. There is no security
 *  boundary to maintain in single-player; the bot's hand is hidden
 *  purely as a game-mechanic concern.
 *
 *  During the `awaiting_ready` phase we additionally hide the *human's*
 *  hand so the deal isn't revealed until the player commits to playing
 *  the round — same UX as online play. This stops a player from peeking
 *  at their hand and bailing out of the match before the cards are
 *  "locked in."
 */
function filterBotState(
  state: GameState,
  opts: { hidePlayerHand?: boolean } = {},
): GameState {
  const oppRevealed = state.revealedToOpponent?.[BOT_SEAT] ?? [];
  const oppRevealedKeys = new Set(
    oppRevealed.map((c) => `${c.suit}-${c.rank}`),
  );
  return {
    ...state,
    players: {
      P1: opts.hidePlayerHand
        ? {
            id: HUMAN_SEAT,
            hand: state.players[HUMAN_SEAT].hand.map(() => ({ ...HIDDEN_CARD })),
          }
        : state.players[HUMAN_SEAT],
      P2: {
        id: BOT_SEAT,
        hand: state.players[BOT_SEAT].hand.map((c) =>
          oppRevealedKeys.has(`${c.suit}-${c.rank}`) ? { ...c } : { ...HIDDEN_CARD },
        ),
      },
    },
  };
}

/** Pure local mulligan: thin wrapper around `applyStartingMulligan` so
 *  the bot match plays out the same way an online match would (server's
 *  `applyMulligan` in server/match.ts produces identical state
 *  evolution). The face-up cards stay as-is — they're part of the open
 *  information from the start of the match. Kept as a named wrapper
 *  for grep-discoverability ("applyMulliganLocally" appears in the
 *  bot-mode call sites verbatim). */
function applyMulliganLocally(
  state: GameState,
  decisions: Record<PlayerId, boolean>,
): GameState {
  return applyStartingMulligan(state, decisions);
}

function applyIntent(state: GameState, seat: PlayerId, intent: Intent): GameState {
  switch (intent.type) {
    case 'play':
      return applyMove(state, {
        player: seat,
        cardIndexInHand: intent.cardIndexInHand,
        laneId: intent.laneId,
      });
    case 'draw':
      // Plumb the optional `slot` through so multi-faceup pool draws
      // route correctly. Undefined `slot` (bot pick / legacy callers)
      // is handled by the engine — it defaults to slot 0.
      return applyDraw(state, {
        player: seat,
        source: intent.source,
        ...(intent.source === 'faceUp' && intent.slot !== undefined
          ? { slot: intent.slot }
          : {}),
      });
    case 'claim': {
      const result = canClaimTower(state, seat, intent.laneId);
      if (!result.canClaim) {
        throw new Error(`claim on lane ${intent.laneId} no longer legal`);
      }
      return applyClaim(state, {
        player: seat,
        laneId: intent.laneId,
        cardsToReveal: result.cardsToReveal,
        claimCategory: intent.claimCategory,
      });
    }
    case 'mid-mulligan':
      // Engine validates budget / variant / phase / one-per-turn cap;
      // bot mode just routes the intent through. Used by both the
      // human-clicked in-game mulligan button and the bot's heuristic /
      // ISMCTS when it picks `{kind: 'mulligan'}` in the category-registry
      // variant (where mulligansLeft > 0).
      return applyMulligan(state, { player: seat });
    default:
      throw new Error(`bot mode does not handle intent ${intent.type}`);
  }
}

function pickAnyLegalIntent(state: GameState): Intent | null {
  if (state.phase === 'play') {
    const hand = state.players[BOT_SEAT].hand;
    for (let i = 0; i < hand.length; i++) {
      for (const lane of state.lanes) {
        if (lane.owner !== 'None') continue;
        if (lane.sides[BOT_SEAT].cards.length >= 5) continue;
        return { type: 'play', cardIndexInHand: i, laneId: lane.id };
      }
    }
  } else if (state.phase === 'draw') {
    if (state.deck.length > 0) return { type: 'draw', source: 'deck' };
    if (state.faceUpCard) return { type: 'draw', source: 'faceUp' };
  }
  return null;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function raceWithTimeout<T>(p: Promise<T>, ms: number): Promise<T> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('bot decision timed out')), ms);
    p.then(
      (v) => {
        clearTimeout(timer);
        resolve(v);
      },
      (err) => {
        clearTimeout(timer);
        reject(err);
      },
    );
  });
}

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
