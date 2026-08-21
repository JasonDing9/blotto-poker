import { applyMove, applyDraw, applyMulligan } from './game/engine.ts';
import { rulesFor } from './game/variants/index.ts';
import { canClaimTower, applyClaim } from './game/claim.ts';
import { sortTowerSide } from './game/sort.ts';
import type { GameState, Card, GameVariant, HandCategory, PlayerId, MoveLogEntry } from './game/types.ts';
import { isPlayerLogEntry } from './game/types.ts';
import {
  createCardEl,
  createCardBackEl,
  setFourColorEnabled,
  getFourColorEnabled,
} from './ui/cards.ts';
import { renderHistory, REGISTRY_LABELS } from './ui/history.ts';
import {
  renderSettingsModal,
  renderStartingMulliganPrompt,
  renderTransitionScreen,
} from './ui/settings.ts';
import { renderDeckOverviewPanel } from './ui/overlay.ts';
import {
  flyCard,
  rectOf,
  cardKey,
  snapshotRectsByKey,
  flipMove,
  flipFromBeforeRects,
  spreadHandForDraw,
  ensureRectsVisible,
  flipDeckTopToFaceUp,
  setAnimationsEnabled,
  getAnimationsEnabled,
  finishAllAnimations,
  TOWER_SORT_DURATION,
  TOWER_SORT_STAGGER,
  TOWER_SORT_INITIAL_DELAY,
  animateDealCascade,
  animateReturnToDeck,
  type DealTarget,
} from './ui/animation.ts';
import { LocalGameMode } from './modes/local-mode.ts';
import { OnlineGameMode } from './modes/online-mode.ts';
import { BotGameMode } from './modes/bot-mode.ts';
import type { BotDifficulty } from './bot/types.ts';
import type { GameMode, GameSnapshot, Selection, TimeControl } from './modes/game-mode.ts';
import type { Intent, PlayerProfileView } from './protocol/types.ts';
import {
  renderLobby,
  renderOnlineHeader,
  renderConnectionPlaceholder,
  getStoredToken,
  storeToken,
} from './lobby/lobby.ts';
import {
  renderBotConfigPage,
  parseBotPlayParams,
} from './lobby/bot-config.ts';
import { renderRulesPage } from './ui/rules.ts';
import { renderAboutPage } from './ui/about.ts';
import { renderLeaderboardPage } from './ui/leaderboard.ts';
import { applyAvatar } from './ui/avatar.ts';
import { renderProfilePage } from './ui/profile.ts';
import { renderReplayPage } from './ui/replay.ts';
import { renderSignupPage } from './ui/signup.ts';
import { renderAccountSettingsPage } from './ui/account-settings.ts';
import {
  maybeHandleAuthRedirect,
  mountAuthChip,
  refreshCurrentUser,
} from './ui/auth-client.ts';
import { renderClaimVictoryBanner } from './ui/claim-victory.ts';
import { renderGameOverBanner } from './ui/game-over-banner.ts';
import { renderChatPanel, resetChatState } from './ui/chat.ts';
import { renderPreDealOverlay } from './ui/pre-deal.ts';
import { showInlineToast } from './ui/flash-toast.ts';
import { renderAbortModal } from './ui/abort-modal.ts';
import { renderClaimModal } from './ui/claim-modal.ts';
import type { ResolveSeatResponse } from './protocol/types.ts';

const app = document.getElementById('app')!;

const ANIM_PREF_KEY = 'blotto:animations';
const FOUR_COLOR_PREF_KEY = 'blotto:four-color';

let activeHistoryKeyHandler: ((e: KeyboardEvent) => void) | null = null;

(function loadPrefs() {
  try {
    const stored = localStorage.getItem(ANIM_PREF_KEY);
    if (stored !== null) setAnimationsEnabled(stored !== 'false');
  } catch {
    /* ignore */
  }
  try {
    const stored = localStorage.getItem(FOUR_COLOR_PREF_KEY);
    setFourColorEnabled(stored === 'true');
  } catch {
    /* ignore */
  }
})();

// Prime the cached auth user once so the header chip renders with the
// right state on every page rather than flashing "Sign in" → "username".
void refreshCurrentUser();
// Handle post-magic-link redirect (?auth=ok|expired|error) before rendering
// anything that reads the auth state.
maybeHandleAuthRedirect();

// Global top-right auth chip. Lives in the static `<header>` in index.html
// (outside `#app`), so per-page renders that wipe `#app` don't disturb it.
// Mounted exactly once; it self-rerenders on auth-state changes.
const headerAuth = document.getElementById('header-auth');
if (headerAuth) mountAuthChip(headerAuth);

route();

/**
 * Top-level routing. Each *kind* of game has its own URL prefix so the
 * address bar always reflects what the user is actually doing:
 *
 *   /                — lobby (also `/lobby`, `/index.html`)
 *   /play            — online match. Canonical URL is `?match=CODE`
 *                      (no seat — server resolves identity → seat
 *                      via GET /api/match/:code/seat). Legacy
 *                      `?match=CODE&seat=P1|P2` URLs are still
 *                      honoured as a fast-path. Hitting `/play` bare
 *                      redirects to `/play/local` so old bookmarks
 *                      still find the pass-and-play board.
 *   /play/local      — pass-and-play (no params).
 *   /play/bot        — bot-game configuration page (difficulty, TC,
 *                      mulligan toggle).
 *   /play/bot/game   — actual bot match. Picks up `?bot=...&...` from
 *                      the config page; visiting it directly without
 *                      params bounces to `/play/bot`.
 *   /replay/:id      — finished-match viewer.
 *   /u/:username     — public profile.
 *   /settings        — account settings.
 *   /signup          — signup page.
 *   /rules           — how-to-play.
 */
function route() {
  const path = window.location.pathname;
  if (path === '/play') {
    void bootOnlinePlay();
  } else if (path === '/play/local') {
    const params = new URLSearchParams(window.location.search);
    const variantParam = params.get('variant');
    const variant: GameVariant =
      variantParam === 'category-registry' ? 'category-registry' : 'classic';
    bootGameApp({ kind: 'local', variant });
  } else if (path === '/play/bot') {
    renderBotConfigPage(app);
  } else if (path === '/play/bot/game') {
    void bootBotPlay();
  } else if (path === '/rules') {
    renderRulesPage(app);
  } else if (path === '/about') {
    renderAboutPage(app);
  } else if (path === '/leaderboard') {
    renderLeaderboardPage(app);
  } else if (path === '/signup') {
    void renderSignupPage(app);
  } else if (path === '/settings') {
    void renderAccountSettingsPage(app);
  } else if (path.startsWith('/u/')) {
    const username = decodeURIComponent(path.slice(3));
    if (username) void renderProfilePage(app, username);
    else renderLobby(app);
  } else if (path.startsWith('/replay/')) {
    const matchId = decodeURIComponent(path.slice('/replay/'.length));
    if (matchId) void renderReplayPage(app, matchId);
    else renderLobby(app);
  } else if (path === '/' || path === '/lobby' || path === '/index.html') {
    renderLobby(app);
  } else {
    renderLobby(app);
  }
}

/** Online match boot path. Canonical URL is `/play?match=CODE` —
 *  the server resolves which seat the requester is entitled to via
 *  `GET /api/match/:code/seat` (lichess-style identity-resolved
 *  routing). Legacy `/play?match=CODE&seat=P1|P2` URLs are still
 *  honoured: the `seat` param is treated as a hint that lets us skip
 *  the resolve roundtrip when we already have a stored token. Hitting
 *  `/play` with no `match` param falls back to pass-and-play so old
 *  bookmarks keep working. */
async function bootOnlinePlay() {
  const params = new URLSearchParams(window.location.search);
  const code = params.get('match');
  const seatHint = params.get('seat');

  if (!code) {
    // No match code — fall back to pass-and-play. Use `replace` so
    // the back button doesn't trap users on the bare `/play` URL.
    window.location.replace('/play/local');
    return;
  }

  // Legacy fast-path: if the URL still carries `seat=` AND we have a
  // matching token in sessionStorage, we can skip the resolve roundtrip
  // and connect directly. This keeps existing tabs working through a
  // page reload without changing the share URL behaviour.
  if (seatHint === 'P1' || seatHint === 'P2') {
    const cachedToken = getStoredToken(code);
    if (cachedToken) {
      const wsUrl = buildWsUrl(code, seatHint, cachedToken);
      bootGameApp({ kind: 'online', code, seat: seatHint, wsUrl });
      return;
    }
  }

  // Canonical path: ask the server who we are. The resolver checks
  // (1) logged-in identity match, (2) any token we hand it via the
  // `x-blotto-token` header, then (3) auto-joins as P2 if open, then
  // (4) returns spectator role if both seats are filled and we're
  // neither.
  const resolved = await resolveSeat(code);
  if (!resolved) {
    // Network failure or 404. Bounce to lobby with a soft fallback —
    // the lobby's auto-detect will surface a clearer error if we're
    // already in another match.
    window.location.replace('/');
    return;
  }
  if (resolved.role === 'spectator') {
    // Spectator placeholder: real read-only mode is a future feature.
    // For now, surface a clean refusal and send the user home so they
    // don't sit on a hung "connecting…" forever.
    alert(
      'This match is full and spectating isn\u2019t supported yet. ' +
        'You\u2019ll be sent back to the lobby.',
    );
    window.location.replace('/');
    return;
  }
  storeToken(code, resolved.token);
  const wsUrl = buildWsUrl(code, resolved.seat, resolved.token);
  bootGameApp({ kind: 'online', code, seat: resolved.seat, wsUrl });
}

/** Bot match boot path. `/play/bot/game?bot=...` carries everything we
 *  need; visiting it without a difficulty bounces back to the bot
 *  config page so users always start from a configured launch. */
async function bootBotPlay() {
  const params = new URLSearchParams(window.location.search);
  const botParam = params.get('bot');
  if (!botParam || !isBotDifficulty(botParam)) {
    window.location.replace('/play/bot');
    return;
  }
  const cfg = parseBotPlayParams(params);
  bootGameApp({
    kind: 'bot',
    difficulty: cfg.difficulty,
    timeControl: cfg.timeControl
      ? { totalMs: cfg.timeControl.totalMs, incrementMs: cfg.timeControl.incrementMs }
      : null,
    mulligan: cfg.mulligan,
    first: cfg.first,
    variant: cfg.variant,
  });
}

/** Look up the requester's seat in `code` via the canonical resolver
 *  endpoint. Returns the parsed `ResolveSeatResponse` on success and
 *  `null` on transport / 4xx errors so the boot path can soft-fall to
 *  the lobby. We forward any cached sessionStorage token via the
 *  `x-blotto-token` header so guests resuming an existing seat don't
 *  get bumped to spectator just because the server has no session
 *  identity for them. */
async function resolveSeat(code: string): Promise<ResolveSeatResponse | null> {
  const cached = getStoredToken(code);
  const headers: Record<string, string> = {};
  if (cached) headers['x-blotto-token'] = cached;
  try {
    const res = await fetch(`/api/match/${encodeURIComponent(code)}/seat`, {
      method: 'GET',
      headers,
    });
    if (!res.ok) return null;
    return (await res.json()) as ResolveSeatResponse;
  } catch {
    return null;
  }
}

function buildWsUrl(code: string, seat: string, token: string): string {
  const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
  const host = window.location.host;
  const params = new URLSearchParams({ match: code, seat, token });
  return `${proto}://${host}/ws?${params.toString()}`;
}

type BootOpts =
  | { kind: 'local'; variant?: GameVariant }
  | { kind: 'online'; code: string; seat: 'P1' | 'P2'; wsUrl: string }
  | {
      kind: 'bot';
      difficulty: BotDifficulty;
      timeControl: TimeControl;
      mulligan: boolean;
      first: 'random' | 'human' | 'bot';
      variant: GameVariant;
    };

function isBotDifficulty(value: string): value is BotDifficulty {
  return value === 'easy' || value === 'medium' || value === 'hard' || value === 'expert';
}

/**
 * The body of the game application. Owns the orchestrator-side view state
 * (selection, viewing index, modal flags) and forwards player intents into
 * a {@link GameMode} instance — local or online — that owns the engine
 * state, history, and clocks.
 */
function bootGameApp(opts: BootOpts) {
  let mode: GameMode;
  let onlineMode: OnlineGameMode | null = null;
  let localMode: LocalGameMode | null = null;
  /** Did the *local* user just click Abort? Used by the aborted-status
   *  listener to distinguish the "you aborted" flash from the "opponent
   *  aborted" one without needing a second server round-trip. Flipped to
   *  true in `handleAbortOrResign` and consumed on the status flip. */
  let didLocalAbort = false;
  /** Latched once the aborted-status modal has mounted so a duplicate
   *  status flip (e.g. the WS close arriving after the `match-aborted`
   *  message both call setStatus('aborted')) doesn't stack two backdrops. */
  let abortModalShown = false;
  /** Latched the moment the local seat clicks Abort/Resign. Stops the
   *  button from re-firing while we wait for the server round-trip and
   *  prevents the "click again" → second intent → "Match has been
   *  aborted" alert race that confused users. Reset isn't needed: a
   *  resolved abort/resign navigates away from the in-game DOM. */
  let abortInFlight = false;
  /** One-shot dismiss for the game-over banner. Flipped by the ×/Esc
   *  handler so the banner reopens on subsequent winners (e.g. after a
   *  rematch) but stays closed for the current game once the user has
   *  read it. Keyed by `stateHistory.length` so a reset naturally
   *  re-arms it. */
  let gameOverBannerDismissedAt: number | null = null;
  if (opts.kind === 'online') {
    onlineMode = new OnlineGameMode({
      callbacks: {
        onChange: () => doRender(),
        onTimerTick: () => updateTimerDisplay(),
        // Chat deltas don't touch the board state, so we re-render just
        // the chat panel in place instead of rebuilding the whole app
        // (which would blow away in-flight FLIP animations). The live
        // panel reads straight from `mode.getSnapshot().chat` so all we
        // need to do is detach + re-attach the single panel element.
        onChatChange: () => refreshChatPanel(),
        onErrorToast: (message) => {
          showInlineToast({
            headline: 'Server rejected the action',
            body: message,
            tone: 'warn',
          });
        },
      },
      wsUrl: opts.wsUrl,
      seat: opts.seat,
    });
    onlineMode.onRematchReady((info) => {
      try {
        sessionStorage.setItem(`blotto:token:${info.code}`, info.token);
      } catch {
        /* sessionStorage unavailable */
      }
      const url = `/play?match=${encodeURIComponent(info.code)}`;
      window.location.href = url;
    });
    onlineMode.onStatusChange((status) => {
      if (status === 'aborted') {
        // Either we aborted ourselves or the other seat did. Rather than
        // immediately whisking the user away from /play (the old behavior
        // set a flash and called `location.replace('/')` which left them
        // staring at an unexplained lobby), we hold them on the now-frozen
        // board with a modal that names what happened and gives a single
        // CTA to leave. They control when they navigate, which means they
        // actually read the explanation.
        if (abortModalShown) return;
        abortModalShown = true;
        renderAbortModal({
          by: didLocalAbort ? 'you' : 'opponent',
          onReturnToLobby: () => {
            // replace() rather than assign() so there's nothing to go back
            // to that would just show an empty board.
            window.location.replace('/');
          },
        });
        return;
      }
      doRender();
    });
    mode = onlineMode;
  } else if (opts.kind === 'bot') {
    mode = new BotGameMode(
      {
        onChange: () => doRender(),
        onTimerTick: () => updateTimerDisplay(),
      },
      {
        timeControl: opts.timeControl,
        difficulty: opts.difficulty,
        mulligan: opts.mulligan,
        first: opts.first,
        variant: opts.variant,
      },
    );
  } else {
    localMode = new LocalGameMode(
      {
        onChange: () => doRender(),
        onTimerTick: () => updateTimerDisplay(),
      },
      { variant: opts.variant },
    );
    mode = localMode;
  }

  let selection: Selection = { selectedCardIndex: null, selectedLaneId: null };
  /**
   * Currently-viewed point in the match history.
   *   - `null` = viewing live state (snap.state)
   *   - `-1`   = viewing the pre-mulligan "as dealt" state
   *              (snap.dealState; only valid when a starting mulligan
   *              happened, in which case dealState is non-null)
   *   - `i >= 0` = viewing snap.stateHistory[i]
   */
  let viewingIndex: number | null = null;
  const overlayRef = { open: false };
  let settingsOpen: 'new-game' | 'preferences' | null = null;
  let historyViewer: PlayerId =
    opts.kind === 'online' ? opts.seat : 'P1';
  /** Post-game freeze view: when `true`, the opponent's hand is shown
   *  in full (the default — useful for post-mortem review). When
   *  `false`, the renderer falls back to live-game redaction (only
   *  cards the opponent revealed via reveal-claims), letting the
   *  player re-examine what they actually saw mid-match. Toggled by
   *  the small "Show opponent hand" control that appears in the
   *  Moves panel header once the game ends. */
  let postGameRevealOpponentHand: boolean = true;
  let turnTransition: PlayerId | null = null;
  let prevLogLen = 0;
  let lastEvalPct = 50;
  let replayPerspective: PlayerId | null = null;
  let replayPromise: Promise<void> | null = null;
  let pendingNavigateTarget: number | null | undefined = undefined;
  /** Per-seat client-side hand display order. Each value is a list of
   *  `cardKey` strings whose union matches the current hand. Cards drawn
   *  during the game are appended at the right; played cards are dropped.
   *  This is purely a rendering concern — it never reaches the engine, the
   *  server, or the move log. Pass-and-play tracks both seats; online play
   *  only ever touches its own seat. */
  const handDisplayOrders: Record<PlayerId, string[] | null> = { P1: null, P2: null };
  /** Index into `state.moveLog` up to which we've already painted (and, for
   *  online play, animated) opponent moves. `-1` is a sentinel that means
   *  "haven't rendered yet"; it gets set to the live moveLog length on the
   *  first render so we don't replay history as a flurry of animations. */
  let prevAnimMoveLogLen = -1;
  /** Tracks the matchPhase + per-seat hand identities of the most recent
   *  render so we can detect the two animated transitions:
   *    1. awaiting_ready -> mulligan_window: initial deal flies cards from
   *       the deck pile into both seats' hands simultaneously.
   *    2. mulligan_window -> playing (with at least one accepted mulligan):
   *       the accepting seats' old hand returns to the deck and a fresh
   *       hand fans out.
   *  Stored as serialized hand keys rather than the live array so we don't
   *  hold onto stale Card object references between renders. */
  let prevDealAnimSnapshot: {
    matchPhase: 'awaiting_ready' | 'mulligan_window' | 'playing';
    handKeys: Record<PlayerId, string>;
  } | null = null;

  // ── Hand display order ──
  //
  // Players can drag cards within their hand to rearrange them however
  // they like (sort by rank, group suits, line up potential straights —
  // pure ergonomics). The rearranged order is *only* a rendering concern;
  // `cardIndexInHand` in the engine still indexes the authoritative hand
  // array. We map state-index ↔ display-position when we render.

  function reconcileHandOrder(playerId: PlayerId, hand: Card[]): string[] {
    const liveKeys = hand.map(cardKey);
    const liveSet = new Set(liveKeys);
    const existing = handDisplayOrders[playerId];
    if (!existing) {
      handDisplayOrders[playerId] = liveKeys.slice();
      return liveKeys.slice();
    }
    // Keep the existing relative order for any card still in hand, then
    // append newly-drawn cards at the right edge in their natural order.
    const filtered = existing.filter((k) => liveSet.has(k));
    const filteredSet = new Set(filtered);
    for (const k of liveKeys) {
      if (!filteredSet.has(k)) filtered.push(k);
    }
    handDisplayOrders[playerId] = filtered;
    return filtered;
  }

  function reorderHand(playerId: PlayerId, sourceKey: string, targetIdx: number) {
    const order = handDisplayOrders[playerId];
    if (!order) return;
    const fromIdx = order.indexOf(sourceKey);
    if (fromIdx < 0) return;
    // No-op moves: dropping in the same gap that already separates the
    // dragged card from its neighbours leaves the order untouched.
    if (fromIdx === targetIdx || fromIdx === targetIdx - 1) return;

    const beforeRects = snapshotRectsByKey('.hand .hand-card');
    const next = order.slice();
    next.splice(fromIdx, 1);
    const insertAt = fromIdx < targetIdx ? targetIdx - 1 : targetIdx;
    next.splice(insertAt, 0, sourceKey);
    handDisplayOrders[playerId] = next;
    doRender();
    flipMove('.hand .hand-card', beforeRects);
  }

  // ── Intent helpers ───────────────────────────────────────────────────

  /** Compute next state by playing card at `cardIndexInHand` into `laneId`,
   *  then commit through `mode` (passing the producing intent so online mode
   *  can forward it to the server). */
  function playCard(state: GameState, cardIndexInHand: number, laneId: number) {
    const sourceCardEl = document.querySelector(
      `.hand-card[data-card-index="${cardIndexInHand}"] .card`,
    );
    const towerEl = document.querySelector(`.tower[data-lane-id="${laneId}"]`);
    ensureRectsVisible([sourceCardEl, towerEl]);

    const sourceRect = rectOf(sourceCardEl);
    const card = state.players[state.currentPlayer].hand[cardIndexInHand];
    const playedKey = cardKey(card);
    const beforeHandRects = snapshotRectsByKey('.hand .hand-card');
    beforeHandRects.delete(playedKey);
    const ownTowerSelector =
      `.tower[data-lane-id="${laneId}"] .tower-slots:not(.tower-slots--opponent) .slot.filled`;
    const beforeOwnTowerRects = snapshotRectsByKey(ownTowerSelector);

    let next: GameState;
    try {
      next = applyMove(state, {
        player: state.currentPlayer,
        cardIndexInHand,
        laneId,
      });
    } catch (e) {
      console.error(e);
      alert(e instanceof Error ? e.message : String(e));
      return;
    }

    commitState(next, { type: 'play', cardIndexInHand, laneId }, {
      selectedCardIndex: null,
      selectedLaneId: null,
    });

    if (sourceRect) {
      const destEl = document.querySelector('[data-just-placed="me"]') as HTMLElement | null;
      const destRect = rectOf(destEl);
      if (destEl && destRect) {
        flipMove('.hand .hand-card', beforeHandRects);
        // The fly animation owns the first ~520ms of visual attention. If
        // we kick off the tower cascade in parallel the user's eye stays
        // on the flying ghost and the reshuffle reads as an instant snap
        // by the time their focus returns. Delaying the cascade until the
        // card lands makes the poker-aware sort a beat the user actually
        // sees.
        flipMove(ownTowerSelector, beforeOwnTowerRects, {
          duration: TOWER_SORT_DURATION,
          stagger: TOWER_SORT_STAGGER,
          initialDelay: TOWER_SORT_INITIAL_DELAY,
        });
        flyCard(card, sourceRect, destRect, { hideDest: destEl });
      }
    }
  }

  function animateDrawAndApply(
    state: GameState,
    source: 'deck' | 'faceUp',
    sourceEl: Element | null,
    drawnCard: Card | undefined,
    // Which face-up slot the player clicked. Defaults to 0 so the
    // deck-draw callers (and any legacy single-slot caller) stay
    // unchanged. Ignored for `source === 'deck'`.
    slot: number = 0,
  ) {
    const handEl = document.querySelector('.hand') as HTMLElement | null;
    ensureRectsVisible([sourceEl, handEl]);

    const sourceRect = rectOf(sourceEl);
    const drawIntent: Intent =
      source === 'faceUp'
        ? { type: 'draw', source, slot }
        : { type: 'draw', source };

    // Compute the post-draw state UPFRONT so we can animate using the
    // engine's real replenishment card, not a stale prediction. The
    // turn-end tick in `advanceToNextPlayer` may shuffle the deck if
    // another slot's timer expires the same turn, which means
    // `state.deck[0]` at click time is not necessarily what actually
    // lands in the drawn slot. Reading `nextState.faceUpCards[slot]`
    // captures the real card identity. Online + deck still bails out
    // before this (the local view's deck is a 2♠ sentinel).
    let nextState: GameState | null = null;
    if (opts.kind !== 'online' || source !== 'deck') {
      try {
        const drawArgs =
          source === 'faceUp'
            ? { player: state.currentPlayer, source, slot }
            : { player: state.currentPlayer, source };
        nextState = applyDraw(state, drawArgs);
      } catch (err) {
        console.error(err);
        alert(err instanceof Error ? err.message : String(err));
        return;
      }
    }

    const apply = () => {
      try {
        if (nextState) {
          commitState(nextState, drawIntent, { selectedCardIndex: null, selectedLaneId: null });
        } else {
          // Online + deck path: server is authoritative, just send intent.
          const drawArgs =
            source === 'faceUp'
              ? { player: state.currentPlayer, source, slot }
              : { player: state.currentPlayer, source };
          const next = applyDraw(state, drawArgs);
          commitState(next, drawIntent, { selectedCardIndex: null, selectedLaneId: null });
        }
      } catch (err) {
        console.error(err);
        alert(err instanceof Error ? err.message : String(err));
      }
    };

    // Online + deck: the local client only knows that *some* card was drawn
    // — the wire view replaces deck cards with a 2♠ redaction placeholder
    // — so we can't show the real card flying yet. Send the intent now and
    // let the server's broadcast trigger the fly animation through
    // planOpponentMoveAnimations, by which time the real card is known.
    if (opts.kind === 'online' && source === 'deck') {
      apply();
      return;
    }

    if (!sourceRect || !handEl || !drawnCard || !getAnimationsEnabled()) {
      apply();
      return;
    }

    let deckPileRect: DOMRect | null = null;
    let faceUpSlotRect: DOMRect | null = null;
    let nextFaceUpCard: Card | null = null;
    // The "next face-up card" preview requires a real card identity to
    // flip in. Locally we read the engine's actual replenishment from
    // the pre-computed `nextState` (handles same-turn timer expiries
    // that would otherwise re-shuffle the deck). Online skips the
    // preview entirely and lets the broadcast plan drive the flip-in
    // through `selfDrawFaceUp` once the real next-card identity
    // arrives from the server.
    if (
      source === 'faceUp' &&
      state.deck.length > 0 &&
      opts.kind !== 'online' &&
      nextState
    ) {
      deckPileRect = rectOf(document.querySelector('.deck-pile .card'));
      faceUpSlotRect = rectOf(sourceEl);
      nextFaceUpCard = nextState.faceUpCards[slot] ?? null;
    }

    const spread = spreadHandForDraw(handEl);
    if (!spread) {
      apply();
      return;
    }

    const animations: Promise<unknown>[] = [
      spread.flipDone,
      flyCard(drawnCard, sourceRect, spread.destRect),
    ];

    if (source === 'faceUp' && deckPileRect && faceUpSlotRect && nextFaceUpCard) {
      if (sourceEl instanceof HTMLElement) sourceEl.style.visibility = 'hidden';
      animations.push(flipDeckTopToFaceUp(nextFaceUpCard, deckPileRect, faceUpSlotRect));
    }

    Promise.all(animations).then(() => {
      spread.placeholder.remove();
      apply();
    });
  }

  function makeDropTarget(slotEl: HTMLElement, state: GameState) {
    slotEl.addEventListener('dragover', (e) => {
      e.preventDefault();
      e.dataTransfer!.dropEffect = 'move';
    });
    slotEl.addEventListener('dragenter', (e) => {
      e.preventDefault();
      slotEl.classList.add('drop-hover');
    });
    slotEl.addEventListener('dragleave', () => {
      slotEl.classList.remove('drop-hover');
    });
    slotEl.addEventListener('drop', (e) => {
      e.preventDefault();
      e.stopPropagation();
      slotEl.classList.remove('drop-hover');
      try {
        const data = JSON.parse(e.dataTransfer!.getData('text/plain')) as { cardIndex: number };
        const laneId = parseInt(slotEl.dataset.laneId!, 10);
        playCard(state, data.cardIndex, laneId);
      } catch (err) {
        console.error(err);
      }
    });
  }

  function makeTowerDropTarget(towerEl: HTMLElement, state: GameState) {
    towerEl.addEventListener('dragover', (e) => {
      e.preventDefault();
      e.dataTransfer!.dropEffect = 'move';
    });
    towerEl.addEventListener('dragenter', (e) => {
      e.preventDefault();
      towerEl.classList.add('drop-hover');
    });
    towerEl.addEventListener('dragleave', (e) => {
      if (e.currentTarget === towerEl && !towerEl.contains(e.relatedTarget as Node)) {
        towerEl.classList.remove('drop-hover');
      }
    });
    towerEl.addEventListener('drop', (e) => {
      e.preventDefault();
      towerEl.classList.remove('drop-hover');
      const laneId = parseInt(towerEl.dataset.laneId!, 10);
      try {
        const data = JSON.parse(e.dataTransfer!.getData('text/plain')) as { cardIndex: number };
        playCard(state, data.cardIndex, laneId);
      } catch (err) {
        console.error(err);
      }
    });
  }

  /** Find which gap a drop at `clientX` should land in, expressed as an
   *  index in `[0, cards.length]`. Returns `cards.length` for "after the
   *  last card". Robust against multi-line wrapped hands by first picking
   *  the nearest row by Y. */
  function findHandDropIndex(cards: HTMLElement[], clientX: number, clientY: number): number {
    if (cards.length === 0) return 0;
    const rects = cards.map((el) => el.getBoundingClientRect());
    let bestRow = rects[0].top;
    let bestRowDist = Math.abs(clientY - (rects[0].top + rects[0].height / 2));
    for (const r of rects) {
      const d = Math.abs(clientY - (r.top + r.height / 2));
      if (d < bestRowDist) {
        bestRow = r.top;
        bestRowDist = d;
      }
    }
    const ROW_TOLERANCE = 8;
    let lastRowIdx = -1;
    for (let i = 0; i < cards.length; i++) {
      const r = rects[i];
      if (Math.abs(r.top - bestRow) > ROW_TOLERANCE) continue;
      lastRowIdx = i;
      if (clientX < r.left + r.width / 2) return i;
    }
    return lastRowIdx >= 0 ? lastRowIdx + 1 : cards.length;
  }

  function clearHandShifts(handEl: HTMLElement) {
    handEl.querySelectorAll('.hand-card').forEach((el) => {
      (el as HTMLElement).style.transform = '';
    });
  }

  /** Apply translate-X shifts to the non-source hand cards so the user
   *  can see, in real time, what their hand will look like once they drop.
   *  Cards in `(source, target)` shift left by one card-step; cards in
   *  `[target, source)` shift right. The dragged card itself stays put
   *  but is visually faded by `.dragging` so the gap it leaves behind is
   *  obvious. */
  function applyHandShifts(handEl: HTMLElement, sourceIdx: number, targetIdx: number) {
    const cards = Array.from(handEl.querySelectorAll('.hand-card')) as HTMLElement[];
    if (cards.length < 2 || sourceIdx < 0 || sourceIdx >= cards.length) return;
    const r0 = cards[0].getBoundingClientRect();
    const r1 = cards[1].getBoundingClientRect();
    const cardStep = r1.left - r0.left;
    if (cardStep <= 0) return;
    for (let i = 0; i < cards.length; i++) {
      let shift = 0;
      if (i === sourceIdx) {
        // Source: kept in slot at low opacity.
      } else if (sourceIdx < targetIdx && i > sourceIdx && i < targetIdx) {
        shift = -cardStep;
      } else if (sourceIdx > targetIdx && i >= targetIdx && i < sourceIdx) {
        shift = cardStep;
      }
      cards[i].style.transform = shift !== 0 ? `translateX(${shift}px)` : '';
    }
  }

  function makeHandReorderTarget(handEl: HTMLElement, state: GameState) {
    let lastTargetIdx: number | null = null;

    handEl.addEventListener('dragover', (e) => {
      // The .hand element is a drop target only for *re-arranging* — drags
      // from outside the game (e.g. images dragged from the desktop)
      // should be ignored. Browsers don't expose the dataTransfer payload
      // until drop, so we instead rely on the body marker class set by
      // our own dragstart.
      if (!document.body.classList.contains('dragging-card')) return;
      e.preventDefault();
      e.dataTransfer!.dropEffect = 'move';

      const cards = Array.from(handEl.querySelectorAll('.hand-card')) as HTMLElement[];
      const draggingEl = handEl.querySelector('.hand-card.dragging') as HTMLElement | null;
      const sourceIdx = draggingEl ? cards.indexOf(draggingEl) : -1;
      // Drags can originate from a different hand context (e.g. perspective
      // swap mid-drag in pass-and-play); without a known source we just
      // bail out of the preview rather than guessing.
      if (sourceIdx < 0) return;

      const targetIdx = findHandDropIndex(cards, e.clientX, e.clientY);
      if (targetIdx === lastTargetIdx) return;
      lastTargetIdx = targetIdx;
      applyHandShifts(handEl, sourceIdx, targetIdx);
    });
    handEl.addEventListener('dragleave', (e) => {
      if (!handEl.contains(e.relatedTarget as Node)) {
        clearHandShifts(handEl);
        lastTargetIdx = null;
      }
    });
    handEl.addEventListener('drop', (e) => {
      if (!document.body.classList.contains('dragging-card')) return;
      e.preventDefault();
      e.stopPropagation();
      clearHandShifts(handEl);
      lastTargetIdx = null;
      try {
        const data = JSON.parse(e.dataTransfer!.getData('text/plain')) as { cardIndex: number };
        const sourceCard = state.players[state.currentPlayer].hand[data.cardIndex];
        if (!sourceCard) return;
        const cards = Array.from(handEl.querySelectorAll('.hand-card')) as HTMLElement[];
        const targetIdx = findHandDropIndex(cards, e.clientX, e.clientY);
        reorderHand(state.currentPlayer, cardKey(sourceCard), targetIdx);
      } catch (err) {
        console.error(err);
      }
    });
  }

  function makeClickTarget(slotEl: HTMLElement, state: GameState) {
    slotEl.addEventListener('click', (e) => {
      e.stopPropagation();
      const laneId = parseInt(slotEl.dataset.laneId!, 10);
      if (selection.selectedCardIndex != null) {
        playCard(state, selection.selectedCardIndex, laneId);
      } else {
        updateSelection({ selectedCardIndex: selection.selectedCardIndex, selectedLaneId: laneId });
      }
    });
  }

  // ── Render ──

  /**
   * Whether the local player is currently allowed to act. The render-time
   * `state` may have its `currentPlayer` overridden for perspective so we
   * always answer this off the live snapshot.
   */
  function liveCanAct(): boolean {
    const snap = mode.getSnapshot();
    const live = snap.state;
    if (live.winner) return false;
    // Pre-deal / mulligan window blocks board interaction in any mode
    // that uses the lifecycle (online or bot). The overlay covers the
    // board, but defense in depth — if styling fails we still want
    // hand-clicks to be no-ops until the game actually starts.
    if (snap.matchPhase && snap.matchPhase !== 'playing') return false;
    if (opts.kind === 'online') return live.currentPlayer === opts.seat;
    if (opts.kind === 'bot') return live.currentPlayer === 'P1';
    return true;
  }

  function render(
    state: GameState,
    sel: Selection,
    viewOnly: boolean = false,
  ) {
    const snap = mode.getSnapshot();
    const { selectedCardIndex, selectedLaneId } = sel;
    const current = state.players[state.currentPlayer];
    const canAct = liveCanAct();
    const canPlay =
      !viewOnly &&
      canAct &&
      state.phase === 'play' &&
      current.hand.length > 0 &&
      state.lanes.some((l) => l.sides[state.currentPlayer].cards.length < 5);

    const showDropTargets = canPlay && selectedCardIndex !== null;

    const currentLogLen = state.moveLog.length;
    let placeAnim: { player: PlayerId; laneId: number; cardKey: string } | null = null;
    // Walk the entries committed since the previous render and pick the
    // latest `play` to mark its just-placed tower slot. Older code only
    // looked at the very last entry under a `currentLogLen === prevLogLen + 1`
    // strict-equality guard, which silently dropped the play animation
    // whenever the same commit also pushed table events behind the play
    // (e.g. a registry-variant play that ends a turn ticking a face-up
    // timer to zero adds `face_up_expired` + `face_up_replenished` AFTER
    // the play — `lastEntry.type` is then `face_up_replenished` and the
    // `placeAnim` flag never gets set, so `playCard`'s call to
    // `[data-just-placed="me"]` finds nothing and the fly skips). Late
    // game with the deck near-empty makes this hit constantly because
    // every other turn-end expires a slot.
    for (let i = currentLogLen - 1; i >= prevLogLen; i--) {
      const entry = state.moveLog[i];
      if (entry.type === 'play') {
        placeAnim = {
          player: entry.player,
          laneId: entry.laneId,
          cardKey: cardKey(entry.card),
        };
        break;
      }
    }
    prevLogLen = currentLogLen;

    app.innerHTML = '';

    if (opts.kind === 'online' && onlineMode) {
      app.appendChild(
        renderOnlineHeader({
          code: opts.code,
          seat: opts.seat,
          status: onlineMode.getConnectionStatus(),
        }),
      );
      // Claim-victory banner: only relevant mid-game, when the opponent's
      // socket has actually dropped. `opponentDisconnectedAt` is `null`
      // while they're connected (or in local mode), so the banner is
      // normally absent and self-tears-down when they reconnect and we
      // re-render.
      const live = snap.state;
      const showClaim =
        !live.winner &&
        live.moveLog.length > 0 &&
        snap.opponentDisconnectedAt !== null;
      if (showClaim) {
        const banner = renderClaimVictoryBanner({
          disconnectedAt: snap.opponentDisconnectedAt,
          onClaim: () => mode.claimVictory(),
        });
        if (banner) app.appendChild(banner);
      }
    }

    const table = document.createElement('div');
    table.className = 'table';

    const opponentId: PlayerId = state.currentPlayer === 'P1' ? 'P2' : 'P1';
    const opponentHand = state.players[opponentId].hand;
    const isPreDeal =
      (opts.kind === 'online' || opts.kind === 'bot') &&
      snap.matchPhase === 'awaiting_ready';

    const opponentHandSection = document.createElement('div');
    opponentHandSection.className = 'opponent-hand-section';
    const opponentLabel = document.createElement('div');
    opponentLabel.className = 'opponent-hand-label';
    opponentLabel.textContent = handLabelFor(
      opponentId,
      snap.playerProfiles,
      state.currentPlayer,
    );
    opponentHandSection.appendChild(opponentLabel);
    const opponentHandEl = document.createElement('div');
    opponentHandEl.className = 'opponent-hand';
    const revealedCards = state.revealedToOpponent?.[opponentId] ?? [];
    const gameIsOver = !!snap.state.winner;
    if (isPreDeal) {
      const handSize = opponentHand.length || 5;
      for (let i = 0; i < handSize; i++) {
        opponentHandEl.appendChild(createCardBackEl());
      }
    } else {
      // Post-game freeze: by default we treat game-over as "show all"
      // so the player can review their opponent's full hand. The
      // `postGameRevealOpponentHand` toggle lets them flip back to
      // mid-game redaction (only revealed cards stay face-up) so they
      // can re-examine what was visible to them at this move.
      const fullReveal = gameIsOver && postGameRevealOpponentHand;
      for (let i = 0; i < opponentHand.length; i++) {
        const card = opponentHand[i];
        const isRevealed = revealedCards.some(
          (rc) => rc.suit === card.suit && rc.rank === card.rank,
        );
        if (isRevealed || fullReveal) {
          const el = createCardEl(card);
          if (isRevealed) el.classList.add('revealed-card');
          opponentHandEl.appendChild(el);
        } else {
          opponentHandEl.appendChild(createCardBackEl());
        }
      }
    }
    opponentHandSection.appendChild(opponentHandEl);
    table.appendChild(opponentHandSection);

    const towersEl = document.createElement('div');
    towersEl.className = 'towers';

    for (const lane of state.lanes) {
      const towerEl = document.createElement('div');
      towerEl.className = 'tower';
      towerEl.dataset.laneId = String(lane.id);
      towerEl.setAttribute('role', 'group');
      towerEl.setAttribute('aria-label', `Tower ${lane.id}`);
      const mySide = lane.sides[state.currentPlayer];
      const isFull = mySide.cards.length >= 5;
      const canDrop = canPlay && !isFull;
      if (canDrop) towerEl.classList.add('can-drop');
      if (canDrop && showDropTargets) towerEl.classList.add('droppable');
      if (selectedLaneId === lane.id) towerEl.classList.add('selected-target');
      if (lane.owner === 'P1') towerEl.classList.add('tower--p1');
      if (lane.owner === 'P2') towerEl.classList.add('tower--p2');
      if (lane.owner !== 'None') {
        towerEl.classList.add(
          lane.owner === state.currentPlayer ? 'tower--won-mine' : 'tower--won-theirs',
        );
      }

      const sideOpp = document.createElement('div');
      sideOpp.className = 'tower-side ' + opponentId;
      const slotsOpp = document.createElement('div');
      slotsOpp.className = 'tower-slots tower-slots--opponent';
      const oppCards = sortTowerSide(lane.sides[opponentId].cards);
      for (let i = 0; i < oppCards.length; i++) {
        const card = oppCards[i];
        const slot = document.createElement('div');
        slot.className = 'slot filled';
        slot.style.setProperty('--idx', String(4 - i));
        slot.dataset.cardKey = cardKey(card);
        const cardEl = createCardEl(card);
        if (
          placeAnim &&
          placeAnim.player === opponentId &&
          placeAnim.laneId === lane.id &&
          placeAnim.cardKey === cardKey(card)
        ) {
          cardEl.dataset.justPlaced = 'opp';
        }
        slot.appendChild(cardEl);
        slotsOpp.appendChild(slot);
      }
      sideOpp.appendChild(slotsOpp);
      towerEl.appendChild(sideOpp);

      const center = document.createElement('div');
      center.className = 'tower-center';
      const label = document.createElement('div');
      label.className = 'tower-label';
      label.textContent = `Tower ${lane.id}`;
      const owner = document.createElement('div');
      owner.className = 'tower-owner ' + (lane.owner === 'None' ? 'unclaimed' : lane.owner);
      owner.textContent = lane.owner === 'None' ? '-' : `${lane.owner} wins`;
      center.appendChild(label);
      center.appendChild(owner);

      // Claim button visibility: you must be the active player, the
      // lane unowned, and we must be in the play phase. In every
      // variant, claiming is a play-phase action — classic claims are
      // free side-actions taken instead of (or in addition to) playing
      // a card, and registry claims *replace* the play action and
      // transition straight into the draw phase. Either way, you can't
      // claim during `'draw'` (you've already spent your action) and
      // you can't claim while the engine is between turns.
      if (
        !viewOnly &&
        canAct &&
        state.phase === 'play' &&
        lane.owner === 'None'
      ) {
        const claimResult = canClaimTower(state, state.currentPlayer, lane.id);
        if (claimResult.canClaim) {
          const claimBtn = document.createElement('button');
          claimBtn.type = 'button';
          claimBtn.className = 'btn-claim';
          claimBtn.textContent = 'Claim';
          // Registry: surface that claiming consumes the turn so the
          // player isn't surprised when their hand goes uninteractive
          // after clicking. Classic claims are free, no hint needed.
          if (state.config.variant === 'category-registry') {
            claimBtn.title = 'Claim this tower (ends your turn, you draw instead of playing)';
            claimBtn.classList.add('btn-claim--turn-action');
          }
          claimBtn.onclick = (e) => {
            e.stopPropagation();
            triggerClaimFlow(state, lane.id);
          };
          center.appendChild(claimBtn);
        }
      }
      towerEl.appendChild(center);

      const sideMe = document.createElement('div');
      sideMe.className = 'tower-side ' + state.currentPlayer;
      const slotsMe = document.createElement('div');
      slotsMe.className = 'tower-slots';
      const myCardsRaw = lane.sides[state.currentPlayer].cards;
      const myCards = sortTowerSide(myCardsRaw);
      // The next-position drop slot is only meaningful while the game is
      // live. During the pre-deal handshake the deal is still hidden, so
      // a dashed empty slot would just be visual noise (and would imply
      // the lane is interactable when it isn't).
      const showDropSlot = !isFull && !isPreDeal;
      for (let i = 0; i < myCards.length; i++) {
        const card = myCards[i];
        const slot = document.createElement('div');
        slot.className = 'slot filled';
        slot.style.setProperty('--idx', String(i));
        slot.dataset.cardKey = cardKey(card);
        const cardEl = createCardEl(card);
        if (
          placeAnim &&
          placeAnim.player === state.currentPlayer &&
          placeAnim.laneId === lane.id &&
          placeAnim.cardKey === cardKey(card)
        ) {
          cardEl.dataset.justPlaced = 'me';
        }
        slot.appendChild(cardEl);
        slotsMe.appendChild(slot);
      }
      if (showDropSlot) {
        const dropSlot = document.createElement('div');
        dropSlot.className = 'slot';
        dropSlot.dataset.laneId = String(lane.id);
        dropSlot.style.setProperty('--idx', String(myCardsRaw.length));
        if (canPlay) {
          dropSlot.classList.add('can-drop');
          if (showDropTargets) dropSlot.classList.add('droppable');
          makeDropTarget(dropSlot, state);
          makeClickTarget(dropSlot, state);
        }
        slotsMe.appendChild(dropSlot);
      }
      sideMe.appendChild(slotsMe);
      towerEl.appendChild(sideMe);

      // Registry variant: every tower reserves a fixed-height footer
      // strip below the player's cards. Before a claim it stays empty
      // (and invisible save for the reserved space), so the lane's
      // height never jumps when a claim lands. After a claim, the
      // owning player's category chip lives here — at the *end* of
      // the tower, so the claim reads as a footer for the lane rather
      // than an annotation glued to the centre divider. Width is
      // capped at 2× the card slot so longer chips ("Quads → Trips",
      // "Straight Flush") wrap inside the lane's geometry instead of
      // pushing siblings apart.
      if (state.config.variant === 'category-registry') {
        const footer = document.createElement('div');
        footer.className = 'tower-footer';
        const reg =
          lane.owner !== 'None' ? state.claimedCategories[lane.owner] ?? [] : [];
        const entry = reg.find((e) => e.laneId === lane.id);
        if (entry && lane.owner !== 'None') {
          const chip = document.createElement('div');
          chip.className = `tower-claim-cat tower-claim-cat--${lane.owner.toLowerCase()}`;
          const downranked = entry.effectiveCategory !== entry.category;
          if (downranked) chip.classList.add('tower-claim-cat--downranked');
          if (downranked) {
            const face = document.createElement('span');
            face.className = 'tower-claim-cat__face';
            face.textContent = REGISTRY_LABELS[entry.category];
            const arrow = document.createElement('span');
            arrow.className = 'tower-claim-cat__arrow';
            arrow.textContent = '\u2192';
            const eff = document.createElement('span');
            eff.className = 'tower-claim-cat__eff';
            eff.textContent = REGISTRY_LABELS[entry.effectiveCategory];
            chip.append(face, arrow, eff);
            chip.title = `Claimed as ${entry.category}, downranked to ${entry.effectiveCategory}`;
          } else {
            chip.textContent = REGISTRY_LABELS[entry.category];
            chip.title = `Claimed as ${entry.category}`;
          }
          footer.appendChild(chip);
        }
        towerEl.appendChild(footer);
      }

      if (canDrop) {
        makeTowerDropTarget(towerEl, state);
        towerEl.addEventListener('click', (e) => {
          if (e.target instanceof Element && e.target.closest('.slot')) return;
          if (selectedCardIndex != null) {
            playCard(state, selectedCardIndex, lane.id);
          } else {
            updateSelection({ selectedCardIndex, selectedLaneId: lane.id });
          }
        });
      }

      towersEl.appendChild(towerEl);
    }

    const deckArea = document.createElement('div');
    deckArea.className =
      'deck-area' + (state.phase === 'draw' && !viewOnly && canAct ? ' draw-phase' : '');

    const deckRow = document.createElement('div');
    deckRow.className = 'deck-row';

    if (state.deck.length > 0) {
      const pile = document.createElement('div');
      pile.className = 'deck-pile';
      pile.appendChild(createCardBackEl());
      const countLabel = document.createElement('div');
      countLabel.className = 'deck-label';
      countLabel.textContent = `${state.deck.length} cards`;
      pile.appendChild(countLabel);

      if (state.phase === 'draw' && !viewOnly && canAct) {
        pile.onclick = () => {
          const drawnCard = state.deck[0];
          animateDrawAndApply(state, 'deck', pile.querySelector('.card'), drawnCard);
        };
      }
      deckRow.appendChild(pile);
    } else {
      // Deck exhausted: render a dashed outline placeholder so the felt's
      // geometry stays stable (face-up card slot doesn't slide where the
      // pile used to live), and so the player can see at a glance that
      // deck-draws are no longer an option. The shape mirrors a real
      // card back via .deck-pile sizing.
      const empty = document.createElement('div');
      empty.className = 'deck-pile deck-pile--empty';
      empty.setAttribute('aria-disabled', 'true');
      empty.setAttribute('title', 'Deck empty');
      const emptyLabel = document.createElement('div');
      emptyLabel.className = 'deck-label deck-label--empty';
      emptyLabel.textContent = 'Deck empty';
      empty.appendChild(emptyLabel);
      deckRow.appendChild(empty);
    }

    // Multi-slot face-up draft pool. Variants with `faceUpPoolSize: 1`
    // (classic) render a single slot exactly like the legacy single
    // face-up card; variants with larger pools (category-registry = 3)
    // render every non-null slot as its own clickable card, each with
    // an optional timer badge for variants that rotate slots on a
    // turn-count. Slot 0 retains the historical `data-face-up-slot="0"`
    // hook so the existing fly-to-hand animations targeting the single
    // legacy slot keep working without changes.
    //
    // Multi-slot pools (≥2 face-ups) lay out horizontally beneath the
    // deck-pile via `.deck-faceup-pool` so the deck-area doesn't grow
    // into a 4-deep vertical stack that dominates `.board-row`'s
    // height. Single-slot variants render the face-up directly into
    // `.deck-row` (legacy column layout) so nothing changes for
    // classic.
    const variantRulesForUI = rulesFor(state);
    const showTimers = variantRulesForUI.faceUpTimerTurns !== null;
    const multiSlotPool = state.faceUpCards.length > 1;
    const faceUpContainer = multiSlotPool
      ? (() => {
          const pool = document.createElement('div');
          pool.className = 'deck-faceup-pool';
          deckRow.appendChild(pool);
          return pool;
        })()
      : deckRow;
    state.faceUpCards.forEach((slotCard, slotIdx) => {
      if (!slotCard) return;
      const faceUp = document.createElement('div');
      faceUp.className = 'deck-faceup';
      faceUp.dataset.faceUpSlot = String(slotIdx);
      const faceUpCardEl = isPreDeal
        ? createCardBackEl()
        : createCardEl(slotCard);
      faceUp.appendChild(faceUpCardEl);

      // Timer badge: small pill showing turns-until-expiry. Only
      // rendered for variants with `faceUpTimerTurns != null` and only
      // for genuinely-present cards (the `!slotCard` early-return
      // above already excludes empty slots). We highlight low timers
      // (≤2) in red so the player gets a "use it or lose it" cue.
      if (showTimers) {
        const turnsLeft = state.faceUpTimers[slotIdx] ?? 0;
        const timerBadge = document.createElement('div');
        timerBadge.className = 'deck-faceup-timer' + (turnsLeft <= 2 ? ' urgent' : '');
        // `⏳` (U+23F3 HOURGLASS WITH FLOWING SAND) + `\uFE0E` (U+FE0E
        // VARIATION SELECTOR-15) requests text-style monochrome
        // rendering, so the system-font hourglass glyph picks up the
        // badge's white text color (and stays white on the urgent red
        // background). This renders the actual "emoji-shaped"
        // hourglass — more refined than a hand-drawn SVG path — and
        // works on macOS, iOS, Windows (Segoe UI Symbol), and modern
        // Chrome/Firefox/Safari. The `font-variant-emoji: text` CSS
        // declaration on the badge is belt-and-suspenders for the
        // same effect on newer browsers. On the rare platform that
        // ignores both, we degrade to the colored emoji — still a
        // recognizable hourglass, just colored.
        // Number leads, icon trails: "5 ⏳" reads as "5 turns left"
        // rather than "timer: 5".
        timerBadge.textContent = `${turnsLeft}\u23F3\uFE0E`;
        timerBadge.title = `Rotates back into deck in ${turnsLeft} turn${turnsLeft === 1 ? '' : 's'}`;
        faceUp.appendChild(timerBadge);
      }

      const faceUpLabel = document.createElement('div');
      faceUpLabel.className = 'deck-label';
      faceUpLabel.textContent =
        state.faceUpCards.length > 1 ? `Slot ${slotIdx + 1}` : 'Face up';
      faceUp.appendChild(faceUpLabel);

      if (state.phase === 'draw' && !viewOnly && canAct && !isPreDeal) {
        faceUp.onclick = () => {
          animateDrawAndApply(state, 'faceUp', faceUpCardEl, slotCard, slotIdx);
        };
      }
      faceUpContainer.appendChild(faceUp);
    });

    deckArea.appendChild(deckRow);

    // Always render the prompt so it reserves vertical space in
    // `.deck-area`; toggle visibility instead of presence. Without
    // this the deck-area shrinks during the play phase, which can
    // pull `.board-row` shorter (when the deck-area was the row's
    // tallest child) and produce a noticeable board-height pulse
    // between play and draw phases.
    const prompt = document.createElement('div');
    prompt.className = 'draw-prompt';
    prompt.textContent = 'Draw or take face-up';
    if (!(state.phase === 'draw' && !viewOnly && canAct)) {
      prompt.classList.add('draw-prompt-hidden');
    }
    deckArea.appendChild(prompt);

    const boardRow = document.createElement('div');
    boardRow.className = 'board-row';
    const boardCenter = document.createElement('div');
    boardCenter.className = 'board-center';
    boardCenter.appendChild(towersEl);
    boardRow.appendChild(boardCenter);
    boardRow.appendChild(deckArea);
    table.appendChild(boardRow);

    const handSection = document.createElement('div');
    handSection.className = 'hand-section';
    const handLabel = document.createElement('div');
    handLabel.className = 'hand-label';
    const baseLabel = handLabelFor(
      state.currentPlayer,
      snap.playerProfiles,
      state.currentPlayer,
    );
    handLabel.textContent = viewOnly ? `${baseLabel} (history)` : baseLabel;
    handSection.appendChild(handLabel);

    const handEl = document.createElement('div');
    handEl.className = 'hand';

    if (isPreDeal) {
      const handSize = current.hand.length || 5;
      for (let i = 0; i < handSize; i++) {
        const wrapper = document.createElement('div');
        wrapper.className = 'hand-card disabled';
        wrapper.appendChild(createCardBackEl());
        handEl.appendChild(wrapper);
      }
      handSection.appendChild(handEl);
      table.appendChild(handSection);
    } else {

    // Live: render in the player's chosen display order.
    // History viewing: render the historical hand in its natural order so
    // we don't pollute the snapshot with a reorder the user did later.
    let displayHand: Array<{ card: Card; stateIndex: number }>;
    if (!viewOnly) {
      const orderedKeys = reconcileHandOrder(state.currentPlayer, current.hand);
      displayHand = [];
      const usedStateIndices = new Set<number>();
      for (const key of orderedKeys) {
        const stateIdx = current.hand.findIndex(
          (c, i) => !usedStateIndices.has(i) && cardKey(c) === key,
        );
        if (stateIdx >= 0) {
          usedStateIndices.add(stateIdx);
          displayHand.push({ card: current.hand[stateIdx], stateIndex: stateIdx });
        }
      }
    } else {
      displayHand = current.hand.map((card, stateIndex) => ({ card, stateIndex }));
    }

    // Drag is enabled whenever we're looking at a live hand, even if it
    // isn't the local player's turn — reordering is purely cosmetic and
    // useful while waiting for the opponent. Only the "play this card"
    // click handler is gated on `canPlay`.
    const canDrag = !viewOnly;

    // Cards in our own hand that the opponent has seen (via a face-up
    // draw or a claim reveal). We mirror the opponent-hand glow with
    // an eye badge on our side so the player remembers which of their
    // cards are public information without having to scrub history.
    // `revealedToOpponent[currentPlayer]` is the list of OUR cards
    // visible to them — same field the opponent-hand renderer above
    // reads to glow the OPPONENT's known-to-us cards. Symmetric on
    // both sides of the felt.
    const ownRevealedToOpp = state.revealedToOpponent?.[state.currentPlayer] ?? [];

    displayHand.forEach(({ card, stateIndex }) => {
      const wrapper = document.createElement('div');
      const isSeenByOpp = ownRevealedToOpp.some(
        (c) => c.suit === card.suit && c.rank === card.rank,
      );
      wrapper.className =
        'hand-card' +
        (canPlay ? '' : ' disabled') +
        (selectedCardIndex === stateIndex ? ' selected' : '') +
        (isSeenByOpp ? ' seen-by-opponent' : '');
      wrapper.dataset.cardIndex = String(stateIndex);
      wrapper.dataset.cardKey = cardKey(card);
      wrapper.setAttribute('role', 'button');
      wrapper.setAttribute('aria-label', `Hand card ${stateIndex + 1}`);
      wrapper.appendChild(createCardEl(card));

      if (isSeenByOpp) {
        // Small eye badge anchored top-right of the wrapper. Same
        // visual idiom as the face-up timer pill so the two info
        // chips read as a family. `pointer-events: none` so clicking
        // the badge still counts as a click on the card behind it.
        //
        // Inline SVG (not the Unicode 👁 glyph) so the icon stays a
        // solid white shape across every platform — Chrome/Safari on
        // macOS honor U+FE0E and render the eye monochrome, but
        // Windows and several Android versions ignore it and draw
        // the colored OS emoji which clashes with the pill's
        // grayscale chrome. `currentColor` makes the path inherit
        // the badge's text color so future restyles only need to
        // touch the wrapper.
        const eye = document.createElement('div');
        eye.className = 'hand-card-eye';
        eye.title = 'Opponent has seen this card';
        eye.setAttribute('aria-label', 'Opponent has seen this card');
        eye.innerHTML =
          '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true" focusable="false">' +
          '<path d="M12 5c-7 0-10 7-10 7s3 7 10 7 10-7 10-7-3-7-10-7zm0 12c-2.76 0-5-2.24-5-5s2.24-5 5-5 5 2.24 5 5-2.24 5-5 5zm0-8c-1.66 0-3 1.34-3 3s1.34 3 3 3 3-1.34 3-3-1.34-3-3-3z"/>' +
          '</svg>';
        wrapper.appendChild(eye);
      }

      if (canDrag) {
        wrapper.draggable = true;
        wrapper.addEventListener('dragstart', (e) => {
          e.dataTransfer!.setData('text/plain', JSON.stringify({ cardIndex: stateIndex }));
          e.dataTransfer!.effectAllowed = 'move';
          wrapper.classList.add('dragging');
          document.body.classList.add('dragging-card');
        });
        wrapper.addEventListener('dragend', () => {
          wrapper.classList.remove('dragging');
          document.body.classList.remove('dragging-card');
          clearHandShifts(handEl);
        });
      }

      if (canPlay) {
        wrapper.addEventListener('click', () => {
          if (selectedCardIndex === stateIndex) {
            if (selectedLaneId != null) {
              playCard(state, stateIndex, selectedLaneId);
              return;
            }
            updateSelection({ selectedCardIndex: null, selectedLaneId: selectedLaneId ?? null });
          } else {
            updateSelection({ selectedCardIndex: stateIndex, selectedLaneId });
          }
        });
      }
      handEl.appendChild(wrapper);
    });

    if (canDrag) {
      makeHandReorderTarget(handEl, state);
    }

    handSection.appendChild(handEl);
    table.appendChild(handSection);
    }

    const controls = document.createElement('div');
    controls.className = 'controls';
    const status = document.createElement('div');
    if (state.winner === 'P1' || state.winner === 'P2') {
      const suffix = snap.wonByTimeout ? ' (on time)' : '';
      const statusLine = document.createElement('div');
      statusLine.className = 'status-line';
      statusLine.innerHTML = `<strong>Winner: ${state.winner}${suffix}</strong>`;
      status.appendChild(statusLine);
    } else if (state.winner === 'Draw') {
      const statusLine = document.createElement('div');
      statusLine.className = 'status-line';
      statusLine.textContent = 'Game ended in a draw.';
      status.appendChild(statusLine);
    }
    controls.appendChild(status);

    // Mid-game mulligan button (category-registry variant only). Lives
    // in the controls strip beneath the hand because it's a player-
    // level action, not a per-lane / per-card one. We render the
    // button at all times that the mechanic is theoretically
    // available (variant supports it, game not over, past setup) and
    // just toggle the disabled state with a tooltip explaining why
    // it can't be clicked right now. Keeping the button mounted
    // avoids a layout reflow in the bottom-right of the felt when
    // the phase changes (play/draw) or turn switches.
    //
    // Display counter uses the LOCAL seat (so in bot/online modes I
    // always see MY remaining mulligans, not the opponent's during
    // their turn). Eligibility uses the active actor — only the
    // current player can actually fire a mulligan.
    //
    // IMPORTANT: read the actor from `snap.state.currentPlayer`, NOT
    // from the `state` argument. `state` is `perspectiveAdjust`-ed in
    // online/bot modes (currentPlayer is rewritten to the local seat
    // so the local hand always anchors the bottom of the screen).
    // Using `state.currentPlayer` here would make the button always
    // think it was the local seat's turn — disabling would never
    // fire during the opponent's turn.
    const variantRules = rulesFor(state);
    const inSetupPhase =
      snap.matchPhase === 'awaiting_ready' ||
      snap.matchPhase === 'mulligan_window';
    if (
      !viewOnly &&
      !state.winner &&
      !inSetupPhase &&
      variantRules.mulligansPerPlayer > 0
    ) {
      const actor = snap.state.currentPlayer;
      const localSeatForMull: PlayerId | null =
        opts.kind === 'online' ? opts.seat : opts.kind === 'bot' ? 'P1' : null;
      const isActorLocal = localSeatForMull === null || localSeatForMull === actor;
      const displaySeat = localSeatForMull ?? actor;
      const displayRemaining = snap.state.mulligansLeft[displaySeat] ?? 0;
      const actorRemaining = snap.state.mulligansLeft[actor] ?? 0;
      const lastEntry = snap.state.moveLog[snap.state.moveLog.length - 1];
      const alreadyMulliganedThisTurn =
        !!lastEntry && lastEntry.type === 'mulligan' && lastEntry.player === actor;

      const mulliganBtn = document.createElement('button');
      mulliganBtn.type = 'button';
      mulliganBtn.className = 'btn-mid-mulligan';
      mulliganBtn.textContent = `↺ Mulligan (${displayRemaining} left)`;

      let disabledReason: string | null = null;
      if (!isActorLocal) disabledReason = "Not your turn";
      else if (actorRemaining <= 0) disabledReason = "You've used all your mulligans this game";
      else if (alreadyMulliganedThisTurn) disabledReason = 'Only one mulligan per turn';
      else if (state.phase !== 'play') disabledReason = 'Mulligan only available during the play phase';

      if (disabledReason) {
        mulliganBtn.disabled = true;
        mulliganBtn.title = disabledReason;
      } else {
        mulliganBtn.title =
          'Reshuffle your hand and redraw to 5 cards. Free action; ' +
          'you can still play a card or claim a tower this turn.';
        mulliganBtn.onclick = () => triggerMidMulliganFlow(state);
      }
      controls.appendChild(mulliganBtn);
    }
    table.appendChild(controls);

    const layout = document.createElement('div');
    layout.className = 'game-layout';

    const showDeckOverview = overlayRef.open;
    if (showDeckOverview) {
      layout.appendChild(
        renderDeckOverviewPanel(state, () => {
          overlayRef.open = false;
          doRender();
        }),
      );
    }

    const tableColumn = document.createElement('div');
    tableColumn.className = 'table-column';

    const hasTimeControl = snap.timeControl !== null;
    const gameOver = !!snap.state.winner;
    const liveCurrent = snap.state.currentPlayer;

    let activePlayer: PlayerId | null;
    let p1RemMs: number;
    let p2RemMs: number;

    if (viewOnly && gameOver && viewingIndex !== null && viewingIndex >= 0) {
      const histState = snap.stateHistory[viewingIndex];
      activePlayer = histState.winner ? null : histState.currentPlayer;
      const histTimers = snap.timerHistory[viewingIndex] ?? { P1: 0, P2: 0 };
      p1RemMs = histTimers.P1;
      p2RemMs = histTimers.P2;
    } else {
      activePlayer = gameOver ? null : liveCurrent;
      // Only subtract live elapsed time when the server says the clock is
      // ticking. Before the first move (online matches) and during the
      // pass-and-play handoff the clock is paused.
      const elapsedSinceTurn =
        !gameOver && hasTimeControl && snap.clockRunning
          ? Date.now() - snap.turnStartTime
          : 0;
      p1RemMs = hasTimeControl
        ? liveCurrent === 'P1' && !gameOver
          ? snap.playerTimers.P1 - elapsedSinceTurn
          : snap.playerTimers.P1
        : 0;
      p2RemMs = hasTimeControl
        ? liveCurrent === 'P2' && !gameOver
          ? snap.playerTimers.P2 - elapsedSinceTurn
          : snap.playerTimers.P2
        : 0;
    }

    const remByPlayer: Record<PlayerId, number> = { P1: p1RemMs, P2: p2RemMs };

    const opponentPresence: 'online' | 'offline' | undefined =
      opts.kind === 'online' && onlineMode
        ? onlineMode.isOpponentConnected()
          ? 'online'
          : 'offline'
        : undefined;

    // Whoever's listed as `currentPlayer` on the initial dealt state is
    // the seat the engine picked to move first. The flag stays stable
    // for the lifetime of this game (it doesn't flip after each move).
    // While the deal is still redacted (`awaiting_ready`) the server
    // pins `currentPlayer` to the viewing seat so neither side can scout
    // who moves first; we suppress the badge in that case to avoid
    // showing a fake "1ST" tag that flips when the deal is revealed.
    const firstMoverSeat: PlayerId | null =
      snap.matchPhase === 'awaiting_ready'
        ? null
        : snap.stateHistory.length > 0
          ? snap.stateHistory[0].currentPlayer
          : null;

    const oppPlayerBar = renderPlayerBar({
      playerId: opponentId,
      isActive: activePlayer === opponentId,
      hasTimeControl,
      remainingMs: remByPlayer[opponentId],
      presence: opponentPresence,
      profile: snap.playerProfiles[opponentId],
      movesFirst: firstMoverSeat === opponentId,
      seatFilled: snap.seatFilled[opponentId] ?? true,
    });
    const myPlayerBar = renderPlayerBar({
      playerId: state.currentPlayer,
      isActive: activePlayer === state.currentPlayer,
      hasTimeControl,
      remainingMs: remByPlayer[state.currentPlayer],
      profile: snap.playerProfiles[state.currentPlayer],
      movesFirst: firstMoverSeat === state.currentPlayer,
    });

    tableColumn.appendChild(oppPlayerBar);
    tableColumn.appendChild(table);
    tableColumn.appendChild(myPlayerBar);

    layout.appendChild(tableColumn);

    // ── Side column: Moves on top, Chat below ──
    // Both panels share a single column so the layout stays a tidy
    // two-up (board | sidebar) instead of fanning out into a
    // three-column "board | history | chat" arrangement that competes
    // with the board for horizontal space. The history-panel CSS already
    // pins it to a fixed 260px width; the chat panel is told to match
    // via `.game-sidebar` styling.
    const sideColumn = document.createElement('div');
    sideColumn.className = 'game-sidebar';

    // Post-game perspective toggle. Visible only once the match ends,
    // so the live game keeps its existing single-perspective UX. Two
    // states match the natural review use case:
    //   - "Both visible" (default): omniscient view of every hand.
    //   - "My view": re-applies live-game redaction so the opponent's
    //     hand is hidden except for cards they revealed via reveal-
    //     claims, letting the player re-check what they actually saw
    //     at this point in the game.
    // For the richer 3-way (P1 / P2 / Both) toggle, see the replay
    // viewer in `ui/replay.ts` — that's the "open from profile"
    // workflow where third-person perspective also matters.
    if (gameOver) {
      const perspectiveBar = document.createElement('div');
      perspectiveBar.className = 'postgame-perspective-bar';
      const label = document.createElement('span');
      label.className = 'postgame-perspective-label';
      label.textContent = 'Opponent hand';
      perspectiveBar.appendChild(label);
      const group = document.createElement('div');
      group.className = 'postgame-perspective-group';
      group.setAttribute('role', 'radiogroup');
      group.setAttribute('aria-label', 'Opponent hand visibility');
      const btnReveal = document.createElement('button');
      btnReveal.type = 'button';
      btnReveal.className =
        'postgame-pers-btn' +
        (postGameRevealOpponentHand ? ' postgame-pers-btn--active' : '');
      btnReveal.textContent = 'Show all';
      btnReveal.title = 'Reveal both hands (post-mortem view)';
      btnReveal.setAttribute(
        'aria-pressed',
        String(postGameRevealOpponentHand),
      );
      btnReveal.onclick = () => {
        if (postGameRevealOpponentHand) return;
        postGameRevealOpponentHand = true;
        doRender();
      };
      const btnHide = document.createElement('button');
      btnHide.type = 'button';
      btnHide.className =
        'postgame-pers-btn' +
        (!postGameRevealOpponentHand ? ' postgame-pers-btn--active' : '');
      btnHide.textContent = 'My view';
      btnHide.title = 'Hide opponent hand (only show what was revealed mid-game)';
      btnHide.setAttribute(
        'aria-pressed',
        String(!postGameRevealOpponentHand),
      );
      btnHide.onclick = () => {
        if (!postGameRevealOpponentHand) return;
        postGameRevealOpponentHand = false;
        doRender();
      };
      group.appendChild(btnReveal);
      group.appendChild(btnHide);
      perspectiveBar.appendChild(group);
      sideColumn.appendChild(perspectiveBar);
    }

    sideColumn.appendChild(
      renderHistory({
        gameState: snap.state,
        stateHistory: snap.stateHistory as GameState[],
        viewingIndex,
        historyViewer,
        onNavigate: navigateTo,
        onNewGame: () => {
          settingsOpen = 'new-game';
          doRender();
        },
        onPreferences: () => {
          settingsOpen = 'preferences';
          doRender();
        },
        onPeekToggle: () => {
          overlayRef.open = !overlayRef.open;
          doRender();
        },
        peekOpen: overlayRef.open,
        // Abort/Resign is only meaningful in online play. In pass-and-play
        // the same keyboard / device is used for both seats, so "I give up"
        // is a matter of closing the tab; offering a Resign button here
        // would just be a confusing way to end the round. Online seats,
        // however, need an explicit way to tell the other side they're done.
        // Resign is meaningful in any mode where the local player has a
        // fixed seat (online + bot). Pass-and-play stays out because the
        // device is shared and "I give up" isn't well-defined.
        onAbortOrResign:
          opts.kind === 'online' || opts.kind === 'bot'
            ? handleAbortOrResign
            : undefined,
        localSeat:
          opts.kind === 'online' ? opts.seat : opts.kind === 'bot' ? 'P1' : null,
        // Drives the Abort vs Resign label: only `awaiting_ready`
        // shows Abort. Local matches don't expose this (no abort button
        // either) so the field stays undefined.
        matchPhase: opts.kind === 'online' ? snap.matchPhase ?? null : null,
        // Pre-deal: the wire-level state has both hands as the hidden
        // sentinel, so a normal "?" render still reveals the hand size.
        // Hide the deal row entirely until both players have readied up
        // and (optionally) used the mulligan window.
        hideInitialDeal:
          (opts.kind === 'online' || opts.kind === 'bot') &&
          snap.matchPhase === 'awaiting_ready',
        // Mulligan choices, one per seat. `phaseState[seat].mulligan`
        // becomes 'accept' / 'decline' as soon as the seat decides (or
        // the window auto-closes), so the history row reflects each
        // player's choice retroactively. All modes have a starting-hand
        // mulligan now (local runs it as a sequential pass-and-play flow),
        // so forward the field whenever phase state is present.
        mulliganDecisions: snap.phaseState
          ? {
              P1: snap.phaseState.P1?.mulligan ?? null,
              P2: snap.phaseState.P2?.mulligan ?? null,
            }
          : null,
        preMulliganHands: snap.preMulliganHands,
        dealState: snap.dealState,
      }),
    );

    if (opts.kind === 'online') {
      // Local mode has no peer to chat with, so we skip the render
      // entirely — no DOM cost, no empty panel.
      const chatMount = document.createElement('div');
      chatMount.id = 'chat-mount';
      chatMount.className = 'chat-mount';
      sideColumn.appendChild(chatMount);
      chatMount.appendChild(renderChatPanelForCurrent());
    }

    layout.appendChild(sideColumn);

    // Use replay eval if viewing history, otherwise use live eval.
    // Only AlphaBlotto's NN-evaluated rootValue is trustworthy enough
    // to surface as a static bar: easy/medium/hard's heuristic +
    // ISMCTS rootValue is noisy (rollout depth + heuristic leaf
    // approximations swing it by 0.1–0.3 across moves on the same
    // position) and the bar would mislead more than it helps. Local
    // and online modes never produce a `botEval` so this gate is
    // a no-op there.
    const showEvalBar = opts.kind === 'bot' && opts.difficulty === 'expert';
    const displayEval = showEvalBar
      ? ((snap.evalHistory && viewingIndex != null && viewingIndex >= 0)
          ? snap.evalHistory[viewingIndex]
          : snap.botEval)
      : null;

    if (displayEval) {
      if (!document.getElementById('bot-eval-styles')) {
        const style = document.createElement('style');
        style.id = 'bot-eval-styles';
        style.textContent = `
          .table { position: relative; }
          .bot-eval-sidebar {
            position: absolute;
            left: -32px;
            top: 0;
            bottom: 0;
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 2px;
            width: 28px;
          }
          .bot-eval-sidebar__track {
            width: 20px;
            flex: 1;
            background: #3b82f6;
            border-radius: 4px;
            overflow: hidden;
            position: relative;
          }
          .bot-eval-sidebar__fill {
            position: absolute;
            top: 0;
            width: 100%;
            background: #ef4444;
            transition: height 0.4s ease;
          }
          .bot-eval-sidebar__mid {
            position: absolute;
            top: 50%;
            left: 0;
            right: 0;
            height: 2px;
            background: rgba(255,255,255,0.3);
            pointer-events: none;
          }
          .bot-eval-sidebar__score {
            font-size: 10px;
            font-weight: 600;
            color: #e5e7eb;
            font-family: monospace;
          }
          .bot-eval-sidebar__iters {
            font-size: 9px;
            color: #6b7280;
            white-space: nowrap;
          }
          .bot-thinking-long {
            position: absolute;
            left: -4px;
            bottom: -24px;
            font-size: 10px;
            color: #fbbf24;
            white-space: nowrap;
          }
        `;
        document.head.appendChild(style);
      }
      const evalBar = document.createElement('div');
      evalBar.className = 'bot-eval-sidebar';
      evalBar.title = "AlphaBlotto's win-probability estimate (red = bot favoured, blue = you favoured)";
      // Red fills from top = bot winning. Blue fills from bottom = player winning.
      // rootValue +1 = bot certain it wins → 100% red from top.
      // rootValue -1 = bot certain it loses → 0% red (all blue).
      const botPct = Math.round(((displayEval.rootValue + 1) / 2) * 100);
      const sign = displayEval.rootValue >= 0 ? '+' : '';
      evalBar.innerHTML = `
        <div class="bot-eval-sidebar__score">${sign}${displayEval.rootValue.toFixed(2)}</div>
        <div class="bot-eval-sidebar__track">
          <div class="bot-eval-sidebar__fill" style="height: ${lastEvalPct}%"></div>
          <div class="bot-eval-sidebar__mid"></div>
        </div>
        <div class="bot-eval-sidebar__iters">${displayEval.iterations.toLocaleString()}</div>
        ${snap.botThinkingLong ? '<div class="bot-thinking-long">Taking extra time...</div>' : ''}
      `;
      const table = layout.querySelector('.table');
      if (table) {
        table.appendChild(evalBar);
        // Animate from previous value to new value on next frame
        if (botPct !== lastEvalPct) {
          requestAnimationFrame(() => {
            const fill = evalBar.querySelector('.bot-eval-sidebar__fill') as HTMLElement;
            if (fill) fill.style.height = `${botPct}%`;
          });
          lastEvalPct = botPct;
        }
      }
    }

    app.appendChild(layout);

    if (
      (opts.kind === 'online' || opts.kind === 'bot') &&
      snap.matchPhase !== 'playing'
    ) {
      const overlay = renderPreDealOverlay({
        snapshot: snap,
        localSeat: opts.kind === 'online' ? opts.seat : 'P1',
        onReady: (ready) => mode.sendReady(ready),
        onMulligan: (accept) => mode.sendMulligan(accept),
      });
      if (overlay) {
        tableColumn.style.position = 'relative';
        tableColumn.appendChild(overlay);
      }
    }

    // ── Game-over banner ──
    // Only render once per game — the dismiss handler flips
    // `gameOverBannerDismissedAt` so subsequent re-renders skip the DOM
    // insert until the next game starts (which re-arms via
    // `stateHistory.length` comparison on reset). The banner sits at
    // document-root so it floats above the board.
    const bannerGameOver = !!snap.state.winner;
    if (
      bannerGameOver &&
      gameOverBannerDismissedAt !== snap.stateHistory.length
    ) {
      // Online matches use a negotiated rematch handshake (lichess
      // pattern). Local + bot fall through to a one-click reset on
      // `onRematch`. The handshake state is held on the snapshot so
      // the banner re-renders correctly when the server broadcasts
      // a `rematch-status` update.
      const onlineModeRef =
        opts.kind === 'online' && onlineMode ? onlineMode : null;
      const rematchHandshake =
        onlineModeRef
          ? {
              offerBy: snap.rematchOfferBy,
              declined: snap.rematchDeclined,
              onOffer: () => onlineModeRef.sendRematchOffer(),
              onDecline: () => onlineModeRef.sendRematchDecline(),
            }
          : undefined;
      const banner = renderGameOverBanner({
        snapshot: snap,
        localSeat:
          opts.kind === 'online' ? opts.seat : opts.kind === 'bot' ? 'P1' : null,
        rated: snap.rated,
        rematchHandshake,
        // First paint is not dismissible — the user has to actively close
        // it, same as chess.com. Subsequent re-renders (e.g. if they
        // reopen via "View result") are dismissible.
        dismissible: gameOverBannerDismissedAt !== null,
        callbacks: {
          onRematch: () => {
            gameOverBannerDismissedAt = snap.stateHistory.length;
            resetGame();
          },
          onNewGame: () => {
            gameOverBannerDismissedAt = snap.stateHistory.length;
            settingsOpen = 'new-game';
            doRender();
          },
          onReturnToLobby:
            opts.kind === 'online'
              ? () => window.location.assign('/')
              : undefined,
          onDismiss: () => {
            gameOverBannerDismissedAt = snap.stateHistory.length;
            // Clear the one-shot decline flag once the user has
            // visually acknowledged the banner. Without this the
            // "Rematch declined." line would re-appear on every
            // subsequent render until a state change wiped it.
            onlineModeRef?.clearRematchDeclined();
            doRender();
          },
        },
      });
      // The "declined" flag is also a one-shot — once it's been
      // rendered, we clear it on the next `onChange` rather than
      // letting it stick. We don't clear immediately because the
      // user needs to actually see it; a setTimeout-clear after a
      // few seconds keeps the banner from looping.
      if (snap.rematchDeclined) {
        setTimeout(() => {
          onlineModeRef?.clearRematchDeclined();
          doRender();
        }, 4000);
      }
      if (banner) app.appendChild(banner);
    } else if (!bannerGameOver) {
      // Re-arm the dismiss flag so the next game's end-banner fires.
      gameOverBannerDismissedAt = null;
    }

    if (settingsOpen) {
      app.appendChild(
        renderSettingsModal(
          snap.timeControl,
          getAnimationsEnabled(),
          getFourColorEnabled(),
          {
            onStart: (tc, animsOn, fourColor) => {
              setAnimationsEnabled(animsOn);
              try {
                localStorage.setItem(ANIM_PREF_KEY, String(animsOn));
              } catch {
                /* ignore */
              }
              setFourColorEnabled(fourColor);
              try {
                localStorage.setItem(FOUR_COLOR_PREF_KEY, String(fourColor));
              } catch {
                /* ignore */
              }
              settingsOpen = null;
              resetGame(tc);
            },
            onCancel: () => {
              settingsOpen = null;
              doRender();
            },
            onAnimationsToggle: (enabled) => {
              setAnimationsEnabled(enabled);
              try {
                localStorage.setItem(ANIM_PREF_KEY, String(enabled));
              } catch {
                /* ignore */
              }
            },
            onFourColorToggle: (enabled) => {
              setFourColorEnabled(enabled);
              try {
                localStorage.setItem(FOUR_COLOR_PREF_KEY, String(enabled));
              } catch {
                /* ignore */
              }
            },
          },
          settingsOpen,
        ),
      );
    }
  }

  // ── Player bar / clock display ──

  function formatTime(ms: number): string {
    const totalSec = Math.max(0, Math.ceil(ms / 1000));
    const min = Math.floor(totalSec / 60);
    const sec = totalSec % 60;
    return `${min}:${sec.toString().padStart(2, '0')}`;
  }

  const LOW_TIME_THRESHOLD_MS = 10_000;

  function renderPlayerBar(barOpts: {
    playerId: PlayerId;
    isActive: boolean;
    hasTimeControl: boolean;
    remainingMs: number;
    presence?: 'online' | 'offline';
    profile: PlayerProfileView | null;
    /** True iff this seat opened the deal — i.e. the engine's
     *  randomised first mover for this game. We surface it so players
     *  can tell who's white vs black at a glance, since P1/P2 labels
     *  are tied to host/joiner, not move order. */
    movesFirst?: boolean;
    /** False while the seat is unclaimed (e.g. host has just created an
     *  online match and P2 hasn't joined yet). The bar swaps to a
     *  "Waiting for opponent…" placeholder in that case. Defaults to
     *  true so non-online surfaces don't have to thread it. */
    seatFilled?: boolean;
  }): HTMLElement {
    const {
      playerId,
      isActive,
      hasTimeControl,
      remainingMs,
      presence,
      profile,
      movesFirst,
      seatFilled = true,
    } = barOpts;
    const bar = document.createElement('div');
    bar.id = `player-bar-${playerId}`;
    bar.className = `player-bar player-bar--${playerId.toLowerCase()}`;
    if (isActive) bar.classList.add('active');
    if (hasTimeControl && remainingMs <= 0) {
      bar.classList.add('timed-out');
    } else if (hasTimeControl && remainingMs <= LOW_TIME_THRESHOLD_MS && isActive) {
      bar.classList.add('low-time');
    }

    // Empty-seat state: P2 hasn't joined the match yet. Render a stripped
    // placeholder ("Waiting for opponent…", no rating, no avatar letter,
    // no timer) so the host can tell at a glance that the game hasn't
    // begun, and so a real "Guest joined" doesn't get visually
    // confused with an empty seat that already says "Guest".
    if (!seatFilled) {
      bar.classList.add('player-bar--empty');
      const avatarEmpty = document.createElement('div');
      avatarEmpty.className = 'player-avatar player-avatar--empty';
      avatarEmpty.setAttribute('aria-hidden', 'true');
      avatarEmpty.textContent = '…';
      bar.appendChild(avatarEmpty);

      const infoEmpty = document.createElement('div');
      infoEmpty.className = 'player-info';
      const nameEmpty = document.createElement('div');
      nameEmpty.className = 'player-name player-name--empty';
      nameEmpty.textContent = 'Waiting for opponent…';
      infoEmpty.appendChild(nameEmpty);
      bar.appendChild(infoEmpty);
      return bar;
    }

    // Avatar: full image if the user has uploaded one, otherwise the first
    // letter of their username. Guest seats (no profile at all) get a
    // dedicated "?" glyph + class so they read as anonymous rather than
    // as some "1" / "2" placeholder. The presence dot is rendered on
    // top regardless.
    const avatar = document.createElement('div');
    avatar.className = 'player-avatar';
    if (profile?.avatarUrl && /^https?:\/\//.test(profile.avatarUrl)) {
      const img = document.createElement('img');
      img.className = 'player-avatar-img';
      img.src = profile.avatarUrl;
      img.alt = '';
      avatar.appendChild(img);
    } else if (profile) {
      // Suit token: the user's chosen gen:<suit>:<color> spec if any (stored
      // in avatarUrl), otherwise the deterministic default from their id.
      applyAvatar(avatar, profile.userId, profile.avatarUrl);
    } else {
      avatar.classList.add('player-avatar--guest');
      avatar.textContent = '?';
    }
    if (presence) {
      const dot = document.createElement('span');
      dot.className = `player-presence player-presence--${presence}`;
      dot.title = presence === 'online' ? 'Connected' : 'Disconnected';
      avatar.appendChild(dot);
    }
    bar.appendChild(avatar);

    const info = document.createElement('div');
    info.className = 'player-info';

    const name = document.createElement('div');
    name.className = 'player-name';
    if (profile) {
      // Bot-mode and the local-human seat use synthetic profiles whose
      // userIds start with `bot-` / `local-`. These aren't real
      // accounts on the server, so linking to `/u/Bot · Hard` would
      // 404. Render them as plain text and keep the link for actually
      // logged-in seats.
      const isLinkable =
        !profile.userId.startsWith('bot-') &&
        !profile.userId.startsWith('local-');
      if (isLinkable) {
        const link = document.createElement('a');
        link.className = 'player-name-link';
        link.href = `/u/${encodeURIComponent(profile.username)}`;
        link.textContent = profile.username;
        name.appendChild(link);
      } else {
        name.textContent = profile.username;
        // Reassure players that the bot isn't cheating: all difficulties play
        // under imperfect information (ISMCTS/PIMC over sampled worlds), so the
        // bot genuinely can't see the cards in your hand. A small info glyph
        // next to the name signals there's an explanation, revealed on hover.
        if (profile.userId.startsWith('bot-')) {
          const botInfo = document.createElement('span');
          botInfo.className = 'player-bot-info';
          botInfo.textContent = 'ⓘ';
          botInfo.style.cssText =
            'margin-left:6px;font-size:12px;opacity:0.6;cursor:help;vertical-align:middle;';
          const note = `${profile.username} plays from its own view of the game. It can't see the cards in your hand; it reasons about what you might be holding, the same as a human opponent.`;
          botInfo.title = note;
          botInfo.setAttribute('aria-label', note);
          name.appendChild(botInfo);
        }
      }
    } else {
      // Guest seat — show "Guest" rather than a bare "P1" / "P2", which
      // read like internal codes to anyone who doesn't know what they
      // mean. The seat label is still visible on the player bar's
      // colour-coded avatar ring, so the disambiguation between the two
      // sides isn't lost.
      name.textContent = 'Guest';
      name.classList.add('player-name--guest');
    }
    if (movesFirst) {
      // Pill that names the first mover so players can read move order
      // without having to wait for someone to actually play. Sits right
      // after the name so it pairs visually with the same row's avatar
      // dot. The CSS pairs an entrance animation (`.player-first-chip
      // --reveal`) with the badge so it pulses on first appearance —
      // we add the modifier class on every render and let the
      // animation be a no-op after its first run; the chip is keyed
      // off match phase, so it only mounts once per deal.
      const firstChip = document.createElement('span');
      firstChip.className = 'player-first-chip player-first-chip--reveal';
      firstChip.textContent = 'Moves first';
      firstChip.title = 'Plays the first card this deal';
      firstChip.setAttribute('aria-label', 'Plays the first card this deal');
      name.appendChild(firstChip);
    }
    info.appendChild(name);

    const rating = document.createElement('div');
    rating.className = 'player-rating';
    // Synthetic profiles (bot mode, local-mode placeholder) have no
    // meaningful Glicko-2 rating; treat them like guest seats and
    // leave the row blank rather than rendering a misleading "0?".
    const isSynthetic =
      !!profile &&
      (profile.userId.startsWith('bot-') || profile.userId.startsWith('local-'));
    if (profile && !isSynthetic) {
      const provisional = profile.rd > 110;
      const r = Math.round(profile.rating);
      rating.textContent = provisional ? `${r}?` : `${r}`;
      rating.title = `Rating ${r}, RD ${Math.round(profile.rd)}, ${profile.gamesPlayed} games${
        provisional ? ' (provisional)' : ''
      }`;
      if (provisional) rating.classList.add('player-rating--provisional');
    } else {
      // Guest, bot, or local-mode synthetic seat: show "unrated" so the
      // row reads as intentional rather than empty. We still flag with
      // `--guest` for the dim styling.
      rating.textContent = 'unrated';
      rating.classList.add('player-rating--guest');
    }
    info.appendChild(rating);
    bar.appendChild(info);

    const timer = document.createElement('div');
    timer.className = 'player-timer' + (hasTimeControl ? '' : ' unlimited');
    const timerValue = document.createElement('span');
    timerValue.className = 'timer-value';
    timerValue.textContent = hasTimeControl ? formatTime(remainingMs) : '∞';
    timer.appendChild(timerValue);
    bar.appendChild(timer);

    return bar;
  }

  /** Build a fresh chat-panel element for the current snapshot. Separate
   *  from `refreshChatPanel()` so `render()` can mount the panel once per
   *  full re-render. Online-only — never called in local mode. */
  function renderChatPanelForCurrent(): HTMLElement {
    const snap = mode.getSnapshot();
    const matchKey = opts.kind === 'online' ? opts.code : 'local';
    return renderChatPanel({
      matchKey,
      messages: snap.chat,
      localSeat: opts.kind === 'online' ? opts.seat : null,
      playerProfiles: snap.playerProfiles,
      // The input stays disabled until the opponent is actually
      // connected. `onlineMode.opponentConnected` isn't exposed as a
      // snapshot field directly, but we can derive it from the presence
      // of `opponentDisconnectedAt`: null means "currently connected".
      opponentConnected: snap.opponentDisconnectedAt === null,
      onSend: (text) => mode.sendChat(text),
    });
  }

  /** Cheap in-place chat re-render used by the `onChatChange` callback so
   *  incoming messages don't force a whole-board re-render (which would
   *  tear down in-flight FLIP animations). Finds the single mount point
   *  and replaces its child. */
  function refreshChatPanel(): void {
    const mount = document.getElementById('chat-mount');
    if (!mount) return;
    mount.innerHTML = '';
    mount.appendChild(renderChatPanelForCurrent());
  }

  function updateTimerDisplay() {
    const snap = mode.getSnapshot();
    if (!snap.timeControl || snap.state.winner) return;
    const p1Bar = document.getElementById('player-bar-P1');
    const p2Bar = document.getElementById('player-bar-P2');
    if (!p1Bar || !p2Bar) return;

    const elapsed = snap.clockRunning ? Date.now() - snap.turnStartTime : 0;
    const p1Rem =
      snap.state.currentPlayer === 'P1' ? snap.playerTimers.P1 - elapsed : snap.playerTimers.P1;
    const p2Rem =
      snap.state.currentPlayer === 'P2' ? snap.playerTimers.P2 - elapsed : snap.playerTimers.P2;

    const p1Val = p1Bar.querySelector('.timer-value');
    const p2Val = p2Bar.querySelector('.timer-value');
    if (p1Val) p1Val.textContent = formatTime(p1Rem);
    if (p2Val) p2Val.textContent = formatTime(p2Rem);

    const p1Active = snap.state.currentPlayer === 'P1';
    const p2Active = snap.state.currentPlayer === 'P2';
    p1Bar.classList.toggle('active', p1Active);
    p2Bar.classList.toggle('active', p2Active);
    p1Bar.classList.toggle('timed-out', p1Rem <= 0);
    p2Bar.classList.toggle('timed-out', p2Rem <= 0);
    p1Bar.classList.toggle('low-time', p1Active && p1Rem > 0 && p1Rem <= LOW_TIME_THRESHOLD_MS);
    p2Bar.classList.toggle('low-time', p2Active && p2Rem > 0 && p2Rem <= LOW_TIME_THRESHOLD_MS);
  }

  // ── Top-level render dispatch ──

  function doRender() {
    const snap = mode.getSnapshot();
    // Local-mode starting-mulligan flow: between P1 and P2 deciding,
    // hold on the standard pass-device transition screen so the
    // active seat's hand isn't visible to the wrong human. Reuses
    // the existing `renderTransitionScreen` widget (same chrome as
    // the per-turn pass-device hand-off) for visual consistency.
    if (
      opts.kind === 'local' &&
      localMode &&
      localMode.getStartingMulliganPhase() === 'handoff_to_p2'
    ) {
      renderTransitionScreen('P2', app, () => {
        localMode.confirmStartingMulliganHandoff();
        doRender();
      });
      return;
    }
    // After P2's mulligan decision the device is still with P2, but the first
    // turn is P1's, so hand it back before play begins.
    if (
      opts.kind === 'local' &&
      localMode &&
      localMode.getStartingMulliganPhase() === 'handoff_to_p1'
    ) {
      renderTransitionScreen('P1', app, () => {
        localMode.confirmStartingMulliganHandoff();
        doRender();
      });
      return;
    }
    // The pass-and-play "hand the device to opponent" overlay only makes
    // sense in local mode. In online mode each seat has its own browser tab
    // so we never see the other player's view.
    if (turnTransition && opts.kind === 'local') {
      renderTransitionScreen(turnTransition, app, () => {
        turnTransition = null;
        historyViewer = mode.getSnapshot().state.currentPlayer;
        mode.resumeTimer();
        doRender();
      });
      return;
    }
    // Online: suppress the locally-shuffled placeholder game until the
    // server's first authoritative view arrives. Without this, a rejected
    // WS handshake (bad token, expired match) leaves a fake board visible
    // beneath the disconnect banner.
    if (opts.kind === 'online' && onlineMode) {
      const status = onlineMode.getConnectionStatus();
      // Show the full-board placeholder when:
      //   * we haven't yet received the server's first authoritative view
      //     (initial handshake), or
      //   * we've been kicked out because another tab/device grabbed the
      //     seat — there's nothing meaningful to show under the banner.
      // For 'reconnecting' we keep the board visible (the header pill turns
      // amber and pulses) so the user doesn't lose their place during a
      // network blip.
      if (!onlineMode.hasReceivedFirstView() || status === 'seat-occupied') {
        app.innerHTML = '';
        app.appendChild(
          renderOnlineHeader({ code: opts.code, seat: opts.seat, status }),
        );
        app.appendChild(
          renderConnectionPlaceholder({ status, seat: opts.seat }),
        );
        return;
      }
    }
    const isViewing = viewingIndex !== null;
    if (isViewing) {
      // viewingIndex === -1 is the sentinel for "viewing the pre-mulligan
      // 'as dealt' state". The mode hands us that synthesised state on
      // snap.dealState; falls back to stateHistory[0] if for some reason
      // dealState is missing (no starting mulligan happened, or older
      // replays without the field) so the deal row's click target always
      // resolves to *something* sensible.
      const vIdx = viewingIndex as number;
      const sourceState =
        vIdx === -1
          ? (snap.dealState ?? snap.stateHistory[0])
          : snap.stateHistory[vIdx];
      const viewState = JSON.parse(JSON.stringify(sourceState)) as GameState;
      // Online and bot matches anchor the human's seat at the bottom of
      // the screen — the human IS the local player, full stop, so the
      // perspective should never follow `state.currentPlayer` (which
      // would flip the felt every time it's the opponent / bot's turn
      // while scrubbing). Pass-and-play, by contrast, lets the device
      // owner toggle perspective via the history viewer because both
      // seats are local.
      const perspective =
        opts.kind === 'online' || opts.kind === 'bot'
          ? mode.getLocalPlayer()
          : replayPerspective ?? snap.state.currentPlayer;
      viewState.currentPlayer = perspective;
      render(viewState, { selectedCardIndex: null, selectedLaneId: null }, true);
    } else {
      const liveState = snap.state;
      // Both online matches and bot matches anchor the local human at the
      // bottom of the screen even when it's not their turn, so we have to
      // rotate the rendering perspective. Pass-and-play stays on the live
      // current-player perspective because the device is being shared.
      const fixedSeat: PlayerId | null =
        opts.kind === 'online' ? opts.seat : opts.kind === 'bot' ? 'P1' : null;
      const renderState =
        fixedSeat !== null ? perspectiveAdjust(liveState, fixedSeat) : liveState;
      // Snapshot before-rects (capturing the DOM as it currently looks for
      // the *previous* state) so we can fly opponent cards from where they
      // last were into where the new render places them. Bot matches and
      // online matches both have a "remote" mover whose actions need to
      // animate in.
      // Always call this even in local pass-and-play: although per-seat
      // opponent animations are skipped there, the same function emits
      // table-level animations (face-up timer expiry → shuffle back to
      // deck + replenish, mid-mulligan re-deal) that fire for every
      // mode. The function itself guards the per-seat branch on
      // `opts.kind === 'local'`.
      const opponentAnims = planOpponentMoveAnimations();
      // Capture pre-render rects for the deal/mulligan animations *before*
      // we re-render. These animations need to know:
      //   * the deck rect (still visible; relatively stable across renders
      //     anyway, but capturing pre-render is safer if the table reflows).
      //   * for the mulligan re-deal, the OLD hand card rects so we can
      //     send them flying back into the deck before the new hand fans
      //     out. Once `render()` runs the old DOM is gone.
      const dealPlan =
        opts.kind === 'online' || opts.kind === 'bot' ? planDealAnimations(snap) : null;
      render(renderState, selection, false);
      if (opponentAnims.length > 0) {
        void runOpponentMoveAnimations(opponentAnims);
      }
      if (dealPlan) {
        void runDealAnimations(dealPlan);
      }
      // Local-mode starting-mulligan prompt: floats above the board
      // for whichever seat is currently deciding. The hand is fully
      // visible underneath so the player can see what they're
      // deciding on; the overlay just adds a clear Keep / Mulligan
      // choice and blocks regular board interaction (the matchPhase
      // check in `liveCanAct` already returns false during the
      // mulligan window).
      const smPhase = localMode?.getStartingMulliganPhase();
      if (
        opts.kind === 'local' &&
        localMode &&
        (smPhase === 'p1_deciding' || smPhase === 'p2_deciding')
      ) {
        const decidingSeat: PlayerId =
          smPhase === 'p1_deciding' ? 'P1' : 'P2';
        app.appendChild(
          renderStartingMulliganPrompt({
            seat: decidingSeat,
            onKeep: () => localMode!.decideStartingMulligan(decidingSeat, false),
            onMulligan: () => localMode!.decideStartingMulligan(decidingSeat, true),
          }),
        );
      }
    }
  }

  // ── Initial deal + mulligan re-deal animations (online only) ──
  //
  // Two transitions get a deck-to-hand fly cascade:
  //   1. `awaiting_ready` -> `mulligan_window`: both seats just clicked
  //      Ready, the deal flips face-up. We fan all 5 cards out of the
  //      deck pile into each seat's hand slots in parallel (opponent's
  //      ghosts stay face-down because we can't see their hand).
  //   2. `mulligan_window` -> `playing` with at least one seat that
  //      accepted: their old hand flies BACK into the deck (face-down
  //      ghosts; the shuffle mixes the discarded hand with the deck so
  //      we don't pretend identities survived) before the fresh hand
  //      fans out the same way as the initial deal.
  //
  // The plan is captured BEFORE the render so we have rects for the OLD
  // hand cards (mulligan case). The actual flight runs AFTER the render
  // so the destinations are the freshly-painted slots.
  type DealPlan = {
    deckRect: DOMRect;
    /** Old-hand rects per seat, captured pre-render. Only populated for
     *  the mulligan re-deal (the initial deal has nothing meaningful to
     *  fly back — the previous frame was just face-down placeholders that
     *  are still on screen at the start of the new frame). */
    returnRects: Record<PlayerId, DOMRect[]>;
    /** True when this is the awaiting_ready -> mulligan_window transition.
     *  Used to skip the "fly back to deck" stage. */
    initialDeal: boolean;
    /** Per-seat: did this seat's hand actually change? For the initial
     *  deal both seats are dealing fresh, so both are true. For mulligan
     *  only the accepting seats are true. */
    deal: Record<PlayerId, boolean>;
  };

  function planDealAnimations(snap: ReturnType<typeof mode.getSnapshot>): DealPlan | null {
    // Online and bot matches both have a fixed "self at the bottom"
    // seat and the same `awaiting_ready → mulligan_window → playing`
    // lifecycle, so the same plan structure applies to both. Local
    // pass-and-play skips the cascade because there's no
    // awaiting_ready phase (the game opens directly into the
    // mulligan window) and the per-seat perspective rotates with
    // currentPlayer, which would make the rect captures unreliable.
    if (opts.kind !== 'online' && opts.kind !== 'bot') return null;
    const phase = snap.matchPhase;
    if (!phase) return null;
    const newKeys: Record<PlayerId, string> = {
      P1: snap.state.players.P1.hand.map(cardKey).join(','),
      P2: snap.state.players.P2.hand.map(cardKey).join(','),
    };
    const prev = prevDealAnimSnapshot;
    // Always update the tracker so a missed transition (e.g. user landed
    // mid-window from a refresh) doesn't replay forever.
    prevDealAnimSnapshot = { matchPhase: phase, handKeys: newKeys };
    if (!prev) return null;
    if (viewingIndex !== null) return null;
    if (snap.state.winner) return null;

    const initialDeal =
      prev.matchPhase === 'awaiting_ready' && phase === 'mulligan_window';
    const mulliganRedeal =
      prev.matchPhase === 'mulligan_window' &&
      phase === 'playing' &&
      ((snap.phaseState.P1.mulligan === 'accept' && newKeys.P1 !== prev.handKeys.P1) ||
        (snap.phaseState.P2.mulligan === 'accept' && newKeys.P2 !== prev.handKeys.P2));
    if (!initialDeal && !mulliganRedeal) return null;

    const deckRect = rectOf(document.querySelector('.deck-pile .card'));
    if (!deckRect) return null;

    // For mulligan re-deal, capture the OLD hand card rects per seat
    // *now*, while they're still rendered, so the return-to-deck flight
    // has somewhere to start from. The opponent's "real" cards from the
    // mulligan_window phase are the face-down card backs in
    // `.opponent-hand`.
    const returnRects: Record<PlayerId, DOMRect[]> = { P1: [], P2: [] };
    if (mulliganRedeal) {
      const localSeat: PlayerId = opts.kind === 'online' ? opts.seat : 'P1';
      const oppSeat: PlayerId = localSeat === 'P1' ? 'P2' : 'P1';
      if (snap.phaseState[localSeat].mulligan === 'accept') {
        const ownCards = Array.from(
          document.querySelectorAll('.hand .hand-card'),
        ) as HTMLElement[];
        returnRects[localSeat] = ownCards.map((el) => el.getBoundingClientRect());
      }
      if (snap.phaseState[oppSeat].mulligan === 'accept') {
        const oppCards = Array.from(
          document.querySelectorAll('.opponent-hand .card'),
        ) as HTMLElement[];
        returnRects[oppSeat] = oppCards.map((el) => el.getBoundingClientRect());
      }
    }

    const deal: Record<PlayerId, boolean> = initialDeal
      ? { P1: true, P2: true }
      : {
          P1: snap.phaseState.P1.mulligan === 'accept' && newKeys.P1 !== prev.handKeys.P1,
          P2: snap.phaseState.P2.mulligan === 'accept' && newKeys.P2 !== prev.handKeys.P2,
        };

    return { deckRect, returnRects, initialDeal, deal };
  }

  async function runDealAnimations(plan: DealPlan): Promise<void> {
    if (opts.kind !== 'online' && opts.kind !== 'bot') return;
    const localSeat: PlayerId = opts.kind === 'online' ? opts.seat : 'P1';
    const oppSeat: PlayerId = localSeat === 'P1' ? 'P2' : 'P1';

    // Resolve the post-render hand wrappers FIRST so we can hide
    // them before the return-to-deck phase. By the time this code
    // runs the renderer has already swapped the DOM to the
    // post-mulligan hand, so the new cards sit at the exact same
    // screen positions as the `returnRects` we're flying ghosts out
    // of. Without hiding them the user would see the new face-up
    // hand stationary while face-down ghosts pull away from
    // underneath them. The deal cascade in step 2 then progressively
    // re-reveals each card as its ghost arrives via `onArrive`.
    // Initial-deal has nothing to fly back so the hide is a no-op
    // there (the cards are still rendered, just no return phase).
    //
    // When animations are disabled the deal-cascade no-ops without
    // ever re-revealing the cards, so we only hide when there's an
    // animation in flight to do the unhiding for us.
    const animOn = getAnimationsEnabled();
    const ownWrappers = plan.deal[localSeat]
      ? (Array.from(document.querySelectorAll('.hand .hand-card')) as HTMLElement[])
      : [];
    const oppWrappers = plan.deal[oppSeat]
      ? (Array.from(document.querySelectorAll('.opponent-hand .card')) as HTMLElement[])
      : [];
    if (!plan.initialDeal && animOn) {
      for (const el of ownWrappers) el.style.visibility = 'hidden';
      for (const el of oppWrappers) el.style.visibility = 'hidden';
    }

    // Step 1 (mulligan only): fly the discarded hand back to the deck.
    // We run this for both seats in parallel so the table doesn't feel
    // sequential when both sides happen to mulligan.
    if (!plan.initialDeal) {
      const flights: Promise<void>[] = [];
      for (const seat of [localSeat, oppSeat] as PlayerId[]) {
        if (!plan.deal[seat]) continue;
        const rects = plan.returnRects[seat];
        if (rects.length === 0) continue;
        flights.push(animateReturnToDeck(rects, plan.deckRect, { stagger: 50 }));
      }
      if (flights.length > 0) await Promise.all(flights);
    }

    // Step 2: fan the new hand out of the deck for each dealing seat.
    // We resolve the new-card destinations from the freshly-rendered
    // DOM. Local seat shows the real cards; the opponent's slots are
    // card backs and we render face-down ghosts to match.
    const cascades: Promise<void>[] = [];

    if (plan.deal[localSeat]) {
      const ownHand = mode.getSnapshot().state.players[localSeat].hand;
      const ownTargets: DealTarget[] = ownWrappers.map((el, i) => ({
        rect: el.getBoundingClientRect(),
        element: el,
        card: ownHand[i] ?? null,
      }));
      cascades.push(animateDealCascade(plan.deckRect, ownTargets));
    }
    if (plan.deal[oppSeat]) {
      const oppTargets: DealTarget[] = oppWrappers.map((el) => ({
        rect: el.getBoundingClientRect(),
        element: el,
        card: null,
      }));
      cascades.push(animateDealCascade(plan.deckRect, oppTargets));
    }

    await Promise.all(cascades);
  }

  // ── Opponent-move animations (online play only) ──
  //
  // When the opponent makes a move, the only signal the local client gets is
  // a fresh `PlayerView` from the server. We compare its `moveLog` against
  // what we last rendered and stage the corresponding fly-card animations:
  //   * play     — last opponent card-back ↦ tower slot (revealed in flight)
  //   * draw deck — deck pile ↦ new card-back at end of opponent hand
  //   * draw face-up — face-up slot ↦ new card-back; deck pile flips into
  //                    the now-empty face-up slot (mirrors the local-player
  //                    animation in `animateDrawAndApply`).
  type OpponentAnim =
    | {
        kind: 'play';
        card: Card;
        sourceRect: DOMRect;
        laneId: number;
        beforeTowerRects: Map<string, DOMRect>;
      }
    | { kind: 'drawDeck'; deckRect: DOMRect }
    | {
        kind: 'drawFaceUp';
        // Which slot the opponent picked from (0/1/2 in the registry
        // variant, always 0 in classic). The source rect is captured
        // at plan-time from that specific slot's DOM; the destination
        // replenishment also lands back into the same slot, so the
        // consumer needs the index to query the correct wrapper after
        // re-render.
        slot: number;
        revealedCard: Card | null;
        faceUpRect: DOMRect;
        deckRect: DOMRect | null;
        nextFaceUpCard: Card | null;
      }
    | {
        // Local seat drew from the deck. We deferred the fly until the
        // broadcast arrived (see `animateDrawAndApply`) so we could show
        // the real card; `beforeOwnHandRects` captures hand positions
        // pre-broadcast so existing cards FLIP smoothly to make room.
        kind: 'selfDrawDeck';
        card: Card;
        deckRect: DOMRect;
        beforeOwnHandRects: DOMRect[];
      }
    | {
        // Local seat drew from the face-up slot. The fly-to-hand half
        // already ran in `animateDrawAndApply` (we knew the card up
        // front), but the new-face-up flip-in had to wait because the
        // local deck is redacted to 2♠ sentinels. Now that the
        // broadcast has the real next face-up card, we run the flip
        // animation here. The destination slot rect is queried after
        // render (the optimistic state cleared the slot to null, so it
        // doesn't exist in the pre-render DOM). `slot` identifies which
        // slot the replenishment lands into so the consumer queries the
        // correct wrapper (not always slot 0 in multi-slot variants).
        kind: 'selfDrawFaceUp';
        slot: number;
        nextFaceUpCard: Card;
        deckRect: DOMRect;
      }
    | {
        // Variant-driven rotation: a face-up slot's timer hit zero and
        // the engine shuffled the expired card back into the deck and
        // dealt a fresh one in its place. The animation fires for ALL
        // modes (local pass-and-play included) because it's a public
        // table change everyone sees, not a per-seat action.
        //
        // `slotRect` is captured pre-render while the expired card is
        // still in the slot DOM. `newCard` may be `null` if the deck
        // ran out at the moment of replenishment, in which case we
        // only animate the return-to-deck half.
        kind: 'faceUpExpiry';
        slot: number;
        expiredCard: Card;
        newCard: Card | null;
        slotRect: DOMRect;
        deckRect: DOMRect;
      }
    | {
        // Mid-game mulligan: the actor returned their entire hand to
        // the deck and the engine dealt them a fresh hand of the same
        // size from the shuffled deck. Fires for all modes because
        // both seats can mulligan in registry (the human via the
        // toolbar button, the bot via its ISMCTS/heuristic). The
        // re-deal cascade mirrors the starting-mulligan animation in
        // `runDealAnimations` — what differs is the trigger source
        // and the per-seat targeting selector.
        //
        // `isSelf` controls the source selector (own `.hand` vs
        // `.opponent-hand`) and whether the dealt cards fly face-up
        // (we know the new identities for self via `newHand` and
        // for the opponent we render face-down ghosts because we
        // never learn their hand).
        kind: 'midMulligan';
        player: PlayerId;
        isSelf: boolean;
        oldRects: DOMRect[];
        deckRect: DOMRect;
        newHand: Card[];
      };

  function planOpponentMoveAnimations(): OpponentAnim[] {
    // This function emits TWO classes of animation plans:
    //
    //   1. Per-seat player actions (play / draw): skipped in local
    //      pass-and-play because both seats click the same DOM and the
    //      click-time flight already covers them. Always emitted in
    //      online and bot modes for the remote / bot opponent.
    //   2. Table events (face-up timer expiry → shuffle back into deck
    //      + replenish): emitted in ALL modes including local, because
    //      the rotation is a public table change with no player to
    //      attribute it to, and the click-time flight only covers the
    //      player's own draw, not the variant-driven expiry that fires
    //      during `advanceToNextPlayer`.
    //
    // The local-mode short-circuit therefore can't be at the function
    // entry anymore — it gates only the per-seat branch below.
    const isLocal = opts.kind === 'local';
    const localSeat: PlayerId = opts.kind === 'online' ? opts.seat : 'P1';
    const snap = mode.getSnapshot();
    const newLog = snap.state.moveLog;
    if (prevAnimMoveLogLen < 0) {
      prevAnimMoveLogLen = newLog.length;
      return [];
    }
    if (viewingIndex !== null) {
      // While the user is scrubbing history, suppress live animations but
      // still advance the tracker so we don't replay every queued move when
      // they jump back to live.
      prevAnimMoveLogLen = newLog.length;
      return [];
    }
    const newEntries = newLog.slice(prevAnimMoveLogLen);
    prevAnimMoveLogLen = newLog.length;
    if (newEntries.length === 0) return [];

    const oppHandCards = document.querySelectorAll('.opponent-hand .card');
    const oppHandLastEl = oppHandCards[oppHandCards.length - 1];
    const oppHandLastRect = rectOf(oppHandLastEl);
    const ownHandWrappers = Array.from(
      document.querySelectorAll('.hand .hand-card'),
    ) as HTMLElement[];
    const ownHandRects = ownHandWrappers.map((el) => el.getBoundingClientRect());
    const deckPileRect = rectOf(document.querySelector('.deck-pile .card'));
    // Per-slot face-up rects so an opponent's draw from slot 2 animates
    // from slot 2's actual screen position, not slot 0's. The selector
    // returns elements in DOM order which matches slot index, but we
    // key by the wrapper's `data-face-up-slot` to be defensive against
    // variants/renderers that might reorder them.
    const faceUpSlotRects = new Map<number, DOMRect>();
    for (const wrapper of Array.from(
      document.querySelectorAll('.deck-faceup[data-face-up-slot]'),
    )) {
      const slotAttr = (wrapper as HTMLElement).dataset.faceUpSlot;
      if (slotAttr == null) continue;
      const slot = Number(slotAttr);
      const cardEl = wrapper.querySelector('.card');
      const rect = rectOf(cardEl);
      if (rect) faceUpSlotRects.set(slot, rect);
    }
    // Per-slot post-render face-up cards. `state.faceUpCard` is just
    // a mirror of `faceUpCards[0]`, so reading it would target the
    // wrong card for any draw from slot 1 or 2 — the replenishment
    // flip-in would animate "the new slot-0 card" out of the deck
    // even though the actual replenishment happened in slot N.
    const faceUpSlotCards: (Card | null)[] = snap.state.faceUpCards ?? [
      snap.state.faceUpCard,
    ];

    const plan: OpponentAnim[] = [];
    for (let i = 0; i < newEntries.length; i++) {
      const entry = newEntries[i];
      // Table-event branch: face-up expiry pairs (face_up_expired →
      // face_up_replenished with cause:'expired'). We pair them
      // explicitly so we can resolve `newCard` from the replenishment
      // entry (it carries the freshly-dealt card identity) rather than
      // re-reading the slot from the post-render state, which would
      // race with further events later in the same commit.
      if (entry.type === 'face_up_expired') {
        if (!deckPileRect) continue;
        const expiredSlot = entry.slot;
        const replenished = newEntries
          .slice(i + 1)
          .find(
            (e): e is Extract<MoveLogEntry, { type: 'face_up_replenished' }> =>
              e.type === 'face_up_replenished' &&
              e.slot === expiredSlot &&
              e.cause === 'expired',
          );
        const slotEl = document.querySelector(
          `.deck-faceup[data-face-up-slot="${expiredSlot}"] .card`,
        );
        const slotRect = rectOf(slotEl);
        if (!slotRect) continue;
        plan.push({
          kind: 'faceUpExpiry',
          slot: expiredSlot,
          expiredCard: entry.expiredCard,
          newCard: replenished ? replenished.card : null,
          slotRect,
          deckRect: deckPileRect,
        });
        continue;
      }
      // Mid-game mulligan: also a table-level event (visible to both
      // seats) even though it's player-attributed. The animation
      // mirrors the starting mulligan re-deal — old hand returns to
      // the deck (face-down ghosts, the shuffle erases identity from
      // the public view), new hand fans out face-up for self /
      // face-down for the opponent.
      //
      // Like face-up expiry, this runs in local pass-and-play too
      // because the mulligator IS the rendered "self" at click time
      // (the engine refuses an off-turn mulligan, so currentPlayer
      // matches `entry.player`), and we want their hand swap to read
      // as a deliberate redraw, not a silent DOM swap.
      if (entry.type === 'mulligan') {
        if (!deckPileRect) continue;
        // Local pass-and-play renders whichever seat is on-turn at
        // the bottom of the table; that seat is the only one who
        // can mulligan and is therefore always the rendered "self".
        // Bot/online keep their fixed seat at the bottom regardless
        // of turn order, so we compare seats explicitly.
        const mulliganIsSelf = isLocal ? true : entry.player === localSeat;
        const sourceEls = mulliganIsSelf
          ? (Array.from(document.querySelectorAll('.hand .hand-card')) as HTMLElement[])
          : (Array.from(document.querySelectorAll('.opponent-hand .card')) as HTMLElement[]);
        const oldRects = sourceEls.map((el) => el.getBoundingClientRect());
        if (oldRects.length === 0) continue;
        plan.push({
          kind: 'midMulligan',
          player: entry.player,
          isSelf: mulliganIsSelf,
          oldRects,
          deckRect: deckPileRect,
          newHand: entry.drawn,
        });
        continue;
      }
      // System-level entries we don't animate directly (claim, the
      // replenished-half of expiry consumed by the pair above, the
      // 'drawn'-cause replenishment that the per-seat draw animation
      // already covers, etc).
      if (!isPlayerLogEntry(entry)) continue;
      if (isLocal) continue;
      const isSelf = entry.player === localSeat;
      // Bot mode: the local human's draws are animated synchronously at
      // click time because the engine has full info — there's no need to
      // defer like online mode does. Skip the self-branch entirely.
      if (isSelf && opts.kind === 'bot') continue;
      if (isSelf) {
        // The orchestrator runs `play` fly animations optimistically at
        // click time. Deck and face-up draws are the exceptions:
        //   * Deck: we deferred the entire fly because the local client
        //     didn't know the drawn card identity until this broadcast.
        //   * Face-up: the fly-to-hand already ran (the actor knew the
        //     face-up card), but the *next-face-up* flip-in waited for
        //     this broadcast — the local deck is redacted, so the
        //     "next card" identity wasn't known until now.
        if (
          entry.type === 'draw' &&
          entry.source === 'deck' &&
          deckPileRect &&
          entry.card
        ) {
          plan.push({
            kind: 'selfDrawDeck',
            card: entry.card,
            deckRect: deckPileRect,
            beforeOwnHandRects: ownHandRects,
          });
        } else if (
          entry.type === 'draw' &&
          entry.source === 'faceUp' &&
          deckPileRect
        ) {
          const slot = entry.slot ?? 0;
          const nextFaceUpCard = faceUpSlotCards[slot] ?? null;
          if (nextFaceUpCard) {
            plan.push({
              kind: 'selfDrawFaceUp',
              slot,
              nextFaceUpCard,
              deckRect: deckPileRect,
            });
          }
        }
        continue;
      }
      if (entry.type === 'play' && oppHandLastRect) {
        const beforeTowerRects = snapshotRectsByKey(
          `.tower[data-lane-id="${entry.laneId}"] .tower-slots--opponent .slot.filled`,
        );
        plan.push({
          kind: 'play',
          card: entry.card,
          sourceRect: oppHandLastRect,
          laneId: entry.laneId,
          beforeTowerRects,
        });
      } else if (entry.type === 'draw') {
        if (entry.source === 'deck' && deckPileRect) {
          plan.push({ kind: 'drawDeck', deckRect: deckPileRect });
        } else if (entry.source === 'faceUp') {
          // Resolve the per-slot source rect AND per-slot next-card
          // from the entry's slot. Without this, both the fly-from
          // position and the replenishment card identity always
          // resolved to slot 0, so an opponent drawing slot 2 would
          // visually fly slot 0's card and flip a fresh slot-0 card
          // out of the deck.
          const slot = entry.slot ?? 0;
          const faceUpRect = faceUpSlotRects.get(slot);
          if (faceUpRect) {
            plan.push({
              kind: 'drawFaceUp',
              slot,
              revealedCard: entry.card,
              faceUpRect,
              deckRect: deckPileRect,
              nextFaceUpCard: faceUpSlotCards[slot] ?? null,
            });
          }
        }
      }
      // `claim` intentionally has no fly animation — the existing tower
      // recolor + ownership badge are sufficient.
    }
    return plan;
  }

  async function runOpponentMoveAnimations(plan: OpponentAnim[]): Promise<void> {
    if (!getAnimationsEnabled()) return;
    // Front-load the "rotating" visual overrides for every face-up
    // expiry in this plan BEFORE the for loop runs any animation. The
    // expiry items are sequenced after the player's action (draw / play)
    // in the plan, so without this pre-pass the soon-to-rotate slot
    // would be visibly showing its post-render new card + reset `5⏳`
    // timer during the player's draw animation, then "instant 5 → 0"
    // when the expiry iteration finally hides it. Pre-applying makes
    // the timer narrative read smoothly as `N → 0 → 5` from the first
    // frame after render.
    const expirySnapshots = new Map<number, FaceUpSlotSnapshot | null>();
    for (const item of plan) {
      if (item.kind !== 'faceUpExpiry') continue;
      expirySnapshots.set(item.slot, applyExpiredSlotOverrides(item.slot));
    }
    for (const item of plan) {
      if (item.kind === 'play') {
        const destEl = document.querySelector(
          '[data-just-placed="opp"]',
        ) as HTMLElement | null;
        const destRect = rectOf(destEl);
        if (destEl && destRect) {
          flipMove(
            `.tower[data-lane-id="${item.laneId}"] .tower-slots--opponent .slot.filled`,
            item.beforeTowerRects,
            {
              duration: TOWER_SORT_DURATION,
              stagger: TOWER_SORT_STAGGER,
              initialDelay: TOWER_SORT_INITIAL_DELAY,
            },
          );
          await flyCard(item.card, item.sourceRect, destRect, { hideDest: destEl });
        }
      } else if (item.kind === 'drawDeck') {
        const oppHandCards = document.querySelectorAll('.opponent-hand .card');
        const newBack = oppHandCards[oppHandCards.length - 1] as HTMLElement | null;
        const destRect = rectOf(newBack);
        if (newBack && destRect) {
          await flyCard(null, item.deckRect, destRect, {
            faceDown: true,
            hideDest: newBack,
          });
        }
      } else if (item.kind === 'selfDrawDeck') {
        const ownHandWrappers = Array.from(
          document.querySelectorAll('.hand .hand-card'),
        ) as HTMLElement[];
        if (ownHandWrappers.length === 0) continue;
        const newWrapper = ownHandWrappers[ownHandWrappers.length - 1];
        const newCardEl =
          (newWrapper.querySelector('.card') as HTMLElement | null) ?? newWrapper;
        const destRect = newCardEl.getBoundingClientRect();
        const existingWrappers = ownHandWrappers.slice(0, -1);
        flipFromBeforeRects(existingWrappers, item.beforeOwnHandRects);
        await flyCard(item.card, item.deckRect, destRect, { hideDest: newCardEl });
      } else if (item.kind === 'drawFaceUp') {
        const oppHandCards = document.querySelectorAll('.opponent-hand .card');
        const newBack = oppHandCards[oppHandCards.length - 1] as HTMLElement | null;
        const destRect = rectOf(newBack);
        // The replenishment lands back in the SAME slot the opponent
        // drew from, so target that wrapper specifically. Querying
        // `.deck-faceup .card` returned slot 0 every time and made
        // multi-slot draws flip a fresh card into the wrong position.
        const faceUpEl = document.querySelector(
          `.deck-faceup[data-face-up-slot="${item.slot}"] .card`,
        ) as HTMLElement | null;
        const newFaceUpRect = rectOf(faceUpEl);

        const animations: Promise<unknown>[] = [];
        if (newBack && destRect) {
          animations.push(
            flyCard(item.revealedCard, item.faceUpRect, destRect, { hideDest: newBack }),
          );
        }
        if (item.deckRect && newFaceUpRect && item.nextFaceUpCard && faceUpEl) {
          faceUpEl.style.visibility = 'hidden';
          animations.push(
            flipDeckTopToFaceUp(item.nextFaceUpCard, item.deckRect, newFaceUpRect).then(
              () => {
                faceUpEl.style.visibility = '';
              },
            ),
          );
        }
        await Promise.all(animations);
      } else if (item.kind === 'selfDrawFaceUp') {
        const faceUpEl = document.querySelector(
          `.deck-faceup[data-face-up-slot="${item.slot}"] .card`,
        ) as HTMLElement | null;
        const newFaceUpRect = rectOf(faceUpEl);
        if (faceUpEl && newFaceUpRect) {
          faceUpEl.style.visibility = 'hidden';
          await flipDeckTopToFaceUp(
            item.nextFaceUpCard,
            item.deckRect,
            newFaceUpRect,
          ).then(() => {
            faceUpEl.style.visibility = '';
          });
        }
      } else if (item.kind === 'midMulligan') {
        // Two-stage cascade mirroring the starting mulligan re-deal:
        //   1. Old hand flies face-down (identity erased by shuffle)
        //      into the deck pile.
        //   2. New hand fans out of the deck pile into the freshly-
        //      rendered hand slots — face-up for self (we know the
        //      identities from `entry.drawn`), face-down ghosts for
        //      the opponent (we never learn their hand).
        //
        // Critically we have to HIDE the freshly-rendered hand cards
        // BEFORE step 1: by the time this runs the renderer has
        // already swapped the DOM to the post-mulligan hand, so the
        // new cards sit at the exact same screen positions as the
        // pre-render `oldRects` we're flying back. Without hiding,
        // the user sees the new face-up cards stationary while
        // face-down ghosts fly away from "underneath" them — a
        // disorienting double-render. The deal cascade in step 2
        // then progressively re-reveals each card as its ghost
        // arrives via `onArrive`.
        const newWrappers = item.isSelf
          ? (Array.from(document.querySelectorAll('.hand .hand-card')) as HTMLElement[])
          : (Array.from(document.querySelectorAll('.opponent-hand .card')) as HTMLElement[]);
        if (newWrappers.length === 0) continue;
        // Skip the hide when animations are off — the cascade no-ops
        // immediately and would leave the cards permanently invisible.
        if (getAnimationsEnabled()) {
          for (const el of newWrappers) el.style.visibility = 'hidden';
        }
        await animateReturnToDeck(item.oldRects, item.deckRect, { stagger: 50 });
        const targets: DealTarget[] = newWrappers.map((el, idx) => ({
          rect: el.getBoundingClientRect(),
          element: el,
          card: item.isSelf ? (item.newHand[idx] ?? null) : null,
        }));
        await animateDealCascade(item.deckRect, targets);
      } else if (item.kind === 'faceUpExpiry') {
        // Two-stage rotation:
        //   1. Old card flies face-up from the slot to the deck pile
        //      so the player can read "that was the X going back" —
        //      the engine logs the card identity, so we don't lose
        //      info by showing the face during flight.
        //   2. A fresh card flips out of the deck into the now-empty
        //      slot, mirroring the `flipDeckTopToFaceUp` we already
        //      use for the post-draw replenishment animation.
        //
        // The slot's `.card` is already hidden and its timer pill is
        // already showing `0⏳` from the front-loaded
        // `applyExpiredSlotOverrides` pass above, so the slot reads
        // as "expired, rotating now" from the moment the post-render
        // paint hits — no `N → 5 → 0` flash if other animations
        // (e.g. the player's draw) run before this iteration.
        // Restoring the slot is the iteration's responsibility so
        // each rotation hands the slot back to the renderer
        // independently as it lands.
        //
        // If the deck ran out at the exact moment of expiry
        // (`newCard === null`) we only run stage 1 — there's nothing
        // to flip in and the slot won't re-render at all.
        const snapshot = expirySnapshots.get(item.slot) ?? null;
        try {
          await flyCard(item.expiredCard, item.slotRect, item.deckRect, {
            faceDown: false,
          });
          if (item.newCard) {
            const newSlotCard = snapshot?.slotWrapper.querySelector('.card') as
              | HTMLElement
              | null;
            const newSlotRect = rectOf(newSlotCard) ?? item.slotRect;
            await flipDeckTopToFaceUp(item.newCard, item.deckRect, newSlotRect);
          }
        } finally {
          restoreExpiredSlot(snapshot);
          expirySnapshots.delete(item.slot);
        }
      }
    }
  }

  /**
   * For online play we always want the local seat to be drawn at the bottom
   * of the felt regardless of whose turn it is. We achieve this by handing
   * the renderer a state whose `currentPlayer` is set to our seat — the
   * existing layout uses that as "view from this side." Disabled-state
   * checks use {@link liveCanAct} which looks at the authoritative state.
   */
  function perspectiveAdjust(state: GameState, seat: PlayerId): GameState {
    if (state.currentPlayer === seat) return state;
    const flipped: GameState = {
      ...state,
      currentPlayer: seat,
    };
    return flipped;
  }

  /** Render a possessive-style hand caption. The local seat (yours)
   *  always reads "Your hand" so the player gets a clear "this row is
   *  me" anchor regardless of whether they're logged in. Other seats
   *  use their username if they have one ("alice's hand"), or
   *  "Opponent's hand" for guest seats — never the bare "P2's hand"
   *  internal code, which reads like a bug.
   *
   *  `localSeat` is the seat playing this client (P1 or P2 in online,
   *  the bot-mode human seat, or `null` in pass-and-play where the
   *  device swaps between seats each turn — pass-and-play uses
   *  `currentPlayer` as a stand-in by passing it as `localSeat`). */
  function handLabelFor(
    seat: PlayerId,
    profiles: GameSnapshot['playerProfiles'],
    localSeat: PlayerId | null,
  ): string {
    if (seat === localSeat) return 'Your hand';
    const profile = profiles[seat];
    if (profile?.userId.startsWith('local-')) return 'Your hand';
    if (profile) return `${profile.username}'s hand`;
    return 'Opponent\u2019s hand';
  }

  /**
   * Drive a claim through the right UX path. There are three paths:
   *
   *   1. Reveal needed — open the modal so the player can see (and
   *      confirm) which hand cards will become public.
   *   2. Registry variant, no reveal needed — *still* open the modal:
   *      claiming burns a category permanently, so we always make the
   *      player explicitly confirm it (and pick an alternate if the
   *      override picker has one). Even when the auto-min is the only
   *      valid choice, the modal serves as a "are you sure you want
   *      to spend this slot?" gate.
   *   3. Classic, no reveal needed — apply directly. Classic claims
   *      have no per-claim choice, so an extra confirm step would be
   *      pure friction.
   */
  /**
   * Mid-game mulligan flow: apply on click, no confirm dialog.
   *
   * The button's hover tooltip describes the action and remaining
   * budget, and the render-time disabled-state gating prevents the
   * obviously-wrong cases (zero budget, already mulliganed this turn,
   * not your turn). A modal on every click was friction without
   * recovering any safety on top of those gates.
   */
  function triggerMidMulliganFlow(fromState: GameState): void {
    const actor = fromState.currentPlayer;
    const remaining = fromState.mulligansLeft[actor] ?? 0;
    if (remaining <= 0) return;
    // No confirm dialog: the button's hover tooltip already explains
    // what the action does and how many remain, and a modal on every
    // click is friction the user explicitly didn't want. Disabled-state
    // gating in the button render already prevents the obviously-wrong
    // cases (no budget left, already mulliganed this turn, not your
    // turn) so the click here is intentional.
    try {
      const next = applyMulligan(fromState, { player: actor });
      commitState(
        next,
        { type: 'mid-mulligan' },
        { selectedCardIndex: null, selectedLaneId: null },
      );
    } catch (err) {
      console.error(err);
      alert(err instanceof Error ? err.message : String(err));
    }
  }

  function triggerClaimFlow(fromState: GameState, laneId: number): void {
    const result = canClaimTower(fromState, fromState.currentPlayer, laneId);
    if (!result.canClaim) return;
    const autoCategory = result.registryClaim?.autoCategory;
    const apply = (chosenCategory: HandCategory | undefined = autoCategory) => {
      try {
        const next = applyClaim(fromState, {
          player: fromState.currentPlayer,
          laneId,
          cardsToReveal: result.cardsToReveal,
          claimCategory: chosenCategory,
        });
        commitState(
          next,
          { type: 'claim', laneId, claimCategory: chosenCategory },
          { selectedCardIndex: null, selectedLaneId: null },
        );
      } catch (err) {
        console.error(err);
        alert(err instanceof Error ? err.message : String(err));
      }
    };
    const isRegistry = fromState.config.variant === 'category-registry';
    if (result.needsReveal) {
      renderClaimModal({
        laneId,
        cardsToReveal: result.cardsToReveal,
        registryClaim: result.registryClaim,
        onConfirm: apply,
        onCancel: () => {
          // Nothing to undo — the claim attempt never mutated state.
          // The modal handles its own dismissal via backdrop / Esc /
          // Cancel button.
        },
      });
    } else if (isRegistry) {
      renderClaimModal({
        laneId,
        cardsToReveal: [],
        registryClaim: result.registryClaim,
        onConfirm: apply,
        onCancel: () => {},
      });
    } else {
      apply();
    }
  }

  function commitState(nextState: GameState, intent: Intent, nextSelection: Selection) {
    const oldState = mode.getSnapshot().state;
    // Pass-and-play swaps which seat the device "belongs to" between
    // turns, so the history viewer follows whoever just moved (their
    // perspective is the only one that ever existed in this device's
    // history). Online and bot matches always belong to the local
    // human, so we leave the history viewer pinned where init/reset
    // put it — otherwise scrubbing in a bot match could flip into the
    // bot's perspective after its turn lands.
    if (
      oldState.phase === 'play' &&
      nextState.phase === 'draw' &&
      opts.kind === 'local'
    ) {
      historyViewer = oldState.currentPlayer;
    }

    const playerSwitched = nextState.currentPlayer !== oldState.currentPlayer;

    selection = nextSelection;
    viewingIndex = null;

    // Pass-and-play needs the "hand off the device" overlay between turns.
    // In online mode there's nothing to hand off, so we skip it entirely.
    if (playerSwitched && !nextState.winner && opts.kind === 'local') {
      turnTransition = nextState.currentPlayer;
      mode.pauseTimer();
    }

    mode.commit(nextState, intent);
  }

  function updateSelection(nextSelection: Selection) {
    selection = nextSelection;
    doRender();
  }

  /**
   * Online-only "Abort / Resign" affordance. Maps the same UI button to two
   * very different server actions depending on whether any move has been
   * committed:
   *   - pre-move-1  → `mode.reset` (free abort, no rating impact).
   *   - mid-game    → `mode.resign` (opponent wins; will be a rated loss
   *                   once rating ships). Shown with a confirm to reduce
   *                   fat-finger concedes.
   * Post-game we don't render the button at all; rematch flows through the
   * "+ New" button / settings modal.
   */
  function handleAbortOrResign() {
    const snap = mode.getSnapshot();
    const live = snap.state;
    if (live.winner) return;
    // Once we've already initiated an abort/resign, ignore further
    // clicks. Without this guard, a user clicking the button twice
    // before the round-trip completes used to send a second intent
    // that the server rejected with "Match has been aborted", which
    // surfaced as a jarring browser-native alert popup.
    if (abortInFlight) return;
    // Phase-based abort policy: Abort is only legal while we're still
    // in `awaiting_ready`. Once both seats ready up the deal is
    // revealed and any exit becomes a Resign. The server enforces the
    // same rule; this client gate is a UX improvement (we show the
    // confirm dialog up front instead of letting the user click an
    // Abort that the server would reject with a toast).
    const inAbortWindow =
      opts.kind === 'online' && snap.matchPhase === 'awaiting_ready';
    if (inAbortWindow) {
      // Pre-handshake abort: kill the match entirely. The server tears
      // down the Match and broadcasts `match-aborted` to both sides;
      // the `onStatusChange('aborted')` listener below then opens the
      // abort modal. NOTE: we do NOT call `mode.reset()` — that would
      // reshuffle and keep the same match code alive, which is *not*
      // what the Abort affordance promises.
      const isOnline = opts.kind === 'online';
      if (isOnline && 'abort' in mode && typeof mode.abort === 'function') {
        // Flag the source so the aborted-status modal can say "You
        // backed out" vs "Your opponent aborted". The match-aborted
        // broadcast doesn't distinguish who pulled the trigger.
        didLocalAbort = true;
        abortInFlight = true;
        markLeaveButtonPending('Aborting…');
        mode.abort();
      } else {
        // Local / hot-seat modes don't have a server-side match to tear
        // down; the closest equivalent is returning to the lobby.
        window.location.assign('/');
      }
      return;
    }
    const confirmed = window.confirm(
      'Resign this match? Your opponent will win. (Counts as a rated loss when the match is rated.)',
    );
    if (!confirmed) return;
    abortInFlight = true;
    markLeaveButtonPending('Resigning…');
    const seat = mode.getLocalPlayer();
    mode.resign(seat);
  }

  /** Disable the in-game leave button and update its label so the user
   *  sees immediate confirmation that their click landed. We intentionally
   *  patch the existing DOM node instead of triggering a full re-render
   *  — re-rendering during the abort window would clobber any in-flight
   *  game-end animations, and a single button update is cheap. */
  function markLeaveButtonPending(label: string): void {
    const btn = document.querySelector(
      '.history-panel .btn-history-leave',
    ) as HTMLButtonElement | null;
    if (!btn) return;
    btn.disabled = true;
    btn.textContent = label;
    btn.setAttribute('aria-busy', 'true');
  }

  /**
   * Mobile UX: when the player taps a move in the history panel, the board
   * might be scrolled off the top of the screen (stacked layout ≤940 px).
   * If so, bring the board back into view so they can actually see what
   * changed. If the board is already visible — which is always the case on
   * desktop's side-by-side layout — this is a no-op, so prev/next-spamming
   * on desktop doesn't cause phantom scroll jitter.
   */
  function scrollBoardIntoViewIfNeeded() {
    const table = document.querySelector('.table');
    if (!(table instanceof HTMLElement)) return;
    const rect = table.getBoundingClientRect();
    const viewportH = window.innerHeight || document.documentElement.clientHeight;
    const isVisible = rect.bottom > 0 && rect.top < viewportH;
    if (isVisible) return;
    const reducedMotion = !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    table.scrollIntoView({
      behavior: reducedMotion ? 'auto' : 'smooth',
      block: 'start',
    });
  }

  function navigateTo(index: number | null) {
    scrollBoardIntoViewIfNeeded();

    if (replayPromise) {
      pendingNavigateTarget = index;
      finishAllAnimations();
      return;
    }

    const snap = mode.getSnapshot();
    const liveIdx = snap.stateHistory.length - 1;
    const fromActual = viewingIndex === null ? liveIdx : viewingIndex;
    const toActual = index === null ? liveIdx : index;
    const isStepForward = toActual === fromActual + 1 && toActual >= 1;
    // Special-case the deal → post-mulligan transition (idx -1 → 0).
    // The -1 sentinel is only valid when a starting mulligan happened
    // (snap.dealState is populated), so we gate on that too. Handled
    // via its own animation routine since there's no MoveLogEntry to
    // drive the standard `runReplayStep` path.
    const isStartingMulliganStep =
      fromActual === -1 && toActual === 0 && snap.dealState != null;

    if (isStartingMulliganStep && getAnimationsEnabled()) {
      const promise = runStartingMulliganReplay(toActual, index);
      replayPromise = promise;
      promise.finally(() => {
        if (replayPromise === promise) replayPromise = null;
        if (pendingNavigateTarget !== undefined) {
          const next = pendingNavigateTarget;
          pendingNavigateTarget = undefined;
          navigateTo(next);
        }
      });
      return;
    }

    if (isStepForward && getAnimationsEnabled()) {
      const fromState = snap.stateHistory[fromActual];
      const toState = snap.stateHistory[toActual];
      // One commit can append multiple log entries (e.g. a `draw` plus
      // `face_up_replenished` from the immediate replenishment, plus
      // any timer-driven `face_up_expired` / `face_up_replenished`
      // from the turn-end tick). Walk back to the most recent
      // player-attributed entry so the replay animation keys off the
      // actual move the user clicked, not whichever system event
      // happens to be at the tail. Without this fix, a face-up draw
      // in the registry variant would frequently skip its replay
      // animation because the tail is `face_up_replenished`.
      let action: MoveLogEntry | null = null;
      for (let i = toState.moveLog.length - 1; i >= fromState.moveLog.length; i--) {
        const e = toState.moveLog[i];
        if (isPlayerLogEntry(e)) {
          action = e;
          break;
        }
      }
      if (
        action &&
        (action.type === 'play' || action.type === 'draw' || action.type === 'mulligan')
      ) {
        const promise = runReplayStep(toActual, index, action);
        replayPromise = promise;
        promise.finally(() => {
          if (replayPromise === promise) replayPromise = null;
          if (pendingNavigateTarget !== undefined) {
            const next = pendingNavigateTarget;
            pendingNavigateTarget = undefined;
            navigateTo(next);
          }
        });
        return;
      }
    }

    replayPerspective = null;
    viewingIndex = index;
    doRender();
  }

  /** Snapshot of a face-up slot's pre-rotation DOM state so the expiry
   *  animation can override its presentation ("hide card, show 0⏳
   *  urgent") and then restore the renderer's values when the rotation
   *  finishes. Same shape used by both the live opponent-move pipeline
   *  and the replay forward-step animation. */
  interface FaceUpSlotSnapshot {
    slotWrapper: HTMLElement;
    cardEl: HTMLElement | null;
    timerEl: HTMLElement | null;
    originalTimerText: string | null;
    wasUrgent: boolean;
  }

  /**
   * Switch a face-up slot into "rotating" visual state so its timer
   * narrative reads as `N → 0 → 5` instead of jumping `N → 5` while the
   * old card is still on its way back to the deck:
   *   * The slot's `.card` child is hidden (renderer has already
   *     swapped in the new card; without this the new card would sit
   *     visible during adjacent animations like the player's draw
   *     animation that runs ahead of the expiry).
   *   * The timer pill is forced to `0⏳` + `urgent` so the badge
   *     reads "expired, rotating now" while the old card flies to the
   *     deck and the new card flips in.
   *
   * Returns the snapshot for {@link restoreExpiredSlot} to revert
   * once the rotation completes. Returns `null` when the slot DOM is
   * gone (the deck overlay can re-render mid-flight in rare races).
   */
  function applyExpiredSlotOverrides(slot: number): FaceUpSlotSnapshot | null {
    const slotWrapper = document.querySelector(
      `.deck-faceup[data-face-up-slot="${slot}"]`,
    ) as HTMLElement | null;
    if (!slotWrapper) return null;
    const cardEl = slotWrapper.querySelector('.card') as HTMLElement | null;
    const timerEl = slotWrapper.querySelector('.deck-faceup-timer') as HTMLElement | null;
    const snapshot: FaceUpSlotSnapshot = {
      slotWrapper,
      cardEl,
      timerEl,
      originalTimerText: timerEl?.textContent ?? null,
      wasUrgent: timerEl?.classList.contains('urgent') ?? false,
    };
    if (cardEl) cardEl.style.visibility = 'hidden';
    if (timerEl) {
      timerEl.textContent = '0\u23F3\uFE0E';
      timerEl.classList.add('urgent');
    }
    return snapshot;
  }

  /**
   * Revert the overrides applied by {@link applyExpiredSlotOverrides}.
   * Safe to call with `null` so the expiry animation's `finally` can
   * unconditionally restore without an explicit guard. Restores the
   * original `urgent` class (the new card may legitimately be at a
   * low timer that should keep the urgent styling — we shouldn't
   * strip it if it wasn't ours to strip).
   */
  function restoreExpiredSlot(snapshot: FaceUpSlotSnapshot | null): void {
    if (!snapshot) return;
    if (snapshot.cardEl) snapshot.cardEl.style.visibility = '';
    if (snapshot.timerEl) {
      if (snapshot.originalTimerText !== null) {
        snapshot.timerEl.textContent = snapshot.originalTimerText;
      }
      if (!snapshot.wasUrgent) snapshot.timerEl.classList.remove('urgent');
    }
  }

  /** Pre-render snapshot of the data needed to replay a single
   *  end-of-turn face-up timer expiry. Captured *before* the post-render
   *  swaps the slot to its new card so the expired card's flight starts
   *  from where it visibly was, not from where its replacement landed. */
  interface ReplayExpiry {
    slot: number;
    expiredCard: Card;
    /** `null` when the deck ran out at the exact moment of expiry —
     *  stage 1 (return-to-deck) still runs but stage 2 (flip-in) is
     *  skipped because the slot won't re-render at all. */
    newCard: Card | null;
    preSlotRect: DOMRect;
    preDeckRect: DOMRect;
  }

  /**
   * Walk the moveLog entries committed in this replay step and pair up
   * `face_up_expired` / `face_up_replenished:expired` entries by slot so
   * we can animate each rotation as a single "flew out → flipped in"
   * sequence. The replenishment entry carries the freshly-dealt card
   * identity, which is what we need for stage 2; we wouldn't be able to
   * recover it from the post-render state because a single commit can
   * produce multiple expiries that overwrite each other in the slot.
   *
   * Skips entries without a matching pair (defensive — shouldn't happen
   * in practice but keeps us from animating ghosts). Skips slot rects
   * we can't measure (e.g. slot DOM hasn't been laid out yet).
   */
  function collectReplayExpiries(
    fromState: GameState,
    toState: GameState,
    preDeckRect: DOMRect | null,
  ): ReplayExpiry[] {
    const out: ReplayExpiry[] = [];
    if (!preDeckRect) return out;
    const pending = new Map<number, Card>();
    for (let i = fromState.moveLog.length; i < toState.moveLog.length; i++) {
      const e = toState.moveLog[i];
      if (e.type === 'face_up_expired') {
        pending.set(e.slot, e.expiredCard);
        continue;
      }
      if (e.type !== 'face_up_replenished') continue;
      if (e.cause !== 'expired') continue;
      const expiredCard = pending.get(e.slot);
      if (expiredCard === undefined) continue;
      pending.delete(e.slot);
      const slotEl = document.querySelector(
        `.deck-faceup[data-face-up-slot="${e.slot}"] .card`,
      );
      const slotRect = rectOf(slotEl);
      if (!slotRect) continue;
      out.push({
        slot: e.slot,
        expiredCard,
        newCard: e.card,
        preSlotRect: slotRect,
        preDeckRect,
      });
    }
    return out;
  }

  /**
   * Front-load the "rotating" visual overrides for every replay expiry
   * in one pass. Each entry's slot gets its `.card` hidden and its
   * timer pill forced to `0⏳ urgent` immediately, so the post-render
   * paint never shows the new card + reset `5⏳` even if the action
   * animation (play / draw fly) runs ahead of the rotation. Returns
   * the snapshot map keyed by slot for {@link runReplayExpiries} to
   * consume in its iteration `finally`.
   */
  function applyAllReplayExpiryOverrides(
    expiries: ReplayExpiry[],
  ): Map<number, FaceUpSlotSnapshot | null> {
    const snapshots = new Map<number, FaceUpSlotSnapshot | null>();
    for (const item of expiries) {
      snapshots.set(item.slot, applyExpiredSlotOverrides(item.slot));
    }
    return snapshots;
  }

  /**
   * Run captured expiry animations sequentially after the main action
   * animation. Same two-stage rotation as the live `faceUpExpiry`
   * branch in `runOpponentMoveAnimations`:
   *   1. Expired card flies face-up from its old slot rect into the
   *      deck pile so the user can read "that was the X going back".
   *   2. New card flips out of the deck into the (post-render) slot.
   *
   * Expects snapshots to have been pre-applied via
   * {@link applyAllReplayExpiryOverrides} immediately after the
   * post-state `doRender()` — otherwise the action animation would
   * run with the slot showing the new card + reset `5⏳` and the user
   * would see a `N → 5 → 0` flash before stage 1 starts (each step in
   * the chain skips by ~250ms which is well over a frame). Restores
   * each slot in its own iteration `finally` so a thrown animation
   * can't leave the slot permanently obscured.
   */
  async function runReplayExpiries(
    expiries: ReplayExpiry[],
    snapshots: Map<number, FaceUpSlotSnapshot | null>,
  ): Promise<void> {
    for (const item of expiries) {
      const snapshot = snapshots.get(item.slot) ?? null;
      try {
        await flyCard(item.expiredCard, item.preSlotRect, item.preDeckRect, {
          faceDown: false,
        });
        if (item.newCard) {
          const newSlotCard = snapshot?.slotWrapper.querySelector('.card') as
            | HTMLElement
            | null;
          const newSlotRect = rectOf(newSlotCard) ?? item.preSlotRect;
          await flipDeckTopToFaceUp(item.newCard, item.preDeckRect, newSlotRect);
        }
      } finally {
        restoreExpiredSlot(snapshot);
        snapshots.delete(item.slot);
      }
    }
  }

  async function runReplayStep(
    toActualIdx: number,
    finalIndex: number | null,
    action: MoveLogEntry,
  ): Promise<void> {
    if (action.type !== 'play' && action.type !== 'draw' && action.type !== 'mulligan') return;

    try {
      const replaySnap = mode.getSnapshot();
      const fromState = replaySnap.stateHistory[toActualIdx - 1];
      const toState = replaySnap.stateHistory[toActualIdx];
      const gameOver = !!replaySnap.stateHistory[replaySnap.stateHistory.length - 1].winner;
      const isOwn = action.player === historyViewer;
      const showFaceUp =
        action.type === 'play' ||
        (action.type === 'draw' && action.source === 'faceUp') ||
        action.type === 'mulligan' ||
        gameOver ||
        isOwn;

      replayPerspective = historyViewer;
      viewingIndex = toActualIdx - 1;
      doRender();

      // Capture pre-render expiry rects now, while the slot DOM still
      // shows the about-to-expire cards. Mulligan never triggers an
      // end-of-turn tick (it stays in the play phase), so we only
      // bother for play / draw — but collecting here costs nothing
      // for a turn with no expiries (the helper returns []).
      const preDeckRect = rectOf(document.querySelector('.deck-pile .card'));
      const expiries =
        fromState && toState && action.type !== 'mulligan'
          ? collectReplayExpiries(fromState, toState, preDeckRect)
          : [];
      // Pre-applied AFTER each branch's post-state doRender(). Declared
      // here so the post-action `runReplayExpiries` call below can see
      // it regardless of which branch ran.
      let expirySnapshots: Map<number, FaceUpSlotSnapshot | null> = new Map();

      if (action.type === 'mulligan') {
        // Replay the mulligan as a deck-cascade just like the live
        // animation: discarded hand flies face-down back into the
        // deck pile, fresh hand fans out from the deck. Self side
        // shows the new identities (we know them from `action.drawn`);
        // opponent side stays face-down because the broadcast view
        // never reveals their hand.
        //
        // Same hide-first dance as the live mid-mulligan: once we
        // render the post-mulligan state, the new cards occupy the
        // exact slots we're about to fly ghosts out of. Without
        // hiding them, the user would see the new face-up hand
        // stationary while face-down ghosts pull away from
        // underneath them. The deal cascade in step 2 re-reveals
        // each card as its ghost lands via `onArrive`.
        const handSelector = isOwn ? '.hand' : '.opponent-hand';
        const childSelector = isOwn ? '.hand-card' : ':scope > *';
        const handEl = document.querySelector(handSelector);
        const deckPileRect = rectOf(document.querySelector('.deck-pile .card'));
        if (!handEl || !deckPileRect) return;

        ensureRectsVisible([handEl, document.querySelector('.deck-pile')]);
        const oldRects = Array.from(handEl.querySelectorAll(childSelector)).map((el) =>
          el.getBoundingClientRect(),
        );

        viewingIndex = toActualIdx;
        doRender();

        const newHandEl = document.querySelector(handSelector);
        if (!newHandEl) return;
        const newWrappers = Array.from(newHandEl.querySelectorAll(childSelector)) as HTMLElement[];
        // Skip the hide when animations are off — the cascade no-ops
        // immediately and would leave the cards permanently invisible.
        if (getAnimationsEnabled()) {
          for (const el of newWrappers) el.style.visibility = 'hidden';
        }

        await animateReturnToDeck(oldRects, deckPileRect, { stagger: 50 });
        const targets: DealTarget[] = newWrappers.map((el, idx) => ({
          rect: el.getBoundingClientRect(),
          element: el,
          card: isOwn ? (action.drawn[idx] ?? null) : null,
        }));
        await animateDealCascade(deckPileRect, targets);
      } else if (action.type === 'play') {
        const handSelector = isOwn ? '.hand' : '.opponent-hand';
        const childSelector = isOwn ? '.hand-card' : ':scope > *';
        const handEl = document.querySelector(handSelector);
        const towerSideSelector = isOwn
          ? '.tower-slots:not(.tower-slots--opponent)'
          : '.tower-slots--opponent';
        const towerSelector =
          `.tower[data-lane-id="${action.laneId}"] ${towerSideSelector} .slot.filled`;
        const beforeTowerRects = snapshotRectsByKey(towerSelector);

        let sourceEl: Element | null = null;
        let beforeOwnRects: Map<string, DOMRect> = new Map();
        let beforeOppRects: DOMRect[] = [];

        if (isOwn) {
          sourceEl = document.querySelector(
            `.hand .hand-card[data-card-key="${cardKey(action.card)}"] .card`,
          );
          beforeOwnRects = snapshotRectsByKey('.hand .hand-card');
          beforeOwnRects.delete(cardKey(action.card));
        } else if (handEl) {
          const oppCards = Array.from(handEl.querySelectorAll(childSelector));
          sourceEl = oppCards[oppCards.length - 1] ?? null;
          beforeOppRects = oppCards.slice(0, -1).map((el) => el.getBoundingClientRect());
        }

        const towerEl = document.querySelector(`.tower[data-lane-id="${action.laneId}"]`);
        ensureRectsVisible([sourceEl, towerEl]);

        const sourceRect = rectOf(sourceEl);
        if (!sourceRect) return;

        viewingIndex = toActualIdx;
        doRender();
        // Immediately mask any expiring face-up slot's post-render
        // state so the fly-to-tower animation below doesn't read
        // against a slot displaying the new card + reset `5⏳`. The
        // override holds until `runReplayExpiries` restores it.
        expirySnapshots = applyAllReplayExpiryOverrides(expiries);

        const destSelector = isOwn ? '[data-just-placed="me"]' : '[data-just-placed="opp"]';
        const destEl = document.querySelector(destSelector) as HTMLElement | null;
        const destRect = rectOf(destEl);
        if (!destEl || !destRect) return;

        if (isOwn) {
          flipMove('.hand .hand-card', beforeOwnRects);
        } else {
          const newOppEls = Array.from(
            document.querySelectorAll(`${handSelector} ${childSelector}`),
          );
          flipFromBeforeRects(newOppEls, beforeOppRects);
        }
        flipMove(towerSelector, beforeTowerRects, {
          duration: TOWER_SORT_DURATION,
          stagger: TOWER_SORT_STAGGER,
          initialDelay: TOWER_SORT_INITIAL_DELAY,
        });

        await flyCard(action.card, sourceRect, destRect, {
          hideDest: destEl,
          faceDown: !showFaceUp,
        });
      } else if (action.type === 'draw') {
        const handSelector = isOwn ? '.hand' : '.opponent-hand';
        const childSelector = isOwn ? '.hand-card' : ':scope > *';
        const handEl = document.querySelector(handSelector);
        // Pick the correct face-up slot rather than always slot 0 —
        // a draw from slot 2 in registry mode would otherwise replay
        // as if the player took the leftmost card, which makes the
        // history visually lie about which card was chosen.
        const drawSlot = action.source === 'faceUp' ? action.slot ?? 0 : 0;
        const deckEl =
          action.source === 'deck'
            ? document.querySelector('.deck-pile .card')
            : document.querySelector(
                `.deck-faceup[data-face-up-slot="${drawSlot}"] .card`,
              );
        const drawnCard = action.card;
        if (!deckEl || !handEl || !drawnCard) return;

        ensureRectsVisible([deckEl, handEl]);

        const sourceRect = rectOf(deckEl);
        if (!sourceRect) return;

        let deckPileRect: DOMRect | null = null;
        let faceUpSlotRect: DOMRect | null = null;
        let nextFaceUpCard: Card | null = null;
        if (action.source === 'faceUp') {
          deckPileRect = rectOf(document.querySelector('.deck-pile .card'));
          faceUpSlotRect = sourceRect;
          nextFaceUpCard = mode.getSnapshot().stateHistory[toActualIdx].faceUpCard;
        }

        const beforeChildRects = Array.from(handEl.querySelectorAll(childSelector)).map((el) =>
          el.getBoundingClientRect(),
        );

        viewingIndex = toActualIdx;
        doRender();
        // Mask expiring face-up slots before the draw fly runs so the
        // user doesn't see a `N → 5 → 0` flash on the rotating slot
        // during the draw-to-hand animation. Restored per-slot inside
        // `runReplayExpiries`.
        expirySnapshots = applyAllReplayExpiryOverrides(expiries);

        const newHandEl = document.querySelector(handSelector);
        if (!newHandEl) return;
        const newCards = Array.from(newHandEl.querySelectorAll(childSelector));
        const newCardEl = newCards[newCards.length - 1] as HTMLElement | undefined;
        if (!newCardEl) return;
        const destRect = newCardEl.getBoundingClientRect();

        const existingCards = newCards.slice(0, -1);
        flipFromBeforeRects(existingCards, beforeChildRects);

        const animations: Promise<unknown>[] = [
          flyCard(drawnCard, sourceRect, destRect, {
            hideDest: newCardEl,
            faceDown: !showFaceUp,
          }),
        ];

        if (action.source === 'faceUp' && deckPileRect && faceUpSlotRect && nextFaceUpCard) {
          // Same per-slot wrapper for the replenishment flip-in: the
          // fresh card lands back in the slot the player drew from,
          // not slot 0.
          const newFaceUpEl = document.querySelector(
            `.deck-faceup[data-face-up-slot="${drawSlot}"] .card`,
          ) as HTMLElement | null;
          if (newFaceUpEl) newFaceUpEl.style.visibility = 'hidden';
          animations.push(
            flipDeckTopToFaceUp(nextFaceUpCard, deckPileRect, faceUpSlotRect).then(() => {
              if (newFaceUpEl) newFaceUpEl.style.visibility = '';
            }),
          );
        }

        await Promise.all(animations);
      }

      // After the player's action finishes, replay any end-of-turn
      // face-up timer expiries that fired inside `advanceToNextPlayer`
      // for this commit. Runs sequentially in slot order so the user
      // can read each rotation distinctly rather than seeing two
      // overlapping flights. No-op for mulligan turns and for turns
      // where no slot's timer hit zero. Overrides were pre-applied in
      // the branch that handled the action so the user has been
      // looking at `0⏳` slots throughout the action animation rather
      // than seeing them flash through `1 → 5` before this point.
      await runReplayExpiries(expiries, expirySnapshots);
    } finally {
      replayPerspective = null;
      viewingIndex = finalIndex;
      doRender();
    }
  }

  /**
   * Replay the starting-hand mulligan transition when the user steps
   * forward from the deal row (viewingIndex === -1) to the first
   * playable state (viewingIndex === 0). Mirrors the live cascade in
   * `runDealAnimations` for the `mulligan_window → playing` edge:
   *   1. Each accepting seat's pre-mulligan hand flies face-down back
   *      into the deck (parallel across seats).
   *   2. The fresh hand fans out of the deck — face-up for the
   *      perspective seat (we know their cards from `stateHistory[0]`)
   *      and face-down ghosts for the opponent (their hand stays
   *      hidden while the match is live).
   *
   * Only the seats that actually mulliganed get animated; a seat that
   * declined keeps their dealt cards in place and is skipped on both
   * stages. If neither seat mulliganed (defensive — `dealState` is
   * supposed to be `null` in that case) we snap straight to the
   * post-state with no animation rather than running an empty cascade.
   */
  async function runStartingMulliganReplay(
    toActualIdx: number,
    finalIndex: number | null,
  ): Promise<void> {
    try {
      const replaySnap = mode.getSnapshot();
      const dealState = replaySnap.dealState;
      const post0 = replaySnap.stateHistory[0];
      if (!dealState || !post0) {
        return;
      }

      // Determine which seats actually mulliganed by diffing hands.
      // `phaseState.*.mulligan === 'accept'` is the authoritative signal,
      // but we also require the post-state hand to differ from dealState
      // so a hypothetical "accepted but redrew the identical hand" edge
      // doesn't animate a no-op.
      const handsEqual = (a: readonly Card[], b: readonly Card[]) =>
        a.length === b.length && a.every((c, i) => cardKey(c) === cardKey(b[i]));
      const mulliganed: Record<PlayerId, boolean> = {
        P1:
          replaySnap.phaseState.P1.mulligan === 'accept' &&
          !handsEqual(dealState.players.P1.hand, post0.players.P1.hand),
        P2:
          replaySnap.phaseState.P2.mulligan === 'accept' &&
          !handsEqual(dealState.players.P2.hand, post0.players.P2.hand),
      };
      if (!mulliganed.P1 && !mulliganed.P2) return;

      // Render the pre-mulligan ("as dealt") state so we can capture
      // the hand-card rects before they're swapped out of the DOM.
      replayPerspective = historyViewer;
      viewingIndex = -1;
      doRender();

      const perspectiveSeat = historyViewer;
      const oppSeat: PlayerId = perspectiveSeat === 'P1' ? 'P2' : 'P1';
      const ownHandEl = document.querySelector('.hand');
      const oppHandEl = document.querySelector('.opponent-hand');
      const deckPileRect = rectOf(document.querySelector('.deck-pile .card'));
      if (!deckPileRect) return;

      const oldOwnRects =
        mulliganed[perspectiveSeat] && ownHandEl
          ? Array.from(ownHandEl.querySelectorAll('.hand-card')).map((el) =>
              el.getBoundingClientRect(),
            )
          : [];
      const oldOppRects =
        mulliganed[oppSeat] && oppHandEl
          ? Array.from(oppHandEl.querySelectorAll(':scope > *')).map((el) =>
              el.getBoundingClientRect(),
            )
          : [];

      viewingIndex = toActualIdx;
      doRender();

      const newOwnHandEl = document.querySelector('.hand');
      const newOppHandEl = document.querySelector('.opponent-hand');
      const ownWrappers =
        mulliganed[perspectiveSeat] && newOwnHandEl
          ? (Array.from(newOwnHandEl.querySelectorAll('.hand-card')) as HTMLElement[])
          : [];
      const oppWrappers =
        mulliganed[oppSeat] && newOppHandEl
          ? (Array.from(newOppHandEl.querySelectorAll(':scope > *')) as HTMLElement[])
          : [];

      // Hide-first dance: the renderer has already swapped to the
      // post-mulligan hand, so the new cards sit at the same screen
      // positions as the `oldRects` we're flying ghosts out of.
      // Without hiding them the user would see the new hand sitting
      // still while face-down ghosts pull away from underneath. The
      // deal cascade in stage 2 re-reveals each card as its ghost
      // lands via `onArrive`. Skip the hide when animations are off
      // so the no-op cascade doesn't leave the cards permanently
      // invisible.
      if (getAnimationsEnabled()) {
        for (const el of ownWrappers) el.style.visibility = 'hidden';
        for (const el of oppWrappers) el.style.visibility = 'hidden';
      }

      const flights: Promise<void>[] = [];
      if (oldOwnRects.length > 0) {
        flights.push(animateReturnToDeck(oldOwnRects, deckPileRect, { stagger: 50 }));
      }
      if (oldOppRects.length > 0) {
        flights.push(animateReturnToDeck(oldOppRects, deckPileRect, { stagger: 50 }));
      }
      if (flights.length > 0) await Promise.all(flights);

      const cascades: Promise<void>[] = [];
      if (ownWrappers.length > 0) {
        const newHand = post0.players[perspectiveSeat].hand;
        const ownTargets: DealTarget[] = ownWrappers.map((el, idx) => ({
          rect: el.getBoundingClientRect(),
          element: el,
          card: newHand[idx] ?? null,
        }));
        cascades.push(animateDealCascade(deckPileRect, ownTargets));
      }
      if (oppWrappers.length > 0) {
        const oppTargets: DealTarget[] = oppWrappers.map((el) => ({
          rect: el.getBoundingClientRect(),
          element: el,
          card: null,
        }));
        cascades.push(animateDealCascade(deckPileRect, oppTargets));
      }
      if (cascades.length > 0) await Promise.all(cascades);
    } finally {
      replayPerspective = null;
      viewingIndex = finalIndex;
      doRender();
    }
  }

  function resetGame(timeControl: TimeControl = mode.getSnapshot().timeControl) {
    overlayRef.open = false;
    historyViewer = opts.kind === 'online' ? opts.seat : 'P1';
    postGameRevealOpponentHand = true;
    turnTransition = null;
    prevLogLen = 0;
    handDisplayOrders.P1 = null;
    handDisplayOrders.P2 = null;
    document.body.classList.remove('dragging-card');
    viewingIndex = null;
    selection = { selectedCardIndex: null, selectedLaneId: null };
    mode.reset({ timeControl });
  }

  // Keyboard scrubbing for the in-game move history. Left / Right step
  // through past moves; Home / End jump to the deal / live position.
  // Skipped when focus is in a text input or contenteditable so typing
  // and form interaction stay unaffected. We leave the listener installed
  // for the lifetime of the page — when the user navigates away the
  // game DOM is gone, so the `.table` guard makes the handler a no-op.
  function onHistoryKey(e: KeyboardEvent) {
    const target = e.target;
    if (target instanceof HTMLElement) {
      if (/input|textarea|select/i.test(target.tagName)) return;
      if (target.isContentEditable) return;
    }
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (!app.querySelector('.table')) return;

    const snap = mode.getSnapshot();
    const liveIdx = snap.stateHistory.length - 1;
    // When a starting mulligan happened the mode hands us a synthesized
    // pre-mulligan state on snap.dealState; treat -1 as a valid history
    // position to its left so ArrowLeft / Home can reach it.
    const leftmostIdx = snap.dealState ? -1 : 0;
    const cur = viewingIndex === null ? liveIdx : viewingIndex;
    if (e.key === 'ArrowLeft') {
      e.preventDefault();
      navigateTo(Math.max(leftmostIdx, cur - 1));
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      const next = cur + 1;
      navigateTo(next >= liveIdx ? null : next);
    } else if (e.key === 'Home') {
      e.preventDefault();
      navigateTo(leftmostIdx);
    } else if (e.key === 'End') {
      e.preventDefault();
      navigateTo(null);
    }
  }
  if (activeHistoryKeyHandler) {
    document.removeEventListener('keydown', activeHistoryKeyHandler);
  }
  activeHistoryKeyHandler = onHistoryKey;
  document.addEventListener('keydown', onHistoryKey);

  doRender();
}
