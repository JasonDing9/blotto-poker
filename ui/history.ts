import type {
  ClaimedCategoryEntry,
  GameState,
  HandCategory,
  MoveLogEntry,
  PlayerId,
} from '../game/types.ts';
import { isPlayerLogEntry } from '../game/types.ts';
import { shortCard } from './cards.ts';

/** Compact human label for each poker category — used in the registry
 *  strip and tooltips, deliberately shorter than the rules-page
 *  spelling so the strip stays one line at modest widths. Exported so
 *  the per-tower claim badge can render the same shortform in the
 *  same casing without forking labels across two files. */
export const REGISTRY_LABELS: Record<HandCategory, string> = {
  RoyalFlush: 'Royal',
  StraightFlush: 'SF',
  FourOfAKind: 'Quads',
  FullHouse: 'FH',
  Flush: 'Flush',
  Straight: 'Str',
  ThreeOfAKind: 'Trips',
  TwoPair: '2P',
  OnePair: 'Pair',
  HighCard: 'High',
};

export interface ActionLine {
  text: string;
  cssClass: string;
  logIdx: number;
}

/**
 * Build a `logIdx → stateHistoryIdx` lookup table.
 *
 * Each `commit()` in a mode pushes exactly one entry to `stateHistory`
 * but can push *multiple* entries to `moveLog`: a face-up draw, for
 * example, emits a `draw` plus a `face_up_replenished`, and an
 * end-of-turn timer expiry adds a `face_up_expired` + a second
 * `face_up_replenished` per slot that rotated. So `logIdx + 1` is NOT
 * a valid `stateHistory` index once any face-up rotation has happened
 * (the moveLog "runs ahead" of stateHistory by however many system
 * entries have accumulated).
 *
 * `stateHistory[k]` is the snapshot *after* the k-th commit. All log
 * entries `[stateHistory[k-1].moveLog.length, stateHistory[k].moveLog.length)`
 * were produced by that k-th commit, so navigating to "the state right
 * after this log entry" is `stateHistory[mapping[logIdx]]` regardless
 * of where the entry sits inside its commit.
 */
function buildLogToStateIdx(stateHistory: GameState[]): number[] {
  const mapping: number[] = [];
  for (let k = 1; k < stateHistory.length; k++) {
    const prevLen = stateHistory[k - 1].moveLog.length;
    const curLen = stateHistory[k].moveLog.length;
    for (let i = prevLen; i < curLen; i++) {
      mapping[i] = k;
    }
  }
  return mapping;
}

interface CategorizedActions {
  /** Mid-game mulligan (category-registry variant). At most one per
   *  turn — engine enforces — so a single-entry slot is sufficient.
   *  Rendered as the first row of the turn, above play/claim, since
   *  in-engine the mulligan happens before the player's primary
   *  action. `null` for turns without a mulligan and for the classic
   *  variant (which rejects the action). */
  mulligan: ActionLine | null;
  claims: ActionLine[];
  play: ActionLine | null;
  draw: ActionLine | null;
  /** Face-up pool slots that expired *during this seat's
   *  end-of-turn tick* (i.e. the engine emitted them inside
   *  `advanceToNextPlayer` after this player's draw). Each entry is a
   *  paired summary "↻ slot N: K♦→7♣" — the card that rotated out and
   *  what replaced it. Always empty for variants without a face-up
   *  timer (today: classic), and empty for turns where no slot
   *  expired. */
  faceUpRotations: ActionLine[];
  endIdx: number;
}

export interface HistoryRound {
  round: number;
  p1: CategorizedActions | null;
  p2: CategorizedActions | null;
  lastLogIdx: number;
}

function categorizeEntries(
  entries: { entry: MoveLogEntry; logIdx: number }[],
  viewer: PlayerId,
  gameOver: boolean,
  stateHistory: GameState[],
  logToStateIdx: number[],
): CategorizedActions {
  const claims: ActionLine[] = [];
  const faceUpRotations: ActionLine[] = [];
  let mulligan: ActionLine | null = null;
  let play: ActionLine | null = null;
  let draw: ActionLine | null = null;
  let endIdx = -1;
  // We need to pair expired+replenished entries by slot — they come
  // adjacent in the log but we want to render them as a single
  // "K♦→7♣" line rather than two separate rows. Stash by slot until
  // we see the matching follow-up.
  const pendingExpired = new Map<number, MoveLogEntry & { type: 'face_up_expired' }>();

  for (const { entry: e, logIdx } of entries) {
    endIdx = logIdx;
    if (e.type === 'face_up_expired') {
      pendingExpired.set(e.slot, e);
      continue;
    }
    if (e.type === 'face_up_replenished') {
      // Only render the rotation row when there *was* a preceding
      // expiry — the engine also emits `replenished` after every
      // player draw with `cause: 'drawn'`, and we don't want a row
      // for "draw fired" since the draw entry already carries it.
      if (e.cause !== 'expired') continue;
      const expired = pendingExpired.get(e.slot);
      pendingExpired.delete(e.slot);
      if (!expired) continue;
      const inTxt = e.card ? shortCard(e.card) : '∅';
      faceUpRotations.push({
        text: `↻ Slot ${e.slot + 1}: ${shortCard(expired.expiredCard)} → ${inTxt}`,
        cssClass: 'action-faceup-rotation',
        logIdx,
      });
      continue;
    }
    if (e.type === 'mulligan') {
      // Mid-game mulligan: render the *new* hand inline (the cards
      // that were discarded are noise for everyone except the actor's
      // memory). Redact opponent cards while the game is live, same
      // rule as a deck-source draw entry — once the game is over,
      // hands are fully revealed. The remaining-budget count
      // (`e.remaining`) is intentionally not appended here — the
      // mulligan button beneath the hand already shows the current
      // budget, and stamping it on every prior history row created
      // visual noise that desynced with the live count.
      const showCards = e.player === viewer || gameOver;
      const handTxt = showCards
        ? e.drawn.map(shortCard).join(' ')
        : e.drawn.map(() => '?').join(' ');
      mulligan = {
        text: `↺ ${handTxt}`,
        cssClass: 'action-mulligan',
        logIdx,
      };
    } else if (e.type === 'claim') {
      const rev = e.revealed.length > 0 ? ` (${e.revealed.map(shortCard).join(',')})` : '';
      claims.push({ text: `★ T${e.laneId}${rev}`, cssClass: 'action-claim', logIdx });
    } else if (e.type === 'play') {
      play = { text: `${shortCard(e.card)} → T${e.laneId}`, cssClass: 'action-play', logIdx };
      // Detect lanes that auto-resolved on this play (engine flips
      // `lane.owner` to whichever side won when both sides hit five
      // cards, with no separate `claim` log entry). We diff the
      // snapshot before this play's commit against the snapshot
      // after, looking for lanes that flipped from 'None' to a real
      // owner without a paired `claim` entry. `logToStateIdx[logIdx]`
      // gives the commit's stateHistory index; subtracting one gets
      // the pre-commit snapshot. (`logIdx + 1` would silently land on
      // the wrong snapshot once any earlier draw/expiry had inflated
      // moveLog past stateHistory.)
      const afterIdx = logToStateIdx[logIdx];
      const before = afterIdx != null ? stateHistory[afterIdx - 1] : undefined;
      const after = afterIdx != null ? stateHistory[afterIdx] : undefined;
      if (before && after) {
        for (const laneAfter of after.lanes) {
          const laneBefore = before.lanes.find((l) => l.id === laneAfter.id);
          if (!laneBefore) continue;
          if (laneBefore.owner !== 'None') continue;
          if (laneAfter.owner === 'None') continue;
          claims.push({
            text: `★ T${laneAfter.id} → ${laneAfter.owner} (auto)`,
            cssClass: 'action-claim action-claim--auto',
            logIdx,
          });
        }
      }
    } else if (e.type === 'draw') {
      if (e.source === 'faceUp') {
        const cardText = e.card ? shortCard(e.card) : '?';
        draw = { text: `↑ ${cardText}`, cssClass: 'action-draw action-draw-faceup', logIdx };
      } else {
        const showCard = e.player === viewer || gameOver;
        const cardText = showCard && e.card ? shortCard(e.card) : 'deck';
        draw = { text: `+ ${cardText}`, cssClass: 'action-draw', logIdx };
      }
    }
  }

  return { mulligan, claims, play, draw, faceUpRotations, endIdx };
}

export function buildHistoryRounds(
  log: MoveLogEntry[],
  viewer: PlayerId,
  gameOver: boolean,
  firstPlayer: PlayerId = 'P1',
  stateHistory: GameState[] = [],
  logToStateIdx: number[] = buildLogToStateIdx(stateHistory),
): HistoryRound[] {
  if (log.length === 0) return [];

  const groups: { player: PlayerId; entries: { entry: MoveLogEntry; logIdx: number }[] }[] = [];
  let cur: typeof groups[0] | null = null;
  for (let i = 0; i < log.length; i++) {
    const entry = log[i];
    // Skip engine-attributed entries (face-up expiry / replenishment)
    // when grouping by seat — they describe table state, not a
    // player's action. We still track their `logIdx` separately below
    // for the optional "slot 2 expired" inline rendering. For the
    // round/seat grouping they belong to whatever player's turn was
    // just ending; the engine emits them inside `advanceToNextPlayer`,
    // i.e. right after the previous seat's draw, so attaching them to
    // the *previous* seat's group reads naturally as "P1 played 5♠,
    // drew K♣, slot 2 expired (J♦ rotated out, replaced by 7♥)".
    if (!isPlayerLogEntry(entry)) {
      if (cur) cur.entries.push({ entry, logIdx: i });
      continue;
    }
    if (!cur || cur.player !== entry.player) {
      if (cur) groups.push(cur);
      cur = { player: entry.player, entries: [] };
    }
    cur.entries.push({ entry, logIdx: i });
  }
  if (cur) groups.push(cur);

  const categorized = groups.map(g => ({
    player: g.player,
    actions: categorizeEntries(g.entries, viewer, gameOver, stateHistory, logToStateIdx),
  }));

  // A "round" pairs the first-mover's turn with the second-mover's response.
  // This keeps the visual list reading top-down/left-to-right (move 1 in the
  // top-left cell) regardless of which seat opened the match — the renderer
  // then maps the first mover's actions to the left column.
  const rounds: HistoryRound[] = [];
  let roundNum = 1;
  let pendingFirst: CategorizedActions | undefined;

  const stash = (actions: CategorizedActions, player: PlayerId): HistoryRound => ({
    round: roundNum++,
    p1: player === 'P1' ? actions : null,
    p2: player === 'P2' ? actions : null,
    lastLogIdx: actions.endIdx,
  });

  for (const cat of categorized) {
    if (cat.player === firstPlayer) {
      // Two consecutive first-mover groups would only happen via an engine
      // bug (turns alternate strictly). Flush defensively so we don't drop
      // moves on the floor.
      if (pendingFirst !== undefined) rounds.push(stash(pendingFirst, firstPlayer));
      pendingFirst = cat.actions;
    } else {
      rounds.push({
        round: roundNum++,
        p1: firstPlayer === 'P1' ? pendingFirst ?? null : cat.actions,
        p2: firstPlayer === 'P1' ? cat.actions : pendingFirst ?? null,
        lastLogIdx: cat.actions.endIdx,
      });
      pendingFirst = undefined;
    }
  }
  if (pendingFirst !== undefined) rounds.push(stash(pendingFirst, firstPlayer));

  return rounds;
}

/** Tiny label per seat for the mulligan history row. `'pending'`
 *  appears only while the window is still open and someone is viewing
 *  history mid-handshake (rare); `null` (no mulligan info available
 *  at all) renders an em-dash so the column doesn't read as empty. */
function mulliganLabel(decision: 'pending' | 'accept' | 'decline' | null): string {
  switch (decision) {
    case 'accept': return 'redrew';
    case 'decline': return 'kept';
    case 'pending': return '…';
    default: return '\u2014';
  }
}

function buildAlignedRows(
  p1: CategorizedActions | null,
  p2: CategorizedActions | null,
  variant: 'classic' | 'category-registry',
): { p1?: ActionLine; p2?: ActionLine }[] {
  const rows: { p1?: ActionLine; p2?: ActionLine }[] = [];

  // Mid-game mulligan (registry variant only — categorizeEntries never
  // populates this slot for classic since the engine rejects the action
  // there). Sits above the primary-action row to match in-engine order:
  // mulligan happens before the player's play / claim choice.
  if (p1?.mulligan || p2?.mulligan) {
    rows.push({
      p1: p1?.mulligan ?? undefined,
      p2: p2?.mulligan ?? undefined,
    });
  }

  if (variant === 'category-registry') {
    // Registry: claim *replaces* the play (`claimReplacesPlay: true`),
    // so each turn has exactly one primary action — either a play or
    // a claim, never both. Collapse them into a single primary-action
    // row instead of stacking the claim above the play (which is the
    // classic free-side-action layout). This keeps each turn's column
    // height the same regardless of whether the player played or
    // claimed, and stops a registry claim from reading as a sub-line
    // of the (non-existent) play row above it.
    const p1Primary = p1?.play ?? p1?.claims[0];
    const p2Primary = p2?.play ?? p2?.claims[0];
    if (p1Primary || p2Primary) {
      rows.push({ p1: p1Primary, p2: p2Primary });
    }
    if (p1?.draw || p2?.draw) {
      rows.push({ p1: p1?.draw ?? undefined, p2: p2?.draw ?? undefined });
    }
    // Face-up pool rotations (timer expiry). Engine ticks the timer
    // at the END of the seat's turn (inside `advanceToNextPlayer`),
    // so each rotation is attributed to whichever seat's turn just
    // ended — naturally aligned to that seat's column. Render
    // separate rows per slot rotation since multiple slots can expire
    // on the same end-of-turn tick.
    const p1Rotations = p1?.faceUpRotations ?? [];
    const p2Rotations = p2?.faceUpRotations ?? [];
    const maxRotations = Math.max(p1Rotations.length, p2Rotations.length);
    for (let i = 0; i < maxRotations; i++) {
      rows.push({ p1: p1Rotations[i], p2: p2Rotations[i] });
    }
    return rows;
  }

  // Classic layout: claims are free side-actions stacked above the
  // play row (and a 5v5 auto-resolution shows up as a synthesised
  // "(auto)" claim line for the play turn that filled the lane).
  const p1Claims = p1?.claims ?? [];
  const p2Claims = p2?.claims ?? [];
  const maxClaims = Math.max(p1Claims.length, p2Claims.length);
  for (let i = 0; i < maxClaims; i++) {
    rows.push({ p1: p1Claims[i], p2: p2Claims[i] });
  }

  if (p1?.play || p2?.play) {
    rows.push({ p1: p1?.play ?? undefined, p2: p2?.play ?? undefined });
  }

  if (p1?.draw || p2?.draw) {
    rows.push({ p1: p1?.draw ?? undefined, p2: p2?.draw ?? undefined });
  }

  return rows;
}

export interface HistoryContext {
  gameState: GameState;
  stateHistory: GameState[];
  viewingIndex: number | null;
  historyViewer: PlayerId;
  onNavigate: (index: number | null) => void;
  onNewGame: () => void;
  onPreferences: () => void;
  onPeekToggle?: () => void;
  peekOpen?: boolean;
  peekDisabled?: boolean;
  /**
   * Optional "Abort" / "Resign" affordance. Only shown when provided; the
   * button text flips on phase, not per-seat:
   *   - matchPhase === 'awaiting_ready' (pre-handshake): "Abort" — no
   *     rating impact, the match disappears for both seats. Either seat
   *     may abort, even if they personally have already clicked Ready,
   *     as long as the OPPONENT hasn't readied yet (otherwise we'd be
   *     past the handshake).
   *   - matchPhase past awaiting_ready: "Resign" — counts as a loss.
   *     Triggered by the second seat clicking Ready (which auto-opens
   *     the mulligan window).
   *   - post-game: button is hidden; rematch is driven by "+ New" instead.
   * Caller is responsible for confirming destructive intent before invoking.
   */
  onAbortOrResign?: () => void;
  /** Phase of the live match. Drives the Abort/Resign label decision so
   *  the button always reflects what the server will accept. `null` /
   *  undefined falls back to "Resign" (safer default — better to show
   *  the consequences if we're not sure than to advertise a free abort
   *  that the server then refuses). */
  matchPhase?: 'awaiting_ready' | 'mulligan_window' | 'playing' | null;
  /** Seat playing this client. Kept for the localSeat-coloured peek
   *  toggle and the small badge work below; abort copy no longer
   *  branches on it. */
  localSeat?: PlayerId | null;
  /** When true, hide the initial-deal row entirely (both seats' hands).
   *  Set during the pre-deal `awaiting_ready` phase, where the deal
   *  is redacted on the wire and showing "?? ?? ?? ?? ??" still
   *  leaks the hand size. */
  hideInitialDeal?: boolean;
  /** Per-seat mulligan decision after the pre-deal handshake. Rendered
   *  as a "Mulligan: P1 redrew, P2 kept" row above the moves so the
   *  history is self-contained — matching what we already broadcast
   *  via system chat. `null` for seats that didn't have a mulligan
   *  window (local matches, replays of older matches), `'pending'`
   *  while the window is open, `'accept'` / `'decline'` once decided. */
  mulliganDecisions?: Record<PlayerId, 'pending' | 'accept' | 'decline' | null> | null;
  preMulliganHands?: Record<string, readonly any[]> | null;
  /** Pre-mulligan "as dealt" full game state. When present, the deal
   *  row reads its cards from here (rather than `stateHistory[0]`),
   *  so the user sees what was *actually* dealt instead of what's
   *  left after mulligan. The deal row also navigates to this state
   *  via `onNavigate(-1)` so scrubbing back shows the original hand
   *  on the board too. `null` when no starting mulligan happened. */
  dealState?: GameState | null;
}

export function renderHistory(ctx: HistoryContext): HTMLElement {
  const {
    gameState,
    stateHistory,
    viewingIndex,
    historyViewer,
    onNavigate,
    onNewGame,
    onPreferences,
    onPeekToggle,
    peekOpen,
    peekDisabled,
    onAbortOrResign,
    hideInitialDeal,
    mulliganDecisions,
    dealState,
  } = ctx;
  const fullLog = gameState.moveLog;
  // Map every moveLog index → the stateHistory snapshot that contains
  // it. Used for: (a) accurate click-to-navigate targets, since
  // `logIdx + 1` is wrong as soon as any face-up rotation has inflated
  // the moveLog past stateHistory (a face-up draw emits draw +
  // replenished from one commit, end-of-turn expiry emits expired +
  // replenished per slot), and (b) consistent active-cell highlighting
  // so every entry in the currently-viewed commit lights up, not just
  // the literal last one.
  const logToStateIdx = buildLogToStateIdx(stateHistory);
  const safeViewingState =
    viewingIndex !== null && viewingIndex >= 0 ? stateHistory[viewingIndex] : null;
  const viewedLogLen = safeViewingState ? safeViewingState.moveLog.length : fullLog.length;
  const isViewing = viewingIndex !== null;
  const gameOver = !!gameState.winner;
  const activeLogIdx = isViewing && viewedLogLen > 0 ? viewedLogLen - 1 : -1;

  // Whoever moves first this match anchors the LEFT column so the move list
  // always reads top-down, left-then-right (move 1 always upper-left). The
  // P1/P2 colour classes stay tied to the actual player, so the labels swap
  // position but colour-coding is preserved.
  // Find the first *player-attributed* entry — system-level entries
  // (face-up expiry / replenishment) can come before any player move
  // in pathological edge cases (e.g. timer expiry on turn 1) and
  // shouldn't dictate which seat anchors the left column.
  const firstPlayerEntry = fullLog.find(isPlayerLogEntry);
  const firstPlayer: PlayerId = firstPlayerEntry
    ? firstPlayerEntry.player
    : stateHistory[0]?.currentPlayer ?? 'P1';
  const leftIsP1 = firstPlayer === 'P1';

  const panel = document.createElement('div');
  panel.className = 'history-panel';

  const header = document.createElement('div');
  header.className = 'history-header';

  // Header layout is two rows:
  //   Row 1 — "Moves" heading on the left, the small utility-icon group
  //           (peek / how-to-play / preferences) on the right.
  //   Row 2 — the heavyweight match-action buttons (Abort or Resign,
  //           plus + New) right-aligned.
  // Splitting them keeps the 'how to play' icon visible without it being
  // crowded out by the louder Resign button when the panel is narrow.
  const headerTop = document.createElement('div');
  headerTop.className = 'history-header-top';
  const heading = document.createElement('div');
  heading.className = 'history-heading';
  heading.textContent = 'Moves';
  headerTop.appendChild(heading);

  const utilityActions = document.createElement('div');
  utilityActions.className = 'history-header-actions history-header-actions--utility';
  if (onPeekToggle) {
    const peekBtn = document.createElement('button');
    peekBtn.className = 'btn-history-icon' + (peekOpen ? ' active' : '');
    peekBtn.textContent = '🂠';
    peekBtn.title = peekOpen ? 'Hide deck & opponent' : 'Show deck & opponent';
    peekBtn.setAttribute('aria-label', 'Toggle deck and opponent overview');
    peekBtn.disabled = !!peekDisabled;
    peekBtn.onclick = onPeekToggle;
    utilityActions.appendChild(peekBtn);
  }
  const rulesLink = document.createElement('a');
  rulesLink.className = 'btn-history-icon';
  rulesLink.textContent = '?';
  rulesLink.title = 'How to play';
  rulesLink.setAttribute('aria-label', 'How to play');
  rulesLink.href = '/rules';
  // Open in a new tab so the current match state (in-memory) isn't wiped
  // out by a same-tab navigation. Users can swap back to check a rule and
  // keep playing.
  rulesLink.target = '_blank';
  rulesLink.rel = 'noopener';
  utilityActions.appendChild(rulesLink);
  const prefsBtn = document.createElement('button');
  prefsBtn.className = 'btn-history-icon';
  prefsBtn.textContent = '⚙';
  prefsBtn.title = 'Preferences';
  prefsBtn.setAttribute('aria-label', 'Preferences');
  prefsBtn.onclick = onPreferences;
  utilityActions.appendChild(prefsBtn);
  headerTop.appendChild(utilityActions);
  header.appendChild(headerTop);

  const headerActions = document.createElement('div');
  headerActions.className = 'history-header-actions history-header-actions--match';
  if (onAbortOrResign && !gameOver) {
    const leaveBtn = document.createElement('button');
    // Abort vs Resign is decided by phase, not per-seat: once both
    // players have readied up (matchPhase moves past awaiting_ready),
    // the deal is revealed and we treat any exit as a Resign. The
    // server-side guard mirrors this so a client that's racing the
    // phase transition can't sneak an abort through. localSeat is
    // unused here for the copy; we keep it on the props for the rest
    // of the component.
    const isResign = ctx.matchPhase ? ctx.matchPhase !== 'awaiting_ready' : true;
    leaveBtn.className = 'btn-history-leave' + (isResign ? ' btn-history-leave--resign' : '');
    leaveBtn.textContent = isResign ? 'Resign' : 'Abort';
    leaveBtn.title = isResign
      ? 'Concede the match (counts as a loss once rating is enabled)'
      : 'End this match and return to the lobby. The game hasn’t started yet, nothing is at stake.';
    leaveBtn.setAttribute(
      'aria-label',
      isResign ? 'Resign the match' : 'Abort the match',
    );
    leaveBtn.onclick = onAbortOrResign;
    headerActions.appendChild(leaveBtn);
  }
  // "+ New" used to live here permanently, but during a live match it just
  // added noise — there's no legal "start another game right now" flow
  // while the current one is in-flight (you'd have to abort or resign
  // first). We now only show it post-game, where it acts as a
  // less-prominent fallback to the game-over banner's Rematch / New-game
  // buttons for users who dismissed the banner and want to start
  // another match from the history panel.
  if (gameOver) {
    const newGameBtn = document.createElement('button');
    newGameBtn.className = 'btn-new-game-sidebar';
    newGameBtn.textContent = '+ New';
    newGameBtn.onclick = onNewGame;
    headerActions.appendChild(newGameBtn);
  }
  // Hide the second row entirely when nothing is in it (e.g. game in
  // progress on a local match — Abort/Resign is online-only and + New is
  // game-over-only) so the panel doesn't get an empty gap above the
  // column labels.
  if (headerActions.childNodes.length > 0) {
    header.appendChild(headerActions);
  }

  const colLabels = document.createElement('div');
  colLabels.className = 'history-col-labels';
  const p1ColLabel = '<span class="col-p1">P1</span>';
  const p2ColLabel = '<span class="col-p2">P2</span>';
  colLabels.innerHTML = leftIsP1 ? p1ColLabel + p2ColLabel : p2ColLabel + p1ColLabel;
  header.appendChild(colLabels);
  panel.appendChild(header);

  // Registry strip — only shown for the category-registry variant.
  // Surfaces both players' burned categories so the player can see at
  // a glance which interpretations are downranked. Sits between the
  // header and the move list so it's always visible without scrolling.
  if (gameState.config.variant === 'category-registry') {
    const registry = renderRegistryStrip(gameState, leftIsP1);
    panel.appendChild(registry);
  }

  const list = document.createElement('div');
  list.className = 'history-list';

  if (stateHistory.length > 0 && !hideInitialDeal) {
    // Source the deal-row hands from the pre-mulligan dealState when
    // available — that's the "as actually dealt" snapshot we want users
    // to see at the top of the move list. Falling back to
    // stateHistory[0] preserves the behaviour for matches with no
    // mulligan and for older replays that pre-date the dealState
    // field. Lanes / face-up are identical between pre- and
    // post-mulligan, so only the players' hands need to come from
    // dealState.
    const dealHandSource = dealState ?? stateHistory[0];
    const p1Hand = dealHandSource.players.P1.hand;
    const p2Hand = dealHandSource.players.P2.hand;

    // When dealState is present, clicking the deal row navigates to
    // the -1 sentinel — main.ts treats that as "render snap.dealState
    // in the playing area" — so the user can scrub back and actually
    // see the original hand on the board, not just in the sidebar.
    const dealTargetIdx = dealState ? -1 : 0;
    // "active" highlight: the deal row is active when the live cursor
    // is sitting on its corresponding index (-1 when dealState exists,
    // else 0).
    const dealIsActive = isViewing && viewingIndex === dealTargetIdx;

    const dealContainer = document.createElement('div');
    dealContainer.className = 'history-round history-deal' + (dealIsActive ? ' active' : '');
    dealContainer.onclick = () => onNavigate(dealTargetIdx);

    const dealRow = document.createElement('div');
    dealRow.className = 'history-row';

    const dealLabel = document.createElement('span');
    dealLabel.className = 'round-num';
    dealLabel.textContent = '⚑';
    dealRow.appendChild(dealLabel);

    const p1El = document.createElement('span');
    p1El.className = 'round-p1 deal-cards';
    if (historyViewer === 'P1' || gameOver) {
      p1El.textContent = p1Hand.map(shortCard).join(' ');
    } else {
      p1El.textContent = p1Hand.map(() => '?').join(' ');
      p1El.classList.add('deal-hidden');
    }

    const p2El = document.createElement('span');
    p2El.className = 'round-p2 deal-cards';
    if (historyViewer === 'P2' || gameOver) {
      p2El.textContent = p2Hand.map(shortCard).join(' ');
    } else {
      p2El.textContent = p2Hand.map(() => '?').join(' ');
      p2El.classList.add('deal-hidden');
    }

    if (leftIsP1) {
      dealRow.appendChild(p1El);
      dealRow.appendChild(p2El);
    } else {
      dealRow.appendChild(p2El);
      dealRow.appendChild(p1El);
    }

    dealContainer.appendChild(dealRow);
    list.appendChild(dealContainer);
  }

  // Mulligan row — sits between the deal and the first play. Surfaces
  // each seat's choice in the dedicated "moves" panel so a reader who
  // has the chat collapsed still sees what happened in the pre-deal
  // window. Suppressed if no mulligan info is available (older
  // replays, local matches, etc.).
  if (
    mulliganDecisions &&
    !hideInitialDeal &&
    (mulliganDecisions.P1 != null || mulliganDecisions.P2 != null)
  ) {
    // The row navigates to the post-mulligan state (stateHistory[0])
    // — that's the actual playable starting position. The deal row
    // above navigates to the pre-mulligan dealState (-1) when one
    // exists, so the two rows now bookend the deal-and-mulligan
    // transition cleanly.
    const postMulliganTargetIdx = 0;
    const mullActive = isViewing && viewingIndex === postMulliganTargetIdx;
    const mullContainer = document.createElement('div');
    mullContainer.className = 'history-round history-mulligan' + (mullActive ? ' active' : '');
    mullContainer.onclick = () => onNavigate(postMulliganTargetIdx);
    const mullRow = document.createElement('div');
    mullRow.className = 'history-row history-mulligan-row';
    const lbl = document.createElement('span');
    lbl.className = 'round-num';
    lbl.textContent = '↺';
    lbl.title = 'Starting mulligan';
    mullRow.appendChild(lbl);

    // Each seat: when "accept", render the *new* hand inline (so users
    // see what they redrew without needing to scrub the history). We
    // redact opponent cards while the game is live, same rule as a
    // draw entry from the deck. When "decline", render the same "kept"
    // label as before — no cards changed. When pending / null, render
    // the sentinel ("…" or em-dash).
    const post0 = stateHistory[0];
    const renderSeatCell = (seat: PlayerId, sideClass: 'round-p1' | 'round-p2'): HTMLElement => {
      const cell = document.createElement('span');
      cell.className = `${sideClass} mulligan-cell`;
      const decision = mulliganDecisions[seat];
      cell.classList.add('mulligan-' + (decision ?? 'none'));

      if (decision === 'accept') {
        // The post-mulligan hand lives on stateHistory[0]. Redact
        // opponent cards during a live match — once the game is over,
        // hands are fully revealed and there's nothing left to hide.
        const visible = gameOver || ctx.localSeat === seat || historyViewer === seat;
        const newHand = post0?.players[seat].hand ?? [];
        const cardsTxt = visible
          ? newHand.map(shortCard).join(' ')
          : newHand.map(() => '?').join(' ');
        cell.textContent = `↺ ${cardsTxt}`;
        cell.title = visible ? `Redrew to: ${cardsTxt}` : 'Opponent mulliganed';
      } else {
        cell.textContent = mulliganLabel(decision);
      }
      return cell;
    };

    const p1Cell = renderSeatCell('P1', 'round-p1');
    const p2Cell = renderSeatCell('P2', 'round-p2');

    if (leftIsP1) {
      mullRow.appendChild(p1Cell);
      mullRow.appendChild(p2Cell);
    } else {
      mullRow.appendChild(p2Cell);
      mullRow.appendChild(p1Cell);
    }
    mullContainer.appendChild(mullRow);
    list.appendChild(mullContainer);
  }

  const rounds = buildHistoryRounds(
    fullLog,
    historyViewer,
    gameOver,
    firstPlayer,
    stateHistory,
    logToStateIdx,
  );
  for (let ri = 0; ri < rounds.length; ri++) {
    const r = rounds[ri];
    const startLogIdx = ri === 0 ? 0 : rounds[ri - 1].lastLogIdx + 1;
    const isActive = isViewing && activeLogIdx >= startLogIdx && activeLogIdx <= r.lastLogIdx;

    const roundContainer = document.createElement('div');
    roundContainer.className = 'history-round' + (isActive ? ' active' : '');

    const alignedRows = buildAlignedRows(r.p1, r.p2, gameState.config.variant);

    for (let i = 0; i < alignedRows.length; i++) {
      const ar = alignedRows[i];
      const rowEl = document.createElement('div');
      rowEl.className = 'history-row';

      const numEl = document.createElement('span');
      numEl.className = 'round-num';
      if (i === 0) {
        numEl.textContent = `${r.round}.`;
        numEl.classList.add('clickable');
        // Round-number jumps to the state after this round's *last*
        // log entry. Use the lookup so we land on the right snapshot
        // even when later entries in the round are system events
        // (face-up rotations) that don't correspond to their own
        // stateHistory push.
        const roundTargetIdx = logToStateIdx[r.lastLogIdx] ?? stateHistory.length - 1;
        numEl.onclick = (e) => { e.stopPropagation(); onNavigate(roundTargetIdx); };
      }
      rowEl.appendChild(numEl);

      // Each row cell points at `stateHistory[logToStateIdx[logIdx]]`
      // — the snapshot right after the commit that produced this log
      // entry. For player-attributed entries that's the state right
      // after the player's action; for entries inside a multi-log
      // commit it points to the same snapshot (correct, since the
      // commit landed all entries atomically). The same lookup drives
      // the active-cell highlight so every cell inside the currently
      // viewed snapshot lights up, not just the last log entry of it.
      const cellTargetIdx = (line: ActionLine) =>
        logToStateIdx[line.logIdx] ?? stateHistory.length - 1;
      const cellIsActive = (line: ActionLine) =>
        isViewing && viewingIndex === cellTargetIdx(line);

      const p1Cell = document.createElement('span');
      p1Cell.className = 'round-p1';
      if (ar.p1) {
        p1Cell.textContent = ar.p1.text;
        p1Cell.classList.add(...ar.p1.cssClass.split(/\s+/), 'clickable');
        if (cellIsActive(ar.p1)) p1Cell.classList.add('cell-active');
        const targetIdx = cellTargetIdx(ar.p1);
        p1Cell.onclick = (e) => { e.stopPropagation(); onNavigate(targetIdx); };
      }

      const p2Cell = document.createElement('span');
      p2Cell.className = 'round-p2';
      if (ar.p2) {
        p2Cell.textContent = ar.p2.text;
        p2Cell.classList.add(...ar.p2.cssClass.split(/\s+/), 'clickable');
        if (cellIsActive(ar.p2)) p2Cell.classList.add('cell-active');
        const targetIdx = cellTargetIdx(ar.p2);
        p2Cell.onclick = (e) => { e.stopPropagation(); onNavigate(targetIdx); };
      }

      if (leftIsP1) {
        rowEl.appendChild(p1Cell);
        rowEl.appendChild(p2Cell);
      } else {
        rowEl.appendChild(p2Cell);
        rowEl.appendChild(p1Cell);
      }

      roundContainer.appendChild(rowEl);
    }

    list.appendChild(roundContainer);
  }

  panel.appendChild(list);

  const nav = document.createElement('div');
  nav.className = 'history-nav';

  const btnFirst = document.createElement('button');
  btnFirst.className = 'nav-btn';
  btnFirst.textContent = '⏮';
  btnFirst.disabled = viewingIndex === 0;
  btnFirst.onclick = () => onNavigate(0);

  const btnPrev = document.createElement('button');
  btnPrev.className = 'nav-btn';
  btnPrev.textContent = '◀';
  btnPrev.disabled = viewingIndex === 0;
  btnPrev.onclick = () => {
    const cur = viewingIndex ?? stateHistory.length - 1;
    onNavigate(Math.max(0, cur - 1));
  };

  const btnNext = document.createElement('button');
  btnNext.className = 'nav-btn';
  btnNext.textContent = '▶';
  btnNext.disabled = viewingIndex === null || viewingIndex >= stateHistory.length - 1;
  btnNext.onclick = () => {
    if (viewingIndex === null) return;
    const next = viewingIndex + 1;
    if (next >= stateHistory.length - 1) {
      onNavigate(null);
    } else {
      onNavigate(next);
    }
  };

  const btnLast = document.createElement('button');
  btnLast.className = 'nav-btn';
  btnLast.textContent = '⏭';
  btnLast.disabled = viewingIndex === null;
  btnLast.title = 'Return to live game';
  btnLast.setAttribute('aria-label', 'Return to live game');
  btnLast.onclick = () => onNavigate(null);

  const liveLabel = isViewing
    ? document.createElement('button')
    : document.createElement('span');
  liveLabel.className = 'nav-label' + (isViewing ? ' viewing' : ' live');
  if (isViewing) {
    // Show "move X of N" (by moveLog length) rather than the raw
    // stateHistory index. After a mid-game reload the two diverge — the
    // array might only contain the last N states even though the game has
    // many more total moves — and the raw index would read something like
    // "1 / 24" while the player is actually at move 43 of 66.
    liveLabel.textContent = `${viewedLogLen} / ${fullLog.length}`;
    (liveLabel as HTMLButtonElement).title = 'Return to live game';
    liveLabel.setAttribute('aria-label', 'Return to live game');
    (liveLabel as HTMLButtonElement).onclick = () => onNavigate(null);
  } else {
    liveLabel.textContent = 'LIVE';
  }

  nav.appendChild(btnFirst);
  nav.appendChild(btnPrev);
  nav.appendChild(liveLabel);
  nav.appendChild(btnNext);
  nav.appendChild(btnLast);
  panel.appendChild(nav);

  requestAnimationFrame(() => {
    if (!isViewing) {
      list.scrollTop = list.scrollHeight;
    } else {
      const activeRow = list.querySelector('.cell-active') ?? list.querySelector('.active');
      if (activeRow) activeRow.scrollIntoView({ block: 'nearest' });
    }
  });

  return panel;
}

/**
 * Two-row strip showing each player's burned categories in claim order.
 * Each chip:
 *   - face-value label (the category that was claimed)
 *   - downrank arrow + effective label when the claim was downranked,
 *     so it's obvious at a glance which claims paid full price vs.
 *     which were already cascading.
 *
 * Layout mirrors the column-label row: P1 column on the left or right
 * depending on who moves first, matching the rest of the move list.
 */
function renderRegistryStrip(state: GameState, leftIsP1: boolean): HTMLElement {
  const root = document.createElement('div');
  root.className = 'history-registry';

  const renderColumn = (player: PlayerId): HTMLElement => {
    const col = document.createElement('div');
    col.className = `history-registry-col col-${player.toLowerCase()}`;
    const label = document.createElement('span');
    label.className = 'history-registry-label';
    label.textContent = `${player} registry`;
    col.appendChild(label);

    const chipRow = document.createElement('div');
    chipRow.className = 'history-registry-chips';
    const entries = state.claimedCategories[player] ?? [];
    if (entries.length === 0) {
      const empty = document.createElement('span');
      empty.className = 'history-registry-empty';
      empty.textContent = 'None yet';
      chipRow.appendChild(empty);
    } else {
      for (const entry of entries) {
        chipRow.appendChild(renderRegistryChip(entry));
      }
    }
    col.appendChild(chipRow);
    return col;
  };

  const p1Col = renderColumn('P1');
  const p2Col = renderColumn('P2');
  if (leftIsP1) {
    root.appendChild(p1Col);
    root.appendChild(p2Col);
  } else {
    root.appendChild(p2Col);
    root.appendChild(p1Col);
  }
  return root;
}

function renderRegistryChip(entry: ClaimedCategoryEntry): HTMLElement {
  const chip = document.createElement('span');
  chip.className = 'history-registry-chip';
  const downranked = entry.effectiveCategory !== entry.category;
  chip.classList.toggle('history-registry-chip--downranked', downranked);

  const face = document.createElement('span');
  face.className = 'history-registry-chip-face';
  face.textContent = REGISTRY_LABELS[entry.category];
  chip.appendChild(face);

  if (downranked) {
    const arrow = document.createElement('span');
    arrow.className = 'history-registry-chip-arrow';
    arrow.textContent = '\u2192';
    chip.appendChild(arrow);
    const eff = document.createElement('span');
    eff.className = 'history-registry-chip-eff';
    eff.textContent = REGISTRY_LABELS[entry.effectiveCategory];
    chip.appendChild(eff);
  }

  // Tooltip — full names + lane id, useful for short labels above.
  const tooltip = downranked
    ? `Tower ${entry.laneId}: ${REGISTRY_LABELS[entry.category]} (downranked to ${REGISTRY_LABELS[entry.effectiveCategory]})`
    : `Tower ${entry.laneId}: ${REGISTRY_LABELS[entry.category]}`;
  chip.title = tooltip;
  return chip;
}
