/**
 * Replay viewer for finished matches.
 *
 * Fetches `/api/matches/:id`, walks the engine over the recorded intent
 * log to reconstruct every intermediate position, and renders a static
 * board with prev / next / autoplay controls so a player can scrub
 * through the game move-by-move.
 *
 * Replays render with the same DOM classes as the live game (`.table`,
 * `.tower`, `.tower-slots`, `.deck-area`, `.hand-section`, `.player-bar`,
 * etc.) so all the felt CSS in `index.html` applies. We deliberately
 * do NOT reuse `main.ts`'s `bootGame()` / `render()` closure — those
 * are tightly coupled to a live `GameMode` (timers, optimistic ack,
 * presence) and threading them through a static review viewer would
 * be a much bigger refactor than the parity win is worth. The DOM
 * shape is the contract, not the renderer call site, and this module
 * upholds it.
 *
 * The history sidebar is the same `renderHistory()` component used in
 * the live game, with `viewingIndex` driving navigation — clicks on
 * the moves panel scrub the replay; the transport controls below
 * advance through `stateHistory` indices.
 */

import { applyDraw, applyMove } from '../game/engine.ts';
import { applyClaim, canClaimTower } from '../game/claim.ts';
import { sortTowerSide } from '../game/sort.ts';
import type { Card, GameState, PlayerId } from '../game/types.ts';
import type { Intent } from '../protocol/types.ts';
import { cardKey, createCardEl, createCardBackEl } from './cards.ts';
import { renderHistory } from './history.ts';

interface ReplayResponse {
  id: string;
  code: string;
  winnerSeat: PlayerId | 'Draw' | null;
  resultKind: 'regulation' | 'timeout' | 'resign' | 'adjudicated';
  rated: boolean;
  timeControl: { totalMs: number; incrementMs: number } | null;
  startedAt: number;
  endedAt: number;
  players: Record<
    PlayerId,
    { userId: string | null; username: string | null }
  >;
  initialState: GameState | null;
  moves: Array<{ seat: PlayerId; intent: Intent; timestamp: number }>;
}

let replayStylesInjected = false;

export async function renderReplayPage(
  app: HTMLElement,
  matchId: string,
): Promise<void> {
  injectReplayStyles();
  app.innerHTML = '';
  const wrap = document.createElement('div');
  wrap.className = 'replay-page';
  wrap.innerHTML = `
    <a class="replay-back" href="/">← Back to lobby</a>
    <div class="replay-body" data-role="body">
      <div class="replay-loading">Loading replay…</div>
    </div>
  `;
  app.appendChild(wrap);

  const body = wrap.querySelector<HTMLElement>('[data-role="body"]')!;

  let res: Response | null = null;
  try {
    res = await fetch(`/api/matches/${encodeURIComponent(matchId)}`);
  } catch {
    body.innerHTML =
      '<div class="replay-empty"><h2>Could not reach the server</h2></div>';
    return;
  }
  if (res.status === 404) {
    body.innerHTML = `
      <div class="replay-empty">
        <h2>Replay not found</h2>
        <p>This match id is unknown. The link may be wrong, or the
           match has been pruned from the archive.</p>
      </div>`;
    return;
  }
  if (!res.ok) {
    body.innerHTML = `
      <div class="replay-empty">
        <h2>Couldn't load replay</h2>
        <p>Server returned HTTP ${res.status}.</p>
      </div>`;
    return;
  }

  let data: ReplayResponse;
  try {
    data = (await res.json()) as ReplayResponse;
  } catch (err) {
    body.innerHTML = `<div class="replay-empty"><h2>Replay corrupt</h2><p>${
      err instanceof Error ? err.message : String(err)
    }</p></div>`;
    return;
  }

  if (!data.initialState) {
    body.innerHTML = `
      <div class="replay-empty">
        <h2>Replay no longer available</h2>
        <p>This match was played before we started archiving game
           replays. The match summary is still on the players'
           profiles, but a step-by-step playback isn't available.</p>
      </div>`;
    return;
  }

  // Reconstruct every position by re-running the engine. We treat
  // resign / abort intents as terminators and stop applying after
  // them; the engine's own state.winner field will already be set on
  // the last "real" move that ended the game (regulation / claim).
  const states = reconstructStates(data.initialState, data.moves);
  renderReplayUI(body, data, states);
}

function reconstructStates(
  initial: GameState,
  moves: ReplayResponse['moves'],
): GameState[] {
  const out: GameState[] = [initial];
  let s = initial;
  for (const m of moves) {
    const next = applyIntent(s, m.intent, m.seat);
    if (!next) break;
    out.push(next);
    s = next;
    if (s.winner) break;
  }
  return out;
}

function applyIntent(
  state: GameState,
  intent: Intent,
  seat: PlayerId,
): GameState | null {
  // Replay-only: ignore intents the live engine handles outside its
  // pure-function trio (resign, reset, abort, chat). Resign synthesises
  // a winner that the live server applies through a different code
  // path, so we do the same minimal patch here.
  if (intent.type === 'play') {
    const hand = state.players[seat].hand;
    const card = hand[intent.cardIndexInHand];
    if (!card) return null;
    return applyMove(state, {
      player: seat,
      laneId: intent.laneId,
      cardIndexInHand: intent.cardIndexInHand,
    });
  }
  if (intent.type === 'draw') {
    return applyDraw(state, { player: seat, source: intent.source });
  }
  if (intent.type === 'claim') {
    // canClaimTower derives the cards-to-reveal list from the engine
    // state, which is exactly what the live server does for `claim`
    // intents. Replay-time we have full visibility into both hands so
    // the same call is well-defined.
    const claimResult = canClaimTower(state, seat, intent.laneId);
    return applyClaim(state, {
      player: seat,
      laneId: intent.laneId,
      cardsToReveal: claimResult.cardsToReveal,
    });
  }
  if (intent.type === 'resign') {
    const winner: PlayerId = seat === 'P1' ? 'P2' : 'P1';
    return { ...state, winner };
  }
  // 'reset', 'abort', 'chat', 'claim-victory' don't mutate the engine
  // state in a way the replay viewer cares about.
  return null;
}

function renderReplayUI(
  body: HTMLElement,
  data: ReplayResponse,
  states: GameState[],
): void {
  body.innerHTML = '';
  const total = states.length - 1; // moves; states[0] is the deal.
  let idx = total; // start at the end of the match by default

  const p1Name = data.players.P1.username ?? 'P1';
  const p2Name = data.players.P2.username ?? 'P2';
  const ratedTag = data.rated ? ' · Rated' : ' · Casual';
  const tcTag = data.timeControl
    ? `${Math.round(data.timeControl.totalMs / 60_000)}+${Math.round(data.timeControl.incrementMs / 1_000)}`
    : 'Untimed';
  const winnerLine = winnerSentence(data, p1Name, p2Name);

  // Replay header — title + match metadata + outcome line. Sits above
  // the felt, mirroring the lobby/profile typography.
  const header = document.createElement('header');
  header.className = 'replay-header';
  header.innerHTML = `
    <h1 class="replay-title">${escapeHtml(p1Name)} vs ${escapeHtml(p2Name)}</h1>
    <div class="replay-subline">
      <span class="replay-code">${escapeHtml(data.code)}</span>
      <span class="replay-tc">${escapeHtml(tcTag)}${escapeHtml(ratedTag)}</span>
      <span class="replay-when">${formatRelative(data.endedAt)}</span>
    </div>
    <div class="replay-outcome">${escapeHtml(winnerLine)}</div>
  `;
  body.appendChild(header);

  // Two-column layout that matches the live game:
  //   left:  player bar + felt + player bar
  //   right: moves panel (renderHistory) + transport controls
  const layout = document.createElement('div');
  layout.className = 'game-layout replay-layout';

  const tableCol = document.createElement('div');
  tableCol.className = 'game-table-column';

  // Perspective is user-controlled via the toggle below. Three modes:
  //   - 'omniscient' (default): both hands visible, P1 at the bottom.
  //     Best for spectator scrubbing — no redaction, no surprises.
  //   - 'P1' / 'P2': mimic what that seat saw *during* the live game.
  //     The other seat's hand is hidden (card backs) except for the
  //     cards they actively revealed to that seat via reveal-claims;
  //     those stay face-up like they would have been in-game.
  //
  // Persisted in localStorage so the choice survives page reloads;
  // each replay opens in whatever mode the user used last.
  type ReplayPerspective = 'omniscient' | PlayerId;
  let perspective: ReplayPerspective = readPerspectivePref();
  const profilesForBars = {
    P1: data.players.P1.username ?? null,
    P2: data.players.P2.username ?? null,
  };

  const tableEl = document.createElement('div');
  tableEl.className = 'table';

  const oppBarMount = document.createElement('div');
  oppBarMount.className = 'replay-bar-mount replay-bar-mount--top';
  const meBarMount = document.createElement('div');
  meBarMount.className = 'replay-bar-mount replay-bar-mount--bottom';

  tableCol.appendChild(oppBarMount);
  tableCol.appendChild(tableEl);
  tableCol.appendChild(meBarMount);

  const sideCol = document.createElement('div');
  sideCol.className = 'game-sidebar';

  const historyMount = document.createElement('div');
  historyMount.className = 'replay-history-mount';
  sideCol.appendChild(historyMount);

  // Replay-only autoplay control. First/prev/next/last are already
  // rendered by the history panel above (`history-nav`), so we don't
  // duplicate them — duplicate transports just look like a UI bug.
  // Keep autoplay + a move counter here; arrow-key bindings still
  // work for prev/next, and Space toggles autoplay.
  const controls = document.createElement('div');
  controls.className = 'replay-controls';
  controls.innerHTML = `
    <button type="button" class="replay-btn replay-btn--play" data-act="play" title="Play / pause (Space)">\u25b6</button>
    <span class="replay-progress">
      Move <span data-role="progress-current">0</span> of <span>${total}</span>
    </span>
  `;
  sideCol.appendChild(controls);

  // Perspective toggle. Lives in its own row beneath the transport
  // controls so the move counter / play button row stays uncluttered
  // and the radio behaviour is obvious.
  const perspectiveBar = document.createElement('div');
  perspectiveBar.className = 'replay-perspective-bar';
  perspectiveBar.innerHTML = `
    <span class="replay-perspective-label">View as</span>
    <div class="replay-perspective-group" role="radiogroup" aria-label="Replay perspective">
      <button type="button" class="replay-pers-btn" data-perspective="omniscient" title="Both hands visible (spectator)">Both</button>
      <button type="button" class="replay-pers-btn" data-perspective="P1" title="See only what ${escapeHtml(p1Name)} saw during the game">${escapeHtml(p1Name)}</button>
      <button type="button" class="replay-pers-btn" data-perspective="P2" title="See only what ${escapeHtml(p2Name)} saw during the game">${escapeHtml(p2Name)}</button>
    </div>
  `;
  sideCol.appendChild(perspectiveBar);

  function syncPerspectiveButtons() {
    for (const btn of perspectiveBar.querySelectorAll<HTMLButtonElement>(
      '.replay-pers-btn',
    )) {
      const isActive = btn.dataset.perspective === perspective;
      btn.classList.toggle('replay-pers-btn--active', isActive);
      btn.setAttribute('aria-pressed', String(isActive));
    }
  }
  perspectiveBar.addEventListener('click', (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>(
      '.replay-pers-btn',
    );
    if (!btn) return;
    const next = btn.dataset.perspective as ReplayPerspective | undefined;
    if (!next || next === perspective) return;
    perspective = next;
    writePerspectivePref(next);
    paint();
  });

  layout.appendChild(tableCol);
  layout.appendChild(sideCol);
  body.appendChild(layout);

  const playBtn = controls.querySelector<HTMLButtonElement>('[data-act="play"]')!;
  const progressEl = controls.querySelector<HTMLElement>('[data-role="progress-current"]')!;

  let autoplayTimer: number | null = null;
  function stopAutoplay() {
    if (autoplayTimer !== null) {
      window.clearTimeout(autoplayTimer);
      autoplayTimer = null;
    }
    playBtn.textContent = '\u25b6';
    playBtn.title = 'Play / pause (Space)';
  }
  function startAutoplay() {
    playBtn.textContent = '\u23f8';
    playBtn.title = 'Pause (Space)';
    const tick = () => {
      if (idx >= total) {
        stopAutoplay();
        return;
      }
      idx += 1;
      paint();
      autoplayTimer = window.setTimeout(tick, 900);
    };
    autoplayTimer = window.setTimeout(tick, 900);
  }

  function setIdx(next: number) {
    idx = Math.max(0, Math.min(total, next));
    stopAutoplay();
    paint();
  }

  function paint() {
    progressEl.textContent = String(idx);
    syncPerspectiveButtons();

    // Bottom-of-felt seat: the chosen seat for P1/P2 view, P1 by
    // convention for the omniscient spectator view (matches what
    // people see when they open a third-person Lichess game on
    // someone else's account).
    const bottomSeat: PlayerId = perspective === 'P2' ? 'P2' : 'P1';
    const topSeat: PlayerId = bottomSeat === 'P1' ? 'P2' : 'P1';

    // Replay player bars are rebuilt every paint so the "shown below"
    // chip lands on the seat we're currently rendering at the bottom.
    oppBarMount.innerHTML = '';
    oppBarMount.appendChild(
      renderReplayPlayerBar(topSeat, profilesForBars[topSeat], bottomSeat),
    );
    meBarMount.innerHTML = '';
    meBarMount.appendChild(
      renderReplayPlayerBar(bottomSeat, profilesForBars[bottomSeat], bottomSeat),
    );

    renderReplayBoard(tableEl, states[idx], bottomSeat, perspective);
    historyMount.innerHTML = '';
    historyMount.appendChild(
      renderHistory({
        gameState: states[states.length - 1],
        stateHistory: states,
        viewingIndex: idx === total ? null : idx,
        historyViewer: bottomSeat,
        onNavigate: (next) => setIdx(next === null ? total : next),
        onNewGame: () => {},
        onPreferences: () => {},
        localSeat: bottomSeat,
        matchPhase: 'playing',
      }),
    );
  }

  controls.addEventListener('click', (e) => {
    const t = e.target;
    if (!(t instanceof HTMLElement)) return;
    const act = t.closest<HTMLElement>('[data-act]')?.dataset.act;
    if (act === 'play') {
      if (autoplayTimer !== null) stopAutoplay();
      else if (idx >= total) {
        idx = 0;
        paint();
        startAutoplay();
      } else startAutoplay();
    }
  });

  function onKey(e: KeyboardEvent) {
    if (e.target instanceof HTMLElement && /input|textarea/i.test(e.target.tagName)) return;
    if (e.key === 'ArrowLeft') {
      e.preventDefault();
      setIdx(idx - 1);
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      setIdx(idx + 1);
    } else if (e.key === ' ') {
      e.preventDefault();
      if (autoplayTimer !== null) stopAutoplay();
      else startAutoplay();
    }
  }
  document.addEventListener('keydown', onKey);
  // The page is destroyed by the next route() call, which reassigns
  // `app.innerHTML`. Clean up the global key listener at that point so
  // we don't leak listeners across navigations.
  const observer = new MutationObserver(() => {
    if (!document.body.contains(body)) {
      document.removeEventListener('keydown', onKey);
      stopAutoplay();
      observer.disconnect();
    }
  });
  observer.observe(document.body, { childList: true, subtree: true });

  paint();
}

function winnerSentence(
  data: ReplayResponse,
  p1Name: string,
  p2Name: string,
): string {
  const winnerName =
    data.winnerSeat === 'P1' ? p1Name : data.winnerSeat === 'P2' ? p2Name : null;
  const reason =
    data.resultKind === 'resign'
      ? 'by resignation'
      : data.resultKind === 'timeout'
      ? 'on time'
      : data.resultKind === 'adjudicated'
      ? 'by adjudication'
      : '';
  if (winnerName) {
    return `${winnerName} won${reason ? ' ' + reason : ''}.`;
  }
  return 'Match ended in a draw.';
}

/** Build a `.player-bar` for the replay viewer using the same DOM
 *  shape as the live `renderPlayerBar` in `main.ts`. We deliberately
 *  reimplement the slim subset we need here (no presence dot, no
 *  timer, no rating) instead of importing the live function — that
 *  function is a closure inside `bootGame()` and isn't exported. */
function renderReplayPlayerBar(
  seat: PlayerId,
  username: string | null,
  perspective: PlayerId,
): HTMLElement {
  const bar = document.createElement('div');
  bar.className = `player-bar player-bar--${seat.toLowerCase()}`;
  // Replay player bars are passive (no live timer / presence). The
  // `replay-player-bar` modifier hides chrome that doesn't apply.
  bar.classList.add('replay-player-bar-overlay');

  const avatar = document.createElement('div');
  avatar.className = 'player-avatar';
  if (username) {
    avatar.textContent = username.charAt(0).toUpperCase();
  } else {
    avatar.classList.add('player-avatar--guest');
    avatar.textContent = '?';
  }
  bar.appendChild(avatar);

  const info = document.createElement('div');
  info.className = 'player-info';
  const name = document.createElement('div');
  name.className = 'player-name';
  if (username) {
    const link = document.createElement('a');
    link.className = 'player-name-link';
    link.href = `/u/${encodeURIComponent(username)}`;
    link.textContent = username;
    name.appendChild(link);
  } else {
    name.textContent = 'Guest';
    name.classList.add('player-name--guest');
  }
  if (seat === perspective) {
    const youChip = document.createElement('span');
    youChip.className = 'replay-perspective-chip';
    youChip.textContent = 'shown below';
    youChip.title = 'This seat is rendered at the bottom of the felt';
    name.appendChild(youChip);
  }
  info.appendChild(name);

  const rating = document.createElement('div');
  rating.className = 'player-rating player-rating--guest';
  rating.textContent = `Replay \u00b7 ${seat}`;
  info.appendChild(rating);
  bar.appendChild(info);

  const timer = document.createElement('div');
  timer.className = 'player-timer unlimited';
  const timerValue = document.createElement('span');
  timerValue.className = 'timer-value';
  timerValue.textContent = '\u221e';
  timer.appendChild(timerValue);
  bar.appendChild(timer);

  return bar;
}

/** Paint `state` into `host` using the live game's `.table` DOM. The
 *  felt CSS in index.html is keyed off these classes, so reusing them
 *  gives us the same visual feel for free.
 *
 *  `bottomSeat` decides which seat is rendered at the bottom of the
 *  felt. `mode` controls the redaction policy:
 *
 *    - `'omniscient'`: spectator/post-mortem view. Both hands are
 *      shown face-up, regardless of `revealedToOpponent`. This is
 *      the default and matches the original replay behaviour.
 *    - `'P1'` / `'P2'`: re-creates what the named seat saw *during*
 *      the live game. The other seat's hand is rendered as card
 *      backs, except for cards they actively revealed to this seat
 *      via reveal-claims (those stay face-up exactly as they were
 *      shown during the live match). `bottomSeat` will always equal
 *      the named seat in this mode.
 */
function renderReplayBoard(
  host: HTMLElement,
  state: GameState,
  bottomSeat: PlayerId,
  mode: 'omniscient' | PlayerId,
): void {
  host.innerHTML = '';
  const opponentId: PlayerId = bottomSeat === 'P1' ? 'P2' : 'P1';

  // Opponent hand row at the top. In omniscient mode every card is
  // shown face-up (it's a recorded match, no privacy to preserve).
  // In a seat-specific perspective we mirror live-game redaction: any
  // card the opponent revealed to this seat stays face-up; everything
  // else shows as a card back, in the same count and order as the
  // opponent actually held mid-game.
  const oppHandSection = document.createElement('div');
  oppHandSection.className = 'opponent-hand-section';
  const oppLabel = document.createElement('div');
  oppLabel.className = 'opponent-hand-label';
  oppLabel.textContent = `${opponentId}\u2019s hand`;
  oppHandSection.appendChild(oppLabel);
  const oppHandEl = document.createElement('div');
  oppHandEl.className = 'opponent-hand';
  if (mode === 'omniscient') {
    for (const card of state.players[opponentId].hand) {
      oppHandEl.appendChild(createCardEl(card));
    }
  } else {
    // `revealedToOpponent[opponentId]` is the list of cards the
    // opponent has revealed *to* the bottom seat — those stay
    // face-up. Match by (suit, rank) so multiple copies of a
    // logically-identical card behave correctly.
    const revealedKeys = new Set(
      (state.revealedToOpponent?.[opponentId] ?? []).map(cardKey),
    );
    const seenKeys = new Map<string, number>();
    for (const card of state.players[opponentId].hand) {
      const key = cardKey(card);
      const used = seenKeys.get(key) ?? 0;
      // Reveal once per logical occurrence: if the opponent revealed
      // a single 7♠ but holds two 7♠ (impossible in this engine, but
      // defensive), only flip the first one face-up.
      const reveals = (state.revealedToOpponent?.[opponentId] ?? []).filter(
        (r) => cardKey(r) === key,
      ).length;
      if (revealedKeys.has(key) && used < reveals) {
        oppHandEl.appendChild(createCardEl(card));
        seenKeys.set(key, used + 1);
      } else {
        oppHandEl.appendChild(createCardBackEl());
      }
    }
  }
  oppHandSection.appendChild(oppHandEl);
  host.appendChild(oppHandSection);

  // Towers + deck row, mirroring the live `.board-row` layout.
  const boardRow = document.createElement('div');
  boardRow.className = 'board-row';

  const towersEl = document.createElement('div');
  towersEl.className = 'towers';

  for (const lane of state.lanes) {
    const towerEl = document.createElement('div');
    towerEl.className = 'tower';
    towerEl.dataset.laneId = String(lane.id);
    if (lane.owner === 'P1') towerEl.classList.add('tower--p1');
    if (lane.owner === 'P2') towerEl.classList.add('tower--p2');
    if (lane.owner !== 'None') {
      towerEl.classList.add(
        lane.owner === bottomSeat ? 'tower--won-mine' : 'tower--won-theirs',
      );
    }

    // Opponent (top) side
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
      slot.appendChild(createCardEl(card));
      slotsOpp.appendChild(slot);
    }
    sideOpp.appendChild(slotsOpp);
    towerEl.appendChild(sideOpp);

    // Center label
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
    towerEl.appendChild(center);

    // Local-perspective (bottom) side
    const sideMe = document.createElement('div');
    sideMe.className = 'tower-side ' + bottomSeat;
    const slotsMe = document.createElement('div');
    slotsMe.className = 'tower-slots';
    const myCards = sortTowerSide(lane.sides[bottomSeat].cards);
    for (let i = 0; i < myCards.length; i++) {
      const card = myCards[i];
      const slot = document.createElement('div');
      slot.className = 'slot filled';
      slot.style.setProperty('--idx', String(i));
      slot.dataset.cardKey = cardKey(card);
      slot.appendChild(createCardEl(card));
      slotsMe.appendChild(slot);
    }
    sideMe.appendChild(slotsMe);
    towerEl.appendChild(sideMe);

    towersEl.appendChild(towerEl);
  }

  // Deck + face-up area, matching live styling. Empty deck shows the
  // dashed placeholder we render in the live game.
  const deckArea = document.createElement('div');
  deckArea.className = 'deck-area';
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
    deckRow.appendChild(pile);
  } else {
    const empty = document.createElement('div');
    empty.className = 'deck-pile deck-pile--empty';
    const emptyLabel = document.createElement('div');
    emptyLabel.className = 'deck-label deck-label--empty';
    emptyLabel.textContent = 'Deck empty';
    empty.appendChild(emptyLabel);
    deckRow.appendChild(empty);
  }

  state.faceUpCards.forEach((slotCard, slotIdx) => {
    if (!slotCard) return;
    const faceUp = document.createElement('div');
    faceUp.className = 'deck-faceup';
    faceUp.appendChild(createCardEl(slotCard));
    const faceUpLabel = document.createElement('div');
    faceUpLabel.className = 'deck-label';
    faceUpLabel.textContent =
      state.faceUpCards.length > 1 ? `Slot ${slotIdx + 1}` : 'Face up';
    faceUp.appendChild(faceUpLabel);
    deckRow.appendChild(faceUp);
  });

  deckArea.appendChild(deckRow);

  boardRow.appendChild(towersEl);
  boardRow.appendChild(deckArea);
  host.appendChild(boardRow);

  // Local-perspective hand at the bottom — same structure as the live
  // `.hand-section`. Each card lives inside a `.hand-card` wrapper
  // because that class (not `.card`) is what carries the card width /
  // height in the live stylesheet; without it, cards inside `.hand`
  // collapse to 0×0 even though the opponent hand renders correctly
  // (it has a separate `.opponent-hand .card` size rule).
  const handSection = document.createElement('div');
  handSection.className = 'hand-section';
  const handLabel = document.createElement('div');
  handLabel.className = 'hand-label';
  handLabel.textContent = `${bottomSeat}\u2019s hand`;
  handSection.appendChild(handLabel);
  const handEl = document.createElement('div');
  handEl.className = 'hand';
  for (const card of state.players[bottomSeat].hand) {
    const wrapper = document.createElement('div');
    wrapper.className = 'hand-card disabled';
    wrapper.appendChild(createCardEl(card));
    handEl.appendChild(wrapper);
  }
  handSection.appendChild(handEl);
  host.appendChild(handSection);
}

/** localStorage key for the replay perspective preference. Sticky
 *  across page reloads so the choice survives navigation; lives in
 *  its own key so we don't need to migrate or co-locate with other
 *  user preferences. Falls back to 'omniscient' on any read error
 *  (private mode / quota / corrupted value). */
const REPLAY_PERSPECTIVE_KEY = 'blotto:replayPerspective';

function readPerspectivePref(): 'omniscient' | PlayerId {
  try {
    const raw = window.localStorage.getItem(REPLAY_PERSPECTIVE_KEY);
    if (raw === 'P1' || raw === 'P2' || raw === 'omniscient') return raw;
  } catch {
    // localStorage can throw in private-mode / sandboxed contexts;
    // silently fall through to the default below.
  }
  return 'omniscient';
}

function writePerspectivePref(value: 'omniscient' | PlayerId): void {
  try {
    window.localStorage.setItem(REPLAY_PERSPECTIVE_KEY, value);
  } catch {
    // Best-effort persistence — same caveat as readPerspectivePref.
  }
}

function escapeHtml(s: string): string {
  return s.replace(/[&<>"']/g, (ch) => {
    switch (ch) {
      case '&': return '&amp;';
      case '<': return '&lt;';
      case '>': return '&gt;';
      case '"': return '&quot;';
      case "'": return '&#39;';
      default: return ch;
    }
  });
}

function formatRelative(ms: number): string {
  const diff = Date.now() - ms;
  const m = Math.floor(diff / 60_000);
  if (m < 1) return 'just now';
  if (m < 60) return `${m}m ago`;
  const h = Math.floor(m / 60);
  if (h < 24) return `${h}h ago`;
  const d = Math.floor(h / 24);
  if (d < 30) return `${d}d ago`;
  return new Date(ms).toLocaleDateString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
  });
}

function injectReplayStyles() {
  if (replayStylesInjected) return;
  replayStylesInjected = true;
  const style = document.createElement('style');
  style.id = 'blotto-replay-styles';
  style.textContent = REPLAY_CSS;
  document.head.appendChild(style);
}

const REPLAY_CSS = `
/* Replay-only chrome. The actual board (.table, .tower, .deck-area,
 * .player-bar, etc.) inherits its visual style from index.html, so
 * the felt looks identical to the live game. We only style:
 *   - the page wrapper (header, back link, loading/empty placeholders)
 *   - the transport controls beneath the moves panel
 *   - small replay-specific overlays on the player bar (the
 *     "shown below" perspective chip).
 */
.replay-page {
  width: min(1480px, 96vw);
  margin: 16px auto;
  padding: 0 16px 60px;
  color: var(--text, #e8e6e3);
}
.replay-back {
  display: inline-block;
  margin-bottom: 12px;
  font-size: 13px;
  color: var(--text-dim, #8a9bb0);
  text-decoration: none;
  letter-spacing: 0.02em;
}
.replay-back:hover { color: var(--gold, #d4a74a); }
.replay-loading,
.replay-empty {
  padding: 32px;
  text-align: center;
  background: linear-gradient(165deg, #131c34 0%, #0d1426 100%);
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  border-radius: 12px;
  color: var(--text-dim, #8a9bb0);
}
.replay-empty h2 {
  margin: 0 0 8px;
  font-family: 'Playfair Display', serif;
  color: var(--text, #e8e6e3);
}
.replay-header {
  margin-bottom: 12px;
}
.replay-title {
  margin: 0 0 4px;
  font-family: 'Playfair Display', serif;
  font-size: 26px;
  font-weight: 700;
  color: var(--gold, #d4a74a);
}
.replay-subline {
  display: flex;
  gap: 14px;
  font-size: 12px;
  color: var(--text-dim, #8a9bb0);
  text-transform: uppercase;
  letter-spacing: 0.06em;
}
.replay-outcome {
  margin-top: 6px;
  font-size: 14px;
  color: var(--text, #e8e6e3);
}
/* Replay player bar reuses .player-bar styling but shouldn't pulse
 * for low-time / active-turn states (the match is finished). The
 * overlay class drops those animations. */
.replay-player-bar-overlay {
  cursor: default;
}
.replay-perspective-chip {
  display: inline-flex;
  align-items: center;
  margin-left: 6px;
  padding: 1px 7px;
  border-radius: 999px;
  background: rgba(255,255,255,0.06);
  border: 1px solid rgba(255,255,255,0.14);
  color: rgba(232, 234, 241, 0.6);
  font-size: 9px;
  font-weight: 600;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  line-height: 1;
  vertical-align: 1px;
}
.replay-history-mount { flex: 1 1 0; min-height: 0; display: flex; }
.replay-history-mount > .history-panel { flex: 1 1 0; }
.replay-controls {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  flex-wrap: wrap;
  padding: 8px 6px 4px;
  border-top: 1px solid rgba(255,255,255,0.06);
}
.replay-btn {
  appearance: none;
  background: rgba(255,255,255,0.05);
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  color: var(--text, #e8e6e3);
  font-size: 14px;
  padding: 5px 10px;
  border-radius: 6px;
  cursor: pointer;
  font-variant-numeric: tabular-nums;
  transition: background 0.15s, border-color 0.15s;
}
.replay-btn:hover {
  background: rgba(212,167,74,0.12);
  border-color: rgba(212,167,74,0.4);
}
.replay-btn--play {
  background: rgba(212,167,74,0.18);
  border-color: rgba(212,167,74,0.5);
  color: #f0d086;
}
.replay-progress {
  margin-left: 8px;
  font-size: 12px;
  color: var(--text-dim, #8a9bb0);
  font-variant-numeric: tabular-nums;
}
.replay-perspective-bar {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  padding: 4px 6px 8px;
  flex-wrap: wrap;
}
.replay-perspective-label {
  font-size: 11px;
  color: var(--text-dim, #8a9bb0);
  text-transform: uppercase;
  letter-spacing: 0.06em;
  font-weight: 600;
}
.replay-perspective-group {
  display: inline-flex;
  background: rgba(255,255,255,0.04);
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  border-radius: 7px;
  padding: 2px;
  gap: 2px;
}
.replay-pers-btn {
  appearance: none;
  background: transparent;
  border: none;
  color: var(--text-dim, #8a9bb0);
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.04em;
  padding: 4px 10px;
  border-radius: 5px;
  cursor: pointer;
  transition: background 0.15s, color 0.15s;
  font-variant-numeric: tabular-nums;
  max-width: 90px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.replay-pers-btn:hover {
  color: var(--text, #e8e6e3);
}
.replay-pers-btn--active {
  background: rgba(212,167,74,0.22);
  color: #f0d086;
  box-shadow: inset 0 0 0 1px rgba(212,167,74,0.5);
}
`;
