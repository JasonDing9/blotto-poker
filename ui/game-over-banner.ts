import type { PlayerId } from '../game/types.ts';
import type { GameSnapshot } from '../modes/game-mode.ts';

/**
 * The post-game overlay that takes over once `state.winner` is set.
 *
 * Chess.com-style: a modest backdrop with a centred dialog containing the
 * outcome headline ("You win!"), a short reason line, an optional rated
 * badge, and the post-game actions (Rematch, New game settings, Return to
 * lobby). Dismissing the dialog (× / Esc / backdrop click) leaves the
 * board visible for reviewing the final state; the banner can be re-opened
 * from the move-history panel.
 *
 * All copy is precomputed from the `GameSnapshot` — this component never
 * mutates state. Callers supply the button handlers; the `dismissible`
 * flag decides whether clicking the backdrop / × closes the dialog (false
 * for the first-show so it doesn't feel accidentally-skippable).
 */
export interface GameOverBannerCallbacks {
  /** Start a rematch with the same time control. For local / bot
   *  matches this is a one-click "spin up a new game"; for online
   *  matches it sends a `rematch-offer` and waits for the opponent.
   *  When `rematchHandshake` is provided this still drives the
   *  initial offer; subsequent state transitions go through
   *  `rematchHandshake.onAccept` / `onDecline`. */
  onRematch: () => void;
  /** Open the New Game settings dialog (change time control, etc.). */
  onNewGame: () => void;
  /** Return to the lobby without starting anything. Online-only in
   *  practice; for local mode the caller can omit this to hide the
   *  button. */
  onReturnToLobby?: () => void;
  /** User dismissed the dialog but left the board visible. */
  onDismiss: () => void;
}

/** Online-only rematch handshake state + handlers. When supplied, the
 *  banner replaces the static "Rematch" button with a small state
 *  machine: offer / waiting / accept-or-decline / declined. Local
 *  and bot matches leave this undefined and fall back to the
 *  one-click reset path on `onRematch`. */
export interface RematchHandshake {
  /** Seat that has currently extended an offer, or null if no
   *  pending offer. */
  offerBy: PlayerId | null;
  /** True for one render after the OTHER seat declined our offer.
   *  Caller resets the flag via the mode's `clearRematchDeclined()`
   *  on the next user-driven render. */
  declined: boolean;
  /** Send a new rematch-offer. The server interprets a second offer
   *  from the other seat as acceptance, so this also covers the
   *  "accept" path (when `offerBy === opponentSeat`). */
  onOffer: () => void;
  /** Decline a pending offer from the OTHER seat. */
  onDecline: () => void;
}

export interface GameOverBannerOpts {
  snapshot: GameSnapshot;
  /** Which seat *this* client is rendering from. Drives the
   *  "You win / You lose" phrasing. `null` for pass-and-play where both
   *  sides are on the same device — we then say "P1 wins" / "P2 wins"
   *  instead of a second-person headline. */
  localSeat: PlayerId | null;
  /** True if the server flagged this match as rated. Shows a small
   *  "Rated" chip next to the result. */
  rated?: boolean;
  /** When false, the dialog doesn't close on backdrop / × / Esc. Used
   *  for the initial reveal so the user can't accidentally nope past
   *  the result. */
  dismissible?: boolean;
  /** Online-only post-game rematch handshake. When supplied, the
   *  banner becomes a small state machine driven by `offerBy` /
   *  `declined`. Omitted for local + bot matches, which use a
   *  one-click rematch path. */
  rematchHandshake?: RematchHandshake;
  callbacks: GameOverBannerCallbacks;
}

/** Format an integer rating delta with a leading `+` for non-negative
 *  values. The sign-strict variant matters because "0" without a leading
 *  sign reads as "no change" but a Glicko draw between equal seeds *can*
 *  produce a tiny non-zero delta we still want to advertise. */
function formatDelta(n: number): string {
  return n > 0 ? `+${n}` : `${n}`;
}

let stylesInjected = false;

export function renderGameOverBanner(opts: GameOverBannerOpts): HTMLElement | null {
  const winner = opts.snapshot.state.winner;
  if (winner !== 'P1' && winner !== 'P2' && winner !== 'Draw') return null;
  injectStyles();

  const { headline, subline, tone } = describeOutcome(opts, winner);

  const backdrop = document.createElement('div');
  backdrop.className = 'go-banner-backdrop';
  backdrop.setAttribute('role', 'dialog');
  backdrop.setAttribute('aria-modal', 'true');

  const dialog = document.createElement('div');
  dialog.className = `go-banner go-banner--${tone}`;
  backdrop.appendChild(dialog);

  const closeBtn = document.createElement('button');
  closeBtn.type = 'button';
  closeBtn.className = 'go-banner__close';
  closeBtn.setAttribute('aria-label', 'Dismiss result dialog');
  closeBtn.textContent = '×';
  closeBtn.onclick = () => opts.callbacks.onDismiss();
  dialog.appendChild(closeBtn);

  if (opts.rated) {
    const chip = document.createElement('div');
    chip.className = 'go-banner__chip';
    chip.textContent = 'Rated match';
    dialog.appendChild(chip);
  }

  const h = document.createElement('h2');
  h.className = 'go-banner__headline';
  h.textContent = headline;
  dialog.appendChild(h);

  const sub = document.createElement('p');
  sub.className = 'go-banner__sub';
  sub.textContent = subline;
  dialog.appendChild(sub);

  // Rating change row. Only rendered for rated games where the server
  // populated `ratingChanges` for the local seat. Casual / guest /
  // local-mode games skip it silently. We render the local seat's
  // delta as the primary line ("Your rating: 1612 (+12)") and the
  // opponent's delta as a smaller secondary line so the player can see
  // the swing without us having to fetch their profile separately.
  if (opts.rated && opts.localSeat && opts.snapshot.ratingChanges) {
    const localChange = opts.snapshot.ratingChanges[opts.localSeat];
    const oppSeat: PlayerId = opts.localSeat === 'P1' ? 'P2' : 'P1';
    const oppChange = opts.snapshot.ratingChanges[oppSeat];
    if (localChange) {
      const ratingRow = document.createElement('div');
      ratingRow.className = 'go-banner__rating';

      const main = document.createElement('div');
      main.className = 'go-banner__rating-line go-banner__rating-line--local';
      const mainLabel = document.createElement('span');
      mainLabel.className = 'go-banner__rating-label';
      mainLabel.textContent = 'Your rating';
      const mainAfter = document.createElement('span');
      mainAfter.className = 'go-banner__rating-after';
      mainAfter.textContent = String(localChange.after);
      const mainDelta = document.createElement('span');
      mainDelta.className =
        'go-banner__rating-delta ' +
        (localChange.delta >= 0
          ? 'go-banner__rating-delta--up'
          : 'go-banner__rating-delta--down');
      mainDelta.textContent = formatDelta(localChange.delta);
      const mainBefore = document.createElement('span');
      mainBefore.className = 'go-banner__rating-before';
      mainBefore.textContent = `was ${localChange.before}`;
      main.appendChild(mainLabel);
      main.appendChild(mainAfter);
      main.appendChild(mainDelta);
      main.appendChild(mainBefore);
      ratingRow.appendChild(main);

      if (oppChange) {
        const opp = document.createElement('div');
        opp.className = 'go-banner__rating-line go-banner__rating-line--opp';
        const oppName =
          opts.snapshot.playerProfiles[oppSeat]?.username ?? 'Opponent';
        const label = document.createElement('span');
        label.className = 'go-banner__rating-label';
        label.textContent = oppName;
        const after = document.createElement('span');
        after.className = 'go-banner__rating-after';
        after.textContent = String(oppChange.after);
        const delta = document.createElement('span');
        delta.className =
          'go-banner__rating-delta ' +
          (oppChange.delta >= 0
            ? 'go-banner__rating-delta--up'
            : 'go-banner__rating-delta--down');
        delta.textContent = formatDelta(oppChange.delta);
        opp.appendChild(label);
        opp.appendChild(after);
        opp.appendChild(delta);
        ratingRow.appendChild(opp);
      }
      dialog.appendChild(ratingRow);
    }
  }

  // Optional one-shot "Rematch declined" line above the action row,
  // shown for the render immediately after the other seat declined.
  // The orchestrator clears the flag on the next render so this
  // line auto-dismisses.
  if (opts.rematchHandshake?.declined) {
    const declinedLine = document.createElement('div');
    declinedLine.className = 'go-banner__rematch-declined';
    declinedLine.textContent = 'Rematch declined.';
    dialog.appendChild(declinedLine);
  }

  const actions = document.createElement('div');
  actions.className = 'go-banner__actions';

  // Rematch UI branches on whether this is an online match (with a
  // negotiated handshake) or local / bot (instant reset). For online
  // we render a small state machine:
  //   - no pending offer: "Rematch" button calls onOffer
  //   - pending offer FROM us: "Waiting for opponent" disabled chip
  //   - pending offer FROM the other seat: "Accept" + "Decline" pair
  // Local / bot collapses to a single primary "Rematch" button.
  const handshake = opts.rematchHandshake;
  if (!handshake) {
    const rematchBtn = document.createElement('button');
    rematchBtn.type = 'button';
    rematchBtn.className = 'go-banner__btn go-banner__btn--primary';
    rematchBtn.textContent = 'Rematch';
    rematchBtn.title = 'Start a new game with the same time control';
    rematchBtn.onclick = () => opts.callbacks.onRematch();
    actions.appendChild(rematchBtn);
  } else if (handshake.offerBy === null) {
    const rematchBtn = document.createElement('button');
    rematchBtn.type = 'button';
    rematchBtn.className = 'go-banner__btn go-banner__btn--primary';
    rematchBtn.textContent = 'Rematch';
    rematchBtn.title = 'Offer your opponent a rematch (seats swap)';
    rematchBtn.onclick = () => handshake.onOffer();
    actions.appendChild(rematchBtn);
  } else if (handshake.offerBy === opts.localSeat) {
    const waitBtn = document.createElement('button');
    waitBtn.type = 'button';
    waitBtn.className = 'go-banner__btn go-banner__btn--primary go-banner__btn--waiting';
    waitBtn.textContent = 'Waiting for opponent\u2026';
    waitBtn.disabled = true;
    waitBtn.title = 'Rematch offered. Waiting for your opponent to respond.';
    actions.appendChild(waitBtn);
  } else {
    const acceptBtn = document.createElement('button');
    acceptBtn.type = 'button';
    acceptBtn.className = 'go-banner__btn go-banner__btn--primary';
    acceptBtn.textContent = 'Accept rematch';
    acceptBtn.title = 'Your opponent wants a rematch (seats swap)';
    acceptBtn.onclick = () => handshake.onOffer();
    actions.appendChild(acceptBtn);
    const declineBtn = document.createElement('button');
    declineBtn.type = 'button';
    declineBtn.className = 'go-banner__btn go-banner__btn--ghost';
    declineBtn.textContent = 'Decline';
    declineBtn.onclick = () => handshake.onDecline();
    actions.appendChild(declineBtn);
  }

  const newBtn = document.createElement('button');
  newBtn.type = 'button';
  newBtn.className = 'go-banner__btn';
  newBtn.textContent = 'New game…';
  newBtn.title = 'Open New Game settings to pick a different time control';
  newBtn.onclick = () => opts.callbacks.onNewGame();
  actions.appendChild(newBtn);

  if (opts.callbacks.onReturnToLobby) {
    const lobbyBtn = document.createElement('button');
    lobbyBtn.type = 'button';
    lobbyBtn.className = 'go-banner__btn go-banner__btn--ghost';
    lobbyBtn.textContent = 'Return to lobby';
    lobbyBtn.onclick = () => opts.callbacks.onReturnToLobby!();
    actions.appendChild(lobbyBtn);
  }

  // Always-on "View board" affordance — clicking dismisses the banner and
  // leaves the final board visible so the player can review what happened
  // or keep chatting with their opponent. Mirrors the `onDismiss` exit
  // taken by the × / Esc / backdrop, but as a primary, hard-to-miss
  // button rather than an easily-overlooked corner glyph.
  const viewBtn = document.createElement('button');
  viewBtn.type = 'button';
  viewBtn.className = 'go-banner__btn go-banner__btn--ghost go-banner__btn--view';
  viewBtn.textContent = 'View board';
  viewBtn.title = 'Close this dialog and review the final position';
  viewBtn.onclick = () => opts.callbacks.onDismiss();
  actions.appendChild(viewBtn);

  dialog.appendChild(actions);

  // Dismiss interactions. The × button is always wired (so even on the
  // initial reveal you can opt out). Backdrop-click and Esc are gated
  // behind the `dismissible` flag and a brief grace window so we don't
  // accidentally nope past the result on the same click that triggered
  // it. The grace window is short enough to feel snappy if the user
  // genuinely wants to skim the final board.
  const dismissible = opts.dismissible !== false;
  const DISMISS_GRACE_MS = 600;
  const armedAt = Date.now();
  const isArmed = () => Date.now() - armedAt >= DISMISS_GRACE_MS;
  if (dismissible) {
    backdrop.addEventListener('click', (e) => {
      if (e.target === backdrop && isArmed()) opts.callbacks.onDismiss();
    });
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && isArmed()) {
        e.preventDefault();
        opts.callbacks.onDismiss();
      }
    };
    document.addEventListener('keydown', onKey);
    // Detach the listener when the backdrop is removed from the DOM so
    // repeat opens don't stack handlers.
    const observer = new MutationObserver(() => {
      if (!document.body.contains(backdrop)) {
        document.removeEventListener('keydown', onKey);
        observer.disconnect();
      }
    });
    observer.observe(document.body, { childList: true, subtree: true });
  } else {
    closeBtn.hidden = true;
  }

  return backdrop;
}

/**
 * Pick the celebratory / commiserating headline + reason copy for the
 * banner.
 *
 * Outcome heuristics:
 *   - resign:      "Opponent resigned." (or "You resigned." when lost)
 *   - timeout:     "Won on time." / "Lost on time."
 *   - adjudicated: "Opponent disconnected — victory claimed."
 *   - regulation + `winCondition`:
 *       adjacent:  "Claimed adjacent towers X and Y"
 *       odds:      "Claimed towers 1, 3, and 5"
 *       deck-out:  "Held more towers at deck-out (X towers)"
 *   - Draw:        "Even match." (deck-out tie)
 */
function describeOutcome(
  opts: GameOverBannerOpts,
  winner: PlayerId | 'Draw',
): { headline: string; subline: string; tone: 'win' | 'lose' | 'draw' } {
  const snap = opts.snapshot;
  const localSeat = opts.localSeat;
  const profiles = snap.playerProfiles;
  if (winner === 'Draw') {
    return {
      headline: 'Even match.',
      subline: 'The deck ran out with neither side holding a winning set.',
      tone: 'draw',
    };
  }
  const winnerIsLocal = localSeat !== null && winner === localSeat;
  const winnerName = profiles[winner]?.username ?? winner;
  const loserSeat: PlayerId = winner === 'P1' ? 'P2' : 'P1';
  const loserName = profiles[loserSeat]?.username ?? loserSeat;

  let headline: string;
  if (localSeat === null) {
    // Pass-and-play: neutral phrasing (e.g. "P1 wins" / "Ada wins" if we
    // ever hook local profiles up). No "you" pronoun — both players are
    // looking at the same screen.
    headline = `${winnerName} wins.`;
  } else if (winnerIsLocal) {
    headline = 'You win!';
  } else {
    headline = 'You lose.';
  }

  const subline = buildReasonLine(snap, winner, winnerIsLocal, winnerName, loserName);
  const tone: 'win' | 'lose' | 'draw' =
    localSeat === null ? 'win' : winnerIsLocal ? 'win' : 'lose';
  return { headline, subline, tone };
}

function buildReasonLine(
  snap: GameSnapshot,
  winner: PlayerId,
  winnerIsLocal: boolean,
  winnerName: string,
  loserName: string,
): string {
  const kind = snap.resultKind;
  const wc = snap.winCondition;
  const winnerRef = winnerIsLocal ? 'You' : winnerName;
  const loserRef = winnerIsLocal ? loserName : 'you';
  if (kind === 'resign') {
    return winnerIsLocal
      ? `${loserRef} resigned.`
      : `${winnerRef} accepted your resignation.`;
  }
  if (kind === 'timeout') {
    return winnerIsLocal
      ? `${loserRef} ran out of time.`
      : `${winnerRef} won. You ran out of time.`;
  }
  if (kind === 'adjudicated') {
    return winnerIsLocal
      ? `${loserRef} went offline and didn't return.`
      : `${winnerRef} claimed victory after you went offline.`;
  }
  // Regulation — prefer the precomputed winCondition; fall back to a
  // generic line if something upstream forgot to populate it.
  if (wc) {
    if (wc.kind === 'adjacent') {
      const [a, b] = wc.towers;
      return `${winnerRef} claimed adjacent towers ${a} and ${b}.`;
    }
    if (wc.kind === 'odds') {
      return `${winnerRef} claimed towers 1, 3, and 5.`;
    }
    if (wc.kind === 'deck-out') {
      const count = wc.towers.length;
      return `${winnerRef} held ${count} towers when the deck ran out.`;
    }
  }
  // Unknown (older snapshot) — keep it factual.
  return `${winner} wins.`;
}

function injectStyles() {
  if (stylesInjected) return;
  stylesInjected = true;
  const style = document.createElement('style');
  style.id = 'blotto-go-banner-styles';
  style.textContent = CSS;
  document.head.appendChild(style);
}

const CSS = `
.go-banner-backdrop {
  position: fixed;
  inset: 0;
  z-index: 60;
  background: rgba(6, 10, 20, 0.62);
  backdrop-filter: blur(3px);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 24px 16px;
  animation: go-banner-fade 0.18s ease-out;
}
.go-banner {
  position: relative;
  width: 100%;
  max-width: 440px;
  padding: 28px 28px 22px;
  border-radius: 16px;
  background: linear-gradient(180deg, #1a2440 0%, #0e1729 100%);
  border: 1px solid rgba(212, 167, 74, 0.3);
  box-shadow: 0 20px 60px rgba(0, 0, 0, 0.65);
  text-align: center;
  color: #e8eaf1;
  animation: go-banner-pop 0.22s cubic-bezier(0.22, 0.85, 0.25, 1);
}
.go-banner--win {
  border-color: rgba(52, 211, 153, 0.55);
  box-shadow: 0 20px 60px rgba(0, 0, 0, 0.65), 0 0 0 3px rgba(52, 211, 153, 0.08);
}
.go-banner--lose {
  border-color: rgba(192, 57, 43, 0.45);
  box-shadow: 0 20px 60px rgba(0, 0, 0, 0.65), 0 0 0 3px rgba(192, 57, 43, 0.08);
}
.go-banner--draw {
  border-color: rgba(212, 167, 74, 0.45);
}
.go-banner__close {
  position: absolute;
  top: 10px;
  right: 12px;
  width: 32px;
  height: 32px;
  border-radius: 50%;
  background: rgba(255, 255, 255, 0.06);
  border: 1px solid rgba(255, 255, 255, 0.22);
  color: rgba(232, 234, 241, 0.92);
  font-size: 24px;
  font-weight: 600;
  line-height: 1;
  cursor: pointer;
  transition: background 0.15s, color 0.15s, border-color 0.15s, transform 0.15s;
}
.go-banner__close:hover {
  background: rgba(255, 255, 255, 0.16);
  color: #fff;
  border-color: rgba(255, 255, 255, 0.5);
  transform: scale(1.06);
}
.go-banner__close:focus-visible {
  outline: none;
  border-color: var(--gold, #d4a74a);
  box-shadow: 0 0 0 3px rgba(212, 167, 74, 0.25);
}
.go-banner__chip {
  display: inline-block;
  padding: 3px 10px;
  margin-bottom: 12px;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #d4a74a;
  background: rgba(212, 167, 74, 0.12);
  border: 1px solid rgba(212, 167, 74, 0.35);
  border-radius: 999px;
}
.go-banner__headline {
  font-family: 'Playfair Display', Georgia, serif;
  font-size: 34px;
  font-weight: 900;
  margin: 0 0 8px;
  letter-spacing: 0.01em;
  background: linear-gradient(135deg, #f5e7b8 20%, #d4a74a 80%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}
.go-banner--lose .go-banner__headline {
  background: linear-gradient(135deg, #ffbfae 20%, #c4584a 80%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}
.go-banner--draw .go-banner__headline {
  background: linear-gradient(135deg, #e3d8b8 20%, #a8975a 80%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}
.go-banner__sub {
  margin: 0 0 14px;
  font-size: 14px;
  color: rgba(232, 234, 241, 0.75);
  line-height: 1.5;
}
.go-banner__rating {
  margin: 4px 0 18px;
  padding: 12px 14px;
  background: rgba(0, 0, 0, 0.25);
  border: 1px solid rgba(212, 167, 74, 0.22);
  border-radius: 12px;
  display: flex;
  flex-direction: column;
  gap: 6px;
  text-align: left;
}
.go-banner__rating-line {
  display: flex;
  align-items: baseline;
  gap: 8px;
  font-variant-numeric: tabular-nums;
}
.go-banner__rating-line--local {
  font-size: 15px;
}
.go-banner__rating-line--opp {
  font-size: 12.5px;
  color: rgba(232, 234, 241, 0.6);
}
.go-banner__rating-label {
  flex: 0 0 auto;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  font-size: 11px;
  font-weight: 700;
  color: rgba(232, 234, 241, 0.55);
  margin-right: 4px;
}
.go-banner__rating-line--opp .go-banner__rating-label {
  color: rgba(232, 234, 241, 0.45);
}
.go-banner__rating-after {
  font-weight: 700;
  color: #f0e7d0;
}
.go-banner__rating-delta {
  font-weight: 700;
  padding: 1px 6px;
  border-radius: 6px;
  font-size: 0.92em;
}
.go-banner__rating-delta--up {
  color: #7be88f;
  background: rgba(123, 232, 143, 0.12);
}
.go-banner__rating-delta--down {
  color: #ff9a92;
  background: rgba(255, 154, 146, 0.12);
}
.go-banner__rating-before {
  margin-left: auto;
  font-size: 11px;
  color: rgba(232, 234, 241, 0.4);
}
.go-banner__actions {
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.go-banner__btn {
  font: inherit;
  font-size: 14px;
  font-weight: 600;
  padding: 10px 16px;
  border-radius: 10px;
  cursor: pointer;
  border: 1px solid rgba(255, 255, 255, 0.14);
  background: rgba(255, 255, 255, 0.05);
  color: #e8eaf1;
  transition: background 0.15s, border-color 0.15s, color 0.15s, transform 0.1s;
}
.go-banner__btn:hover {
  background: rgba(255, 255, 255, 0.1);
  border-color: rgba(255, 255, 255, 0.25);
}
.go-banner__btn:active {
  transform: translateY(1px);
}
.go-banner__btn--primary {
  background: linear-gradient(180deg, rgba(212, 167, 74, 0.92) 0%, rgba(181, 138, 52, 0.92) 100%);
  border-color: rgba(212, 167, 74, 0.7);
  color: #1a1a2e;
  font-weight: 700;
}
.go-banner__btn--primary:hover {
  background: linear-gradient(180deg, #e3bc66 0%, #c89a42 100%);
  border-color: #d4a74a;
  color: #0e0f1c;
}
.go-banner__btn--ghost {
  background: transparent;
  border-color: transparent;
  color: rgba(232, 234, 241, 0.55);
}
.go-banner__btn--ghost:hover {
  color: #e8eaf1;
  background: rgba(255, 255, 255, 0.05);
}
/* Pending-offer state: same colour as primary so it reads as
 * authoritative, but disabled + a subtle shimmer to indicate
 * "waiting on the network". The pulsing border doesn't get any
 * brighter than the primary CTA, so the recipient's banner (which
 * still has a real Accept button) still wins the eye. */
.go-banner__btn--waiting {
  cursor: progress;
  opacity: 0.85;
  position: relative;
  overflow: hidden;
}
.go-banner__btn--waiting::after {
  content: '';
  position: absolute;
  inset: 0;
  background: linear-gradient(
    90deg,
    transparent 0%,
    rgba(255, 255, 255, 0.15) 50%,
    transparent 100%
  );
  animation: go-banner-shimmer 1.4s linear infinite;
}
@keyframes go-banner-shimmer {
  0%   { transform: translateX(-100%); }
  100% { transform: translateX(100%); }
}
.go-banner__btn--waiting:disabled { opacity: 0.85; }
.go-banner__rematch-declined {
  margin: 12px auto 0;
  text-align: center;
  font-size: 12px;
  letter-spacing: 0.04em;
  color: rgba(255, 138, 122, 0.95);
  font-style: italic;
}
@keyframes go-banner-fade {
  from { opacity: 0; }
  to   { opacity: 1; }
}
@keyframes go-banner-pop {
  from { opacity: 0; transform: translateY(8px) scale(0.97); }
  to   { opacity: 1; transform: translateY(0) scale(1); }
}
`;
