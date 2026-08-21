import type { PlayerId } from '../game/types.ts';
import type { GameSnapshot } from '../modes/game-mode.ts';
import { MULLIGAN_WINDOW_MS } from '../protocol/types.ts';

export interface PreDealOverlayOpts {
  snapshot: GameSnapshot;
  localSeat: PlayerId;
  onReady(ready: boolean): void;
  onMulligan(accept: boolean): void;
}

const PRE_DEAL_CSS = `
.pre-deal-overlay {
  position: absolute;
  inset: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  pointer-events: none;
  /* Sits above in-flight card ghosts (z-index: 1000) so the deal
   * cascade and any mulligan re-deal don't draw OVER the modal:
   * we want the prompt to keep visual primacy while cards fly to
   * their slots. The inner .pre-deal-card is the only
   * pointer-event-receiving element so the table underneath stays
   * unclickable until the player makes a decision regardless. */
  z-index: 1100;
}
.pre-deal-card {
  pointer-events: auto;
  background: rgba(11, 19, 32, 0.96);
  border: 1px solid rgba(160, 200, 255, 0.18);
  border-radius: 16px;
  padding: 20px 28px;
  box-shadow: 0 24px 60px rgba(0, 0, 0, 0.55);
  max-width: min(440px, 90vw);
  text-align: center;
  display: flex;
  flex-direction: column;
  gap: 14px;
  color: #f6f8fb;
}
.pre-deal-eyebrow {
  font-size: 11px;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: #7ec1ff;
  font-weight: 600;
}
.pre-deal-title {
  font-size: 22px;
  font-weight: 700;
  line-height: 1.2;
}
.pre-deal-body {
  font-size: 14px;
  line-height: 1.45;
  color: #c8d1de;
}
.pre-deal-actions {
  display: flex;
  gap: 10px;
  justify-content: center;
  flex-wrap: wrap;
}
.pre-deal-btn {
  font: inherit;
  font-weight: 600;
  font-size: 14px;
  border: 1px solid rgba(160, 200, 255, 0.3);
  background: rgba(255, 255, 255, 0.05);
  color: #f6f8fb;
  border-radius: 999px;
  padding: 10px 22px;
  cursor: pointer;
  transition: transform 80ms ease, background 120ms ease, border-color 120ms ease;
}
.pre-deal-btn:hover:not(:disabled) {
  transform: translateY(-1px);
  background: rgba(255, 255, 255, 0.09);
  border-color: rgba(160, 200, 255, 0.55);
}
.pre-deal-btn:disabled {
  cursor: default;
  opacity: 0.55;
}
.pre-deal-btn--primary {
  background: linear-gradient(180deg, #2f7dff, #1f5fd6);
  border-color: rgba(160, 200, 255, 0.65);
  color: #fff;
}
.pre-deal-btn--primary:hover:not(:disabled) {
  background: linear-gradient(180deg, #3b8bff, #2569de);
}
.pre-deal-btn--accent {
  background: linear-gradient(180deg, #f1a83a, #d6862a);
  border-color: rgba(255, 220, 160, 0.7);
  color: #1a1208;
}
.pre-deal-btn--accent:hover:not(:disabled) {
  background: linear-gradient(180deg, #ffb947, #e5912f);
}
.pre-deal-status {
  font-size: 13px;
  color: #8a96a8;
  display: flex;
  align-items: center;
  gap: 8px;
  justify-content: center;
}
.pre-deal-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #4ad27a;
  box-shadow: 0 0 8px rgba(74, 210, 122, 0.6);
}
.pre-deal-dot--pending {
  background: #f1a83a;
  box-shadow: 0 0 8px rgba(241, 168, 58, 0.6);
}
.pre-deal-countdown {
  font-variant-numeric: tabular-nums;
  font-weight: 700;
  font-size: 20px;
  color: #f1a83a;
}
.pre-deal-countdown--low {
  color: #ff7e6e;
}
`;

let cssInjected = false;

function injectCss() {
  if (cssInjected) return;
  cssInjected = true;
  const style = document.createElement('style');
  style.textContent = PRE_DEAL_CSS;
  document.head.appendChild(style);
}

function makeBtn(
  label: string,
  variant: 'primary' | 'accent' | 'ghost',
  onClick: () => void,
  disabled = false,
): HTMLButtonElement {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = `pre-deal-btn pre-deal-btn--${variant === 'ghost' ? 'ghost' : variant}`;
  btn.textContent = label;
  btn.disabled = disabled;
  btn.addEventListener('click', () => {
    if (btn.disabled) return;
    onClick();
  });
  return btn;
}

export function renderPreDealOverlay(opts: PreDealOverlayOpts): HTMLElement | null {
  const { snapshot, localSeat, onReady, onMulligan } = snapshotOpts(opts);
  injectCss();
  const phase = snapshot.matchPhase;
  if (phase === 'playing') return null;

  const overlay = document.createElement('div');
  overlay.className = 'pre-deal-overlay';
  const card = document.createElement('div');
  card.className = 'pre-deal-card';
  overlay.appendChild(card);

  const opp: PlayerId = localSeat === 'P1' ? 'P2' : 'P1';
  const localPhase = snapshot.phaseState[localSeat];
  const oppPhase = snapshot.phaseState[opp];

  if (phase === 'awaiting_ready') {
    const eyebrow = document.createElement('div');
    eyebrow.className = 'pre-deal-eyebrow';
    eyebrow.textContent = 'Pre-game';
    card.appendChild(eyebrow);

    const title = document.createElement('div');
    title.className = 'pre-deal-title';
    title.textContent = 'Cards are dealt face down';
    card.appendChild(title);

    const body = document.createElement('div');
    body.className = 'pre-deal-body';
    body.textContent =
      'Both players must ready up before hands and turn order are revealed. ' +
      'After reveal, you have 15 seconds to mulligan if you want a fresh hand.';
    card.appendChild(body);

    const actions = document.createElement('div');
    actions.className = 'pre-deal-actions';
    const readyBtn = localPhase.ready
      ? makeBtn('Not ready', 'ghost', () => onReady(false))
      : makeBtn("I'm ready", 'primary', () => onReady(true));
    actions.appendChild(readyBtn);
    card.appendChild(actions);

    const status = document.createElement('div');
    status.className = 'pre-deal-status';
    const dot = document.createElement('span');
    dot.className = oppPhase.ready ? 'pre-deal-dot' : 'pre-deal-dot pre-deal-dot--pending';
    status.appendChild(dot);
    const txt = document.createElement('span');
    txt.textContent = oppPhase.ready
      ? localPhase.ready
        ? 'Both ready - revealing...'
        : 'Opponent is ready.'
      : localPhase.ready
        ? 'Waiting for opponent to ready up...'
        : 'Click when both of you are ready to start.';
    status.appendChild(txt);
    card.appendChild(status);
  } else {
    const eyebrow = document.createElement('div');
    eyebrow.className = 'pre-deal-eyebrow';
    eyebrow.textContent = 'Mulligan window';
    card.appendChild(eyebrow);

    const title = document.createElement('div');
    title.className = 'pre-deal-title';
    title.textContent = 'Keep your hand or mulligan?';
    card.appendChild(title);

    const body = document.createElement('div');
    body.className = 'pre-deal-body';
    body.textContent =
      'Mulligan reshuffles your hand back into the deck and re-deals five fresh cards. ' +
      'Both players decide simultaneously.';
    card.appendChild(body);

    const countdown = document.createElement('div');
    countdown.className = 'pre-deal-countdown';
    card.appendChild(countdown);
    const updateCountdown = () => {
      const deadline = snapshot.mulliganDeadline;
      const remaining = deadline
        ? Math.max(0, deadline - Date.now())
        : MULLIGAN_WINDOW_MS;
      const secs = Math.ceil(remaining / 1000);
      countdown.textContent = `${secs}s`;
      countdown.classList.toggle('pre-deal-countdown--low', secs <= 5);
    };
    updateCountdown();
    const tick = window.setInterval(() => {
      // Render rebuilds the overlay element on every snapshot delta;
      // the previous tick keeps running until we notice it's detached
      // from the DOM. Self-clear when that happens so we don't leak.
      if (!overlay.isConnected) {
        window.clearInterval(tick);
        return;
      }
      updateCountdown();
    }, 200);

    const decided =
      localPhase.mulligan === 'accept' || localPhase.mulligan === 'decline';
    const actions = document.createElement('div');
    actions.className = 'pre-deal-actions';
    actions.appendChild(
      makeBtn(
        localPhase.mulligan === 'decline' ? 'Keeping hand' : 'Keep hand',
        'primary',
        () => onMulligan(false),
        decided,
      ),
    );
    actions.appendChild(
      makeBtn(
        localPhase.mulligan === 'accept' ? 'Mulliganing' : 'Mulligan',
        'accent',
        () => onMulligan(true),
        decided,
      ),
    );
    card.appendChild(actions);

    const status = document.createElement('div');
    status.className = 'pre-deal-status';
    const dot = document.createElement('span');
    const oppDecided =
      oppPhase.mulligan === 'accept' || oppPhase.mulligan === 'decline';
    dot.className = oppDecided
      ? 'pre-deal-dot'
      : 'pre-deal-dot pre-deal-dot--pending';
    status.appendChild(dot);
    const txt = document.createElement('span');
    txt.textContent = oppDecided
      ? oppPhase.mulligan === 'accept'
        ? 'Opponent is mulliganing.'
        : 'Opponent is keeping their hand.'
      : 'Opponent is deciding...';
    status.appendChild(txt);
    card.appendChild(status);
  }

  return overlay;
}

function snapshotOpts(opts: PreDealOverlayOpts) {
  return opts;
}
