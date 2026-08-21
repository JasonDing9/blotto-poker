/**
 * In-place "Match aborted" modal.
 *
 * Shown over the (now-frozen) play page the moment a match is aborted by
 * either seat. Replaces the previous "set a flash + redirect to lobby"
 * pattern, which gave the user no time to read why they were back on the
 * lobby — the toast was already fading by the time they oriented
 * themselves.
 *
 * The dialog is intentionally one-button: the board is no longer a live
 * game, there's nothing to "stay and look at" beyond what was already on
 * screen when the abort fired. The single "Return to lobby" CTA both
 * acknowledges the message and routes the user out.
 *
 * The modal is a plain DOM element appended to `document.body` — it sits
 * above the rest of the app and is dismissed by removing it. We deliberately
 * don't share styles with `game-over-banner` because the tone is
 * different: an abort is administrative, not a result, so we go with a
 * neutral border/headline rather than win/lose accent colors.
 */
export interface AbortModalOpts {
  /** Was the local seat the one who clicked Abort? Used to pick between
   *  "You backed out" and "Your opponent aborted" copy. */
  by: 'you' | 'opponent';
  /** Click handler for the primary "Return to lobby" CTA. The modal does
   *  NOT auto-navigate — callers wire this so they can clear local state
   *  (timers, listeners) before navigating. */
  onReturnToLobby: () => void;
}

export function renderAbortModal(opts: AbortModalOpts): HTMLElement {
  injectStyles();
  const { headline, body } = copyFor(opts.by);

  const backdrop = document.createElement('div');
  backdrop.className = 'abort-modal-backdrop';
  backdrop.setAttribute('role', 'dialog');
  backdrop.setAttribute('aria-modal', 'true');

  const dialog = document.createElement('div');
  dialog.className = 'abort-modal';
  backdrop.appendChild(dialog);

  const headlineEl = document.createElement('div');
  headlineEl.className = 'abort-modal__headline';
  headlineEl.textContent = headline;
  dialog.appendChild(headlineEl);

  const bodyEl = document.createElement('p');
  bodyEl.className = 'abort-modal__body';
  bodyEl.textContent = body;
  dialog.appendChild(bodyEl);

  const actions = document.createElement('div');
  actions.className = 'abort-modal__actions';

  const primary = document.createElement('button');
  primary.type = 'button';
  primary.className = 'abort-modal__cta';
  primary.textContent = 'Return to lobby';
  primary.onclick = () => opts.onReturnToLobby();
  actions.appendChild(primary);

  dialog.appendChild(actions);
  document.body.appendChild(backdrop);

  // Esc as a keyboard shortcut for the primary action. We bind a single
  // listener on the document so it fires regardless of focus location;
  // it's removed when the modal element leaves the DOM.
  const onKey = (e: KeyboardEvent) => {
    if (e.key === 'Escape') {
      e.stopPropagation();
      opts.onReturnToLobby();
    }
  };
  document.addEventListener('keydown', onKey);
  const observer = new MutationObserver(() => {
    if (!document.body.contains(backdrop)) {
      document.removeEventListener('keydown', onKey);
      observer.disconnect();
    }
  });
  observer.observe(document.body, { childList: true, subtree: false });

  // Focus the CTA so an immediate Enter / Space dismisses without
  // requiring a mouse trip.
  queueMicrotask(() => primary.focus());

  return backdrop;
}

function copyFor(by: 'you' | 'opponent'): { headline: string; body: string } {
  return by === 'you'
    ? {
        headline: 'Match aborted.',
        body: 'You backed out before any moves were played, nothing at stake.',
      }
    : {
        headline: 'Your opponent aborted the match.',
        body: 'They left before any moves were played. You can find a new game from the lobby.',
      };
}

let stylesInjected = false;
function injectStyles() {
  if (stylesInjected) return;
  stylesInjected = true;
  const style = document.createElement('style');
  style.id = 'blotto-abort-modal-styles';
  style.textContent = CSS;
  document.head.appendChild(style);
}

const CSS = `
.abort-modal-backdrop {
  position: fixed;
  inset: 0;
  z-index: 80;
  background: rgba(8, 12, 22, 0.55);
  backdrop-filter: blur(2px);
  -webkit-backdrop-filter: blur(2px);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 24px;
  animation: abort-modal-backdrop-in 0.18s ease-out;
}
.abort-modal {
  position: relative;
  width: min(420px, 100%);
  background: linear-gradient(165deg, #161f37 0%, #0e1628 100%);
  border: 1px solid rgba(212, 167, 74, 0.35);
  border-radius: 14px;
  padding: 28px 32px 24px;
  box-shadow: 0 24px 60px rgba(0, 0, 0, 0.6),
              inset 0 1px 0 rgba(255, 255, 255, 0.06);
  text-align: center;
  color: var(--text, #e8eaf1);
  animation: abort-modal-in 0.22s cubic-bezier(0.22, 0.85, 0.25, 1);
}
.abort-modal__headline {
  font-family: 'Playfair Display', Georgia, serif;
  font-size: 22px;
  font-weight: 700;
  letter-spacing: 0.01em;
  color: #f5e7b8;
  margin-bottom: 10px;
}
.abort-modal__body {
  font-size: 14px;
  line-height: 1.5;
  color: rgba(232, 234, 241, 0.8);
  margin: 0 0 22px;
}
.abort-modal__actions {
  display: flex;
  justify-content: center;
}
.abort-modal__cta {
  font: inherit;
  font-size: 14px;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  padding: 11px 26px;
  border-radius: 999px;
  border: 1px solid rgba(212, 167, 74, 0.6);
  background: linear-gradient(140deg, #d4a74a 0%, #b88a2c 100%);
  color: #1a1208;
  cursor: pointer;
  transition: background 0.15s, transform 0.05s, box-shadow 0.15s;
}
.abort-modal__cta:hover {
  background: linear-gradient(140deg, #e1b552 0%, #c2942f 100%);
  box-shadow: 0 8px 18px rgba(212, 167, 74, 0.25);
}
.abort-modal__cta:active { transform: translateY(1px); }
.abort-modal__cta:focus-visible {
  outline: none;
  box-shadow: 0 0 0 3px rgba(212, 167, 74, 0.45);
}
@keyframes abort-modal-backdrop-in {
  from { opacity: 0; }
  to   { opacity: 1; }
}
@keyframes abort-modal-in {
  from { opacity: 0; transform: translateY(8px) scale(0.98); }
  to   { opacity: 1; transform: translateY(0)  scale(1); }
}
`;
