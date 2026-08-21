/**
 * Tiny session-scoped flash-message channel.
 *
 * We use it for "write the reason I left the game page, render it once on
 * the destination page, then forget it" handoffs — e.g. after a match is
 * aborted we `location.replace('/')` and want the lobby to show a toast
 * explaining *why* we're back.
 *
 * Storage: `sessionStorage` (survives a single location change, gone when
 * the tab closes). A same-origin redirect carries it; a tab-close doesn't.
 * JSON payloads so we don't have to version a string format.
 *
 * Consumers should call {@link consumeFlash} exactly once on mount and
 * render whatever they get. Re-rendering the same page shouldn't replay
 * the toast because `consumeFlash` clears the slot.
 */

export type FlashKind = 'match-aborted';

export interface FlashPayload {
  kind: FlashKind;
  /** Who triggered the event. Used to pick between "You aborted" and
   *  "Your opponent aborted" phrasing. */
  by: 'you' | 'opponent';
}

const STORAGE_KEY = 'blotto:flash';

export function setFlash(payload: FlashPayload): void {
  try {
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
  } catch {
    /* sessionStorage may be unavailable (privacy mode / tests) — the
     * missing flash is a UX degrade, not a functional one. */
  }
}

export function consumeFlash(): FlashPayload | null {
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    sessionStorage.removeItem(STORAGE_KEY);
    const parsed = JSON.parse(raw) as FlashPayload;
    if (
      parsed &&
      typeof parsed === 'object' &&
      typeof parsed.kind === 'string' &&
      (parsed.by === 'you' || parsed.by === 'opponent')
    ) {
      return parsed;
    }
    return null;
  } catch {
    return null;
  }
}

/**
 * Render a transient toast for a consumed flash payload.
 *
 * Returns the element (already appended to `document.body`) so callers
 * can remove it early if they want. Self-dismisses after ~5 s with a
 * fade-out, and offers an × button for impatient users.
 */
export function renderFlashToast(payload: FlashPayload): HTMLElement | null {
  injectStyles();
  const { headline, body } = copyForPayload(payload);
  const toast = document.createElement('div');
  toast.className = 'flash-toast';
  toast.setAttribute('role', 'status');
  toast.setAttribute('aria-live', 'polite');
  toast.innerHTML = `
    <div class="flash-toast__body">
      <div class="flash-toast__headline"></div>
      <div class="flash-toast__sub"></div>
    </div>
    <button type="button" class="flash-toast__close" aria-label="Dismiss">×</button>
  `;
  toast.querySelector('.flash-toast__headline')!.textContent = headline;
  toast.querySelector('.flash-toast__sub')!.textContent = body;

  const close = () => {
    toast.classList.add('flash-toast--leaving');
    setTimeout(() => toast.remove(), 220);
  };
  toast.querySelector<HTMLButtonElement>('.flash-toast__close')!.onclick = close;
  document.body.appendChild(toast);

  // Auto-dismiss after a generous read window. Match-aborted in particular
  // is unexpected (the user might have walked away), so we leave the toast
  // up long enough that they can come back to a still-visible explanation.
  const autoTimer = setTimeout(close, 8_000);
  toast.addEventListener(
    'transitionend',
    () => {
      // No-op; we clear the timer on remove below via MutationObserver.
    },
  );
  const observer = new MutationObserver(() => {
    if (!document.body.contains(toast)) {
      clearTimeout(autoTimer);
      observer.disconnect();
    }
  });
  observer.observe(document.body, { childList: true, subtree: false });
  return toast;
}

function copyForPayload(payload: FlashPayload): { headline: string; body: string } {
  switch (payload.kind) {
    case 'match-aborted':
      return payload.by === 'you'
        ? {
            headline: 'Match aborted.',
            body: 'You backed out before any moves were played, nothing at stake.',
          }
        : {
            headline: 'Your opponent aborted the match.',
            body: 'They left before any moves were played. You can find a new game below.',
          };
  }
}

/**
 * Show a one-off transient toast (no sessionStorage hop). Use this for
 * in-page validation feedback — server errors, "you've already aborted",
 * etc. — where we want to tell the user something happened without
 * surfacing a browser-native `alert()` (which is blocking, ugly, and
 * gets confused for a phishing prompt on first sight).
 *
 * Tone affects the accent stripe: `info` is the default gold, `warn`
 * red-tinted. Auto-dismisses after ~4 s; the user can dismiss earlier
 * via the × button.
 */
export function showInlineToast(opts: {
  headline: string;
  body?: string;
  tone?: 'info' | 'warn';
}): HTMLElement {
  injectStyles();
  const toast = document.createElement('div');
  toast.className = 'flash-toast' + (opts.tone === 'warn' ? ' flash-toast--warn' : '');
  toast.setAttribute('role', 'status');
  toast.setAttribute('aria-live', 'polite');
  toast.innerHTML = `
    <div class="flash-toast__body">
      <div class="flash-toast__headline"></div>
      <div class="flash-toast__sub"></div>
    </div>
    <button type="button" class="flash-toast__close" aria-label="Dismiss">×</button>
  `;
  toast.querySelector('.flash-toast__headline')!.textContent = opts.headline;
  const sub = toast.querySelector('.flash-toast__sub') as HTMLElement;
  if (opts.body) {
    sub.textContent = opts.body;
  } else {
    sub.remove();
  }
  const close = () => {
    toast.classList.add('flash-toast--leaving');
    setTimeout(() => toast.remove(), 220);
  };
  toast.querySelector<HTMLButtonElement>('.flash-toast__close')!.onclick = close;
  document.body.appendChild(toast);
  setTimeout(close, 4_000);
  return toast;
}

let stylesInjected = false;
function injectStyles() {
  if (stylesInjected) return;
  stylesInjected = true;
  const style = document.createElement('style');
  style.id = 'blotto-flash-toast-styles';
  style.textContent = CSS;
  document.head.appendChild(style);
}

const CSS = `
.flash-toast {
  position: fixed;
  top: 16px;
  left: 50%;
  transform: translateX(-50%);
  z-index: 70;
  display: flex;
  align-items: flex-start;
  gap: 12px;
  max-width: min(440px, calc(100vw - 32px));
  padding: 12px 14px 12px 16px;
  background: rgba(20, 28, 48, 0.95);
  border: 1px solid rgba(212, 167, 74, 0.32);
  border-radius: 12px;
  box-shadow: 0 10px 40px rgba(0, 0, 0, 0.5);
  color: #e8eaf1;
  animation: flash-toast-in 0.24s cubic-bezier(0.22, 0.85, 0.25, 1);
}
.flash-toast--leaving {
  animation: flash-toast-out 0.22s ease-in forwards;
}
.flash-toast--warn {
  border-color: rgba(232, 100, 90, 0.55);
}
.flash-toast--warn .flash-toast__headline {
  color: #ffb6ad;
}
.flash-toast__body { flex: 1 1 auto; min-width: 0; }
.flash-toast__headline {
  font-family: 'Playfair Display', Georgia, serif;
  font-size: 15px;
  font-weight: 700;
  color: #f5e7b8;
  margin-bottom: 2px;
}
.flash-toast__sub {
  font-size: 13px;
  color: rgba(232, 234, 241, 0.72);
  line-height: 1.4;
}
.flash-toast__close {
  flex: 0 0 auto;
  margin-top: -2px;
  width: 26px;
  height: 26px;
  border-radius: 50%;
  border: 1px solid transparent;
  background: transparent;
  color: rgba(232, 234, 241, 0.55);
  font-size: 20px;
  line-height: 1;
  cursor: pointer;
  transition: background 0.15s, color 0.15s, border-color 0.15s;
}
.flash-toast__close:hover {
  background: rgba(255, 255, 255, 0.08);
  color: #fff;
  border-color: rgba(255, 255, 255, 0.18);
}
@keyframes flash-toast-in {
  from { opacity: 0; transform: translate(-50%, -12px); }
  to   { opacity: 1; transform: translate(-50%, 0); }
}
@keyframes flash-toast-out {
  from { opacity: 1; transform: translate(-50%, 0); }
  to   { opacity: 0; transform: translate(-50%, -12px); }
}
`;
