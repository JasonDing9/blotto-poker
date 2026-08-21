import { DISCONNECT_ADJUDICATION_MS } from '../protocol/types.ts';

/**
 * Banner shown above the board when the opponent's socket has dropped
 * mid-match. Starts as a passive "opponent is offline" notice with a
 * countdown, then flips into an active "Claim victory" button once the
 * adjudication grace period has elapsed.
 *
 * The banner self-ticks via `setInterval` so the rest of the UI doesn't
 * need to know about the countdown. It cleans up when removed from the
 * DOM using a MutationObserver — the caller just calls `.remove()` or
 * re-renders.
 *
 * Contract:
 *   - `disconnectedAt`  : server-side wall-clock ms the opponent's WS
 *                         dropped. `null` if they're currently connected
 *                         (in which case we render nothing, returning
 *                         `null` to the caller).
 *   - `onClaim`         : called when the user clicks "Claim victory".
 *                         The server re-validates the grace period, so a
 *                         racy double-click is harmless — it'll just bounce
 *                         with an error.
 */
export function renderClaimVictoryBanner(opts: {
  disconnectedAt: number | null;
  onClaim: () => void;
}): HTMLElement | null {
  if (opts.disconnectedAt === null) return null;
  injectStyles();

  const banner = document.createElement('div');
  banner.className = 'claim-banner';

  const message = document.createElement('div');
  message.className = 'claim-banner-msg';
  banner.appendChild(message);

  const claimBtn = document.createElement('button');
  claimBtn.type = 'button';
  claimBtn.className = 'claim-banner-btn';
  claimBtn.textContent = 'Claim victory';
  claimBtn.onclick = () => {
    claimBtn.disabled = true;
    claimBtn.textContent = 'Claiming…';
    opts.onClaim();
  };
  banner.appendChild(claimBtn);

  const render = () => {
    const elapsed = Date.now() - opts.disconnectedAt!;
    const remaining = Math.max(0, DISCONNECT_ADJUDICATION_MS - elapsed);
    const secsOffline = Math.floor(elapsed / 1000);
    if (remaining > 0) {
      const secsLeft = Math.ceil(remaining / 1000);
      message.textContent = `Opponent has been offline for ${secsOffline}s. Claim victory in ${secsLeft}s.`;
      claimBtn.hidden = true;
      banner.classList.remove('claim-banner--ready');
    } else {
      const minsOffline = Math.floor(secsOffline / 60);
      const offlineLabel =
        minsOffline > 0
          ? `${minsOffline}m ${secsOffline % 60}s`
          : `${secsOffline}s`;
      message.textContent = `Opponent has been offline for ${offlineLabel}. You can claim victory.`;
      claimBtn.hidden = false;
      banner.classList.add('claim-banner--ready');
    }
  };
  render();

  const tick = setInterval(render, 500);
  // Clean up when the banner is removed from the DOM. A full-page
  // re-render detaches + re-creates us, at which point this observer
  // catches the removal and stops the interval from running indefinitely.
  const observer = new MutationObserver(() => {
    if (!document.body.contains(banner)) {
      clearInterval(tick);
      observer.disconnect();
    }
  });
  observer.observe(document.body, { childList: true, subtree: true });

  return banner;
}

let stylesInjected = false;
function injectStyles() {
  if (stylesInjected) return;
  stylesInjected = true;
  const style = document.createElement('style');
  style.id = 'blotto-claim-styles';
  style.textContent = CSS;
  document.head.appendChild(style);
}

const CSS = `
.claim-banner {
  display: flex;
  align-items: center;
  gap: 14px;
  padding: 10px 16px;
  margin: 0 auto 10px;
  max-width: 1200px;
  background: rgba(40, 20, 16, 0.85);
  border: 1px solid rgba(255, 138, 122, 0.45);
  border-radius: 12px;
  color: #ffdcd3;
  font-size: 13px;
  flex-wrap: wrap;
}
.claim-banner--ready {
  background: rgba(50, 20, 12, 0.92);
  border-color: rgba(255, 138, 122, 0.75);
  box-shadow: 0 0 0 3px rgba(255, 138, 122, 0.12);
}
.claim-banner-msg {
  flex: 1 1 auto;
  min-width: 0;
  letter-spacing: 0.01em;
}
.claim-banner-btn {
  font: inherit;
  font-size: 12.5px;
  font-weight: 700;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  padding: 7px 14px;
  background: #ff8a7a;
  color: #2a0a04;
  border: 1px solid #ff8a7a;
  border-radius: 999px;
  cursor: pointer;
  transition: background 0.15s, border-color 0.15s, opacity 0.15s;
}
.claim-banner-btn:hover:not(:disabled) {
  background: #ffa294;
  border-color: #ffa294;
}
.claim-banner-btn:disabled {
  opacity: 0.6;
  cursor: progress;
}
`;
