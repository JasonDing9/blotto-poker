/**
 * Shared "change my username" modal. Same UI is reachable from two places:
 *   - The header auth-chip dropdown ("Change username" menu item).
 *   - The profile page's own-username edit affordance.
 *
 * Both call sites just hand us an `AuthUserDto` (so we can compute the
 * cooldown countdown without an extra round-trip) and an `onSuccess`
 * callback to run after a successful `POST /api/users/me/username`. The
 * callback decides where to navigate next — the profile page redirects to
 * the new `/u/<name>`; the dropdown just refreshes the chip in place.
 */

import { refreshCurrentUser, type AuthUserDto } from './auth-client.ts';

/** Cooldown between voluntary username changes. Mirrors the server-side
 *  constant in `server/username.ts` so the client can show the countdown
 *  without a round-trip; the server is still the final authority. */
const COOLDOWN_MS = 60 * 24 * 60 * 60 * 1000;

export function openChangeUsernameModal(opts: {
  user: AuthUserDto;
  onSuccess?: (next: AuthUserDto) => void;
}): void {
  injectChangeUsernameStyles();

  // Guard against double-open if multiple call sites race (e.g. user hits
  // the menu item twice fast).
  if (document.querySelector('.cu-modal-backdrop')) return;

  const lockedUntil =
    opts.user.usernameChangedAt != null
      ? opts.user.usernameChangedAt + COOLDOWN_MS
      : 0;
  const onCooldown = lockedUntil > Date.now();

  const backdrop = document.createElement('div');
  backdrop.className = 'cu-modal-backdrop';

  if (onCooldown) {
    const days = Math.max(
      1,
      Math.ceil((lockedUntil - Date.now()) / (24 * 60 * 60 * 1000)),
    );
    backdrop.innerHTML = `
      <div class="cu-modal" role="dialog" aria-modal="true">
        <button type="button" class="cu-modal-close" aria-label="Close">×</button>
        <h2 class="cu-modal-title">Username locked</h2>
        <p class="cu-modal-sub">
          You can change your username again in <strong>${days} day${days === 1 ? '' : 's'}</strong>.
          The 60-day cooldown helps prevent identity-swap griefing on rated leaderboards.
        </p>
        <div class="cu-modal-actions">
          <button type="button" class="cu-modal-cancel" data-action="close">OK</button>
        </div>
      </div>
    `;
  } else {
    backdrop.innerHTML = `
      <div class="cu-modal" role="dialog" aria-modal="true">
        <button type="button" class="cu-modal-close" aria-label="Close">×</button>
        <h2 class="cu-modal-title">Change username</h2>
        <p class="cu-modal-sub">
          You can change your username once every 60 days. Old links to your
          profile won't redirect, so make sure friends can still find you.
        </p>
        <form class="cu-modal-form" novalidate>
          <label class="cu-modal-label" for="cu-new-username">New username</label>
          <input
            id="cu-new-username"
            type="text"
            name="username"
            value="${escapeAttr(opts.user.username)}"
            autocomplete="off"
            autocapitalize="none"
            spellcheck="false"
            minlength="3"
            maxlength="20"
            required
          />
          <div class="cu-modal-hint">
            3–20 characters · letters, numbers, _ or -
          </div>
          <div class="cu-modal-status" data-role="status" aria-live="polite"></div>
          <div class="cu-modal-actions">
            <button type="button" class="cu-modal-cancel" data-action="close">Cancel</button>
            <button type="submit" class="cu-modal-submit">Save</button>
          </div>
        </form>
      </div>
    `;
  }

  document.body.appendChild(backdrop);

  const close = () => {
    backdrop.remove();
    document.removeEventListener('keydown', onKey);
  };
  const onKey = (e: KeyboardEvent) => {
    if (e.key === 'Escape') close();
  };
  document.addEventListener('keydown', onKey);
  backdrop.addEventListener('click', (e) => {
    if (e.target === backdrop) close();
  });
  backdrop.querySelectorAll<HTMLElement>('[data-action="close"]').forEach((b) => {
    b.addEventListener('click', close);
  });
  backdrop
    .querySelector<HTMLButtonElement>('.cu-modal-close')
    ?.addEventListener('click', close);

  if (onCooldown) return;

  const form = backdrop.querySelector<HTMLFormElement>('.cu-modal-form')!;
  const input = backdrop.querySelector<HTMLInputElement>('#cu-new-username')!;
  const status = backdrop.querySelector<HTMLElement>('[data-role="status"]')!;
  const submit = backdrop.querySelector<HTMLButtonElement>('.cu-modal-submit')!;
  input.focus();
  input.select();

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const username = input.value.trim();
    if (!username) return;
    if (username === opts.user.username) {
      // No-op same name (case-sensitive) — close silently rather than
      // pestering the user with a "nothing changed" message.
      close();
      return;
    }
    submit.disabled = true;
    submit.textContent = 'Saving…';
    status.textContent = '';
    status.classList.remove('cu-modal-status--error');
    try {
      const res = await fetch('/api/users/me/username', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username }),
        credentials: 'same-origin',
      });
      if (!res.ok) {
        const err = (await res.json().catch(() => ({}))) as { error?: string };
        throw new Error(err.error ?? `HTTP ${res.status}`);
      }
      const body = (await res.json()) as { user: AuthUserDto };
      // Refresh the cached `/api/me` snapshot so the chip + any other UI
      // that listens to `onAuthChange` updates immediately.
      await refreshCurrentUser();
      close();
      opts.onSuccess?.(body.user);
    } catch (err) {
      submit.disabled = false;
      submit.textContent = 'Save';
      status.textContent =
        err instanceof Error ? err.message : 'Failed to save.';
      status.classList.add('cu-modal-status--error');
    }
  });
}

function escapeAttr(s: string): string {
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

let stylesInjected = false;
function injectChangeUsernameStyles() {
  if (stylesInjected) return;
  stylesInjected = true;
  const style = document.createElement('style');
  style.id = 'blotto-change-username-styles';
  style.textContent = MODAL_CSS;
  document.head.appendChild(style);
}

const MODAL_CSS = `
.cu-modal-backdrop {
  position: fixed;
  inset: 0;
  background: rgba(5,10,22,0.6);
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 1000;
  padding: 20px;
  backdrop-filter: blur(3px);
}
.cu-modal {
  position: relative;
  width: 100%;
  max-width: 420px;
  background: linear-gradient(165deg, #131c34 0%, #0d1426 100%);
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  border-radius: 14px;
  padding: 24px;
  color: var(--text, #e8e6e3);
  box-shadow: 0 24px 48px rgba(0,0,0,0.5);
}
.cu-modal-close {
  position: absolute;
  top: 10px;
  right: 12px;
  background: transparent;
  border: none;
  color: var(--text-dim, #8a9bb0);
  font-size: 22px;
  line-height: 1;
  cursor: pointer;
  padding: 2px 8px;
  border-radius: 6px;
}
.cu-modal-close:hover { background: rgba(255,255,255,0.06); color: var(--text, #e8e6e3); }
.cu-modal-title {
  margin: 0 0 8px;
  font-family: 'Playfair Display', serif;
  font-size: 22px;
  font-weight: 700;
}
.cu-modal-sub {
  margin: 0 0 18px;
  font-size: 13px;
  line-height: 1.5;
  color: var(--text-dim, #8a9bb0);
}
.cu-modal-sub strong { color: var(--text, #e8e6e3); }
.cu-modal-label {
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--text-dim, #8a9bb0);
  display: block;
  margin-bottom: 6px;
}
.cu-modal-form input[type="text"] {
  width: 100%;
  box-sizing: border-box;
  font: inherit;
  font-size: 14px;
  padding: 10px 12px;
  border-radius: 8px;
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  background: rgba(0,0,0,0.25);
  color: var(--text, #e8e6e3);
}
.cu-modal-form input[type="text"]:focus {
  outline: none;
  border-color: var(--gold, #d4a74a);
  box-shadow: 0 0 0 3px var(--gold-glow, rgba(212,167,74,0.15));
}
.cu-modal-hint {
  margin-top: 6px;
  font-size: 12px;
  color: var(--text-dim, #8a9bb0);
}
.cu-modal-status {
  margin-top: 8px;
  font-size: 13px;
  min-height: 18px;
  color: var(--text-dim, #8a9bb0);
}
.cu-modal-status--error { color: #ff8a7a; }
.cu-modal-actions {
  margin-top: 16px;
  display: flex;
  gap: 10px;
  justify-content: flex-end;
}
.cu-modal-cancel,
.cu-modal-submit {
  font: inherit;
  font-size: 13px;
  font-weight: 600;
  letter-spacing: 0.04em;
  padding: 9px 16px;
  border-radius: 8px;
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  cursor: pointer;
}
.cu-modal-cancel {
  background: transparent;
  color: var(--text-dim, #8a9bb0);
}
.cu-modal-cancel:hover {
  background: rgba(255,255,255,0.04);
  color: var(--text, #e8e6e3);
}
.cu-modal-submit {
  background: linear-gradient(140deg, #d4a74a 0%, #b88a2c 100%);
  color: #1a1208;
  border-color: rgba(212,167,74,0.6);
}
.cu-modal-submit:disabled { opacity: 0.6; cursor: progress; }
`;
