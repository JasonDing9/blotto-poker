/**
 * Account-settings page (`/settings`). Reachable from the auth-chip dropdown
 * in the top-right of every page. The page hosts user-scoped configuration
 * that doesn't fit cleanly inline anywhere else:
 *
 *   - Account section: change-username affordance (delegates to the shared
 *     `openChangeUsernameModal`). Future: avatar upload, email change,
 *     delete account.
 *   - Display section: read-only summary of the in-game preference toggles
 *     (animations, four-colour deck) with deep links to the in-game
 *     preferences modal so the source of truth stays in one place.
 *
 * The page is intentionally thin. We do not duplicate form code here — the
 * username form already exists in `ui/change-username-modal.ts` and is
 * shared with the profile page; opening it via the same entry-point keeps
 * the validation rules / cooldown logic in one place.
 */

import { getCurrentUser, type AuthUserDto, refreshCurrentUser } from './auth-client.ts';
import { openChangeUsernameModal } from './change-username-modal.ts';
import {
  SUIT_GLYPHS,
  AVATAR_BGS,
  avatarSpec,
  resolveAvatarIndices,
  applyAvatar,
} from './avatar.ts';

export async function renderAccountSettingsPage(app: HTMLElement): Promise<void> {
  injectAccountSettingsStyles();
  app.innerHTML = '';

  const wrap = document.createElement('div');
  wrap.className = 'settings-page';
  wrap.innerHTML = `
    <a class="settings-back" href="/">← Back to lobby</a>
    <div class="settings-body" data-role="body">
      <div class="settings-loading">Loading settings…</div>
    </div>
  `;
  app.appendChild(wrap);

  const user = await getCurrentUser();
  const body = wrap.querySelector<HTMLElement>('[data-role="body"]')!;

  if (!user) {
    body.innerHTML = `
      <div class="settings-empty">
        <h2>Sign in to manage your account</h2>
        <p>You're not signed in. Use the <a href="/">lobby</a> to sign in with Google, then come back here.</p>
      </div>
    `;
    return;
  }

  renderSettings(body, user);
}

function renderSettings(body: HTMLElement, user: AuthUserDto): void {
  body.innerHTML = `
    <header class="settings-header">
      <h1 class="settings-title">Settings</h1>
      <p class="settings-sub">Account preferences for <strong>${escapeHtml(user.username)}</strong>.</p>
    </header>

    <section class="settings-section">
      <h2 class="settings-section-title">Account</h2>

      <div class="settings-row">
        <div class="settings-row-text">
          <div class="settings-row-label">Username</div>
          <div class="settings-row-value" data-role="username-value">${escapeHtml(user.username)}</div>
          <div class="settings-row-hint">
            Limited to one change every 60 days. Old profile links won't redirect.
          </div>
        </div>
        <button type="button" class="settings-btn" data-action="change-username">Change</button>
      </div>

      <div class="settings-row">
        <div class="settings-row-text">
          <div class="settings-row-label">Sign-in method</div>
          <div class="settings-row-value">${providerLabel(user.provider)}</div>
          <div class="settings-row-hint">${providerHint(user.provider)}</div>
        </div>
      </div>

      <div class="settings-row">
        <div class="settings-row-text">
          <div class="settings-row-label">Member since</div>
          <div class="settings-row-value">${formatDate(user.createdAt)}</div>
        </div>
      </div>
    </section>

    <section class="settings-section">
      <h2 class="settings-section-title">Avatar</h2>
      <div class="settings-avatar-row" data-role="avatar-row">
        <div class="settings-avatar-preview" data-role="avatar-preview" aria-hidden="true"></div>
        <div class="settings-avatar-controls">
          <div class="settings-row-label">Suit</div>
          <div data-role="avatar-suits"></div>
          <div class="settings-row-label" style="margin-top:12px">Color</div>
          <div data-role="avatar-colors"></div>
        </div>
      </div>
      <div class="settings-row-hint">Your suit token, shown on your profile, in the lobby, and in games.</div>
    </section>

    <section class="settings-section">
      <h2 class="settings-section-title">Display</h2>
      <p class="settings-section-sub">
        In-game animation and four-colour-deck toggles live in the game's
        preferences pane (gear icon, top of the moves panel). They follow
        the device, not the account, so they're configured per-browser.
      </p>
    </section>
  `;

  body.querySelector<HTMLButtonElement>('[data-action="change-username"]')!
    .addEventListener('click', () => {
      openChangeUsernameModal({
        user,
        onSuccess: async (next) => {
          await refreshCurrentUser();
          const valueEl = body.querySelector<HTMLElement>('[data-role="username-value"]');
          if (valueEl) valueEl.textContent = next.username;
        },
      });
    });

  wireAvatarPicker(body, user);
}

/** Suit + color picker. Selecting either immediately saves via
 *  `POST /api/users/me/avatar` and refreshes the cached user so the header
 *  chip updates too. Layout is styled inline to stay self-contained. */
function wireAvatarPicker(body: HTMLElement, user: AuthUserDto): void {
  const preview = body.querySelector<HTMLElement>('[data-role="avatar-preview"]');
  const suitsEl = body.querySelector<HTMLElement>('[data-role="avatar-suits"]');
  const colorsEl = body.querySelector<HTMLElement>('[data-role="avatar-colors"]');
  const row = body.querySelector<HTMLElement>('[data-role="avatar-row"]');
  if (!preview || !suitsEl || !colorsEl) return;

  if (row) row.style.cssText = 'display:flex;gap:20px;align-items:flex-start;margin:6px 0 10px;';
  preview.style.cssText =
    'width:56px;height:56px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:26px;flex:0 0 auto;';
  suitsEl.style.cssText = 'display:flex;gap:8px;flex-wrap:wrap;';
  colorsEl.style.cssText = 'display:flex;gap:8px;flex-wrap:wrap;';

  let cur = resolveAvatarIndices(user.id, user.avatarUrl);

  const save = async () => {
    try {
      await fetch('/api/users/me/avatar', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'same-origin',
        body: JSON.stringify({ avatar: avatarSpec(cur.suitIndex, cur.colorIndex) }),
      });
      await refreshCurrentUser(); // updates the header chip
    } catch {
      /* non-fatal: the local selection still reflects the choice */
    }
  };

  const render = () => {
    applyAvatar(preview, user.id, avatarSpec(cur.suitIndex, cur.colorIndex));
    suitsEl.innerHTML = '';
    SUIT_GLYPHS.forEach((glyph, i) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = glyph;
      b.style.cssText = `width:40px;height:40px;border-radius:8px;font-size:20px;display:inline-flex;align-items:center;justify-content:center;cursor:pointer;background:rgba(255,255,255,0.06);color:#e8e6e3;border:2px solid ${i === cur.suitIndex ? 'var(--gold,#d4a74a)' : 'rgba(255,255,255,0.14)'};`;
      b.addEventListener('click', () => {
        cur = { suitIndex: i, colorIndex: cur.colorIndex };
        render();
        void save();
      });
      suitsEl.appendChild(b);
    });
    colorsEl.innerHTML = '';
    AVATAR_BGS.forEach((color, i) => {
      const d = document.createElement('button');
      d.type = 'button';
      d.setAttribute('aria-label', `Color ${i + 1}`);
      d.style.cssText = `width:30px;height:30px;border-radius:50%;background:${color};cursor:pointer;padding:0;border:3px solid ${i === cur.colorIndex ? '#ffffff' : 'rgba(255,255,255,0.18)'};`;
      d.addEventListener('click', () => {
        cur = { suitIndex: cur.suitIndex, colorIndex: i };
        render();
        void save();
      });
      colorsEl.appendChild(d);
    });
  };

  render();
}

function formatDate(ms: number): string {
  return new Date(ms).toLocaleDateString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
  });
}

/** Human label for the account's sign-in provider. */
function providerLabel(provider: string): string {
  switch (provider) {
    case 'google':
      return 'Google';
    case 'magic-link':
      return 'Email magic link';
    default:
      return escapeHtml(provider);
  }
}

/** One-line explanation shown under the sign-in method. */
function providerHint(provider: string): string {
  switch (provider) {
    case 'google':
      return "You sign in with Google. We only use it to authenticate you and don't store your email address.";
    case 'magic-link':
      return 'You sign in with an email magic link.';
    default:
      return '';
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

let stylesInjected = false;
function injectAccountSettingsStyles() {
  if (stylesInjected) return;
  stylesInjected = true;
  const style = document.createElement('style');
  style.id = 'blotto-account-settings-styles';
  style.textContent = ACCOUNT_SETTINGS_CSS;
  document.head.appendChild(style);
}

const ACCOUNT_SETTINGS_CSS = `
.settings-page {
  max-width: 720px;
  margin: 24px auto;
  padding: 0 16px 60px;
  color: var(--text, #e8e6e3);
}
.settings-back {
  display: inline-block;
  margin-bottom: 18px;
  font-size: 13px;
  color: var(--text-dim, #8a9bb0);
  text-decoration: none;
  letter-spacing: 0.02em;
  transition: color 0.15s;
}
.settings-back:hover { color: var(--gold, #d4a74a); }
.settings-loading {
  padding: 40px;
  text-align: center;
  color: var(--text-dim, #8a9bb0);
}
.settings-empty {
  background: linear-gradient(165deg, #131c34 0%, #0d1426 100%);
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  border-radius: 12px;
  padding: 32px;
  text-align: center;
}
.settings-empty h2 {
  margin: 0 0 10px;
  font-family: 'Playfair Display', serif;
  font-weight: 700;
  font-size: 22px;
}
.settings-empty p {
  margin: 0;
  color: var(--text-dim, #8a9bb0);
}
.settings-empty a {
  color: var(--gold, #d4a74a);
}
.settings-header {
  margin-bottom: 18px;
}
.settings-title {
  margin: 0;
  font-family: 'Playfair Display', serif;
  font-size: 30px;
  font-weight: 700;
  letter-spacing: 0.01em;
}
.settings-sub {
  margin: 6px 0 0;
  font-size: 13px;
  color: var(--text-dim, #8a9bb0);
}
.settings-sub strong { color: var(--text, #e8e6e3); }
.settings-section {
  background: linear-gradient(165deg, #131c34 0%, #0d1426 100%);
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  border-radius: 12px;
  padding: 20px;
  margin-bottom: 18px;
}
.settings-section-title {
  margin: 0 0 14px;
  font-family: 'Playfair Display', serif;
  font-weight: 700;
  font-size: 18px;
  letter-spacing: 0.01em;
}
.settings-section-sub {
  margin: 0;
  font-size: 13px;
  line-height: 1.55;
  color: var(--text-dim, #8a9bb0);
}
.settings-row {
  display: flex;
  align-items: flex-start;
  gap: 16px;
  padding: 12px 0;
  border-bottom: 1px solid var(--border-subtle, rgba(255,255,255,0.06));
}
.settings-row:last-child { border-bottom: none; }
.settings-row-text {
  flex: 1;
  min-width: 0;
}
.settings-row-label {
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  color: var(--text-dim, #8a9bb0);
  margin-bottom: 4px;
}
.settings-row-value {
  font-size: 15px;
  font-weight: 600;
  letter-spacing: 0.01em;
}
.settings-row-muted {
  color: var(--text-dim, #8a9bb0);
  font-weight: 400;
  font-style: italic;
}
.settings-row-hint {
  margin-top: 4px;
  font-size: 12px;
  color: var(--text-dim, #8a9bb0);
  line-height: 1.5;
}
.settings-btn {
  align-self: center;
  appearance: none;
  background: rgba(255,255,255,0.04);
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  color: var(--text-dim, #8a9bb0);
  font: inherit;
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  padding: 8px 14px;
  border-radius: 999px;
  cursor: pointer;
  transition: background 0.15s, color 0.15s, border-color 0.15s;
  white-space: nowrap;
}
.settings-btn:hover {
  background: rgba(212,167,74,0.12);
  color: var(--gold, #d4a74a);
  border-color: rgba(212,167,74,0.4);
}
`;
