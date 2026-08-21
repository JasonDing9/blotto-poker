/**
 * Client-side auth glue. Owns:
 *   - a cached `AuthUserDto | null` snapshot (cleared on logout / 401).
 *   - the header "chip" element — either a "Sign in" button or the
 *     currently-signed-in user's name, with a dropdown for profile +
 *     change-username + sign out.
 *   - a modal-based magic-link sign-in flow.
 *
 * All state is local to the tab — the real authority is the `blotto_sid`
 * cookie issued by `/api/auth/verify`. We never try to read the cookie
 * directly (HttpOnly); instead we keep a cached DTO fetched via `/api/me`.
 */

import { resolveAvatar, avatarInlineStyle } from './avatar.ts';

export interface AuthUserDto {
  id: string;
  username: string;
  email: string | null;
  /** Sign-in provider, e.g. "google" or "magic-link". */
  provider: string;
  avatarUrl: string | null;
  createdAt: number;
  /** ms-since-epoch of the most recent successful username change, or `null`
   *  if the user has never changed their username (initial signup pick).
   *  Drives the cooldown countdown on the profile page. */
  usernameChangedAt: number | null;
}

let cachedUser: AuthUserDto | null | undefined = undefined;
const listeners = new Set<(user: AuthUserDto | null) => void>();

/** Fetch + cache `/api/me`. First call hits the network; subsequent calls
 *  return the cached value. Use {@link refreshCurrentUser} to force a refetch. */
export async function getCurrentUser(): Promise<AuthUserDto | null> {
  if (cachedUser !== undefined) return cachedUser;
  return refreshCurrentUser();
}

export async function refreshCurrentUser(): Promise<AuthUserDto | null> {
  try {
    const res = await fetch('/api/me', { credentials: 'same-origin' });
    if (!res.ok) {
      cachedUser = null;
    } else {
      const data = (await res.json()) as { user: AuthUserDto | null };
      cachedUser = data.user;
    }
  } catch {
    cachedUser = null;
  }
  notify();
  return cachedUser;
}

export function getCachedUser(): AuthUserDto | null | undefined {
  return cachedUser;
}

export function onAuthChange(fn: (user: AuthUserDto | null) => void): () => void {
  listeners.add(fn);
  return () => {
    listeners.delete(fn);
  };
}

function notify() {
  for (const fn of listeners) {
    try {
      fn(cachedUser ?? null);
    } catch (err) {
      console.error('[blotto-auth] listener threw', err);
    }
  }
}

/**
 * Render the auth chip into the given host element. The chip reflects the
 * current user state (re-renders on change) and owns its own event wiring;
 * callers just place it in their layout.
 */
export function mountAuthChip(host: HTMLElement): () => void {
  injectAuthStyles();
  const render = () => {
    const user = cachedUser;
    host.innerHTML = '';
    host.classList.add('auth-chip-host');
    if (user === undefined) {
      const stub = document.createElement('span');
      stub.className = 'auth-chip auth-chip--loading';
      stub.textContent = '…';
      host.appendChild(stub);
      return;
    }
    if (!user) {
      const signIn = document.createElement('button');
      signIn.type = 'button';
      signIn.className = 'auth-chip auth-chip--signin';
      signIn.textContent = 'Sign in';
      signIn.onclick = () => openSignInModal();
      host.appendChild(signIn);
      return;
    }
    const chip = document.createElement('div');
    chip.className = 'auth-chip auth-chip--user';
    chip.tabIndex = 0;
    const av = resolveAvatar(user.id, user.avatarUrl);
    chip.innerHTML = `
      <span class="auth-chip-avatar" aria-hidden="true" style="${avatarInlineStyle(av)}">${av.suit}</span>
      <span class="auth-chip-name">${escapeHtml(user.username)}</span>
      <span class="auth-chip-caret" aria-hidden="true">▾</span>
    `;
    const menu = document.createElement('div');
    menu.className = 'auth-menu';
    menu.hidden = true;
    menu.innerHTML = `
      <a class="auth-menu-item" href="/u/${encodeURIComponent(user.username)}">Your profile</a>
      <a class="auth-menu-item" href="/leaderboard">Leaderboard</a>
      <a class="auth-menu-item" href="/settings">Settings</a>
      <div class="auth-menu-divider" aria-hidden="true"></div>
      <button type="button" class="auth-menu-item auth-menu-item--danger" data-action="signout">Sign out</button>
    `;
    chip.appendChild(menu);
    chip.addEventListener('click', (e) => {
      if ((e.target as HTMLElement).closest('.auth-menu-item')) {
        // Let the click handlers below run, but close the dropdown so a
        // selected action doesn't leave the menu hovering over the modal.
        menu.hidden = true;
        return;
      }
      menu.hidden = !menu.hidden;
    });
    document.addEventListener(
      'click',
      (e) => {
        if (!chip.contains(e.target as Node)) menu.hidden = true;
      },
      { capture: true },
    );
    menu.querySelector<HTMLButtonElement>('[data-action="signout"]')!.onclick =
      async () => {
        await fetch('/api/auth/logout', {
          method: 'POST',
          credentials: 'same-origin',
        }).catch(() => undefined);
        await refreshCurrentUser();
      };
    host.appendChild(chip);
  };

  render();
  const unsubscribe = onAuthChange(render);
  if (cachedUser === undefined) {
    void refreshCurrentUser();
  }
  return unsubscribe;
}

interface Provider {
  id: string;
  label: string;
}

/**
 * Modal sign-in flow. Renders the sign-in options advertised by
 * `/api/auth/providers` — Google is primary; the magic-link email form only
 * appears when the server has the fallback enabled. Dismissable via ESC,
 * click-outside, or the close button.
 */
export function openSignInModal(): void {
  injectAuthStyles();
  // Guard against double-open if the user rage-clicks Sign in.
  if (document.querySelector('.auth-modal-backdrop')) return;
  const backdrop = document.createElement('div');
  backdrop.className = 'auth-modal-backdrop';
  backdrop.innerHTML = `
    <div class="auth-modal" role="dialog" aria-modal="true" aria-labelledby="auth-modal-title">
      <div class="auth-modal-head">
        <h2 id="auth-modal-title">Sign in to Blotto</h2>
        <button type="button" class="auth-modal-close" aria-label="Close">×</button>
      </div>
      <div class="auth-modal-body" data-role="body">
        <p class="auth-modal-sub">Loading sign-in options…</p>
      </div>
      <div class="auth-modal-status" data-role="status" aria-live="polite"></div>
    </div>
  `;
  document.body.appendChild(backdrop);

  const close = () => {
    backdrop.remove();
    document.removeEventListener('keydown', onEsc);
  };
  const onEsc = (e: KeyboardEvent) => {
    if (e.key === 'Escape') close();
  };
  document.addEventListener('keydown', onEsc);
  backdrop.addEventListener('click', (e) => {
    if (e.target === backdrop) close();
  });
  backdrop
    .querySelector<HTMLButtonElement>('.auth-modal-close')!
    .addEventListener('click', close);

  const body = backdrop.querySelector<HTMLElement>('[data-role="body"]')!;
  const status = backdrop.querySelector<HTMLElement>('[data-role="status"]')!;
  void renderSignInOptions(body, status);

  // Surface the result of a just-completed verify redirect (if any). We drop
  // the `auth` query param afterwards so reloads don't keep showing the
  // banner.
  maybeHandleAuthRedirect();
}

async function renderSignInOptions(
  body: HTMLElement,
  status: HTMLElement,
): Promise<void> {
  let providers: Provider[] = [];
  try {
    const res = await fetch('/api/auth/providers', { credentials: 'same-origin' });
    const data = (await res.json()) as { providers?: Provider[] };
    providers = data.providers ?? [];
  } catch {
    // Leave `providers` empty — we render a graceful "no methods" fallback.
  }
  const hasGoogle = providers.some((p) => p.id === 'google');
  const hasMagic = providers.some((p) => p.id === 'magic-link');

  body.innerHTML = '';

  const sub = document.createElement('p');
  sub.className = 'auth-modal-sub';
  sub.textContent =
    'Sign in to save your rating and match history across devices.';
  body.appendChild(sub);

  if (hasGoogle) {
    const google = document.createElement('a');
    google.className = 'auth-modal-oauth';
    google.href = '/api/auth/google';
    google.innerHTML = `<span class="auth-modal-oauth-icon" aria-hidden="true">G</span><span>Continue with Google</span>`;
    body.appendChild(google);
  }

  if (hasGoogle && hasMagic) {
    const divider = document.createElement('div');
    divider.className = 'auth-modal-or';
    divider.innerHTML = `<span>or</span>`;
    body.appendChild(divider);
  }

  if (hasMagic) {
    const form = document.createElement('form');
    form.className = 'auth-modal-form';
    form.dataset.form = 'magic';
    form.innerHTML = `
      <label class="auth-modal-label" for="auth-email">Email address</label>
      <input id="auth-email" type="email" name="email" required autocomplete="email" />
      <button type="submit" class="auth-modal-submit">Send magic link</button>
    `;
    body.appendChild(form);
    wireMagicLinkForm(form, status);
  }

  if (!hasGoogle && !hasMagic) {
    sub.textContent = 'No sign-in methods are configured right now.';
  }
}

function wireMagicLinkForm(form: HTMLFormElement, status: HTMLElement): void {
  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const email = (form.elements.namedItem('email') as HTMLInputElement).value.trim();
    if (!email) return;
    const submit = form.querySelector<HTMLButtonElement>('button[type="submit"]')!;
    submit.disabled = true;
    status.textContent = 'Sending…';
    status.classList.remove('auth-modal-status--error');
    try {
      const res = await fetch('/api/auth/request-magic-link', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email }),
      });
      if (!res.ok) {
        const err = (await res.json().catch(() => ({}))) as { error?: string };
        throw new Error(err.error ?? `HTTP ${res.status}`);
      }
      status.textContent = `Check ${email} for your sign-in link. (Link expires in 15 minutes.)`;
      form.querySelector('input')!.setAttribute('disabled', 'true');
      submit.textContent = 'Sent ✓';
    } catch (err) {
      status.textContent =
        err instanceof Error ? err.message : 'Failed to send link.';
      status.classList.add('auth-modal-status--error');
      submit.disabled = false;
    }
  });
}

/** Handle ?auth=ok|expired|error redirects emitted by the magic-link verify
 *  endpoint. Called once at page boot from the lobby / router. */
export function maybeHandleAuthRedirect(): void {
  const url = new URL(window.location.href);
  const authParam = url.searchParams.get('auth');
  if (!authParam) return;
  url.searchParams.delete('auth');
  window.history.replaceState({}, '', url.toString());
  if (authParam === 'ok') {
    void refreshCurrentUser();
  } else if (authParam === 'expired') {
    flashToast('That sign-in link expired. Request a new one to sign in.');
  } else if (authParam === 'error') {
    flashToast('Sign-in failed. Try again or request a new link.');
  }
}

function flashToast(msg: string) {
  injectAuthStyles();
  const toast = document.createElement('div');
  toast.className = 'auth-toast';
  toast.textContent = msg;
  document.body.appendChild(toast);
  setTimeout(() => toast.classList.add('auth-toast--in'), 10);
  setTimeout(() => {
    toast.classList.remove('auth-toast--in');
    setTimeout(() => toast.remove(), 350);
  }, 4500);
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
function injectAuthStyles() {
  if (stylesInjected) return;
  stylesInjected = true;
  const style = document.createElement('style');
  style.id = 'blotto-auth-styles';
  style.textContent = AUTH_CSS;
  document.head.appendChild(style);
}

const AUTH_CSS = `
.auth-chip-host { display: inline-flex; align-items: center; }
.auth-chip {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 6px 12px;
  font: inherit;
  font-size: 13px;
  font-weight: 600;
  letter-spacing: 0.02em;
  border-radius: 999px;
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  background: rgba(255,255,255,0.04);
  color: var(--text, #e8e6e3);
  cursor: pointer;
  position: relative;
  transition: background 0.15s, border-color 0.15s, color 0.15s;
}
.auth-chip:hover {
  background: rgba(255,255,255,0.08);
  border-color: rgba(255,255,255,0.22);
}
.auth-chip--loading { opacity: 0.5; }
.auth-chip--signin { color: var(--gold, #d4a74a); }
.auth-chip-avatar {
  width: 24px;
  height: 24px;
  border-radius: 50%;
  background: var(--gold, #d4a74a);
  color: #1a1208;
  font-weight: 700;
  font-size: 12px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  letter-spacing: 0;
}
.auth-chip-name { max-width: 160px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.auth-chip-caret { font-size: 10px; opacity: 0.6; }
.auth-menu {
  position: absolute;
  top: calc(100% + 8px);
  right: 0;
  min-width: 180px;
  padding: 6px;
  background: #131c34;
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  border-radius: 10px;
  box-shadow: 0 12px 28px rgba(0,0,0,0.45);
  display: flex;
  flex-direction: column;
  z-index: 100;
}
.auth-menu[hidden] { display: none; }
.auth-menu-item {
  appearance: none;
  background: transparent;
  border: none;
  color: var(--text, #e8e6e3);
  font: inherit;
  font-size: 13px;
  padding: 8px 10px;
  border-radius: 6px;
  cursor: pointer;
  text-align: left;
  text-decoration: none;
  letter-spacing: 0.01em;
}
.auth-menu-item:hover { background: rgba(255,255,255,0.08); }
.auth-menu-item--danger { color: #ff8a7a; }
.auth-menu-item--danger:hover {
  background: rgba(255, 138, 122, 0.1);
}
.auth-menu-divider {
  height: 1px;
  margin: 4px 6px;
  background: var(--border-mid, rgba(255,255,255,0.14));
}

.auth-modal-backdrop {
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
.auth-modal {
  width: 100%;
  max-width: 400px;
  background: linear-gradient(165deg, #131c34 0%, #0d1426 100%);
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  border-radius: 14px;
  padding: 24px;
  color: var(--text, #e8e6e3);
  box-shadow: 0 24px 48px rgba(0,0,0,0.5);
}
.auth-modal-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 10px;
}
.auth-modal-head h2 {
  font-family: 'Playfair Display', serif;
  font-size: 22px;
  margin: 0;
  font-weight: 700;
}
.auth-modal-close {
  background: transparent;
  border: none;
  color: var(--text-dim, #8a9bb0);
  font-size: 22px;
  line-height: 1;
  cursor: pointer;
  padding: 2px 8px;
  border-radius: 6px;
}
.auth-modal-close:hover { background: rgba(255,255,255,0.06); color: var(--text, #e8e6e3); }
.auth-modal-sub {
  font-size: 13px;
  line-height: 1.5;
  color: var(--text-dim, #8a9bb0);
  margin: 0 0 16px;
}
.auth-modal-oauth {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 10px;
  width: 100%;
  box-sizing: border-box;
  font: inherit;
  font-size: 14px;
  font-weight: 600;
  letter-spacing: 0.02em;
  padding: 11px 14px;
  border-radius: 8px;
  background: #ffffff;
  color: #1f1f1f;
  border: 1px solid rgba(0,0,0,0.12);
  cursor: pointer;
  text-decoration: none;
  transition: filter 0.15s;
}
.auth-modal-oauth:hover { filter: brightness(0.96); }
.auth-modal-oauth-icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 18px;
  height: 18px;
  border-radius: 50%;
  background: #4285f4;
  color: #fff;
  font-weight: 700;
  font-size: 12px;
}
.auth-modal-or {
  display: flex;
  align-items: center;
  text-align: center;
  gap: 10px;
  margin: 16px 0;
  color: var(--text-dim, #8a9bb0);
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
}
.auth-modal-or::before,
.auth-modal-or::after {
  content: '';
  flex: 1;
  height: 1px;
  background: var(--border-mid, rgba(255,255,255,0.14));
}
.auth-modal-label {
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--text-dim, #8a9bb0);
  display: block;
  margin-bottom: 6px;
}
.auth-modal-form input[type="email"] {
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
.auth-modal-form input[type="email"]:focus {
  outline: none;
  border-color: var(--gold, #d4a74a);
  box-shadow: 0 0 0 3px var(--gold-glow, rgba(212,167,74,0.15));
}
.auth-modal-submit {
  margin-top: 14px;
  width: 100%;
  font: inherit;
  font-size: 14px;
  font-weight: 700;
  letter-spacing: 0.04em;
  padding: 10px 14px;
  border-radius: 8px;
  background: linear-gradient(140deg, #d4a74a 0%, #b88a2c 100%);
  color: #1a1208;
  border: 1px solid rgba(212,167,74,0.6);
  cursor: pointer;
}
.auth-modal-submit:disabled { opacity: 0.6; cursor: progress; }
.auth-modal-status {
  margin-top: 12px;
  font-size: 13px;
  color: var(--text-dim, #8a9bb0);
  min-height: 18px;
}
.auth-modal-status--error { color: #ff8a7a; }

.auth-toast {
  position: fixed;
  bottom: 24px;
  left: 50%;
  transform: translateX(-50%) translateY(12px);
  background: #131c34;
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  color: var(--text, #e8e6e3);
  padding: 12px 18px;
  border-radius: 999px;
  font-size: 13px;
  z-index: 2000;
  opacity: 0;
  transition: opacity 0.25s, transform 0.25s;
  box-shadow: 0 12px 28px rgba(0,0,0,0.45);
  max-width: 90vw;
  text-align: center;
}
.auth-toast--in {
  opacity: 1;
  transform: translateX(-50%) translateY(0);
}
`;
