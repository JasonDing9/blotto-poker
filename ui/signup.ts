/**
 * Signup landing page (`/signup`). Shown after a magic link verifies an email
 * that has no existing account. Reads the `blotto_signup` cookie's intent via
 * `/api/auth/signup-intent`, then asks the user to choose a username before
 * the account row is committed.
 *
 * Three states it has to handle:
 *   1. Active intent → render the form.
 *   2. No / expired intent → render an error CTA back to the lobby's sign-in.
 *   3. Successful submit → location.replace('/') so the lobby can pick up the
 *      newly-set session cookie.
 */

import { refreshCurrentUser } from './auth-client.ts';

const USERNAME_PATTERN = '^[A-Za-z0-9][A-Za-z0-9_-]{1,18}[A-Za-z0-9]$';

export async function renderSignupPage(app: HTMLElement): Promise<void> {
  injectSignupStyles();
  app.innerHTML = '';
  const wrap = document.createElement('div');
  wrap.className = 'signup';
  wrap.innerHTML = `<div class="signup-loading">Loading…</div>`;
  app.appendChild(wrap);

  let intent: { email: string | null; provider: string; expiresAt: number } | null;
  try {
    const res = await fetch('/api/auth/signup-intent', {
      credentials: 'same-origin',
    });
    const data = (await res.json()) as {
      intent:
        | { email: string | null; provider: string; expiresAt: number }
        | null;
    };
    intent = data.intent;
  } catch {
    intent = null;
  }

  if (!intent) {
    renderExpired(wrap);
    return;
  }

  renderForm(wrap, intent);
}

function renderForm(
  wrap: HTMLElement,
  intent: { email: string | null; provider: string; expiresAt: number },
): void {
  // OAuth intents (e.g. Google) carry no email — we identify by the provider
  // instead of echoing an address we deliberately don't store.
  const verifiedLabel = intent.email
    ? escapeHtml(intent.email)
    : `your ${providerName(intent.provider)} account`;
  wrap.innerHTML = `
    <div class="signup-card">
      <h1 class="signup-title">Welcome to Blotto Poker</h1>
      <p class="signup-sub">
        We've verified <strong>${verifiedLabel}</strong>. Pick a
        username to finish setting up your account.
      </p>
      <form class="signup-form" novalidate>
        <label class="signup-label" for="signup-username">Username</label>
        <input
          id="signup-username"
          type="text"
          name="username"
          autocomplete="username"
          autocapitalize="none"
          spellcheck="false"
          minlength="3"
          maxlength="20"
          pattern="${USERNAME_PATTERN}"
          required
        />
        <div class="signup-hint" data-role="hint">
          3–20 characters · letters, numbers, _ or - · must start and end with a letter or number
        </div>
        <div class="signup-status" data-role="status" aria-live="polite"></div>
        <button type="submit" class="signup-submit">Create account</button>
      </form>
      <p class="signup-fineprint">
        Not you? <a href="/" class="signup-link">Cancel and start over</a>
      </p>
    </div>
  `;

  const form = wrap.querySelector<HTMLFormElement>('.signup-form')!;
  const input = wrap.querySelector<HTMLInputElement>('#signup-username')!;
  const status = wrap.querySelector<HTMLElement>('[data-role="status"]')!;
  const submit = wrap.querySelector<HTMLButtonElement>('.signup-submit')!;

  // Focus the input on mount so the keyboard shows up on mobile and the user
  // can just start typing.
  input.focus();

  // Live availability check. Debounced to avoid one request per keystroke;
  // also gated on the input clearing the regex/length rules client-side.
  let abortCtrl: AbortController | null = null;
  let debounce: number | null = null;
  input.addEventListener('input', () => {
    status.textContent = '';
    status.classList.remove('signup-status--error', 'signup-status--ok');
    if (debounce !== null) clearTimeout(debounce);
    if (abortCtrl) abortCtrl.abort();
    const val = input.value.trim();
    if (val.length < 3) return;
    debounce = window.setTimeout(() => void checkAvailability(val), 320);
  });

  async function checkAvailability(username: string) {
    if (abortCtrl) abortCtrl.abort();
    abortCtrl = new AbortController();
    try {
      const res = await fetch('/api/auth/check-username', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username }),
        signal: abortCtrl.signal,
        credentials: 'same-origin',
      });
      const data = (await res.json()) as { available: boolean; error?: string | null };
      if (input.value.trim() !== username) return;
      if (data.available) {
        status.textContent = `${username} is available ✓`;
        status.classList.add('signup-status--ok');
      } else {
        status.textContent = data.error ?? 'Username is not available.';
        status.classList.add('signup-status--error');
      }
    } catch (err) {
      if ((err as { name?: string }).name === 'AbortError') return;
      // Silent — let the submit handler surface the real error.
    }
  }

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const username = input.value.trim();
    if (!username) return;
    submit.disabled = true;
    submit.textContent = 'Creating…';
    status.textContent = '';
    status.classList.remove('signup-status--error', 'signup-status--ok');
    try {
      const res = await fetch('/api/auth/complete-signup', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username }),
        credentials: 'same-origin',
      });
      if (!res.ok) {
        const err = (await res.json().catch(() => ({}))) as { error?: string };
        throw new Error(err.error ?? `Sign-up failed (HTTP ${res.status})`);
      }
      // Refresh the cached `/api/me` snapshot so the lobby renders the new
      // user immediately on landing.
      await refreshCurrentUser();
      window.location.replace('/?auth=ok');
    } catch (err) {
      submit.disabled = false;
      submit.textContent = 'Create account';
      status.textContent =
        err instanceof Error ? err.message : 'Failed to create account.';
      status.classList.add('signup-status--error');
    }
  });
}

/** Human-friendly provider name for the "we've verified …" copy. */
function providerName(provider: string): string {
  switch (provider) {
    case 'google':
      return 'Google';
    case 'discord':
      return 'Discord';
    default:
      return 'linked';
  }
}

function renderExpired(wrap: HTMLElement): void {
  wrap.innerHTML = `
    <div class="signup-card">
      <h1 class="signup-title">Sign-up link expired</h1>
      <p class="signup-sub">
        Your sign-up link has expired or already been used. Head back to the
        lobby and request a fresh sign-in link to continue.
      </p>
      <a href="/" class="signup-submit signup-submit--link">Back to lobby</a>
    </div>
  `;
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

let signupStylesInjected = false;
function injectSignupStyles() {
  if (signupStylesInjected) return;
  signupStylesInjected = true;
  const style = document.createElement('style');
  style.id = 'blotto-signup-styles';
  style.textContent = SIGNUP_CSS;
  document.head.appendChild(style);
}

const SIGNUP_CSS = `
.signup {
  min-height: 100vh;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 24px 16px;
  color: var(--text, #e8e6e3);
}
.signup-loading {
  color: var(--text-dim, #8a9bb0);
  font-size: 14px;
}
.signup-card {
  width: 100%;
  max-width: 440px;
  background: linear-gradient(165deg, #131c34 0%, #0d1426 100%);
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  border-radius: 14px;
  padding: 28px;
  box-shadow: 0 24px 48px rgba(0,0,0,0.5);
}
.signup-title {
  margin: 0 0 8px;
  font-family: 'Playfair Display', serif;
  font-size: 26px;
  font-weight: 700;
  letter-spacing: 0.01em;
}
.signup-sub {
  margin: 0 0 22px;
  font-size: 14px;
  line-height: 1.55;
  color: var(--text-dim, #8a9bb0);
}
.signup-sub strong {
  color: var(--gold, #d4a74a);
  font-weight: 600;
}
.signup-form { display: block; }
.signup-label {
  display: block;
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--text-dim, #8a9bb0);
  margin-bottom: 6px;
}
.signup-form input[type="text"] {
  width: 100%;
  box-sizing: border-box;
  font: inherit;
  font-size: 15px;
  padding: 11px 12px;
  border-radius: 8px;
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  background: rgba(0,0,0,0.25);
  color: var(--text, #e8e6e3);
  letter-spacing: 0.01em;
}
.signup-form input[type="text"]:focus {
  outline: none;
  border-color: var(--gold, #d4a74a);
  box-shadow: 0 0 0 3px var(--gold-glow, rgba(212,167,74,0.15));
}
.signup-hint {
  font-size: 12px;
  margin-top: 6px;
  color: var(--text-dim, #8a9bb0);
  line-height: 1.45;
}
.signup-status {
  margin-top: 8px;
  font-size: 13px;
  min-height: 18px;
  color: var(--text-dim, #8a9bb0);
}
.signup-status--ok { color: #6fdc8c; }
.signup-status--error { color: #ff8a7a; }
.signup-submit {
  margin-top: 16px;
  width: 100%;
  font: inherit;
  font-size: 14px;
  font-weight: 700;
  letter-spacing: 0.04em;
  padding: 11px 14px;
  border-radius: 8px;
  background: linear-gradient(140deg, #d4a74a 0%, #b88a2c 100%);
  color: #1a1208;
  border: 1px solid rgba(212,167,74,0.6);
  cursor: pointer;
  text-align: center;
  text-decoration: none;
  display: inline-block;
  box-sizing: border-box;
}
.signup-submit:disabled { opacity: 0.6; cursor: progress; }
.signup-submit--link:hover { filter: brightness(1.05); }
.signup-fineprint {
  margin-top: 14px;
  font-size: 12px;
  color: var(--text-dim, #8a9bb0);
  text-align: center;
}
.signup-link {
  color: var(--gold, #d4a74a);
  text-decoration: none;
}
.signup-link:hover { text-decoration: underline; }
`;
