/**
 * HTTP surface for authentication.
 *
 * Primary sign-in is Google OAuth. Magic-link email sign-in is kept as a
 * break-glass fallback, gated behind `BLOTTO_ENABLE_MAGIC_LINK` (off by
 * default) — see `magicLinkEnabled()`.
 *
 * Endpoints:
 *   GET  /api/auth/google
 *       → 302 to Google's consent screen. Sets a short-lived state cookie.
 *   GET  /api/auth/google/callback?code=…&state=…
 *       → 302 Location: /?auth=ok (existing user) or /signup (new user).
 *         Verifies the id_token and mints a session / signup intent.
 *   POST /api/auth/request-magic-link { email }   [disabled unless flag on]
 *       → 204. "Emails" the magic link (see `sendMagicLink` below — prints
 *         to console in dev; wire SMTP for prod).
 *   GET  /api/auth/verify?token=…                 [disabled unless flag on]
 *       → 302 Location: /. Sets the session cookie on success.
 *   GET  /api/me
 *       → 200 { user } | 200 { user: null } — never 401, because the client
 *         always asks "who am I?" even when the answer is "nobody".
 *   POST /api/auth/logout
 *       → 204. Deletes the server session and clears the cookie.
 *   GET  /api/auth/providers
 *       → 200 { providers: [...] } so the client knows which buttons to
 *         show without hard-coding. Safe to hit without a session.
 *
 * Everything else in the module is private helpers: cookie parsing,
 * provider registry, and a tiny dev-only email "sender".
 */

import type { IncomingMessage, ServerResponse } from 'node:http';
import { randomBytes } from 'node:crypto';
import nodemailer, { type Transporter } from 'nodemailer';
import {
  consumeMagicLink,
  createMagicLink,
  createSession,
  createSignupIntent,
  deleteSession,
  describeUsernameError,
  finalizeSignup,
  findSignupIntent,
  findUserById,
  findUserByProvider,
  findUserByUsername,
  getUserBySessionId,
  updateAvatar,
  updateUsername,
  type User,
} from './users.ts';
import { validateUsername } from './username.ts';
import { makeKeyedRateLimit } from './rate-limit.ts';

const SESSION_COOKIE = 'blotto_sid';
const SIGNUP_COOKIE = 'blotto_signup';
// Holds the OAuth CSRF `state` (also reused as the OIDC `nonce`) between the
// redirect to Google and the callback. Short-lived — the round trip is a few
// seconds of human consent, not minutes.
const OAUTH_STATE_COOKIE = 'blotto_oauth_state';
// Reasonable default expiry — matches the sessions table definition.
const SESSION_COOKIE_MAX_AGE_S = 30 * 24 * 60 * 60;
// Signup intents are short-lived (30 min) so the cookie tracks the same
// horizon — long enough to pick a name without rushing, short enough that an
// abandoned tab doesn't leave a stale signup pending forever.
const SIGNUP_COOKIE_MAX_AGE_S = 30 * 60;
const OAUTH_STATE_MAX_AGE_S = 10 * 60;

const GOOGLE_AUTH_URL = 'https://accounts.google.com/o/oauth2/v2/auth';
const GOOGLE_TOKEN_URL = 'https://oauth2.googleapis.com/token';

// Per-IP throttles for the auth surface. These endpoints do real work
// (OAuth round-trips, account creation, DB writes) and none are polled by
// the client on a loop, so modest ceilings blunt scripted abuse without
// ever tripping a human. `/api/me` and `/api/auth/providers` are deliberately
// left unthrottled — the client hits them on every page load.
//   - OAuth start/callback: a person clicks "sign in" a handful of times.
//   - Account/profile writes: signup, username change, avatar are rare human
//     actions; magic-link (when the flag is on) also gates email-bombing.
//   - Username availability: called while typing a name, so a higher ceiling.
const oauthLimit = makeKeyedRateLimit(30, 60_000); // 30 OAuth hits / min / IP
const authWriteLimit = makeKeyedRateLimit(20, 60_000); // 20 writes / min / IP
const checkUsernameLimit = makeKeyedRateLimit(40, 60_000); // 40 checks / min / IP

/** Write a 429 and return `true` when the IP is over the limit, so callers
 *  can `if (throttled(...)) return true;`. */
function throttled(
  res: ServerResponse,
  limiter: { check(key: string): boolean },
  ip: string | null,
): boolean {
  if (limiter.check(ip ?? 'unknown')) return false;
  json(res, 429, { error: 'Too many requests. Please slow down and try again.' });
  return true;
}

/** Whether magic-link email sign-in is enabled. Off by default — Google is the
 *  primary method and we don't want to own SMTP deliverability / disposable-
 *  email abuse unless explicitly turned on. Set `BLOTTO_ENABLE_MAGIC_LINK=1`
 *  (or `true`) to restore the email routes + provider button. */
function magicLinkEnabled(): boolean {
  const v = (process.env.BLOTTO_ENABLE_MAGIC_LINK ?? '').toLowerCase();
  return v === '1' || v === 'true' || v === 'yes';
}

const AUTH_COOKIE_OPTS = {
  httpOnly: true,
  // `SameSite=Lax` lets the cookie travel on top-level navigations (so the
  // magic-link click works) while still blocking cross-site XHRs from
  // sending it. Upgrading to `Strict` would break the OAuth callback case.
  sameSite: 'Lax' as const,
  path: '/',
};

export interface AuthUserDto {
  id: string;
  username: string;
  email: string | null;
  /** Sign-in provider, e.g. `"google"` or `"magic-link"`. Lets the client
   *  show "Signed in with Google" without exposing anything sensitive. */
  provider: string;
  avatarUrl: string | null;
  createdAt: number;
  /** ms-since-epoch of the most recent successful username change, or
   *  `null` if the user has never changed their username (initial signup
   *  pick). The client uses this to surface the cooldown countdown. */
  usernameChangedAt: number | null;
}

function toDto(user: User): AuthUserDto {
  return {
    id: user.id,
    username: user.username,
    email: user.email,
    provider: user.provider,
    avatarUrl: user.avatarUrl,
    createdAt: user.createdAt,
    usernameChangedAt: user.usernameChangedAt,
  };
}

// ---------- Public helpers the rest of the server calls ----------

/** Log which magic-link delivery mode is configured. Called once at boot so
 *  operators can sanity-check their env vars without having to trigger a
 *  real sign-in. */
export function logMagicLinkMode() {
  console.log(
    `[blotto-auth] Google OAuth: ${process.env.GOOGLE_CLIENT_ID ? 'configured' : 'NOT configured (set GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET)'}`,
  );
  if (!magicLinkEnabled()) {
    console.log('[blotto-auth] magic links: disabled (set BLOTTO_ENABLE_MAGIC_LINK=1 to enable)');
    return;
  }
  const gmailUser = process.env.BLOTTO_GMAIL_USER;
  const gmailPass = process.env.BLOTTO_GMAIL_APP_PASSWORD;
  const webhook = process.env.BLOTTO_MAIL_URL;
  if (gmailUser && gmailPass) {
    const maskedUser = gmailUser.replace(/(.{1,3}).*(@.*)/, '$1***$2');
    console.log(`[blotto-auth] magic links: Gmail SMTP (${maskedUser})`);
  } else if (webhook) {
    console.log('[blotto-auth] magic links: webhook at BLOTTO_MAIL_URL');
  } else {
    console.log('[blotto-auth] magic links: DEV console (no mail provider configured)');
  }
}

/** Resolve the logged-in user for an arbitrary request. Returns `null` if
 *  no cookie is present, the session has expired, or was deleted. */
export function getUserFromRequest(req: IncomingMessage): User | null {
  const sid = parseCookie(req.headers.cookie)[SESSION_COOKIE];
  if (!sid) return null;
  return getUserBySessionId(sid);
}

/** Extract the raw session cookie value (if any). Used by the WS upgrade
 *  path so a logged-in user gets attached to the game socket in addition
 *  to the match-code token. */
export function getSessionIdFromRequest(req: IncomingMessage): string | null {
  const sid = parseCookie(req.headers.cookie)[SESSION_COOKIE];
  return sid ?? null;
}

// ---------- HTTP handlers ----------

/** Returns `true` if the request was handled by this module (so the caller
 *  can short-circuit). Keeps `server.ts` free of per-route auth noise. */
export async function handleAuthRequest(
  req: IncomingMessage,
  res: ServerResponse,
  url: URL,
  remoteIp: string | null,
): Promise<boolean> {
  if (req.method === 'GET' && url.pathname === '/api/auth/google') {
    if (throttled(res, oauthLimit, remoteIp)) return true;
    handleGoogleStart(req, res);
    return true;
  }
  if (req.method === 'GET' && url.pathname === '/api/auth/google/callback') {
    if (throttled(res, oauthLimit, remoteIp)) return true;
    await handleGoogleCallback(req, res, url, remoteIp);
    return true;
  }
  if (req.method === 'POST' && url.pathname === '/api/auth/request-magic-link') {
    if (!magicLinkEnabled()) {
      json(res, 404, { error: 'Email sign-in is disabled.' });
      return true;
    }
    if (throttled(res, authWriteLimit, remoteIp)) return true;
    await handleRequestMagicLink(req, res, remoteIp);
    return true;
  }
  if (req.method === 'GET' && url.pathname === '/api/auth/verify') {
    if (!magicLinkEnabled()) {
      redirect(res, '/?auth=error');
      return true;
    }
    handleVerifyMagicLink(req, res, url, remoteIp);
    return true;
  }
  if (req.method === 'POST' && url.pathname === '/api/auth/logout') {
    handleLogout(req, res);
    return true;
  }
  if (req.method === 'GET' && url.pathname === '/api/me') {
    handleMe(req, res);
    return true;
  }
  if (
    req.method === 'GET' &&
    url.pathname === '/api/auth/signup-intent'
  ) {
    handleSignupIntentLookup(req, res);
    return true;
  }
  if (
    req.method === 'POST' &&
    url.pathname === '/api/auth/complete-signup'
  ) {
    if (throttled(res, authWriteLimit, remoteIp)) return true;
    await handleCompleteSignup(req, res, remoteIp);
    return true;
  }
  if (
    req.method === 'POST' &&
    url.pathname === '/api/auth/check-username'
  ) {
    if (throttled(res, checkUsernameLimit, remoteIp)) return true;
    await handleCheckUsername(req, res);
    return true;
  }
  if (
    req.method === 'POST' &&
    url.pathname === '/api/users/me/username'
  ) {
    if (throttled(res, authWriteLimit, remoteIp)) return true;
    await handleChangeUsername(req, res);
    return true;
  }
  if (
    req.method === 'POST' &&
    url.pathname === '/api/users/me/avatar'
  ) {
    if (throttled(res, authWriteLimit, remoteIp)) return true;
    await handleUpdateAvatar(req, res);
    return true;
  }
  if (req.method === 'GET' && url.pathname === '/api/auth/providers') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    // Providers appear when they're configured/enabled. The client uses this
    // to decide which buttons to render — Google is primary; magic-link only
    // shows when the fallback flag is on.
    res.end(
      JSON.stringify({
        providers: [
          ...(process.env.GOOGLE_CLIENT_ID
            ? [{ id: 'google', label: 'Continue with Google' }]
            : []),
          ...(magicLinkEnabled()
            ? [{ id: 'magic-link', label: 'Email magic link' }]
            : []),
          ...(process.env.DISCORD_CLIENT_ID
            ? [{ id: 'discord', label: 'Continue with Discord' }]
            : []),
        ],
      }),
    );
    return true;
  }
  return false;
}

async function handleRequestMagicLink(
  req: IncomingMessage,
  res: ServerResponse,
  remoteIp: string | null,
) {
  let body: { email?: string };
  try {
    const raw = await readJsonBody(req);
    body = raw as { email?: string };
  } catch {
    return json(res, 400, { error: 'Bad JSON' });
  }
  const email = (body?.email ?? '').trim().toLowerCase();
  // Tight-but-unfussy email check: we just want a sane shape, the real
  // validation is "can they click the link we send?"
  if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
    return json(res, 400, { error: 'Invalid email address' });
  }
  const { token, expiresAt } = createMagicLink(email, remoteIp);
  const origin = getOrigin(req);
  const link = `${origin}/api/auth/verify?token=${encodeURIComponent(token)}`;
  await sendMagicLink(email, link, expiresAt);
  // Always 204 — don't leak whether the email existed as a registered user.
  res.writeHead(204);
  res.end();
}

/**
 * Magic-link click handler. Two flows:
 *   - Existing user → mint session, redirect to `/?auth=ok`.
 *   - New email     → create a signup intent, set a short-lived signup
 *                     cookie, redirect to `/signup` so the user can pick
 *                     their username before the account is committed.
 *
 * The link is consumed in both cases so refreshes can't double-spend it;
 * the signup intent's own ID is what the `/signup` flow then uses.
 */
function handleVerifyMagicLink(
  req: IncomingMessage,
  res: ServerResponse,
  url: URL,
  remoteIp: string | null,
) {
  const token = url.searchParams.get('token') ?? '';
  if (!token) return redirect(res, '/?auth=error');
  const email = consumeMagicLink(token);
  if (!email) return redirect(res, '/?auth=expired');

  const existing = findUserByProvider('magic-link', email);
  if (existing) {
    const session = createSession(existing.id, {
      userAgent: (req.headers['user-agent'] as string) ?? null,
      ip: req.socket.remoteAddress ?? null,
    });
    res.setHeader(
      'Set-Cookie',
      serializeCookie(SESSION_COOKIE, session.id, {
        ...AUTH_COOKIE_OPTS,
        maxAgeS: SESSION_COOKIE_MAX_AGE_S,
        secure: isSecure(req),
      }),
    );
    return redirect(res, '/?auth=ok');
  }

  const intent = createSignupIntent({
    email,
    provider: 'magic-link',
    providerSub: email,
    userAgent: (req.headers['user-agent'] as string) ?? null,
    ip: remoteIp,
  });
  res.setHeader(
    'Set-Cookie',
    serializeCookie(SIGNUP_COOKIE, intent.id, {
      ...AUTH_COOKIE_OPTS,
      maxAgeS: SIGNUP_COOKIE_MAX_AGE_S,
      secure: isSecure(req),
    }),
  );
  redirect(res, '/signup');
}

// ---------- Google OAuth (Authorization Code flow) ----------

/**
 * Kick off Google sign-in. Mints a random `state` (reused as the OIDC
 * `nonce`), stashes it in a short-lived HttpOnly cookie for the callback to
 * check, and 302s the browser to Google's consent screen.
 *
 * `redirect_uri` is derived from the request origin so it works unchanged in
 * dev (localhost) and prod (the Fly host) — it just has to match one of the
 * "Authorized redirect URIs" registered on the OAuth client in Google Cloud.
 */
function handleGoogleStart(req: IncomingMessage, res: ServerResponse) {
  const clientId = process.env.GOOGLE_CLIENT_ID;
  if (!clientId) return redirect(res, '/?auth=error');
  const state = randomBytes(32).toString('base64url');
  const params = new URLSearchParams({
    client_id: clientId,
    redirect_uri: `${getOrigin(req)}/api/auth/google/callback`,
    response_type: 'code',
    // `openid` is all we need for a stable `sub`. We intentionally do NOT
    // request `email`/`profile` — no email is ever stored (see the account
    // model: identity is keyed on the Google `sub` alone).
    scope: 'openid',
    state,
    nonce: state,
    // Let the user pick which Google account rather than silently reusing the
    // one they're already signed into in the browser.
    prompt: 'select_account',
  });
  res.setHeader(
    'Set-Cookie',
    serializeCookie(OAUTH_STATE_COOKIE, state, {
      ...AUTH_COOKIE_OPTS,
      maxAgeS: OAUTH_STATE_MAX_AGE_S,
      secure: isSecure(req),
    }),
  );
  res.writeHead(302, { Location: `${GOOGLE_AUTH_URL}?${params.toString()}` });
  res.end();
}

/**
 * Google redirect target. Verifies the `state`/CSRF cookie, exchanges the
 * authorization code for tokens over the server→Google back-channel, extracts
 * the `sub` from the id_token, and then mirrors {@link handleVerifyMagicLink}:
 *   - existing account → mint a session, redirect `/?auth=ok`.
 *   - new account      → create a signup intent (NO email), redirect `/signup`.
 */
async function handleGoogleCallback(
  req: IncomingMessage,
  res: ServerResponse,
  url: URL,
  remoteIp: string | null,
) {
  const clientId = process.env.GOOGLE_CLIENT_ID;
  const clientSecret = process.env.GOOGLE_CLIENT_SECRET;
  // Clear the state cookie no matter how this turns out — it's single-use.
  const clearState = serializeCookie(OAUTH_STATE_COOKIE, '', {
    ...AUTH_COOKIE_OPTS,
    maxAgeS: 0,
    secure: isSecure(req),
  });
  const fail = () => {
    res.setHeader('Set-Cookie', clearState);
    redirect(res, '/?auth=error');
  };

  if (!clientId || !clientSecret) return fail();
  if (url.searchParams.get('error')) return fail();

  const code = url.searchParams.get('code');
  const state = url.searchParams.get('state');
  const expectedState = parseCookie(req.headers.cookie)[OAUTH_STATE_COOKIE];
  // Constant-ish CSRF check: the returned state must match the cookie we set.
  if (!code || !state || !expectedState || state !== expectedState) {
    return fail();
  }

  let sub: string | null = null;
  try {
    const tokenRes = await fetch(GOOGLE_TOKEN_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      body: new URLSearchParams({
        code,
        client_id: clientId,
        client_secret: clientSecret,
        redirect_uri: `${getOrigin(req)}/api/auth/google/callback`,
        grant_type: 'authorization_code',
      }).toString(),
    });
    if (!tokenRes.ok) throw new Error(`token endpoint ${tokenRes.status}`);
    const tokenJson = (await tokenRes.json()) as { id_token?: string };
    sub = verifyGoogleIdToken(tokenJson.id_token, clientId, state);
  } catch (err) {
    console.error('[blotto-auth] Google callback failed', err);
  }
  if (!sub) return fail();

  const existing = findUserByProvider('google', sub);
  if (existing) {
    const session = createSession(existing.id, {
      userAgent: (req.headers['user-agent'] as string) ?? null,
      ip: remoteIp,
    });
    res.setHeader('Set-Cookie', [
      clearState,
      serializeCookie(SESSION_COOKIE, session.id, {
        ...AUTH_COOKIE_OPTS,
        maxAgeS: SESSION_COOKIE_MAX_AGE_S,
        secure: isSecure(req),
      }),
    ]);
    return redirect(res, '/?auth=ok');
  }

  const intent = createSignupIntent({
    email: null,
    provider: 'google',
    providerSub: sub,
    userAgent: (req.headers['user-agent'] as string) ?? null,
    ip: remoteIp,
  });
  res.setHeader('Set-Cookie', [
    clearState,
    serializeCookie(SIGNUP_COOKIE, intent.id, {
      ...AUTH_COOKIE_OPTS,
      maxAgeS: SIGNUP_COOKIE_MAX_AGE_S,
      secure: isSecure(req),
    }),
  ]);
  redirect(res, '/signup');
}

/**
 * Validate a Google id_token and return its `sub`, or `null` if anything is
 * off. We DON'T verify the JWT signature: the token was just fetched directly
 * from Google's token endpoint over TLS (a trusted server→server channel), so
 * per OIDC guidance for the authorization-code flow the signature is implied.
 * We still validate issuer / audience / expiry and the `nonce` we minted.
 */
function verifyGoogleIdToken(
  idToken: string | undefined,
  clientId: string,
  expectedNonce: string,
): string | null {
  if (!idToken) return null;
  const parts = idToken.split('.');
  if (parts.length !== 3) return null;
  let payload: {
    iss?: string;
    aud?: string;
    exp?: number;
    nonce?: string;
    sub?: string;
  };
  try {
    payload = JSON.parse(Buffer.from(parts[1], 'base64url').toString('utf8'));
  } catch {
    return null;
  }
  if (
    payload.iss !== 'accounts.google.com' &&
    payload.iss !== 'https://accounts.google.com'
  ) {
    return null;
  }
  if (payload.aud !== clientId) return null;
  if (typeof payload.exp !== 'number' || payload.exp * 1000 <= Date.now()) {
    return null;
  }
  if (payload.nonce !== expectedNonce) return null;
  if (typeof payload.sub !== 'string' || payload.sub.length === 0) return null;
  return payload.sub;
}

function handleLogout(req: IncomingMessage, res: ServerResponse) {
  const cookies = parseCookie(req.headers.cookie);
  const sid = cookies[SESSION_COOKIE];
  if (sid) deleteSession(sid);
  // Clear both auth-related cookies so a half-finished signup gets reset
  // when the user explicitly signs out.
  res.setHeader('Set-Cookie', [
    serializeCookie(SESSION_COOKIE, '', {
      ...AUTH_COOKIE_OPTS,
      maxAgeS: 0,
      secure: isSecure(req),
    }),
    serializeCookie(SIGNUP_COOKIE, '', {
      ...AUTH_COOKIE_OPTS,
      maxAgeS: 0,
      secure: isSecure(req),
    }),
  ]);
  res.writeHead(204);
  res.end();
}

function handleMe(req: IncomingMessage, res: ServerResponse) {
  const user = getUserFromRequest(req);
  json(res, 200, { user: user ? toDto(user) : null });
}

/** Returns the email associated with the current signup cookie so the
 *  /signup page can show "Welcome <email>!" and confirm the link is still
 *  valid. 200 with `{ intent: null }` when the cookie is missing/expired
 *  rather than 4xx, mirroring `/api/me`'s "always-200" pattern. */
function handleSignupIntentLookup(
  req: IncomingMessage,
  res: ServerResponse,
) {
  const id = parseCookie(req.headers.cookie)[SIGNUP_COOKIE];
  const intent = id ? findSignupIntent(id) : null;
  if (!intent) return json(res, 200, { intent: null });
  json(res, 200, {
    intent: {
      email: intent.email,
      provider: intent.provider,
      expiresAt: intent.expiresAt,
    },
  });
}

/** Username-availability probe used by the signup form's onChange. Returns
 *  `{ available: boolean, error?: string }`. Validation errors come back
 *  with `available: false` and a human message; "name in use" is also
 *  `available: false` with `error: 'taken'`. Cheap to call so the form can
 *  debounce on it. */
async function handleCheckUsername(
  req: IncomingMessage,
  res: ServerResponse,
) {
  let body: { username?: unknown };
  try {
    body = (await readJsonBody(req)) as { username?: unknown };
  } catch {
    return json(res, 400, { error: 'Bad JSON' });
  }
  const validated = validateUsername(body?.username);
  if (!validated.ok) {
    return json(res, 200, { available: false, error: validated.message });
  }
  const taken = findUserByUsername(validated.username) !== null;
  json(res, 200, { available: !taken, error: taken ? 'That username is taken.' : null });
}

/**
 * Commit a signup intent into a real account. The body carries the chosen
 * username; the intent ID comes from the `blotto_signup` cookie. On success
 * we set the session cookie, clear the signup cookie, and return the user.
 */
async function handleCompleteSignup(
  req: IncomingMessage,
  res: ServerResponse,
  remoteIp: string | null,
) {
  const intentId = parseCookie(req.headers.cookie)[SIGNUP_COOKIE];
  if (!intentId) {
    return json(res, 401, { error: 'No active signup. Request a new sign-in link.' });
  }
  let body: { username?: unknown };
  try {
    body = (await readJsonBody(req)) as { username?: unknown };
  } catch {
    return json(res, 400, { error: 'Bad JSON' });
  }
  const result = finalizeSignup({
    intentId,
    username: body?.username,
    userAgent: (req.headers['user-agent'] as string) ?? null,
    ip: remoteIp,
  });
  if (!result.ok) {
    if (result.error.kind === 'invalid-intent') {
      // Cookie referenced a stale / expired / unknown intent. Clear it so
      // the client knows to re-request a magic link.
      res.setHeader(
        'Set-Cookie',
        serializeCookie(SIGNUP_COOKIE, '', {
          ...AUTH_COOKIE_OPTS,
          maxAgeS: 0,
          secure: isSecure(req),
        }),
      );
      return json(res, 410, {
        error: 'Your sign-up link expired. Request a new one to continue.',
      });
    }
    if (result.error.kind === 'invalid-username') {
      return json(res, 400, { error: result.error.message });
    }
    return json(res, 409, { error: 'That username is already taken.' });
  }
  res.setHeader('Set-Cookie', [
    serializeCookie(SIGNUP_COOKIE, '', {
      ...AUTH_COOKIE_OPTS,
      maxAgeS: 0,
      secure: isSecure(req),
    }),
    serializeCookie(SESSION_COOKIE, result.session.id, {
      ...AUTH_COOKIE_OPTS,
      maxAgeS: SESSION_COOKIE_MAX_AGE_S,
      secure: isSecure(req),
    }),
  ]);
  json(res, 200, { user: toDto(result.user) });
}

/** Profile-page "change username" endpoint. Authenticated callers only;
 *  enforces format + 60-day cooldown + uniqueness. */
async function handleChangeUsername(
  req: IncomingMessage,
  res: ServerResponse,
) {
  const user = getUserFromRequest(req);
  if (!user) return json(res, 401, { error: 'Sign in to change your username.' });
  let body: { username?: unknown };
  try {
    body = (await readJsonBody(req)) as { username?: unknown };
  } catch {
    return json(res, 400, { error: 'Bad JSON' });
  }
  const result = updateUsername(user.id, body?.username);
  if (!result.ok) {
    const status =
      result.error.kind === 'cooldown'
        ? 429
        : result.error.kind === 'taken'
          ? 409
          : 400;
    return json(res, status, {
      error: describeUsernameError(result.error),
      // Surface the next-eligible-change timestamp so the client can show a
      // precise countdown instead of just the rounded "X days" message.
      nextChangeAt:
        result.error.kind === 'cooldown' ? result.error.nextChangeAt : null,
    });
  }
  json(res, 200, { user: toDto(result.user) });
}

/** Set the caller's avatar to a chosen `gen:<suit>:<color>` spec, or clear it
 *  (null/empty) to revert to the deterministic default. Authenticated only. */
async function handleUpdateAvatar(req: IncomingMessage, res: ServerResponse) {
  const user = getUserFromRequest(req);
  if (!user) return json(res, 401, { error: 'Sign in to change your avatar.' });
  let body: { avatar?: unknown };
  try {
    body = (await readJsonBody(req)) as { avatar?: unknown };
  } catch {
    return json(res, 400, { error: 'Bad JSON' });
  }
  const raw = body?.avatar;
  let avatar: string | null;
  if (raw === null || raw === undefined || raw === '') {
    avatar = null;
  } else if (typeof raw === 'string' && /^gen:\d{1,2}:\d{1,2}$/.test(raw)) {
    avatar = raw;
  } else {
    return json(res, 400, { error: 'Invalid avatar.' });
  }
  updateAvatar(user.id, avatar);
  const updated = findUserById(user.id);
  json(res, 200, { user: updated ? toDto(updated) : null });
}

// ---------- email sender ----------

/**
 * Pluggable magic-link dispatcher with three modes, tried in order:
 *   1. Gmail SMTP         — BLOTTO_GMAIL_USER + BLOTTO_GMAIL_APP_PASSWORD
 *   2. Generic webhook    — BLOTTO_MAIL_URL (POST to a transactional API)
 *   3. Console log        — dev fallback
 *
 * Kept on the server so no mail library ships in the client bundle.
 */
async function sendMagicLink(email: string, link: string, expiresAt: number) {
  const gmailUser = process.env.BLOTTO_GMAIL_USER;
  const gmailPass = process.env.BLOTTO_GMAIL_APP_PASSWORD;
  if (gmailUser && gmailPass) {
    try {
      await sendViaGmailSmtp({ to: email, link, expiresAt, user: gmailUser, pass: gmailPass });
    } catch (err) {
      console.error('[blotto-auth] Gmail SMTP send failed', err);
    }
    return;
  }

  const mailUrl = process.env.BLOTTO_MAIL_URL;
  if (mailUrl) {
    try {
      await fetch(mailUrl, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          to: email,
          subject: 'Your Blotto Poker sign-in link',
          link,
          expiresAt,
        }),
      });
    } catch (err) {
      console.error('[blotto-auth] magic-link webhook failed', err);
    }
    return;
  }

  // eslint-disable-next-line no-console
  console.log(
    `\n[blotto-auth] DEV magic link for ${email}:\n  ${link}\n  (expires at ${new Date(
      expiresAt,
    ).toISOString()})\n`,
  );
}

// Lazily construct the transporter so unit tests that never send mail don't
// pay the SMTP handshake cost, and so the process can start without
// BLOTTO_GMAIL_* env vars set.
let gmailTransporter: Transporter | null = null;
function getGmailTransporter(user: string, pass: string): Transporter {
  if (gmailTransporter) return gmailTransporter;
  gmailTransporter = nodemailer.createTransport({
    service: 'gmail',
    auth: { user, pass },
  });
  return gmailTransporter;
}

async function sendViaGmailSmtp(opts: {
  to: string;
  link: string;
  expiresAt: number;
  user: string;
  pass: string;
}) {
  const fromName = process.env.BLOTTO_MAIL_FROM_NAME ?? 'Blotto Poker';
  const minutes = Math.max(1, Math.round((opts.expiresAt - Date.now()) / 60_000));
  await getGmailTransporter(opts.user, opts.pass).sendMail({
    from: { name: fromName, address: opts.user },
    to: opts.to,
    subject: 'Your Blotto Poker sign-in link',
    text: `Click to sign in to Blotto Poker:\n\n${opts.link}\n\nThis link expires in ${minutes} minute${minutes === 1 ? '' : 's'}. If you didn't request it, ignore this email.`,
    html: `
      <p>Click to sign in to <strong>Blotto Poker</strong>:</p>
      <p><a href="${escapeHtml(opts.link)}">Sign in</a></p>
      <p style="color:#666;font-size:12px">
        Or paste this link into your browser:<br>
        <code>${escapeHtml(opts.link)}</code>
      </p>
      <p style="color:#666;font-size:12px">
        This link expires in ${minutes} minute${minutes === 1 ? '' : 's'}.
        If you didn't request it, ignore this email.
      </p>
    `,
  });
}

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

// ---------- Cookies + shared helpers ----------

function parseCookie(header: string | string[] | undefined): Record<string, string> {
  if (!header) return {};
  const str = Array.isArray(header) ? header.join('; ') : header;
  const out: Record<string, string> = {};
  for (const part of str.split(';')) {
    const i = part.indexOf('=');
    if (i < 0) continue;
    const k = part.slice(0, i).trim();
    const v = part.slice(i + 1).trim();
    if (k.length > 0) out[k] = decodeURIComponent(v);
  }
  return out;
}

function serializeCookie(
  name: string,
  value: string,
  opts: {
    httpOnly?: boolean;
    sameSite?: 'Strict' | 'Lax' | 'None';
    path?: string;
    maxAgeS?: number;
    secure?: boolean;
  },
): string {
  const parts = [`${name}=${encodeURIComponent(value)}`];
  if (opts.httpOnly) parts.push('HttpOnly');
  if (opts.sameSite) parts.push(`SameSite=${opts.sameSite}`);
  if (opts.path) parts.push(`Path=${opts.path}`);
  if (typeof opts.maxAgeS === 'number') parts.push(`Max-Age=${opts.maxAgeS}`);
  if (opts.secure) parts.push('Secure');
  return parts.join('; ');
}

function isSecure(req: IncomingMessage): boolean {
  // Fly terminates TLS at its edge and sets this header; for raw local dev
  // we're on http so the cookie stays non-Secure (and thus still works).
  const proto = req.headers['x-forwarded-proto'];
  if (typeof proto === 'string' && proto.split(',')[0].trim() === 'https') {
    return true;
  }
  return false;
}

function getOrigin(req: IncomingMessage): string {
  const proto = isSecure(req) ? 'https' : 'http';
  const host = (req.headers['x-forwarded-host'] as string) || req.headers.host;
  return `${proto}://${host ?? 'localhost'}`;
}

function redirect(res: ServerResponse, location: string) {
  res.writeHead(302, { Location: location });
  res.end();
}

function json(res: ServerResponse, status: number, body: unknown) {
  res.writeHead(status, { 'Content-Type': 'application/json' });
  res.end(JSON.stringify(body));
}

function readJsonBody(req: IncomingMessage): Promise<unknown> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    req.on('data', (c: Buffer) => chunks.push(c));
    req.on('end', () => {
      const raw = Buffer.concat(chunks).toString('utf8');
      if (raw.length === 0) return resolve({});
      try {
        resolve(JSON.parse(raw));
      } catch (err) {
        reject(err);
      }
    });
    req.on('error', reject);
  });
}
