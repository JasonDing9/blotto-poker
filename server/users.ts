/**
 * Users, sessions, magic links — everything the auth flow reads and writes.
 *
 * Keep this module free of HTTP concerns. `auth.ts` owns the request/response
 * surface and calls into the typed helpers here; separating the two keeps the
 * DB shape easy to unit-test.
 */

import { customAlphabet } from 'nanoid';
import { db } from './db.ts';
import type { GameVariant } from '../game/types.ts';
import {
  USERNAME_CHANGE_COOLDOWN_MS,
  validateUsername,
  usernameErrorMessage,
} from './username.ts';

/** Variants that carry an independent Glicko-2 rating. Each user gets one
 *  rating row per entry (seeded at signup). Keep in sync with `GameVariant`. */
export const RATING_VARIANTS: GameVariant[] = ['classic', 'category-registry'];

/** Seed a fresh (1500 / 350) rating row for every rated variant. Called from
 *  the user-creation paths; safe to run inside their transactions. */
function seedRatings(userId: string): void {
  const stmt = db.prepare(
    `INSERT OR IGNORE INTO ratings
       (user_id, variant, rating, rd, volatility, games_played, last_played_at)
     VALUES (?, ?, 1500, 350, 0.06, 0, NULL)`,
  );
  for (const variant of RATING_VARIANTS) stmt.run(userId, variant);
}

const USER_ID_ALPHA = 'abcdefghijklmnopqrstuvwxyz0123456789';
const SESSION_ID_ALPHA = 'abcdefghijklmnopqrstuvwxyz0123456789';
const SIGNUP_INTENT_ALPHA = 'abcdefghijklmnopqrstuvwxyz0123456789';
const MAGIC_TOKEN_ALPHA =
  'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789';

const newUserId = customAlphabet(USER_ID_ALPHA, 16);
const newSessionId = customAlphabet(SESSION_ID_ALPHA, 32);
const newSignupIntentId = customAlphabet(SIGNUP_INTENT_ALPHA, 32);
const newMagicToken = customAlphabet(MAGIC_TOKEN_ALPHA, 40);

export interface User {
  id: string;
  createdAt: number;
  email: string | null;
  username: string;
  usernameChangedAt: number | null;
  avatarUrl: string | null;
  provider: string;
  providerSub: string;
}

export interface Session {
  id: string;
  userId: string;
  createdAt: number;
  expiresAt: number;
}

export interface Rating {
  userId: string;
  rating: number;
  rd: number;
  volatility: number;
  gamesPlayed: number;
  lastPlayedAt: number | null;
}

// ---------- Users ----------

const USER_SELECT_COLS = `id, created_at AS createdAt, email, username,
                          username_changed_at AS usernameChangedAt,
                          avatar_url AS avatarUrl,
                          provider, provider_sub AS providerSub`;

export function findUserByProvider(
  provider: string,
  providerSub: string,
): User | null {
  const row = db
    .prepare(
      `SELECT ${USER_SELECT_COLS}
         FROM users
        WHERE provider = ? AND provider_sub = ?`,
    )
    .get(provider, providerSub);
  return (row as User | undefined) ?? null;
}

export function findUserById(id: string): User | null {
  const row = db
    .prepare(
      `SELECT ${USER_SELECT_COLS}
         FROM users
        WHERE id = ?`,
    )
    .get(id);
  return (row as User | undefined) ?? null;
}

export function findUserByUsername(username: string): User | null {
  const row = db
    .prepare(
      `SELECT ${USER_SELECT_COLS}
         FROM users
        WHERE username = ? COLLATE NOCASE`,
    )
    .get(username);
  return (row as User | undefined) ?? null;
}

/**
 * Create a new user row (plus an initial `ratings` row seeded with Glicko-2
 * defaults). Caller MUST supply a pre-validated username — uniqueness is
 * enforced by the DB index, so a duplicate raises and the caller can show
 * a "name taken" error. Use {@link findUserByUsername} first if you want
 * to pre-flight the check.
 */
export function createUser(opts: {
  provider: string;
  providerSub: string;
  email: string | null;
  username: string;
  avatarUrl?: string | null;
}): User {
  const id = newUserId();
  const now = Date.now();
  db.transaction(() => {
    db.prepare(
      `INSERT INTO users (id, created_at, email, username, avatar_url, provider, provider_sub)
       VALUES (?, ?, ?, ?, ?, ?, ?)`,
    ).run(
      id,
      now,
      opts.email,
      opts.username,
      opts.avatarUrl ?? null,
      opts.provider,
      opts.providerSub,
    );
    seedRatings(id);
  })();
  return {
    id,
    createdAt: now,
    email: opts.email,
    username: opts.username,
    usernameChangedAt: null,
    avatarUrl: opts.avatarUrl ?? null,
    provider: opts.provider,
    providerSub: opts.providerSub,
  };
}

/**
 * Update an existing user's display name. Validates the format, rejects
 * already-claimed names (case-insensitive) and reserved names, and enforces
 * a 60-day cooldown between voluntary changes. Returns the new user row on
 * success, or a typed error on rejection.
 *
 * The cooldown is intentionally one-sided: a user can change to "alice"
 * even if they only changed away from "alice2" yesterday — the column
 * tracks "when did this user last change", not "when was this name last
 * vacated". The unique index handles the cross-user case.
 */
export type UpdateUsernameError =
  | { kind: 'invalid'; message: string }
  | { kind: 'taken' }
  | { kind: 'cooldown'; nextChangeAt: number };

export function updateUsername(
  userId: string,
  raw: unknown,
): { ok: true; user: User } | { ok: false; error: UpdateUsernameError } {
  const validated = validateUsername(raw);
  if (!validated.ok) {
    return {
      ok: false,
      error: { kind: 'invalid', message: validated.message },
    };
  }
  const current = findUserById(userId);
  if (!current) {
    return {
      ok: false,
      error: { kind: 'invalid', message: 'User not found' },
    };
  }
  // Unchanged name (case-insensitive) is a no-op rather than an error so
  // the form can submit twice without surfacing a fake "taken" message.
  if (current.username.toLowerCase() === validated.username.toLowerCase()) {
    return { ok: true, user: current };
  }
  const lastChange = current.usernameChangedAt;
  if (lastChange != null) {
    const nextChangeAt = lastChange + USERNAME_CHANGE_COOLDOWN_MS;
    if (nextChangeAt > Date.now()) {
      return {
        ok: false,
        error: { kind: 'cooldown', nextChangeAt },
      };
    }
  }
  const now = Date.now();
  try {
    db.prepare(
      `UPDATE users SET username = ?, username_changed_at = ?
        WHERE id = ?`,
    ).run(validated.username, now, userId);
  } catch (err) {
    // SQLite raises SQLITE_CONSTRAINT_UNIQUE when the new name is already
    // taken (case-insensitively, thanks to the COLLATE on the column).
    const code = (err as { code?: string }).code;
    if (code === 'SQLITE_CONSTRAINT_UNIQUE' || code === 'SQLITE_CONSTRAINT') {
      return { ok: false, error: { kind: 'taken' } };
    }
    throw err;
  }
  return {
    ok: true,
    user: { ...current, username: validated.username, usernameChangedAt: now },
  };
}

/** Set (or clear) a user's stored avatar spec. `null` reverts to the
 *  deterministic default derived from their id. Stored in `avatar_url`;
 *  the client stores a `gen:<suit>:<color>` spec there (see ui/avatar.ts). */
export function updateAvatar(userId: string, avatar: string | null): void {
  db.prepare(`UPDATE users SET avatar_url = ? WHERE id = ?`).run(avatar, userId);
}

/** Tiny helper used by the auth handlers to rephrase {@link UpdateUsernameError}
 *  as a single human-readable string. Kept here so the wire surface stays in
 *  sync with `username.ts`'s validator without a ping-pong of imports. */
export function describeUsernameError(err: UpdateUsernameError): string {
  if (err.kind === 'invalid') return err.message;
  if (err.kind === 'taken') return 'That username is already taken.';
  if (err.kind === 'cooldown') {
    const days = Math.max(
      1,
      Math.ceil((err.nextChangeAt - Date.now()) / (24 * 60 * 60 * 1000)),
    );
    return `You can change your username again in ${days} day${days === 1 ? '' : 's'}.`;
  }
  return usernameErrorMessage('invalid-chars');
}

// ---------- Sessions ----------

const SESSION_LIFETIME_MS = 30 * 24 * 60 * 60 * 1000; // 30 days

export function createSession(userId: string, opts: {
  userAgent?: string | null;
  ip?: string | null;
} = {}): Session {
  const id = newSessionId();
  const now = Date.now();
  const expiresAt = now + SESSION_LIFETIME_MS;
  db.prepare(
    `INSERT INTO sessions (id, user_id, created_at, expires_at, user_agent, ip)
     VALUES (?, ?, ?, ?, ?, ?)`,
  ).run(id, userId, now, expiresAt, opts.userAgent ?? null, opts.ip ?? null);
  return { id, userId, createdAt: now, expiresAt };
}

export function getUserBySessionId(sessionId: string): User | null {
  const row = db
    .prepare(
      `SELECT u.id, u.created_at AS createdAt, u.email, u.username,
              u.avatar_url AS avatarUrl, u.provider, u.provider_sub AS providerSub
         FROM sessions s
         JOIN users u ON u.id = s.user_id
        WHERE s.id = ? AND s.expires_at > ?`,
    )
    .get(sessionId, Date.now());
  return (row as User | undefined) ?? null;
}

export function deleteSession(sessionId: string): void {
  db.prepare(`DELETE FROM sessions WHERE id = ?`).run(sessionId);
}

/** Periodic GC — removes expired sessions, burned/expired magic links, and
 *  abandoned signup intents. Called on a timer from `server.ts`; idempotent
 *  and safe to call any time. */
export function gcAuth(): void {
  const now = Date.now();
  db.prepare(`DELETE FROM sessions WHERE expires_at < ?`).run(now);
  db.prepare(
    `DELETE FROM magic_links WHERE expires_at < ? OR consumed_at IS NOT NULL`,
  ).run(now);
  db.prepare(`DELETE FROM signup_intents WHERE expires_at < ?`).run(now);
}

// ---------- Signup intents ----------

/**
 * Short-lived rows that bridge the gap between "magic link verified" and
 * "user has chosen a username". Created by {@link consumeMagicLink} when
 * the verified email has no existing account; consumed by the
 * `/api/auth/complete-signup` endpoint when the user posts back their pick.
 */
export interface SignupIntent {
  id: string;
  /** Verified email for magic-link intents; `null` for OAuth intents where we
   *  deliberately don't persist an email (identity keyed on provider `sub`). */
  email: string | null;
  provider: string;
  providerSub: string;
  createdAt: number;
  expiresAt: number;
}

const SIGNUP_INTENT_LIFETIME_MS = 30 * 60 * 1000; // 30 min

export function createSignupIntent(opts: {
  email: string | null;
  provider: string;
  providerSub: string;
  userAgent?: string | null;
  ip?: string | null;
}): SignupIntent {
  const id = newSignupIntentId();
  const now = Date.now();
  const expiresAt = now + SIGNUP_INTENT_LIFETIME_MS;
  db.prepare(
    `INSERT INTO signup_intents
       (id, email, provider, provider_sub, created_at, expires_at, user_agent, ip)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
  ).run(
    id,
    opts.email,
    opts.provider,
    opts.providerSub,
    now,
    expiresAt,
    opts.userAgent ?? null,
    opts.ip ?? null,
  );
  return {
    id,
    email: opts.email,
    provider: opts.provider,
    providerSub: opts.providerSub,
    createdAt: now,
    expiresAt,
  };
}

/** Look up an active signup intent by id without consuming it. Used to power
 *  the "Welcome <email>! Choose a username" prompt before the user submits. */
export function findSignupIntent(id: string): SignupIntent | null {
  const row = db
    .prepare(
      `SELECT id, email, provider, provider_sub AS providerSub,
              created_at AS createdAt, expires_at AS expiresAt
         FROM signup_intents
        WHERE id = ? AND expires_at > ?`,
    )
    .get(id, Date.now());
  return (row as SignupIntent | undefined) ?? null;
}

/** Burn a signup intent. The caller is expected to wrap this in the same
 *  transaction as the `users` insert so a half-failed signup leaves no
 *  orphan rows behind. */
export function deleteSignupIntent(id: string): void {
  db.prepare(`DELETE FROM signup_intents WHERE id = ?`).run(id);
}

// ---------- Combined helpers ----------

/**
 * Atomic "finalize signup" — consumes the signup intent, creates the user
 * row + ratings row + session in a single transaction. Validates the
 * username (format + uniqueness) before doing any writes; returns a typed
 * error code for the HTTP layer to translate into 4xx / 409 responses.
 */
export type FinalizeSignupError =
  | { kind: 'invalid-intent' }
  | { kind: 'invalid-username'; message: string }
  | { kind: 'username-taken' };

export function finalizeSignup(opts: {
  intentId: string;
  username: unknown;
  userAgent?: string | null;
  ip?: string | null;
}):
  | { ok: true; user: User; session: Session }
  | { ok: false; error: FinalizeSignupError } {
  const validated = validateUsername(opts.username);
  if (!validated.ok) {
    return {
      ok: false,
      error: { kind: 'invalid-username', message: validated.message },
    };
  }
  const intent = findSignupIntent(opts.intentId);
  if (!intent) {
    return { ok: false, error: { kind: 'invalid-intent' } };
  }
  const taken = findUserByUsername(validated.username);
  if (taken) {
    return { ok: false, error: { kind: 'username-taken' } };
  }
  const userId = newUserId();
  const sessionId = newSessionId();
  const now = Date.now();
  const sessionExpires = now + SESSION_LIFETIME_MS;
  try {
    db.transaction(() => {
      db.prepare(
        `INSERT INTO users (id, created_at, email, username, avatar_url, provider, provider_sub)
         VALUES (?, ?, ?, ?, NULL, ?, ?)`,
      ).run(
        userId,
        now,
        intent.email,
        validated.username,
        intent.provider,
        intent.providerSub,
      );
      seedRatings(userId);
      db.prepare(
        `INSERT INTO sessions (id, user_id, created_at, expires_at, user_agent, ip)
         VALUES (?, ?, ?, ?, ?, ?)`,
      ).run(
        sessionId,
        userId,
        now,
        sessionExpires,
        opts.userAgent ?? null,
        opts.ip ?? null,
      );
      db.prepare(`DELETE FROM signup_intents WHERE id = ?`).run(intent.id);
    })();
  } catch (err) {
    const code = (err as { code?: string }).code;
    if (code === 'SQLITE_CONSTRAINT_UNIQUE' || code === 'SQLITE_CONSTRAINT') {
      // Race: someone else grabbed the name between our `findUserByUsername`
      // pre-check and the insert. Surface as a "taken" error so the form
      // shows a sensible message.
      return { ok: false, error: { kind: 'username-taken' } };
    }
    throw err;
  }
  return {
    ok: true,
    user: {
      id: userId,
      createdAt: now,
      email: intent.email,
      username: validated.username,
      usernameChangedAt: null,
      avatarUrl: null,
      provider: intent.provider,
      providerSub: intent.providerSub,
    },
    session: {
      id: sessionId,
      userId,
      createdAt: now,
      expiresAt: sessionExpires,
    },
  };
}

// ---------- Profile lookups ----------

export interface VariantRating {
  rating: number;
  rd: number;
  gamesPlayed: number;
}

export interface PublicProfile {
  username: string;
  avatarUrl: string | null;
  /** One entry per rated variant. Callers that need a single number
   *  (in-game bar, lobby seek) index this by the relevant variant. */
  ratings: Record<GameVariant, VariantRating>;
}

const DEFAULT_VARIANT_RATING: VariantRating = { rating: 1500, rd: 350, gamesPlayed: 0 };

/**
 * Pull the wire-shaped profile a player needs to render an opponent in the
 * in-game player bar or the lobby seek. Returns `null` if the user doesn't
 * exist. Each variant defaults to a fresh 1500/350 rating if its row is
 * somehow missing, so callers always get a value to display.
 */
export function getPublicProfile(userId: string): PublicProfile | null {
  const u = db
    .prepare(`SELECT username, avatar_url AS avatarUrl FROM users WHERE id = ?`)
    .get(userId) as { username: string; avatarUrl: string | null } | undefined;
  if (!u) return null;
  const rows = db
    .prepare(
      `SELECT variant, rating, rd, games_played AS gamesPlayed
         FROM ratings WHERE user_id = ?`,
    )
    .all(userId) as Array<{
      variant: string;
      rating: number;
      rd: number;
      gamesPlayed: number;
    }>;
  const byVariant = new Map(rows.map((r) => [r.variant, r]));
  const ratingFor = (v: GameVariant): VariantRating => {
    const r = byVariant.get(v);
    return r
      ? { rating: r.rating, rd: r.rd, gamesPlayed: r.gamesPlayed }
      : { ...DEFAULT_VARIANT_RATING };
  };
  return {
    username: u.username,
    avatarUrl: u.avatarUrl,
    ratings: {
      classic: ratingFor('classic'),
      'category-registry': ratingFor('category-registry'),
    },
  };
}

/**
 * Pull the full Glicko-2 rating triple for a user (rating + rd +
 * volatility). Used when we need to forward-project rating changes
 * (the in-match preview chat) or run an actual update; the public
 * profile shape doesn't carry σ because clients have no use for it.
 *
 * Returns `null` if the user has no rating row, which should never
 * happen in practice (we seed one on signup) but the caller treats
 * it the same as "skip the preview" so a stray missing row doesn't
 * crash the match.
 */
export function getGlickoState(
  userId: string,
  variant: GameVariant,
): {
  rating: number;
  rd: number;
  volatility: number;
} | null {
  const row = db
    .prepare(
      `SELECT rating, rd, volatility FROM ratings WHERE user_id = ? AND variant = ?`,
    )
    .get(userId, variant) as
    | { rating: number; rd: number; volatility: number }
    | undefined;
  return row ? { rating: row.rating, rd: row.rd, volatility: row.volatility } : null;
}

// ---------- Magic links ----------

const MAGIC_LINK_LIFETIME_MS = 15 * 60 * 1000; // 15 min

export function createMagicLink(email: string, ip?: string | null): {
  token: string;
  expiresAt: number;
} {
  const token = newMagicToken();
  const now = Date.now();
  const expiresAt = now + MAGIC_LINK_LIFETIME_MS;
  db.prepare(
    `INSERT INTO magic_links (token, email, created_at, expires_at, ip)
     VALUES (?, ?, ?, ?, ?)`,
  ).run(token, email.toLowerCase(), now, expiresAt, ip ?? null);
  return { token, expiresAt };
}

/**
 * Consume a magic-link token. Returns the associated email on success and
 * `null` if the token is missing, expired, or already burned. Atomically
 * marks the token consumed so refresh-clickers can't double-use the same
 * link — the second click fails cleanly instead of minting a second session.
 */
export function consumeMagicLink(token: string): string | null {
  const row = db
    .prepare(
      `SELECT email, expires_at AS expiresAt, consumed_at AS consumedAt
         FROM magic_links
        WHERE token = ?`,
    )
    .get(token) as
    | { email: string; expiresAt: number; consumedAt: number | null }
    | undefined;
  if (!row) return null;
  if (row.consumedAt !== null) return null;
  if (row.expiresAt < Date.now()) return null;
  const result = db
    .prepare(
      `UPDATE magic_links SET consumed_at = ? WHERE token = ? AND consumed_at IS NULL`,
    )
    .run(Date.now(), token);
  if (result.changes === 0) return null; // lost the race
  return row.email;
}
