/**
 * Pure username-validation rules, shared between the signup flow, the
 * post-signup change endpoint, and the test suite. Keep this module free of
 * I/O and DB calls — the only thing it answers is "is this string a legal
 * username?", with a minor "would this be confusable with a reserved name?"
 * carve-out.
 */

/** Min/max length matches what we ship to the client form's `pattern` attr. */
export const USERNAME_MIN_LENGTH = 3;
export const USERNAME_MAX_LENGTH = 20;

/**
 * Reserved usernames that we can't allow players to claim. These are paths the
 * router uses, generic words that would be confusing to display next to a real
 * player ("system" beat you), and a small set of impersonation traps.
 *
 * Comparison is case-insensitive — the SQL collation enforces that already
 * but doing it client-side too lets us surface a better error message before
 * the request even goes out.
 */
const RESERVED_USERNAMES = new Set<string>([
  'admin',
  'administrator',
  'api',
  'auth',
  'blotto',
  'guest',
  'help',
  'lobby',
  'login',
  'logout',
  'me',
  'moderator',
  'official',
  'player',
  'play',
  'profile',
  'root',
  'rules',
  'signin',
  'signout',
  'signup',
  'staff',
  'support',
  'system',
  'team',
  'u',
  'user',
  'users',
]);

export type UsernameError =
  | 'too-short'
  | 'too-long'
  | 'invalid-chars'
  | 'starts-with-symbol'
  | 'ends-with-symbol'
  | 'reserved';

/** Map a validation error code to a user-facing message. Kept here so the
 *  HTTP layer and client share the exact same wording. */
export function usernameErrorMessage(err: UsernameError): string {
  switch (err) {
    case 'too-short':
      return `Username must be at least ${USERNAME_MIN_LENGTH} characters.`;
    case 'too-long':
      return `Username can be at most ${USERNAME_MAX_LENGTH} characters.`;
    case 'invalid-chars':
      return 'Username can only contain letters, numbers, underscores, and dashes.';
    case 'starts-with-symbol':
      return 'Username must start with a letter or number.';
    case 'ends-with-symbol':
      return 'Username must end with a letter or number.';
    case 'reserved':
      return 'That username is reserved. Try a different one.';
  }
}

/**
 * Apply the structural rules to a candidate username. Returns the trimmed,
 * canonical (lowercased) form on success, or an error code on failure.
 *
 * We canonicalise to lowercase so the unique-index check can be done in a
 * single lookup; case-different forms of the same name aren't allowed to
 * coexist (`Alice` and `alice` map to the same row).
 */
export function validateUsername(
  raw: unknown,
):
  | { ok: true; username: string }
  | { ok: false; error: UsernameError; message: string } {
  if (typeof raw !== 'string') {
    return {
      ok: false,
      error: 'invalid-chars',
      message: usernameErrorMessage('invalid-chars'),
    };
  }
  const trimmed = raw.trim();
  if (trimmed.length < USERNAME_MIN_LENGTH) {
    return {
      ok: false,
      error: 'too-short',
      message: usernameErrorMessage('too-short'),
    };
  }
  if (trimmed.length > USERNAME_MAX_LENGTH) {
    return {
      ok: false,
      error: 'too-long',
      message: usernameErrorMessage('too-long'),
    };
  }
  if (!/^[a-zA-Z0-9_-]+$/.test(trimmed)) {
    return {
      ok: false,
      error: 'invalid-chars',
      message: usernameErrorMessage('invalid-chars'),
    };
  }
  if (/^[_-]/.test(trimmed)) {
    return {
      ok: false,
      error: 'starts-with-symbol',
      message: usernameErrorMessage('starts-with-symbol'),
    };
  }
  if (/[_-]$/.test(trimmed)) {
    return {
      ok: false,
      error: 'ends-with-symbol',
      message: usernameErrorMessage('ends-with-symbol'),
    };
  }
  const lower = trimmed.toLowerCase();
  if (RESERVED_USERNAMES.has(lower)) {
    return {
      ok: false,
      error: 'reserved',
      message: usernameErrorMessage('reserved'),
    };
  }
  return { ok: true, username: trimmed };
}

/** Cooldown between voluntary username changes. Matches typical chess
 *  / poker site policy — discourages "identity swap" griefing in
 *  rated leaderboards while still letting people fix typos / rebrands
 *  occasionally. */
export const USERNAME_CHANGE_COOLDOWN_MS = 60 * 24 * 60 * 60 * 1000;
