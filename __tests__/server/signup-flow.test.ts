import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { db } from '../../server/db.ts';
import {
  createSignupIntent,
  createUser,
  deleteSignupIntent,
  finalizeSignup,
  findSignupIntent,
  findUserById,
  findUserByUsername,
  updateUsername,
} from '../../server/users.ts';
import { USERNAME_CHANGE_COOLDOWN_MS } from '../../server/username.ts';

function wipeDb() {
  db.exec(`
    DELETE FROM match_moves;
    DELETE FROM matches;
    DELETE FROM ratings;
    DELETE FROM magic_links;
    DELETE FROM signup_intents;
    DELETE FROM sessions;
    DELETE FROM users;
  `);
}

describe('signup intents', () => {
  beforeEach(() => wipeDb());
  afterEach(() => wipeDb());

  it('round-trips create -> find -> consume', () => {
    const intent = createSignupIntent({
      email: 'alice@example.com',
      provider: 'magic-link',
      providerSub: 'alice@example.com',
    });
    expect(intent.id).toMatch(/^[a-z0-9]{32}$/);
    expect(intent.email).toBe('alice@example.com');
    const found = findSignupIntent(intent.id);
    expect(found?.email).toBe('alice@example.com');

    deleteSignupIntent(intent.id);
    expect(findSignupIntent(intent.id)).toBeNull();
  });

  it('treats expired intents as missing', () => {
    const intent = createSignupIntent({
      email: 'alice@example.com',
      provider: 'magic-link',
      providerSub: 'alice@example.com',
    });
    db.prepare(`UPDATE signup_intents SET expires_at = ? WHERE id = ?`).run(
      Date.now() - 1,
      intent.id,
    );
    expect(findSignupIntent(intent.id)).toBeNull();
  });
});

describe('finalizeSignup', () => {
  beforeEach(() => wipeDb());
  afterEach(() => wipeDb());

  function makeIntent(email: string) {
    return createSignupIntent({
      email,
      provider: 'magic-link',
      providerSub: email,
    });
  }

  it('creates a user with the chosen username, a fresh session, and a default rating row', () => {
    const intent = makeIntent('alice@example.com');
    const result = finalizeSignup({
      intentId: intent.id,
      username: 'alice',
      userAgent: 'vitest',
      ip: '127.0.0.1',
    });
    if (!result.ok) throw new Error(`expected ok, got ${result.error.kind}`);
    expect(result.user.username).toBe('alice');
    expect(result.user.email).toBe('alice@example.com');
    expect(result.user.usernameChangedAt).toBeNull();
    expect(result.session.userId).toBe(result.user.id);
    expect(findUserByUsername('alice')?.id).toBe(result.user.id);
    expect(findSignupIntent(intent.id)).toBeNull();
    const rating = db
      .prepare(`SELECT rating, rd, games_played AS gp FROM ratings WHERE user_id = ?`)
      .get(result.user.id) as { rating: number; rd: number; gp: number };
    expect(rating).toEqual({ rating: 1500, rd: 350, gp: 0 });
  });

  it('creates an email-less account from an OAuth (google) intent', () => {
    // Google sign-ups store NO email — identity is keyed on provider + sub.
    const intent = createSignupIntent({
      email: null,
      provider: 'google',
      providerSub: 'google-sub-123',
    });
    expect(intent.email).toBeNull();
    const result = finalizeSignup({ intentId: intent.id, username: 'gary' });
    if (!result.ok) throw new Error(`expected ok, got ${result.error.kind}`);
    expect(result.user.username).toBe('gary');
    expect(result.user.email).toBeNull();
    expect(result.user.provider).toBe('google');
    expect(result.user.providerSub).toBe('google-sub-123');
    // The row round-trips with a NULL email.
    expect(findUserById(result.user.id)?.email).toBeNull();
  });

  it('rejects an invalid username and leaves the intent intact', () => {
    const intent = makeIntent('alice@example.com');
    const result = finalizeSignup({ intentId: intent.id, username: 'a!' });
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.error.kind).toBe('invalid-username');
    expect(findSignupIntent(intent.id)?.id).toBe(intent.id);
  });

  it('rejects a name that is already taken (case-insensitive)', () => {
    createUser({
      provider: 'magic-link',
      providerSub: 'alice@one.com',
      email: 'alice@one.com',
      username: 'Alice',
    });
    const intent = makeIntent('alice2@two.com');
    const result = finalizeSignup({ intentId: intent.id, username: 'alice' });
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.error.kind).toBe('username-taken');
    // Intent stays put so the user can pick a different name without
    // re-requesting a magic link.
    expect(findSignupIntent(intent.id)?.id).toBe(intent.id);
  });

  it('rejects an unknown / expired intent', () => {
    const result = finalizeSignup({ intentId: 'does-not-exist', username: 'alice' });
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.error.kind).toBe('invalid-intent');
  });
});

describe('updateUsername', () => {
  beforeEach(() => wipeDb());
  afterEach(() => wipeDb());

  function user(username: string) {
    return createUser({
      provider: 'magic-link',
      providerSub: `${username}@ex.com`,
      email: `${username}@ex.com`,
      username,
    });
  }

  it('changes the name and stamps usernameChangedAt', () => {
    const u = user('alice');
    const before = Date.now();
    const result = updateUsername(u.id, 'alicenew');
    if (!result.ok) throw new Error(`expected ok, got ${result.error.kind}`);
    expect(result.user.username).toBe('alicenew');
    expect(result.user.usernameChangedAt).not.toBeNull();
    expect(result.user.usernameChangedAt!).toBeGreaterThanOrEqual(before);
    expect(findUserById(u.id)?.username).toBe('alicenew');
    // Old name is now free.
    expect(findUserByUsername('alice')).toBeNull();
  });

  it('treats a no-op same-name (case-insensitive) as success without bumping the timer', () => {
    const u = user('alice');
    const result = updateUsername(u.id, 'ALICE');
    if (!result.ok) throw new Error('expected ok');
    expect(result.user.usernameChangedAt).toBeNull();
  });

  it('rejects an invalid username', () => {
    const u = user('alice');
    const result = updateUsername(u.id, 'a!');
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.error.kind).toBe('invalid');
  });

  it('rejects a name already taken by someone else', () => {
    user('alice');
    const bob = user('bob');
    const result = updateUsername(bob.id, 'alice');
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.error.kind).toBe('taken');
  });

  it('enforces the 60-day cooldown between voluntary changes', () => {
    const u = user('alice');
    const first = updateUsername(u.id, 'alice2');
    expect(first.ok).toBe(true);

    const second = updateUsername(u.id, 'alice3');
    expect(second.ok).toBe(false);
    if (!second.ok) {
      expect(second.error.kind).toBe('cooldown');
      if (second.error.kind === 'cooldown') {
        expect(second.error.nextChangeAt).toBeGreaterThan(Date.now());
      }
    }
  });

  it('lets the user change again after the cooldown elapses', () => {
    const u = user('alice');
    const first = updateUsername(u.id, 'alice2');
    expect(first.ok).toBe(true);
    // Backdate the change to outside the cooldown window.
    db.prepare(`UPDATE users SET username_changed_at = ? WHERE id = ?`).run(
      Date.now() - USERNAME_CHANGE_COOLDOWN_MS - 1_000,
      u.id,
    );
    const second = updateUsername(u.id, 'alice3');
    expect(second.ok).toBe(true);
    if (second.ok) expect(second.user.username).toBe('alice3');
  });
});
