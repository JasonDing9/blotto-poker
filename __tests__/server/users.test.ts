import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import {
  consumeMagicLink,
  createMagicLink,
  createSession,
  createUser,
  deleteSession,
  findUserByProvider,
  findUserById,
  findUserByUsername,
  gcAuth,
  getUserBySessionId,
} from '../../server/users.ts';
import { db } from '../../server/db.ts';

// Between tests we reset the tables so state doesn't leak. `ratings` has a
// foreign key on `users`, so the order matters — delete the children first.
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

describe('users module (in-memory SQLite)', () => {
  beforeEach(() => wipeDb());
  afterEach(() => wipeDb());

  describe('createUser / lookups', () => {
    it('creates a user with a default Glicko rating row and null usernameChangedAt', () => {
      const u = createUser({
        provider: 'magic-link',
        providerSub: 'alice@example.com',
        email: 'alice@example.com',
        username: 'alice',
      });
      expect(u.id).toMatch(/^[a-z0-9]{16}$/);
      expect(u.username).toBe('alice');
      expect(u.usernameChangedAt).toBeNull();
      // Rating seeded to 1500 / 350 / 0.06 / 0 games
      const rating = db
        .prepare(`SELECT rating, rd, volatility, games_played FROM ratings WHERE user_id = ?`)
        .get(u.id) as {
        rating: number;
        rd: number;
        volatility: number;
        games_played: number;
      };
      expect(rating).toEqual({
        rating: 1500,
        rd: 350,
        volatility: 0.06,
        games_played: 0,
      });
    });

    it('is lookupable by id, username, and (provider, providerSub)', () => {
      const u = createUser({
        provider: 'magic-link',
        providerSub: 'bob@example.com',
        email: 'bob@example.com',
        username: 'bob',
      });
      expect(findUserById(u.id)?.id).toBe(u.id);
      expect(findUserByUsername('bob')?.id).toBe(u.id);
      // Lookup is case-insensitive for username.
      expect(findUserByUsername('BOB')?.id).toBe(u.id);
      expect(findUserByProvider('magic-link', 'bob@example.com')?.id).toBe(u.id);
    });

    it('rejects a duplicate username at the SQL layer', () => {
      createUser({ provider: 'magic-link', providerSub: 'a@one.com', email: 'alice@one.com', username: 'alice' });
      // Caller is expected to pre-flight uniqueness; here we just confirm the
      // unique index does the right thing if they don't.
      expect(() =>
        createUser({
          provider: 'magic-link',
          providerSub: 'a@two.com',
          email: 'alice@two.com',
          username: 'alice',
        }),
      ).toThrow();
    });
  });

  describe('sessions', () => {
    it('createSession → getUserBySessionId round-trips the user', () => {
      const u = createUser({ provider: 'magic-link', providerSub: 'c@ex.com', email: 'c@ex.com', username: 'cathy' });
      const s = createSession(u.id, { userAgent: 'vitest', ip: '127.0.0.1' });
      const found = getUserBySessionId(s.id);
      expect(found?.id).toBe(u.id);
    });

    it('deleteSession invalidates the cookie immediately', () => {
      const u = createUser({ provider: 'magic-link', providerSub: 'd@ex.com', email: 'd@ex.com', username: 'doug' });
      const s = createSession(u.id);
      deleteSession(s.id);
      expect(getUserBySessionId(s.id)).toBeNull();
    });

    it('treats an expired session as not-logged-in without needing an explicit GC', () => {
      const u = createUser({ provider: 'magic-link', providerSub: 'e@ex.com', email: 'e@ex.com', username: 'erin' });
      const s = createSession(u.id);
      // Force expiry by editing the row — cheaper than faking time.
      db.prepare(`UPDATE sessions SET expires_at = ? WHERE id = ?`).run(Date.now() - 1_000, s.id);
      expect(getUserBySessionId(s.id)).toBeNull();
    });
  });

  describe('magic links', () => {
    it('round-trips create → consume → email', () => {
      const { token } = createMagicLink('f@ex.com', '::1');
      expect(consumeMagicLink(token)).toBe('f@ex.com');
    });

    it('is single-use: a second consume returns null', () => {
      const { token } = createMagicLink('g@ex.com');
      expect(consumeMagicLink(token)).toBe('g@ex.com');
      expect(consumeMagicLink(token)).toBeNull();
    });

    it('returns null for an expired token', () => {
      const { token } = createMagicLink('h@ex.com');
      db.prepare(`UPDATE magic_links SET expires_at = ? WHERE token = ?`).run(Date.now() - 1, token);
      expect(consumeMagicLink(token)).toBeNull();
    });

    it('returns null for a completely bogus token', () => {
      expect(consumeMagicLink('does-not-exist')).toBeNull();
    });

    it('normalises emails to lowercase on store', () => {
      const { token } = createMagicLink('MixedCase@Example.COM');
      expect(consumeMagicLink(token)).toBe('mixedcase@example.com');
    });
  });

  describe('gcAuth', () => {
    it('removes expired sessions, burned/expired magic links, and stale signup intents', () => {
      const u = createUser({ provider: 'magic-link', providerSub: 'i@ex.com', email: 'i@ex.com', username: 'ivy' });
      const liveSession = createSession(u.id);
      const deadSession = createSession(u.id);
      db.prepare(`UPDATE sessions SET expires_at = ? WHERE id = ?`).run(Date.now() - 1, deadSession.id);

      const { token: liveToken } = createMagicLink('j@ex.com');
      const { token: burnedToken } = createMagicLink('j@ex.com');
      consumeMagicLink(burnedToken);

      // Stale signup intent — should be GC'd.
      db.prepare(
        `INSERT INTO signup_intents (id, email, provider, provider_sub, created_at, expires_at)
         VALUES (?, ?, ?, ?, ?, ?)`,
      ).run('stale-intent', 'k@ex.com', 'magic-link', 'k@ex.com', Date.now() - 5_000, Date.now() - 1);

      gcAuth();

      // Live session still here.
      expect(getUserBySessionId(liveSession.id)?.id).toBe(u.id);
      // Dead one gone.
      expect(
        db.prepare(`SELECT id FROM sessions WHERE id = ?`).get(deadSession.id),
      ).toBeUndefined();
      // Burned magic link removed; live token still usable.
      expect(
        db.prepare(`SELECT token FROM magic_links WHERE token = ?`).get(burnedToken),
      ).toBeUndefined();
      expect(consumeMagicLink(liveToken)).toBe('j@ex.com');
      // Stale signup intent gone.
      expect(
        db.prepare(`SELECT id FROM signup_intents WHERE id = ?`).get('stale-intent'),
      ).toBeUndefined();
    });
  });
});
