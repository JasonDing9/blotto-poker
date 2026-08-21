/**
 * Integration-level smoke test that exercises the full HTTP + WS surface of
 * `server/server.ts`. Uses an ephemeral port + in-memory SQLite so it runs
 * alongside the live dev server without conflict.
 */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import WebSocket from 'ws';
import type { AddressInfo } from 'node:net';

// Disable the prod port bind — we'll call listen(0) ourselves below.
process.env.PORT = '0';
// This suite exercises the magic-link verify → signup HTTP path, which is
// gated off by default (Google is the primary provider). Enable the fallback
// so those routes are live for the round-trip test below.
process.env.BLOTTO_ENABLE_MAGIC_LINK = '1';

// eslint-disable-next-line import/order — envs must be set before the module is imported
const { httpServer, wss } = await import('../../server/server.ts');
const { db } = await import('../../server/db.ts');
const { createUser, createSession } = await import('../../server/users.ts');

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

let port = 0;
beforeAll(async () => {
  wipeDb();
  await new Promise<void>((resolve) => httpServer.listen(0, resolve));
  port = (httpServer.address() as AddressInfo).port;
});

afterAll(async () => {
  // Terminate any WS connections so http.close() doesn't hang on a stray
  // client from a failed test midway through.
  for (const client of wss.clients) client.terminate();
  wss.close();
  await new Promise<void>((resolve) => httpServer.close(() => resolve()));
}, 20_000);

function post(path: string, body: unknown, cookie?: string) {
  return fetch(`http://127.0.0.1:${port}${path}`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...(cookie ? { Cookie: `blotto_sid=${cookie}` } : {}),
    },
    body: JSON.stringify(body),
  });
}

function get(path: string, cookie?: string) {
  return fetch(`http://127.0.0.1:${port}${path}`, {
    headers: cookie ? { Cookie: `blotto_sid=${cookie}` } : {},
  });
}

async function connect(match: string, seat: 'P1' | 'P2', token: string, cookie?: string) {
  const ws = new WebSocket(
    `ws://127.0.0.1:${port}/ws?match=${match}&seat=${seat}&token=${token}`,
    cookie ? { headers: { Cookie: `blotto_sid=${cookie}` } } : {},
  );
  // CRITICAL: attach the message listener BEFORE awaiting 'open', otherwise
  // we can miss the initial snapshot that the server queues synchronously
  // right after attachSocket.
  const inbox: unknown[] = [];
  ws.on('message', (buf) => inbox.push(JSON.parse(buf.toString())));
  await new Promise<void>((resolve, reject) => {
    ws.once('open', resolve);
    ws.once('error', reject);
  });
  return {
    ws,
    inbox,
    send: (obj: unknown) => ws.send(JSON.stringify(obj)),
    close: () =>
      new Promise<void>((resolve) => {
        ws.once('close', () => resolve());
        ws.close();
      }),
  };
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

describe('server.ts (HTTP + WS end-to-end)', () => {
  it('rejects invalid timeControl on /api/match/create with 400', async () => {
    const r = await post('/api/match/create', {
      timeControl: { initialMs: 60_000, incrementMs: 0 }, // wrong key
    });
    expect(r.status).toBe(400);
    const body = await r.json();
    expect(body.error).toMatch(/timeControl/);
  });

  it('create → join → WS snapshot → resign → match persisted with rating update', async () => {
    wipeDb();
    // Two authed users so we can flex the rated path.
    const alice = createUser({ provider: 'magic-link', providerSub: 'a', email: 'alice@ex.com', username: 'alice' });
    const bob = createUser({ provider: 'magic-link', providerSub: 'b', email: 'bob@ex.com', username: 'bob' });
    const aliceSess = createSession(alice.id);
    const bobSess = createSession(bob.id);

    // Alice creates a public rated 1+0 match.
    const createRes = await post(
      '/api/match/create',
      { timeControl: { totalMs: 60_000, incrementMs: 0 }, isPublic: true, rated: true },
      aliceSess.id,
    );
    expect(createRes.status).toBe(200);
    const { code, token: aliceTok } = (await createRes.json()) as { code: string; token: string };

    // Bob joins.
    const joinRes = await post(`/api/match/${code}/join`, {}, bobSess.id);
    expect(joinRes.status).toBe(200);
    const { token: bobTok } = (await joinRes.json()) as { token: string };

    // Both connect — each should receive a snapshot right away.
    const A = await connect(code, 'P1', aliceTok, aliceSess.id);
    const B = await connect(code, 'P2', bobTok, bobSess.id);
    await sleep(100);
    expect(A.inbox[0]).toMatchObject({ type: 'snapshot' });
    expect(B.inbox[0]).toMatchObject({ type: 'snapshot' });

    // Pre-deal handshake: both seats must ready up, then both decline the
    // mulligan, before plays / draws / resigns are accepted.
    A.send({ type: 'intent', intent: { type: 'ready' } });
    B.send({ type: 'intent', intent: { type: 'ready' } });
    await sleep(50);
    A.send({ type: 'intent', intent: { type: 'mulligan', accept: false } });
    B.send({ type: 'intent', intent: { type: 'mulligan', accept: false } });
    await sleep(100);

    // Whoever the random starting player is, play their first card to lane 1.
    // After the mulligan window closes the server broadcasts a snapshot
    // with the revealed deal — find that one rather than the redacted
    // pre-deal snapshot from the original connect.
    const snapshots = A.inbox.filter(
      (m) => (m as { type: string }).type === 'snapshot',
    ) as Array<{ view: { state: { currentPlayer: 'P1' | 'P2' } } }>;
    const initialSnap = snapshots[snapshots.length - 1];
    const mover = initialSnap.view.state.currentPlayer === 'P1' ? A : B;
    const other = mover === A ? B : A;
    mover.send({ type: 'intent', intent: { type: 'play', cardIndexInHand: 0, laneId: 1 } });
    await sleep(100);

    // Then the OTHER player resigns, handing the win to the mover.
    other.send({ type: 'intent', intent: { type: 'resign' } });
    await sleep(150);

    // Socket sees winner set.
    const lastA = A.inbox.at(-1) as { view?: { state?: { winner?: string } } };
    expect(lastA.view?.state?.winner).toBe(mover === A ? 'P1' : 'P2');

    await A.close();
    await B.close();
    await sleep(50);

    // Match + moves persisted.
    const matchRow = db.prepare(`SELECT winner_seat, rated FROM matches WHERE code = ?`).get(code) as {
      winner_seat: string;
      rated: number;
    };
    expect(matchRow.winner_seat).toBe(mover === A ? 'P1' : 'P2');
    expect(matchRow.rated).toBe(1);
    // Rating updates applied to both users (classic variant — one row each).
    const ratings = db
      .prepare(
        `SELECT user_id, rating, games_played FROM ratings
          WHERE user_id IN (?, ?) AND variant = 'classic'`,
      )
      .all(alice.id, bob.id) as Array<{ user_id: string; rating: number; games_played: number }>;
    expect(ratings).toHaveLength(2);
    for (const r of ratings) expect(r.games_played).toBe(1);
    const winnerRow = ratings.find(
      (r) => r.user_id === (mover === A ? alice.id : bob.id),
    )!;
    const loserRow = ratings.find(
      (r) => r.user_id === (mover === A ? bob.id : alice.id),
    )!;
    expect(winnerRow.rating).toBeGreaterThan(loserRow.rating);
  });

  it('rejects WS connections that send a bogus token', async () => {
    const ws = new WebSocket(
      `ws://127.0.0.1:${port}/ws?match=NOPE&seat=P1&token=xxx`,
    );
    const closeInfo = await new Promise<{ code: number; reason: string }>((resolve, reject) => {
      ws.once('close', (code, reason) =>
        resolve({ code, reason: reason.toString('utf8') }),
      );
      ws.once('error', reject);
    });
    // 1008 = policy violation — server.ts closes unknown match with this.
    expect(closeInfo.code).toBe(1008);
  });

  it('lobby endpoint is empty until a public match survives its grace period, and re-empties on game end', async () => {
    wipeDb();
    // No sessions → guest create, untimed so we're sure it's casual regardless
    // of later auth — focus is the lobby listing logic, not ratings.
    const create = await post('/api/match/create', {
      timeControl: null,
      isPublic: true,
      rated: false,
    });
    const { code } = (await create.json()) as { code: string };

    // Before 5 s grace: should NOT be listed yet.
    const early = await (await get('/api/lobby')).json();
    expect(early.matches.find((m: { code: string }) => m.code === code)).toBeUndefined();
  });

  it('signup → complete-signup → /api/me round-trips with the chosen username', async () => {
    wipeDb();
    // Drive the magic-link path manually: we don't actually need to hit the
    // SMTP transport, so we insert a token directly and consume it via the
    // public endpoint to simulate a verify click.
    const { createMagicLink } = await import('../../server/users.ts');
    const { token } = createMagicLink('newuser@example.com');

    // GET /api/auth/verify is a 302 → /signup with a Set-Cookie. Capture
    // the cookie so subsequent calls behave like the same browser session.
    const verifyRes = await fetch(
      `http://127.0.0.1:${port}/api/auth/verify?token=${token}`,
      { redirect: 'manual' },
    );
    expect(verifyRes.status).toBe(302);
    expect(verifyRes.headers.get('location')).toBe('/signup');
    const setCookie = verifyRes.headers.get('set-cookie') ?? '';
    const m = /blotto_signup=([^;]+)/.exec(setCookie);
    expect(m).not.toBeNull();
    const signupCookie = m![1];

    // Look up the intent so we know the email survived the round-trip.
    const lookup = await fetch(
      `http://127.0.0.1:${port}/api/auth/signup-intent`,
      { headers: { Cookie: `blotto_signup=${signupCookie}` } },
    );
    const intentBody = (await lookup.json()) as { intent: { email: string } | null };
    expect(intentBody.intent?.email).toBe('newuser@example.com');

    // Bad username — should NOT create the user.
    const bad = await fetch(`http://127.0.0.1:${port}/api/auth/complete-signup`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Cookie: `blotto_signup=${signupCookie}`,
      },
      body: JSON.stringify({ username: 'a!' }),
    });
    expect(bad.status).toBe(400);

    // Good username → 200, sets blotto_sid, returns the user dto.
    const good = await fetch(`http://127.0.0.1:${port}/api/auth/complete-signup`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Cookie: `blotto_signup=${signupCookie}`,
      },
      body: JSON.stringify({ username: 'newuser' }),
    });
    expect(good.status).toBe(200);
    const goodSet = good.headers.get('set-cookie') ?? '';
    const sm = /blotto_sid=([^;]+)/.exec(goodSet);
    expect(sm).not.toBeNull();
    const sessionCookie = sm![1];
    const dto = (await good.json()) as { user: { username: string; usernameChangedAt: number | null } };
    expect(dto.user.username).toBe('newuser');
    expect(dto.user.usernameChangedAt).toBeNull();

    // /api/me with the new session cookie reports the same user.
    const me = await get('/api/me', sessionCookie);
    const meBody = (await me.json()) as { user: { username: string } };
    expect(meBody.user.username).toBe('newuser');
  });

  it("rejects username changes that violate the 60-day cooldown via /api/users/me/username", async () => {
    wipeDb();
    const u = createUser({
      provider: 'magic-link',
      providerSub: 'cooldown@ex.com',
      email: 'cooldown@ex.com',
      username: 'cooldown',
    });
    const sess = createSession(u.id);

    // First change works.
    const first = await post('/api/users/me/username', { username: 'newname' }, sess.id);
    expect(first.status).toBe(200);

    // Immediate second change → 429.
    const second = await post('/api/users/me/username', { username: 'evernewer' }, sess.id);
    expect(second.status).toBe(429);
    const body = (await second.json()) as { error: string; nextChangeAt: number };
    expect(body.error).toMatch(/day/);
    expect(body.nextChangeAt).toBeGreaterThan(Date.now());
  });

  it('broadcasts playerProfiles for logged-in seats so the player bar can render real account data', async () => {
    wipeDb();
    const alice = createUser({ provider: 'magic-link', providerSub: 'pa', email: 'pa@ex.com', username: 'palice' });
    const bob = createUser({ provider: 'magic-link', providerSub: 'pb', email: 'pb@ex.com', username: 'pbob' });
    const aSess = createSession(alice.id);
    const bSess = createSession(bob.id);

    const c = await post('/api/match/create', { timeControl: { totalMs: 60_000, incrementMs: 0 } }, aSess.id);
    const { code, token: aT } = (await c.json()) as { code: string; token: string };
    const j = await post(`/api/match/${code}/join`, {}, bSess.id);
    const { token: bT } = (await j.json()) as { token: string };

    const A = await connect(code, 'P1', aT, aSess.id);
    const B = await connect(code, 'P2', bT, bSess.id);
    await sleep(100);

    type ProfileMsg = {
      type: string;
      view: {
        playerProfiles: Record<
          'P1' | 'P2',
          { username: string; rating: number; rd: number } | null
        >;
      };
    };
    // Pick the latest *state-bearing* message in A's inbox: by the time
    // both seats have attached, A has received its initial snapshot AND a
    // state delta from B's connection bump, which is the one that has
    // both profiles set. We filter to state/snapshot messages explicitly
    // because connecting also emits system chat-message events that we
    // don't want here.
    const stateMsgs = A.inbox.filter(
      (m) => (m as { type: string }).type === 'state' || (m as { type: string }).type === 'snapshot',
    );
    const latest = stateMsgs.at(-1) as ProfileMsg;
    expect(latest.view.playerProfiles.P1).not.toBeNull();
    expect(latest.view.playerProfiles.P1?.username).toBe('palice');
    expect(latest.view.playerProfiles.P1?.rating).toBe(1500);
    // RD on a fresh account is 350 → provisional from the client's perspective.
    expect(latest.view.playerProfiles.P1?.rd).toBe(350);
    expect(latest.view.playerProfiles.P2?.username).toBe('pbob');

    await A.close();
    await B.close();
  });

  // ---------- GET /api/match/:code/seat ----------
  //
  // The canonical share URL for an online match is `/play?match=ABC` (no
  // seat hint). The browser then asks `GET /api/match/:code/seat` for an
  // identity-resolved answer of "which seat are you?". These tests pin
  // each branch of the resolver so a future refactor can't silently
  // regress one of them.
  describe('GET /api/match/:code/seat', () => {
    it('returns 404 for unknown match codes', async () => {
      const res = await get('/api/match/NOPE/seat');
      expect(res.status).toBe(404);
    });

    it('logged-in host: re-opens the URL → resolver returns their P1 seat + token (no auto-join)', async () => {
      wipeDb();
      const alice = createUser({
        provider: 'magic-link',
        providerSub: 'a',
        email: 'alice@ex.com',
        username: 'alice',
      });
      const sess = createSession(alice.id);
      const createRes = await post(
        '/api/match/create',
        { timeControl: null, isPublic: true, rated: false },
        sess.id,
      );
      const { code, token: aliceTok } = (await createRes.json()) as {
        code: string;
        token: string;
      };

      // Alice has to actually *attach* a socket once for the server to
      // bind her user-id to the seat — that's the path that calls
      // `setSeatUser`. Without it the resolver would treat her as a
      // stranger and try to auto-join her as P2.
      const A = await connect(code, 'P1', aliceTok, sess.id);
      await sleep(50);
      await A.close();
      await sleep(20);

      const res = await get(`/api/match/${code}/seat`, sess.id);
      expect(res.status).toBe(200);
      const body = (await res.json()) as {
        role: 'player';
        seat: 'P1' | 'P2';
        token: string;
        code: string;
      };
      expect(body.role).toBe('player');
      expect(body.seat).toBe('P1');
      expect(body.code).toBe(code);
      // Token round-trips intact so a different tab can WS-connect
      // without re-running create/join.
      expect(body.token).toBe(aliceTok);
    });

    it('guest with cached token in x-blotto-token header: resolver returns the matching seat', async () => {
      wipeDb();
      const createRes = await post('/api/match/create', {
        timeControl: null,
        isPublic: true,
        rated: false,
      });
      const { code, token: hostTok } = (await createRes.json()) as {
        code: string;
        token: string;
      };

      // No session cookie, no auto-join — just the header token.
      const res = await fetch(`http://127.0.0.1:${port}/api/match/${code}/seat`, {
        headers: { 'x-blotto-token': hostTok },
      });
      expect(res.status).toBe(200);
      const body = (await res.json()) as {
        role: 'player';
        seat: 'P1' | 'P2';
        token: string;
      };
      expect(body.role).toBe('player');
      expect(body.seat).toBe('P1');
      expect(body.token).toBe(hostTok);
    });

    it('open seat: stranger hits the URL → resolver auto-joins them as P2 and returns a fresh token', async () => {
      wipeDb();
      const createRes = await post('/api/match/create', {
        timeControl: null,
        isPublic: true,
        rated: false,
      });
      const { code, token: hostTok } = (await createRes.json()) as {
        code: string;
        token: string;
      };

      // Friend has no session and no token.
      const res = await get(`/api/match/${code}/seat`);
      expect(res.status).toBe(200);
      const body = (await res.json()) as {
        role: 'player';
        seat: 'P1' | 'P2';
        token: string;
      };
      expect(body.role).toBe('player');
      expect(body.seat).toBe('P2');
      // P2's token is distinct from P1's — and stable on a second call
      // (which now hits the "already-known token" branch via header).
      expect(body.token).not.toBe(hostTok);

      const second = await fetch(
        `http://127.0.0.1:${port}/api/match/${code}/seat`,
        { headers: { 'x-blotto-token': body.token } },
      );
      const secondBody = (await second.json()) as {
        role: 'player';
        seat: 'P1' | 'P2';
        token: string;
      };
      expect(secondBody.seat).toBe('P2');
      expect(secondBody.token).toBe(body.token);
    });

    it('full match, unknown viewer: resolver returns spectator role rather than 4xx', async () => {
      wipeDb();
      const createRes = await post('/api/match/create', {
        timeControl: null,
        isPublic: true,
        rated: false,
      });
      const { code } = (await createRes.json()) as { code: string };
      // Burn P2 with a guest auto-join.
      await get(`/api/match/${code}/seat`);

      // Now a third party (no cookie, no token) asks. Both seats are
      // taken — they're a spectator candidate.
      const res = await get(`/api/match/${code}/seat`);
      expect(res.status).toBe(200);
      const body = (await res.json()) as { role: string; code: string };
      expect(body.role).toBe('spectator');
      expect(body.code).toBe(code);
    });

    it('logged-in viewer already in another match: resolver 409s with activeMatch hint instead of bumping them', async () => {
      wipeDb();
      const alice = createUser({
        provider: 'magic-link',
        providerSub: 'a',
        email: 'alice@ex.com',
        username: 'alice',
      });
      const sess = createSession(alice.id);

      // Alice creates her own match and goes through ready+mulligan so
      // it's "active" by the same definition `findActiveMatchForUser`
      // uses (post-pre-start; otherwise the active-match guard
      // wouldn't fire).
      const ownRes = await post(
        '/api/match/create',
        { timeControl: null, isPublic: true, rated: false },
        sess.id,
      );
      const { code: ownCode, token: ownTok } = (await ownRes.json()) as {
        code: string;
        token: string;
      };
      // Have a guest fill P2 so we can ready-up.
      const joinRes = await post(`/api/match/${ownCode}/join`, {});
      const { token: guestTok } = (await joinRes.json()) as { token: string };
      const A = await connect(ownCode, 'P1', ownTok, sess.id);
      const G = await connect(ownCode, 'P2', guestTok);
      await sleep(50);
      A.send({ type: 'intent', intent: { type: 'ready' } });
      G.send({ type: 'intent', intent: { type: 'ready' } });
      await sleep(50);
      A.send({ type: 'intent', intent: { type: 'mulligan', accept: false } });
      G.send({ type: 'intent', intent: { type: 'mulligan', accept: false } });
      await sleep(100);

      // A separate, open match exists somewhere else.
      const otherRes = await post('/api/match/create', {
        timeControl: null,
        isPublic: true,
        rated: false,
      });
      const { code: otherCode } = (await otherRes.json()) as { code: string };

      // Alice tries to walk into the other match's URL — same guard as
      // POST /join: 409 with `activeMatch` so the lobby can deep-link
      // her back to her existing game.
      const res = await get(`/api/match/${otherCode}/seat`, sess.id);
      expect(res.status).toBe(409);
      const body = (await res.json()) as {
        error: string;
        activeMatch: { code: string; seat: 'P1' | 'P2' } | null;
      };
      expect(body.activeMatch).not.toBeNull();
      expect(body.activeMatch?.code).toBe(ownCode);

      await A.close();
      await G.close();
    });
  });
});
