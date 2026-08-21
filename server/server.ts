import { createServer, type IncomingMessage, type ServerResponse } from 'node:http';
import { createReadStream, statSync } from 'node:fs';
import { stat } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { customAlphabet } from 'nanoid';
import { WebSocketServer, type WebSocket } from 'ws';
import { Match, validateTimeControl } from './match.ts';
import {
  clientIp,
  makeKeyedRateLimit,
  makeRateLimit,
} from './rate-limit.ts';
import { closeDb } from './db.ts';
import {
  handleAuthRequest,
  getSessionIdFromRequest,
  logMagicLinkMode,
} from './auth.ts';
import {
  findUserByUsername,
  gcAuth,
  getPublicProfile,
  getUserBySessionId,
} from './users.ts';
import { loadMatchById, recentMatchesForUser, recordFinishedMatch } from './matches-db.ts';
import { getLeaderboard } from './leaderboard.ts';
import { db } from './db.ts';
import {
  DEFAULT_SERVER_PORT,
  LOBBY_LISTING_GRACE_MS,
  isPlayerId,
  type ClientMsg,
  type CreateMatchRequest,
  type CreateMatchResponse,
  type JoinMatchResponse,
  type LobbyServerMsg,
  type LobbySummary,
  type ResolveSeatResponse,
  type ServerMsg,
} from '../protocol/types.ts';
import type { GameVariant, PlayerId } from '../game/types.ts';

const PORT = Number(process.env.PORT ?? DEFAULT_SERVER_PORT);

// In production we co-locate the Vite-built static bundle with the API +
// WS server on a single origin. `STATIC_DIR` can be overridden, but by
// default we look for `../dist` relative to this file, which is where
// `npm run build` writes the bundle. If the directory isn't present
// (dev mode — Vite serves the client separately) static serving is just
// skipped and unknown routes fall through to a 404 the way they always
// did.
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const STATIC_DIR = process.env.STATIC_DIR
  ? path.resolve(process.env.STATIC_DIR)
  : path.resolve(__dirname, '../dist');
const INDEX_HTML = path.join(STATIC_DIR, 'index.html');
const STATIC_ENABLED = (() => {
  try {
    return statSync(INDEX_HTML).isFile();
  } catch {
    return false;
  }
})();

// Match codes use a Crockford-ish alphabet (no 0/1/I/O) so they are easy
// to read aloud and type on a phone.
const newMatchCode = customAlphabet('23456789ABCDEFGHJKLMNPQRSTUVWXYZ', 5);
const newMatchId = customAlphabet('abcdefghijklmnopqrstuvwxyz0123456789', 16);
const newToken = customAlphabet('abcdefghijklmnopqrstuvwxyz0123456789', 32);

const matchesByCode = new Map<string, Match>();

// ---------- Lobby listing ----------
//
// Public matches appear in `GET /api/lobby` and are pushed live over
// `/ws/lobby`. A newly-created public match is held out of the list for
// `LOBBY_LISTING_GRACE_MS` so the host has a window to share the code
// privately before strangers start poking it.
const listedCodes = new Set<string>();
/** Pending "list me in N ms" timers, keyed by match code so a quick
 *  create→abort→recreate cycle doesn't leak a timer. */
const pendingListingTimers = new Map<string, ReturnType<typeof setTimeout>>();
/** Active `/ws/lobby` subscribers. Listed-match deltas are pushed to them
 *  on every state change. */
const lobbySubscribers = new Set<WebSocket>();

/** Clamp a client-supplied guest display tag to something safe for the lobby
 *  (short, no control chars). Returns null for anything unusable. */
function sanitizeGuestName(raw: unknown): string | null {
  if (typeof raw !== 'string') return null;
  const cleaned = raw.replace(/[^\w -]/g, '').trim().slice(0, 20);
  return cleaned.length > 0 ? cleaned : null;
}

function matchSummary(match: Match): LobbySummary {
  // P1 is always the match host (the player who clicked "Create"). For
  // logged-in hosts we surface their public profile so challengers can
  // see who/whom they're up against in the listing — matches the trust
  // model on bigger card sites where you can spot a known account before
  // committing. Guest hosts get `null` and the lobby falls back to a
  // generic placeholder.
  const hostUserId = match.getSeatUser('P1');
  let host: LobbySummary['host'] = null;
  if (hostUserId) {
    const profile = getPublicProfile(hostUserId);
    if (profile) {
      // Surface the host's rating for THIS seek's variant.
      const vr = profile.ratings[match.variant];
      host = {
        userId: hostUserId,
        username: profile.username,
        rating: Math.round(vr.rating),
        provisional: vr.rd > 110,
      };
    }
  }
  return {
    code: match.code,
    timeControl: match.getTimeControl(),
    createdAt: match.createdAt,
    // Show the host's INTENT: isRated() can't be true until P2 joins, so an
    // open rated seek would otherwise always read "casual".
    rated: match.wouldBeRated(),
    variant: match.variant,
    host,
    hostGuestName: hostUserId ? null : match.getHostGuestName(),
  };
}

function publicMatchSummaries(): LobbySummary[] {
  const out: LobbySummary[] = [];
  for (const code of listedCodes) {
    const match = matchesByCode.get(code);
    if (match && match.isOpenForJoin()) out.push(matchSummary(match));
  }
  return out;
}

function broadcastLobby(msg: LobbyServerMsg) {
  const payload = JSON.stringify(msg);
  for (const ws of lobbySubscribers) {
    if (ws.readyState === ws.OPEN) ws.send(payload);
  }
}

/** Schedule a public match's lobby debut after its grace period. Called
 *  once at create time; no-ops for invite-only matches. */
function schedulePublicListing(match: Match) {
  if (!match.isPublic) return;
  // Guard: if somehow called twice for the same match (e.g. stale state),
  // reuse the existing timer.
  if (pendingListingTimers.has(match.code)) return;
  const timer = setTimeout(() => {
    pendingListingTimers.delete(match.code);
    if (!matchesByCode.has(match.code)) return;
    if (!match.isOpenForJoin()) return; // P2 already joined in the grace window
    listedCodes.add(match.code);
    broadcastLobby({ type: 'lobby:added', match: matchSummary(match) });
  }, LOBBY_LISTING_GRACE_MS);
  pendingListingTimers.set(match.code, timer);
}

function unlistMatch(code: string) {
  const pending = pendingListingTimers.get(code);
  if (pending) {
    clearTimeout(pending);
    pendingListingTimers.delete(code);
  }
  if (listedCodes.delete(code)) {
    broadcastLobby({ type: 'lobby:removed', code });
  }
}

// ---------- Rate limits ----------
//
// All values are deliberately loose for legit use (a lobby tab refreshing or
// a frantic-clicker won't hit them) but tight enough that brute-force code
// guessing or socket-spam flooding fails within seconds.
const createMatchLimit = makeKeyedRateLimit(10, 60_000); // 10 new matches / min / IP
const joinMatchLimit = makeKeyedRateLimit(20, 60_000); // 20 join attempts / min / IP
const wsConnectLimit = makeKeyedRateLimit(30, 60_000); // 30 socket opens / min / IP
/** Max `intent` messages per socket per 2 seconds. A normal turn fires 2–3
 *  (select/play/draw) so 40 leaves a 10× headroom for any UI spam. */
const INTENT_LIMIT_PER_WINDOW = 40;
const INTENT_WINDOW_MS = 2_000;

const httpServer = createServer((req, res) => {
  handleHttp(req, res).catch((err) => {
    console.error('[blotto-server] unhandled request error', err);
    if (!res.headersSent) json(res, 500, { error: 'Internal error' });
  });
});

async function handleHttp(req: IncomingMessage, res: ServerResponse) {
  withCors(res);
  if (req.method === 'OPTIONS') {
    res.writeHead(204);
    res.end();
    return;
  }
  const url = new URL(req.url ?? '/', `http://localhost:${PORT}`);

  if (req.method === 'GET' && url.pathname === '/api/health') {
    return json(res, 200, { ok: true, matches: matchesByCode.size });
  }

  // Auth endpoints live under `/api/auth/*` and `/api/me`. Handler returns
  // true if it served the request so we can bail out cleanly.
  if (await handleAuthRequest(req, res, url, clientIp(req))) return;

  if (req.method === 'GET' && url.pathname === '/api/lobby') {
    return json(res, 200, { matches: publicMatchSummaries() });
  }

  if (req.method === 'GET' && url.pathname === '/api/leaderboard') {
    const variant: GameVariant =
      url.searchParams.get('variant') === 'category-registry'
        ? 'category-registry'
        : 'classic';
    const page = Number(url.searchParams.get('page') ?? '0');
    const sid = getSessionIdFromRequest(req);
    const viewer = sid ? getUserBySessionId(sid) : null;
    return json(res, 200, getLeaderboard(variant, page, viewer?.id ?? null));
  }

  const profileMatch = url.pathname.match(/^\/api\/users\/([^/]+)$/);
  if (req.method === 'GET' && profileMatch) {
    return handleUserProfile(res, decodeURIComponent(profileMatch[1]));
  }

  // Replay endpoint. Public read (no auth gate) so a shareable link
  // works without authoring a session — same UX as chess.com / lichess
  // game pages. The `id` is the random 20-char nanoid the matches table
  // assigns at game-end, so guessing a valid id is computationally
  // infeasible.
  const replayMatch = url.pathname.match(/^\/api\/matches\/([a-z0-9]{20})$/);
  if (req.method === 'GET' && replayMatch) {
    const replay = loadMatchById(replayMatch[1]);
    if (!replay) return json(res, 404, { error: 'Match not found' });
    return json(res, 200, replay);
  }

  if (req.method === 'POST' && url.pathname === '/api/match/create') {
    const ip = clientIp(req);
    if (!createMatchLimit.check(ip)) {
      return json(res, 429, { error: 'Too many matches created. Try again soon.' });
    }
    return handleCreateMatch(req, res);
  }

  const join = url.pathname.match(/^\/api\/match\/([^/]+)\/join$/);
  if (req.method === 'POST' && join) {
    const ip = clientIp(req);
    if (!joinMatchLimit.check(ip)) {
      return json(res, 429, { error: 'Too many join attempts. Try again soon.' });
    }
    return handleJoinMatch(req, res, decodeURIComponent(join[1]));
  }

  // Identity-resolved seat lookup. Drives the canonical share URL
  // `/play?match=ABC` (no `seat=` in the URL) — the client calls this
  // and the server figures out which seat to hand back based on
  // session identity, an optional client-held token, or open-seat
  // availability. Same rate-limit as /join because the lookup *can*
  // implicitly auto-join the requester as P2 when the seat is open.
  const resolve = url.pathname.match(/^\/api\/match\/([^/]+)\/seat$/);
  if (req.method === 'GET' && resolve) {
    const ip = clientIp(req);
    if (!joinMatchLimit.check(ip)) {
      return json(res, 429, { error: 'Too many join attempts. Try again soon.' });
    }
    return handleResolveSeat(req, res, decodeURIComponent(resolve[1]));
  }

  // Read-only "what match am I currently seated at?" for the lobby's
  // active-match banner. Returns `{active: null}` for guests, anonymous
  // users, and users with nothing in progress; otherwise `{active: {code,
  // seat}}` so the UI can deep-link them back to /play. Pre-start matches
  // are intentionally excluded — those are auto-aborted on next-match
  // attach, so surfacing them as "active" would just confuse the user
  // when the banner disappears the moment they create something else.
  if (req.method === 'GET' && url.pathname === '/api/me/active-match') {
    const sessionId = getSessionIdFromRequest(req);
    const user = sessionId ? getUserBySessionId(sessionId) : null;
    if (!user) return json(res, 200, { active: null });
    const active = findActiveMatchForUser(user.id);
    return json(res, 200, { active });
  }

  if (STATIC_ENABLED && (req.method === 'GET' || req.method === 'HEAD')) {
    return void serveStatic(res, url).catch((err) => {
      console.error('[blotto-server] static serve failed', err);
      if (!res.headersSent) json(res, 500, { error: 'Internal error' });
    });
  }

  json(res, 404, { error: 'Not found' });
}

// Two WS endpoints share one HTTP server via path-based routing:
//   /ws        → the gameplay socket (per-seat, authenticated via token)
//   /ws/lobby  → read-only feed of public open matches
// We do the routing inline in a single WSS handler rather than running
// two `WebSocketServer`s: the `ws` library accepts `path` per-server but
// we want to share the limiter + logging.
const wss = new WebSocketServer({ server: httpServer });

// Custom WS close codes used by the protocol. Stay in the 4000-4999
// "private use" range so they never collide with built-in WS codes.
const CLOSE_SEAT_OCCUPIED = 4001;
const CLOSE_RATE_LIMITED = 4002;
/** WS close code paired with a `match-aborted` broadcast: the match is gone
 *  for good, so the client must navigate home instead of attempting its
 *  normal reconnect-with-backoff loop. */
const CLOSE_MATCH_ABORTED = 4003;

wss.on('connection', (ws, req) => {
  const url = new URL(req.url ?? '/', `http://localhost:${PORT}`);
  const ip = clientIp(req);
  if (!wsConnectLimit.check(ip)) {
    ws.close(CLOSE_RATE_LIMITED, 'Too many connection attempts');
    return;
  }
  if (url.pathname === '/ws/lobby') {
    attachLobbySocket(ws);
    return;
  }
  if (url.pathname !== '/ws') {
    ws.close(1008, 'Unknown endpoint');
    return;
  }
  const code = (url.searchParams.get('match') ?? '').toUpperCase();
  const seat = url.searchParams.get('seat');
  const token = url.searchParams.get('token');

  if (!code || !isPlayerId(seat) || !token) {
    ws.close(1008, 'Missing match/seat/token');
    return;
  }
  const match = matchesByCode.get(code);
  if (!match) {
    ws.close(1008, 'Match not found');
    return;
  }
  if (match.tokens[seat] !== token) {
    ws.close(1008, 'Bad token');
    return;
  }
  // Guest-mode strict seat lock: only one live socket per seat at a time.
  // Reconnects after a clean disconnect work because `setConnected(false)`
  // fires on close, freeing the seat. Stale connections are reaped by the
  // heartbeat below within ~30s, so a network blip won't lock you out for
  // long. Once we have logged-in users we'll loosen this to "same user
  // takes over" rather than "seat is locked".
  if (match.isSeatConnected(seat)) {
    ws.close(CLOSE_SEAT_OCCUPIED, 'Seat in use');
    return;
  }
  // If the browser had an authenticated session, promote the seat from
  // "guest" to the logged-in user. That's the hook rating + match history
  // join on — guests still play (their user id stays null) but their games
  // won't show up in anyone's profile page or affect ratings.
  const sessionId = getSessionIdFromRequest(req);
  const user = sessionId ? getUserBySessionId(sessionId) : null;
  attachSocket(ws, match, seat, user?.id ?? null);
});

// Only auto-bind the port when this file is the script entry-point. Tests
// import the module directly, set `PORT=0`, and call `httpServer.listen`
// themselves so they can pick a free port + wait for the `listening` event
// without racing the module-load side-effects.
const isEntryPoint =
  !!process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href;
if (isEntryPoint) {
  httpServer.listen(PORT, () => {
    console.log(
      `[blotto-server] listening on http://localhost:${PORT}` +
        (STATIC_ENABLED ? ` (serving static from ${STATIC_DIR})` : ''),
    );
    logMagicLinkMode();
  });
}

export { httpServer, wss };

// Periodic sweep of expired sessions + burned/expired magic links. Keeps the
// auth tables small; not performance-critical (runs ~once a minute) and uses
// `unref()` so a shutdown signal doesn't have to wait for the next tick.
const AUTH_GC_INTERVAL_MS = 60_000;
setInterval(() => {
  try {
    gcAuth();
  } catch (err) {
    console.error('[blotto-server] auth GC failed', err);
  }
}, AUTH_GC_INTERVAL_MS).unref();

// Fly (and any decent PaaS) signals shutdown with SIGTERM, then hard-kills
// after the configured grace period. We close the WebSocket server cleanly
// so clients see a close with code 1001 (going away) and reconnect against
// the next instance, rather than hitting a hanging socket.
let shuttingDown = false;
function shutdown(signal: NodeJS.Signals) {
  if (shuttingDown) return;
  shuttingDown = true;
  console.log(`[blotto-server] received ${signal}, shutting down`);
  for (const ws of wss.clients) {
    try {
      ws.close(1001, 'Server shutting down');
    } catch {
      /* ignore */
    }
  }
  wss.close();
  httpServer.close(() => {
    // Flush the SQLite WAL + close the handle so the next deploy doesn't
    // start against a half-closed DB. `closeDb` is safe to call twice so
    // we don't need to coordinate with the safety-net exit below.
    closeDb();
    process.exit(0);
  });
  // Safety net: if something refuses to close (stuck keep-alive), force
  // exit so the platform doesn't have to KILL us.
  setTimeout(() => {
    closeDb();
    process.exit(1);
  }, 10_000).unref();
}
process.on('SIGTERM', shutdown);
process.on('SIGINT', shutdown);

// ---------- HTTP handlers ----------

async function handleCreateMatch(req: IncomingMessage, res: ServerResponse) {
  let body: CreateMatchRequest;
  try {
    const raw = await readBody(req);
    body = raw
      ? (JSON.parse(raw) as CreateMatchRequest)
      : { timeControl: null };
  } catch {
    return json(res, 400, { error: 'Bad JSON' });
  }

  const tcResult = validateTimeControl(body.timeControl);
  if (!tcResult.ok) return json(res, 400, { error: tcResult.error });

  // Single-active-match guard: if the requester is logged in and currently
  // seated at an in-progress match, refuse to spin up another one. This
  // is the post-pre-deal counterpart to `abortPreStartMatchesForUser` —
  // the latter handles the safe case of a stale unstarted match, while
  // this 409 forces the user to deal with their committed game (resume or
  // resign) before opening a new front. The 409 includes the live
  // match code so the lobby can render a "go back to your match" link.
  const sessionId = getSessionIdFromRequest(req);
  const user = sessionId ? getUserBySessionId(sessionId) : null;
  if (user) {
    const active = findActiveMatchForUser(user.id);
    if (active) {
      return json(res, 409, {
        error: 'You already have an active match. Resume it or resign first.',
        activeMatch: active,
      });
    }
  }

  const matchId = newMatchId();
  let code = newMatchCode();
  while (matchesByCode.has(code)) code = newMatchCode();

  const variant: GameVariant =
    body.variant === 'category-registry' ? 'category-registry' : 'classic';

  const tokens: Record<PlayerId, string> = { P1: newToken(), P2: newToken() };
  const match = new Match({
    matchId,
    code,
    tokens,
    timeControl: tcResult.timeControl,
    isPublic: !!body.isPublic,
    ratedRequested: body.rated !== false,
    variant,
    hostGuestName: sanitizeGuestName(body.guestName),
  });
  matchesByCode.set(code, match);
  setupMatchHooks(match);

  const resp: CreateMatchResponse = { matchId, code, seat: 'P1', token: tokens.P1 };
  json(res, 200, resp);
}

/** Wire the cross-cutting lifecycle hooks (rating persistence, abort
 *  cleanup, GC, public listing, rematch handshake) onto a freshly
 *  constructed Match. Extracted so both the public create-match path
 *  and the rematch fan-out can register the same machinery without
 *  duplicating it. */
function setupMatchHooks(match: Match): void {
  // Persist finished games + apply Glicko updates. Rated flag is derived by
  // the Match itself (both seats logged in AND a time control AND the host
  // asked for rated). One-shot: cleared on the match GC path below.
  match.onGameEnded((ev) => {
    let ratingChanges: Awaited<
      ReturnType<typeof recordFinishedMatch>
    >['ratingChanges'] = null;
    try {
      const result = recordFinishedMatch({
        code: match.code,
        users: ev.users,
        winnerSeat: ev.winnerSeat,
        resultKind: ev.resultKind,
        timeControl: ev.timeControl,
        rated: ev.rated,
        startedAt: ev.startedAt,
        endedAt: ev.endedAt,
        initialState: ev.initialState,
        moves: ev.intents,
      });
      ratingChanges = result.ratingChanges;
    } catch (err) {
      console.error('[blotto-server] failed to persist finished match', err);
    }
    // After a rated game the seat's rating + games-played changed; refresh
    // the in-match profile snapshot so the rematch's player bar reflects
    // the new numbers immediately. Casual / guest games are no-ops here.
    if (ev.rated) {
      for (const seat of ['P1', 'P2'] as PlayerId[]) {
        const uid = ev.users[seat];
        if (uid) match.setSeatProfile(seat, resolveProfileForSeat(uid, match.variant));
      }
    }
    if (ratingChanges) {
      match.setRatingChanges(ratingChanges);
    }
  });

  // An abort is terminal: after the per-socket handlers have sent
  // `match-aborted` and closed their sockets, drop the Match from the
  // registry + lobby + dispose its timers so nothing lingers.
  const unsubscribeAbortCleanup = match.subscribe(({ aborted }) => {
    if (!aborted) return;
    matchesByCode.delete(match.code);
    unlistMatch(match.code);
    unsubscribeAbortCleanup();
    queueMicrotask(() => match.dispose());
  });

  scheduleMatchGc(match);
  schedulePublicListing(match);

  // Lichess-style rematch acceptance: when both seats have offered a
  // rematch, Match fires this callback. We spin up a fresh match
  // mirroring the previous match's settings (time control, rated bit,
  // privacy), swapping seats so whoever was P1 last time is P2 here.
  // Player accounts (if any) follow the new seat assignment so the
  // rematch is rated correctly. The new match's per-seat tokens are
  // broadcast back through the OLD match so each side's existing WS
  // can navigate to the new game without an HTTP round-trip.
  match.onRematchAccepted(() => {
    const settings = match.getRematchSettings();
    const rematchId = newMatchId();
    let newCode = newMatchCode();
    while (matchesByCode.has(newCode)) newCode = newMatchCode();
    const newTokens: Record<PlayerId, string> = {
      P1: newToken(),
      P2: newToken(),
    };
    const newMatch = new Match({
      matchId: rematchId,
      code: newCode,
      tokens: newTokens,
      timeControl: settings.timeControl,
      isPublic: false, // rematches are private — they're already paired up
      ratedRequested: settings.ratedRequested,
      variant: settings.variant,
    });
    // Carry user identities into the new match so ratings persist
    // across the rematch chain. Seats are swapped: old P1 -> new P2.
    newMatch.setSeatUser('P1', settings.users.P2);
    newMatch.setSeatUser('P2', settings.users.P1);
    if (settings.users.P2) newMatch.setSeatProfile('P1', resolveProfileForSeat(settings.users.P2, newMatch.variant));
    if (settings.users.P1) newMatch.setSeatProfile('P2', resolveProfileForSeat(settings.users.P1, newMatch.variant));
    // The new match has both seats "joined" implicitly — no lobby
    // step. markP2Joined trips the same flags handleJoinMatch would.
    newMatch.markP2Joined();

    matchesByCode.set(newCode, newMatch);
    setupMatchHooks(newMatch);

    // Tell each old-match seat where to reconnect, with their NEW
    // seat assignment. Old P1 -> New P2 (token NEW.P2), old P2 ->
    // New P1 (token NEW.P1).
    match.broadcastRematchReady({
      P1: { code: newCode, seat: 'P2', token: newTokens.P2 },
      P2: { code: newCode, seat: 'P1', token: newTokens.P1 },
    });
  });
}

function handleJoinMatch(
  req: IncomingMessage,
  res: ServerResponse,
  codeRaw: string,
) {
  const code = codeRaw.toUpperCase();
  const match = matchesByCode.get(code);
  if (!match) return json(res, 404, { error: 'Match not found' });
  // Single-active-match guard, mirror of the create-match path. If the
  // requester is logged in and already in another live match we refuse
  // the join — letting them seat at a second match would silently
  // abandon the first, robbing their existing opponent of the resign /
  // claim-victory affordance. We allow joins for the user's *own* match
  // (e.g. they reloaded the join URL) so reconnect after a network blip
  // still works.
  const sessionId = getSessionIdFromRequest(req);
  const user = sessionId ? getUserBySessionId(sessionId) : null;
  if (user) {
    const active = findActiveMatchForUser(user.id);
    if (active && active.code !== code) {
      return json(res, 409, {
        error: 'You already have an active match. Resume it or resign first.',
        activeMatch: active,
      });
    }
  }
  // Mark P2 as joined *here*, at the HTTP response boundary — the client has
  // their token and is about to open a WS. We pull the match out of the
  // lobby immediately so two people racing for the same public match don't
  // both land on a "seat in use" page once the second socket opens.
  match.markP2Joined();
  unlistMatch(match.code);
  const resp: JoinMatchResponse = {
    matchId: match.matchId,
    code: match.code,
    seat: 'P2',
    token: match.tokens.P2,
  };
  json(res, 200, resp);
}

/**
 * Identity-resolved seat lookup for `GET /api/match/:code/seat`.
 *
 * Powers the lichess-style canonical share URL: the client visits
 * `/play?match=ABC` (no seat hint) and asks the server "who am I in
 * this match?" The seat is resolved in priority order:
 *
 *   1. **Logged-in identity match.** If the requester is a known
 *      seated user (`match.users[seat] === currentUser.id`), return
 *      that seat. Logged-in users can re-open the URL from any tab,
 *      browser, or device and resume their seat without ever needing
 *      a stored token. Glicko ratings depend on this binding too.
 *   2. **Client-supplied token.** Header `x-blotto-token` lets the
 *      client present a token it already has in `sessionStorage` from
 *      an earlier create/join — the server checks it against
 *      `match.tokens` and gives back the matching seat. This is the
 *      *guest* recovery path for the same browser session.
 *   3. **Open seat join.** If P2 is not yet taken and the requester
 *      isn't already in another live match, auto-join them as P2 and
 *      return the P2 token. Mirrors the existing POST /join contract.
 *   4. **Spectator.** Both seats filled, requester is neither
 *      participant — return `role: 'spectator'`. Reserved for future
 *      read-only spectating; the current client renders a refusal
 *      placeholder so this is a graceful no-op.
 *
 * The same single-active-match guard as `handleJoinMatch` applies in
 * the auto-join branch: if the logged-in requester already has a
 * live match somewhere else, we 409 with `activeMatch` so the lobby
 * banner can deep-link them back instead of silently abandoning their
 * existing game.
 */
function handleResolveSeat(
  req: IncomingMessage,
  res: ServerResponse,
  codeRaw: string,
) {
  const code = codeRaw.toUpperCase();
  const match = matchesByCode.get(code);
  if (!match) return json(res, 404, { error: 'Match not found' });

  const sessionId = getSessionIdFromRequest(req);
  const user = sessionId ? getUserBySessionId(sessionId) : null;

  // Priority 1: known seated user. This handles "host opens their own
  // match URL in a different tab/device" and "anyone resumes after a
  // logout/login". `match.users[seat]` is set by `attachSocket` once
  // a logged-in client connects to a seat, so this branch only fires
  // for users who've already taken a seat in this match.
  if (user) {
    for (const seat of ['P1', 'P2'] as PlayerId[]) {
      if (match.getSeatUser(seat) === user.id) {
        const resp: ResolveSeatResponse = {
          role: 'player',
          matchId: match.matchId,
          code: match.code,
          seat,
          token: match.tokens[seat],
        };
        return json(res, 200, resp);
      }
    }
  }

  // Priority 2: client-supplied token (sessionStorage path for guests).
  // We check the header instead of a query param because the URL must
  // stay shareable — we don't want a token leaking via copy/paste.
  const headerToken = req.headers['x-blotto-token'];
  if (typeof headerToken === 'string' && headerToken.length > 0) {
    for (const seat of ['P1', 'P2'] as PlayerId[]) {
      if (match.tokens[seat] === headerToken) {
        const resp: ResolveSeatResponse = {
          role: 'player',
          matchId: match.matchId,
          code: match.code,
          seat,
          token: match.tokens[seat],
        };
        return json(res, 200, resp);
      }
    }
  }

  // Priority 3: open-seat auto-join. Mirrors POST /join exactly so a
  // GET /seat for an open match has identical side-effects as the
  // legacy POST path. Same single-active-match guard.
  if (match.isOpenForJoin()) {
    if (user) {
      const active = findActiveMatchForUser(user.id);
      if (active && active.code !== code) {
        return json(res, 409, {
          error: 'You already have an active match. Resume it or resign first.',
          activeMatch: active,
        });
      }
    }
    match.markP2Joined();
    unlistMatch(match.code);
    const resp: ResolveSeatResponse = {
      role: 'player',
      matchId: match.matchId,
      code: match.code,
      seat: 'P2',
      token: match.tokens.P2,
    };
    return json(res, 200, resp);
  }

  // Priority 4: spectator. Both seats filled, requester is neither
  // participant. We don't have a real read-only spectator path yet
  // (the WS layer assumes a seat); the client renders a refusal
  // placeholder for `role: 'spectator'` for now and will get an
  // upgrade path when real spectating lands.
  const resp: ResolveSeatResponse = {
    role: 'spectator',
    matchId: match.matchId,
    code: match.code,
  };
  return json(res, 200, resp);
}

/**
 * Public profile for `/u/:username`. Returns the account metadata, current
 * Glicko state, and the user's 20 most recent matches with opponents
 * resolved. Unknown usernames → 404 so the frontend can show a clean empty
 * state rather than a spinner.
 */
function handleUserProfile(res: ServerResponse, username: string) {
  const user = findUserByUsername(username);
  if (!user) return json(res, 404, { error: 'User not found' });
  // One rating per variant. Return a keyed object so the profile page can
  // show a Classic and a Category Registry figure side by side.
  const rows = db
    .prepare(
      `SELECT variant, rating, rd, volatility,
              games_played AS gamesPlayed,
              last_played_at AS lastPlayedAt
         FROM ratings WHERE user_id = ?`,
    )
    .all(user.id) as Array<{
      variant: string;
      rating: number;
      rd: number;
      volatility: number;
      gamesPlayed: number;
      lastPlayedAt: number | null;
    }>;
  const byVariant = new Map(rows.map((r) => [r.variant, r]));
  const ratingFor = (v: GameVariant) => {
    const r = byVariant.get(v);
    return r
      ? {
          rating: r.rating,
          rd: r.rd,
          volatility: r.volatility,
          gamesPlayed: r.gamesPlayed,
          lastPlayedAt: r.lastPlayedAt,
        }
      : null;
  };
  const matches = recentMatchesForUser(user.id, 20);
  json(res, 200, {
    user: {
      id: user.id,
      username: user.username,
      avatarUrl: user.avatarUrl,
      createdAt: user.createdAt,
    },
    ratings: {
      classic: ratingFor('classic'),
      'category-registry': ratingFor('category-registry'),
    },
    matches,
  });
}

/** Abort every pre-start match this user is seated in except `exceptCode`.
 *  "Pre-start" means awaiting_ready + zero moves, so an in-progress game
 *  is never auto-aborted out from under the opponent. Called from the
 *  WS attach path: when a logged-in user sits down at a new match, we
 *  clean up the stale ones they left behind in other tabs. */
function abortPreStartMatchesForUser(userId: string, exceptCode: string) {
  for (const [code, m] of matchesByCode) {
    if (code === exceptCode) continue;
    if (m.getSeatUser('P1') !== userId && m.getSeatUser('P2') !== userId) continue;
    if (!m.isPreStart()) continue;
    m.forceAbort('Match aborted - you started another game.');
  }
}

/** Find the in-progress (post-pre-start, pre-game-end) match the user is
 *  currently seated at, if any. "In progress" = not aborted, no winner,
 *  and at least one move has been played OR the match is past
 *  awaiting_ready. We need this to refuse double-seating a user — once
 *  you've passed the pre-deal handshake your stake is real (rating, time,
 *  opponent attention), so we can't silently abandon it for a new lobby
 *  match. The pre-start auto-abort path above handles the safe earlier
 *  case where neither commitment exists yet.
 *
 *  Returns the match descriptor (code + seat the user occupies) so the
 *  caller can echo it in the API error response and the lobby can deep-link
 *  the user back to their match. */
function findActiveMatchForUser(
  userId: string,
): { code: string; seat: PlayerId } | null {
  for (const [code, m] of matchesByCode) {
    if (m.isAborted()) continue;
    if (m.hasWinner()) continue;
    if (m.isPreStart()) continue;
    const seat: PlayerId | null =
      m.getSeatUser('P1') === userId
        ? 'P1'
        : m.getSeatUser('P2') === userId
          ? 'P2'
          : null;
    if (!seat) continue;
    return { code, seat };
  }
  return null;
}

// ---------- WS connection ----------

// WebSocket heartbeat: server pings every 15s, terminates if the client
// hasn't ponged within 30s. This is what makes the strict seat lock
// usable — without it a network blip would hold the seat hostage until
// the OS finally tore down the underlying TCP socket (often minutes).
const HEARTBEAT_INTERVAL_MS = 15_000;
const HEARTBEAT_TIMEOUT_MS = 30_000;

/** Resolve the public profile a seat should advertise in `playerProfiles`.
 *  Returns `null` for guest seats (no logged-in user) so the client falls
 *  back to the generic "P1 / P2" placeholder rendering. */
function resolveProfileForSeat(userId: string | null, variant: GameVariant) {
  if (!userId) return null;
  const profile = getPublicProfile(userId);
  if (!profile) return null;
  // The in-game bar shows the rating for the variant being played.
  const vr = profile.ratings[variant];
  return {
    userId,
    username: profile.username,
    avatarUrl: profile.avatarUrl,
    rating: vr.rating,
    rd: vr.rd,
    gamesPlayed: vr.gamesPlayed,
  };
}

function attachSocket(
  ws: WebSocket,
  match: Match,
  seat: PlayerId,
  userId: string | null,
) {
  const send = (msg: ServerMsg) => {
    if (ws.readyState === ws.OPEN) ws.send(JSON.stringify(msg));
  };

  const intentLimit = makeRateLimit(INTENT_LIMIT_PER_WINDOW, INTENT_WINDOW_MS);

  // Binding happens here rather than at join time because a guest-mode join
  // can be upgraded by a later login (reconnect post-auth). `null` clears
  // the binding, which is what we want when a logged-out guest takes over.
  match.setSeatUser(seat, userId);
  match.setSeatProfile(seat, resolveProfileForSeat(userId, match.variant));
  // Single active match: when a logged-in user sits down at a match, any
  // OTHER pre-start match they had open (e.g. a code-only match they
  // forgot in another tab) gets auto-aborted. This is the "I created a
  // new game and the old one should go away" rule the user asked for.
  // We deliberately scope this to pre-start matches so an in-progress
  // game can't be silently abandoned by sitting down at a different one.
  if (userId) abortPreStartMatchesForUser(userId, match.code);
  match.setConnected(seat, true);
  const sendSnapshot = () =>
    send({
      type: 'snapshot',
      history: match.historyFor(seat),
      view: match.viewFor(seat),
      chat: match.chatHistory(),
    });
  const unsubscribe = match.subscribe(
    ({ resetHistory, aborted, chatMessage, rematchStatus, rematchReady }) => {
      // Aborted matches are terminal: tell the client to leave and then close
      // the socket with a dedicated code so its reconnect loop doesn't kick
      // in. The match itself is torn down below via `disposeAbortedMatch`.
      if (aborted) {
        send({ type: 'match-aborted' });
        if (
          ws.readyState === ws.OPEN ||
          ws.readyState === ws.CONNECTING
        ) {
          ws.close(CLOSE_MATCH_ABORTED, 'Match aborted');
        }
        return;
      }
      // Chat broadcasts carry no game-state delta — forward them verbatim
      // so the chat panel can append without re-rendering the board.
      if (chatMessage) {
        send({ type: 'chat-message', message: chatMessage });
        return;
      }
      // Post-game rematch handshake updates. Both seats receive the same
      // `rematch-status` payload (server tracks a single offer at a
      // time), so the recipient knows whether to show the offer prompt
      // or a "your offer is pending" indicator.
      if (rematchStatus) {
        send({ type: 'rematch-status', ...rematchStatus });
        return;
      }
      // Both seats agreed to a rematch; server has spun up a new Match
      // and is fanning out per-seat coordinates here. Each socket reads
      // its OWN seat's entry out of the per-seat record and sends just
      // that. The client routes to /play with these values.
      if (rematchReady) {
        const mine = rematchReady[seat];
        if (mine) {
          send({
            type: 'rematch-ready',
            code: mine.code,
            seat: mine.seat,
            token: mine.token,
          });
        }
        return;
      }
      // After a reset the old client-side history would chain onto the wrong
      // initial deal, so we push a fresh snapshot the same way we do on
      // connect. Ordinary commits are delta `state` messages.
      if (resetHistory) sendSnapshot();
      else send({ type: 'state', view: match.viewFor(seat) });
    },
  );

  // Initial state + full history for the just-joined client.
  sendSnapshot();

  let lastPongAt = Date.now();
  ws.on('pong', () => {
    lastPongAt = Date.now();
  });
  const heartbeat = setInterval(() => {
    if (Date.now() - lastPongAt > HEARTBEAT_TIMEOUT_MS) {
      ws.terminate();
      return;
    }
    try {
      ws.ping();
    } catch {
      ws.terminate();
    }
  }, HEARTBEAT_INTERVAL_MS);

  ws.on('message', (data) => {
    let msg: ClientMsg;
    try {
      msg = JSON.parse(data.toString()) as ClientMsg;
    } catch {
      send({ type: 'error', message: 'Bad JSON' });
      return;
    }
    if (msg.type === 'intent') {
      if (!intentLimit.check()) {
        // Legit clients will never hit 40 intents / 2 s. Anything that does
        // is either a runaway loop or a deliberate attack; drop the socket
        // rather than DoSing the match engine. The client reconnects with
        // backoff and the abuse window naturally subsides.
        send({ type: 'error', message: 'Rate limit exceeded' });
        ws.close(CLOSE_RATE_LIMITED, 'Rate limit exceeded');
        return;
      }
      const result = match.applyIntent(seat, msg.intent);
      if (!result.ok) send({ type: 'error', message: result.error });
    } else if (msg.type === 'ping') {
      // App-level ping kept for backwards compat; the real keepalive is
      // the WS-frame ping/pong above.
    }
  });

  const onClose = () => {
    clearInterval(heartbeat);
    unsubscribe();
    match.setConnected(seat, false);
  };
  ws.on('close', onClose);
  ws.on('error', onClose);
}

/**
 * Attach a `/ws/lobby` subscriber: they immediately receive a snapshot of
 * currently-listed matches, then stream of add/remove deltas until they
 * disconnect. No message parsing — this is a pure fan-out.
 *
 * Browsers hold the socket open only while the lobby tab is foregrounded;
 * backgrounded tabs will be GC'd by the heartbeat and re-subscribe on
 * return. That's fine: the `init` snapshot re-syncs them on reconnect.
 */
function attachLobbySocket(ws: WebSocket) {
  lobbySubscribers.add(ws);
  try {
    ws.send(
      JSON.stringify({
        type: 'lobby:init',
        matches: publicMatchSummaries(),
      } satisfies LobbyServerMsg),
    );
  } catch {
    /* socket died mid-handshake */
  }

  let lastPongAt = Date.now();
  ws.on('pong', () => {
    lastPongAt = Date.now();
  });
  const heartbeat = setInterval(() => {
    if (Date.now() - lastPongAt > HEARTBEAT_TIMEOUT_MS) {
      ws.terminate();
      return;
    }
    try {
      ws.ping();
    } catch {
      ws.terminate();
    }
  }, HEARTBEAT_INTERVAL_MS);

  const cleanup = () => {
    clearInterval(heartbeat);
    lobbySubscribers.delete(ws);
  };
  ws.on('close', cleanup);
  ws.on('error', cleanup);
}

// ---------- helpers ----------

function withCors(res: ServerResponse) {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
}

function json(res: ServerResponse, status: number, body: unknown) {
  res.writeHead(status, { 'Content-Type': 'application/json' });
  res.end(JSON.stringify(body));
}

function readBody(req: IncomingMessage): Promise<string> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    req.on('data', (c: Buffer) => chunks.push(c));
    req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    req.on('error', reject);
  });
}

/**
 * Serve a file from the built `dist/` directory. Hashed asset filenames
 * (Vite emits them into `dist/assets/`) get a 1-year immutable cache; the
 * entrypoint and any top-level file stays on `no-cache` so we never pin a
 * stale index.html. Unknown paths without an extension fall through to
 * `index.html` so client-side routes like `/play` hydrate correctly.
 */
async function serveStatic(res: ServerResponse, url: URL) {
  const reqPath = decodeURIComponent(url.pathname);
  const candidate = path.resolve(STATIC_DIR, '.' + reqPath);
  if (
    candidate !== STATIC_DIR &&
    !candidate.startsWith(STATIC_DIR + path.sep)
  ) {
    // Path-traversal attempt.
    return json(res, 403, { error: 'Forbidden' });
  }
  try {
    const s = await stat(candidate);
    if (s.isDirectory()) return sendFile(res, INDEX_HTML);
    return sendFile(res, candidate);
  } catch {
    // Unknown paths with no extension = client-side route. Serve the SPA
    // shell so the router can take it from there. Anything that *does*
    // have an extension is a real 404 (missing asset).
    if (!path.extname(reqPath)) return sendFile(res, INDEX_HTML);
    return json(res, 404, { error: 'Not found' });
  }
}

const MIME_BY_EXT: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.xml': 'application/xml; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.avif': 'image/avif',
  '.ico': 'image/x-icon',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2',
  '.ttf': 'font/ttf',
  '.map': 'application/json; charset=utf-8',
};

function sendFile(res: ServerResponse, absPath: string) {
  const ext = path.extname(absPath).toLowerCase();
  const type = MIME_BY_EXT[ext] ?? 'application/octet-stream';
  const isHashedAsset = absPath.includes(`${path.sep}assets${path.sep}`);
  res.writeHead(200, {
    'Content-Type': type,
    'Cache-Control': isHashedAsset
      ? 'public, max-age=31536000, immutable'
      : 'no-cache',
  });
  createReadStream(absPath).pipe(res);
}

/**
 * Drop an idle match after both seats have been disconnected for a while.
 * Keeps the in-memory Map from growing unbounded during a long dev session.
 */
function scheduleMatchGc(match: Match) {
  const intervalMs = 20_000;
  // In-progress / joined games get a long leash so a disconnect-reconnect
  // doesn't nuke a live game. A never-joined open seek whose host has walked
  // away is dead weight in the lobby, so it's dropped fast (with enough grace
  // that a host refreshing the page keeps their seek).
  const joinedIdleMs = 30 * 60_000;
  const openSeekIdleMs = 45_000;
  const startedAt = match.createdAt;
  let lastSeenConnected = Date.now();
  const timer = setInterval(() => {
    if (match.isAnyoneConnected()) {
      lastSeenConnected = Date.now();
      return;
    }
    const idleFor = Date.now() - lastSeenConnected;
    const totalAge = Date.now() - startedAt;
    const idleThreshold = match.isOpenForJoin() ? openSeekIdleMs : joinedIdleMs;
    if (idleFor > idleThreshold || totalAge > 6 * 60 * 60_000) {
      matchesByCode.delete(match.code);
      unlistMatch(match.code);
      match.dispose();
      clearInterval(timer);
    }
  }, intervalMs);
}
