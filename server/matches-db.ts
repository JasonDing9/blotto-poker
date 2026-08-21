/**
 * Persistence for finished games (not to be confused with the in-memory
 * `Match` class in `./match.ts` — that's the live match engine; this module
 * writes a row to the SQLite `matches` table + move history when a game
 * ends).
 *
 * Called from the `Match.onGameEnded` hook in `server.ts`. Never blocks the
 * hot path: the caller awaits writes only because they're synchronous with
 * `better-sqlite3` anyway.
 */

import { customAlphabet } from 'nanoid';
import { db } from './db.ts';
import { GLICKO_DEFAULT, updateFromMatch, type GlickoScore } from './rating/glicko2.ts';
import type { GameState, GameVariant, PlayerId } from '../game/types.ts';
import type { Intent, TimeControlConfig } from '../protocol/types.ts';

const newMatchDbId = customAlphabet('abcdefghijklmnopqrstuvwxyz0123456789', 20);

export type ResultKind = 'regulation' | 'timeout' | 'resign' | 'adjudicated';

export interface StoredMatchInput {
  code: string;
  users: Record<PlayerId, string | null>;
  winnerSeat: PlayerId | 'Draw' | null;
  resultKind: ResultKind;
  timeControl: TimeControlConfig;
  rated: boolean;
  startedAt: number;
  endedAt: number;
  /** Initial GameState at the moment the deal was committed (deck order
   *  + both starting hands + face-up slot + starting player). Combined
   *  with the move log this lets the replay viewer reconstruct every
   *  intermediate position deterministically. May be `null` only for
   *  legacy rows written before the column was added. */
  initialState: GameState;
  moves: Array<{ seat: PlayerId; intent: Intent; timestamp: number }>;
}

export interface StoredMatchSummary {
  id: string;
  code: string;
  winnerSeat: PlayerId | 'Draw' | null;
  resultKind: ResultKind;
  rated: boolean;
  variant: GameVariant;
  startedAt: number;
  endedAt: number;
  /** Username/id of the "other" user for a given viewer seat. May be null
   *  if the opponent was a guest. */
  opponentUsername: string | null;
  opponentId: string | null;
  viewerSeat: PlayerId;
  /** Result string from the viewer's perspective: 'win' | 'loss' | 'draw'. */
  viewerResult: 'win' | 'loss' | 'draw';
}

/**
 * Full match payload for the replay viewer: header info plus the deal
 * snapshot plus the ordered intent log. The client re-runs the engine
 * over the moves to materialise every intermediate position. We don't
 * store intermediate positions because they're trivially derived and
 * the move log is already there for analytics / future tools.
 */
export interface StoredMatchReplay {
  id: string;
  code: string;
  winnerSeat: PlayerId | 'Draw' | null;
  resultKind: ResultKind;
  rated: boolean;
  timeControl: TimeControlConfig;
  startedAt: number;
  endedAt: number;
  /** Both seats' usernames for the player-bar headers in the replay
   *  viewer. `null` for guest seats. */
  players: Record<
    PlayerId,
    { userId: string | null; username: string | null }
  >;
  initialState: GameState | null;
  moves: Array<{ seat: PlayerId; intent: Intent; timestamp: number }>;
}

/**
 * Per-seat rating delta for a finished rated match. `before` and `after`
 * are the integer-rounded ratings (matches what the UI displays
 * elsewhere). The wire format is intentionally tiny because the banner
 * just shows "+12" or "-13"; full pre/post triples (RD, σ) stay
 * server-side. `null` for unrated / guest / aborted games.
 */
export interface MatchRatingChanges {
  P1: { before: number; after: number; delta: number } | null;
  P2: { before: number; after: number; delta: number } | null;
}

export interface RecordFinishedMatchResult {
  /** New row id — useful for replay deeplinks. */
  matchId: string;
  /** Per-seat rating change. `null` per seat when that side was a
   *  guest, or `null` overall for unrated games. */
  ratingChanges: MatchRatingChanges | null;
}

/**
 * Record the finished game. Also applies Glicko-2 updates atomically if
 * `rated` and both seats are logged in. Returns the new match row's id
 * plus the per-seat rating changes so the caller can broadcast a
 * rating-delta to the banner. Returns ratingChanges = null for unrated
 * / guest / drawn games (drawn handling exists for completeness; the
 * engine never produces a Draw winner today).
 */
export function recordFinishedMatch(
  input: StoredMatchInput,
): RecordFinishedMatchResult {
  const id = newMatchDbId();
  let ratingChanges: MatchRatingChanges | null = null;

  const tx = db.transaction(() => {
    db.prepare(
      `INSERT INTO matches (
         id, code, p1_id, p2_id, winner_id, winner_seat,
         result_kind, time_control_json, rated, started_at, ended_at,
         initial_state_json
       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    ).run(
      id,
      input.code,
      input.users.P1,
      input.users.P2,
      input.winnerSeat === 'Draw' || input.winnerSeat === null
        ? null
        : input.users[input.winnerSeat],
      input.winnerSeat,
      input.resultKind,
      input.timeControl ? JSON.stringify(input.timeControl) : null,
      input.rated ? 1 : 0,
      input.startedAt,
      input.endedAt,
      JSON.stringify(input.initialState),
    );

    const insertMove = db.prepare(
      `INSERT INTO match_moves (match_id, seq, seat, intent_json, timestamp)
       VALUES (?, ?, ?, ?, ?)`,
    );
    for (let i = 0; i < input.moves.length; i++) {
      const m = input.moves[i];
      insertMove.run(id, i, m.seat, JSON.stringify(m.intent), m.timestamp);
    }

    if (input.rated && input.users.P1 && input.users.P2 && input.winnerSeat) {
      // Ratings are per-variant — resolve which ladder this game belongs to
      // from the deal snapshot (defaulting to classic for pre-variant rows).
      const variant: GameVariant = input.initialState?.config?.variant ?? 'classic';
      ratingChanges = applyRatingUpdate(
        input.users.P1,
        input.users.P2,
        input.winnerSeat,
        variant,
      );
    }
  });
  tx();
  return { matchId: id, ratingChanges };
}

function scoreFor(seat: PlayerId, winnerSeat: PlayerId | 'Draw'): GlickoScore {
  if (winnerSeat === 'Draw') return 0.5;
  return winnerSeat === seat ? 1 : 0;
}

function applyRatingUpdate(
  p1Id: string,
  p2Id: string,
  winnerSeat: PlayerId | 'Draw',
  variant: GameVariant,
): MatchRatingChanges {
  const loadOrSeed = (userId: string) => {
    const existing = db
      .prepare(
        `SELECT rating, rd, volatility FROM ratings WHERE user_id = ? AND variant = ?`,
      )
      .get(userId, variant) as
      | { rating: number; rd: number; volatility: number }
      | undefined;
    return existing ?? GLICKO_DEFAULT;
  };
  const p1Pre = loadOrSeed(p1Id);
  const p2Pre = loadOrSeed(p2Id);
  const now = Date.now();
  const p1Post = updateFromMatch(p1Pre, p2Pre, scoreFor('P1', winnerSeat));
  // IMPORTANT: use the *pre-match* state of P2 for P1's update and vice versa
  // (Glicko-2 is simultaneous, not sequential), which is what we're doing
  // here by computing both updates from the pair (p1Pre, p2Pre) *before*
  // either has been written back.
  const p2Post = updateFromMatch(p2Pre, p1Pre, scoreFor('P2', winnerSeat));
  // Upsert so the row is created on a player's first game in this variant
  // even if it was never seeded (belt-and-suspenders — signup seeds both).
  const update = db.prepare(
    `INSERT INTO ratings
       (user_id, variant, rating, rd, volatility, games_played, last_played_at)
     VALUES (?, ?, ?, ?, ?, 1, ?)
     ON CONFLICT(user_id, variant) DO UPDATE SET
       rating = excluded.rating,
       rd = excluded.rd,
       volatility = excluded.volatility,
       games_played = ratings.games_played + 1,
       last_played_at = excluded.last_played_at`,
  );
  update.run(p1Id, variant, p1Post.rating, p1Post.rd, p1Post.volatility, now);
  update.run(p2Id, variant, p2Post.rating, p2Post.rd, p2Post.volatility, now);

  const round = (n: number) => Math.round(n);
  const p1Before = round(p1Pre.rating);
  const p2Before = round(p2Pre.rating);
  const p1After = round(p1Post.rating);
  const p2After = round(p2Post.rating);
  return {
    P1: { before: p1Before, after: p1After, delta: p1After - p1Before },
    P2: { before: p2Before, after: p2After, delta: p2After - p2Before },
  };
}

/**
 * Load a page of the given user's most-recent matches for their profile
 * page. Each row comes back with the opponent resolved (username + id) so
 * the rendering code can stay dumb.
 */
export function recentMatchesForUser(userId: string, limit = 20): StoredMatchSummary[] {
  const rows = db
    .prepare(
      `SELECT m.id, m.code,
              m.p1_id  AS p1Id,  m.p2_id  AS p2Id,
              m.winner_seat AS winnerSeat,
              m.result_kind AS resultKind,
              m.rated,
              json_extract(m.initial_state_json, '$.config.variant') AS variant,
              m.started_at AS startedAt,
              m.ended_at   AS endedAt,
              u1.username AS p1Username,
              u2.username AS p2Username
         FROM matches m
    LEFT JOIN users u1 ON u1.id = m.p1_id
    LEFT JOIN users u2 ON u2.id = m.p2_id
        WHERE m.p1_id = ? OR m.p2_id = ?
     ORDER BY m.ended_at DESC
        LIMIT ?`,
    )
    .all(userId, userId, limit) as Array<{
      id: string;
      code: string;
      p1Id: string | null;
      p2Id: string | null;
      winnerSeat: PlayerId | 'Draw' | null;
      resultKind: ResultKind;
      rated: number;
      variant: string | null;
      startedAt: number;
      endedAt: number;
      p1Username: string | null;
      p2Username: string | null;
    }>;
  return rows.map((r) => {
    const viewerSeat: PlayerId = r.p1Id === userId ? 'P1' : 'P2';
    const opponentUsername = viewerSeat === 'P1' ? r.p2Username : r.p1Username;
    const opponentId = viewerSeat === 'P1' ? r.p2Id : r.p1Id;
    let viewerResult: 'win' | 'loss' | 'draw' = 'draw';
    if (r.winnerSeat === 'Draw' || r.winnerSeat === null) viewerResult = 'draw';
    else viewerResult = r.winnerSeat === viewerSeat ? 'win' : 'loss';
    return {
      id: r.id,
      code: r.code,
      winnerSeat: r.winnerSeat,
      resultKind: r.resultKind,
      rated: !!r.rated,
      // Legacy rows serialized before the variant refactor default to classic.
      variant: r.variant === 'category-registry' ? 'category-registry' : 'classic',
      startedAt: r.startedAt,
      endedAt: r.endedAt,
      opponentUsername,
      opponentId,
      viewerSeat,
      viewerResult,
    };
  });
}

/**
 * Load the full replay payload for a single match. Returns `null` if the
 * id is unknown. The caller is responsible for any access-control
 * checks; today every finished match is publicly viewable, mirroring how
 * chess.com / lichess expose game pages by id without auth gates.
 *
 * The intent log is small enough (~50 bytes/move × ~80 moves) that we
 * happily fetch the entire match in one query and let the client cache
 * it. If we ever support unbounded match histories per user we'll
 * paginate here, not at the per-match level.
 */
export function loadMatchById(matchId: string): StoredMatchReplay | null {
  const row = db
    .prepare(
      `SELECT m.id, m.code,
              m.p1_id  AS p1Id,  m.p2_id  AS p2Id,
              m.winner_seat AS winnerSeat,
              m.result_kind AS resultKind,
              m.rated,
              m.time_control_json AS timeControlJson,
              m.started_at AS startedAt,
              m.ended_at   AS endedAt,
              m.initial_state_json AS initialStateJson,
              u1.username AS p1Username,
              u2.username AS p2Username
         FROM matches m
    LEFT JOIN users u1 ON u1.id = m.p1_id
    LEFT JOIN users u2 ON u2.id = m.p2_id
        WHERE m.id = ?`,
    )
    .get(matchId) as
    | {
        id: string;
        code: string;
        p1Id: string | null;
        p2Id: string | null;
        winnerSeat: PlayerId | 'Draw' | null;
        resultKind: ResultKind;
        rated: number;
        timeControlJson: string | null;
        startedAt: number;
        endedAt: number;
        initialStateJson: string | null;
        p1Username: string | null;
        p2Username: string | null;
      }
    | undefined;
  if (!row) return null;
  const moves = db
    .prepare(
      `SELECT seq, seat, intent_json AS intentJson, timestamp
         FROM match_moves WHERE match_id = ? ORDER BY seq ASC`,
    )
    .all(matchId) as Array<{
      seq: number;
      seat: PlayerId;
      intentJson: string;
      timestamp: number;
    }>;
  let initialState: GameState | null = null;
  if (row.initialStateJson) {
    try {
      initialState = JSON.parse(row.initialStateJson) as GameState;
      // Backward compat: replays serialised before the variant refactor
      // don't have `variant` / `claimedCategories` on their initial
      // state. Default them to classic so the replay viewer can rerun
      // the engine without throwing on missing fields. The actual
      // dispatch in `game/variants/index.ts` already falls back to
      // classic for unknown variants, but filling these in here keeps
      // type-safety for downstream readers.
      if (initialState && initialState.config && !initialState.config.variant) {
        initialState.config.variant = 'classic';
      }
      if (initialState && !initialState.claimedCategories) {
        initialState.claimedCategories = { P1: [], P2: [] };
      }
    } catch {
      // Corrupt row: treat as "replay unavailable" rather than 500.
      initialState = null;
    }
  }
  let timeControl: TimeControlConfig = null;
  if (row.timeControlJson) {
    try {
      timeControl = JSON.parse(row.timeControlJson) as TimeControlConfig;
    } catch {
      timeControl = null;
    }
  }
  return {
    id: row.id,
    code: row.code,
    winnerSeat: row.winnerSeat,
    resultKind: row.resultKind,
    rated: !!row.rated,
    timeControl,
    startedAt: row.startedAt,
    endedAt: row.endedAt,
    players: {
      P1: { userId: row.p1Id, username: row.p1Username },
      P2: { userId: row.p2Id, username: row.p2Username },
    },
    initialState,
    moves: moves.map((m) => ({
      seat: m.seat,
      intent: JSON.parse(m.intentJson) as Intent,
      timestamp: m.timestamp,
    })),
  };
}
