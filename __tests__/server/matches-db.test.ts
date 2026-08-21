import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { db } from '../../server/db.ts';
import {
  loadMatchById,
  recentMatchesForUser,
  recordFinishedMatch,
} from '../../server/matches-db.ts';
import { createUser } from '../../server/users.ts';
import { createNewGame } from '../../game/engine.ts';

function makeInitialState() {
  return createNewGame({ startingHandSize: 5, lanes: 5, variant: 'classic' }, 'P1');
}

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

function getRating(userId: string) {
  // Ratings are per-variant now; these fixtures all play the classic variant.
  return db
    .prepare(
      `SELECT rating, rd, volatility, games_played AS gamesPlayed
         FROM ratings WHERE user_id = ? AND variant = 'classic'`,
    )
    .get(userId) as {
    rating: number;
    rd: number;
    volatility: number;
    gamesPlayed: number;
  };
}

describe('matches-db', () => {
  beforeEach(() => wipeDb());
  afterEach(() => wipeDb());

  it('persists the match and each intent as a row under match_moves', () => {
    const alice = createUser({ provider: 'magic-link', providerSub: 'a', email: 'alice@ex.com', username: 'alice' });
    const bob = createUser({ provider: 'magic-link', providerSub: 'b', email: 'bob@ex.com', username: 'bob' });

    const result = recordFinishedMatch({
      code: 'ABCDE',
      users: { P1: alice.id, P2: bob.id },
      winnerSeat: 'P1',
      resultKind: 'resign',
      timeControl: { totalMs: 180_000, incrementMs: 2_000 },
      rated: true,
      startedAt: 1_000,
      endedAt: 2_000,
      initialState: makeInitialState(),
      moves: [
        { seat: 'P1', intent: { type: 'play', cardIndexInHand: 0, laneId: 1 }, timestamp: 1_100 },
        { seat: 'P2', intent: { type: 'resign' }, timestamp: 1_200 },
      ],
    });
    const id = result.matchId;
    expect(id).toMatch(/^[a-z0-9]{20}$/);
    expect(result.ratingChanges).not.toBeNull();
    expect(result.ratingChanges?.P1?.delta).toBeGreaterThan(0);
    expect(result.ratingChanges?.P2?.delta).toBeLessThan(0);
    const row = db.prepare(`SELECT * FROM matches WHERE id = ?`).get(id) as {
      code: string;
      winner_seat: string;
      result_kind: string;
      rated: number;
    };
    expect(row).toMatchObject({
      code: 'ABCDE',
      winner_seat: 'P1',
      result_kind: 'resign',
      rated: 1,
    });
    const moves = db
      .prepare(`SELECT seq, seat, intent_json FROM match_moves WHERE match_id = ? ORDER BY seq`)
      .all(id) as Array<{ seq: number; seat: string; intent_json: string }>;
    expect(moves).toEqual([
      { seq: 0, seat: 'P1', intent_json: '{"type":"play","cardIndexInHand":0,"laneId":1}' },
      { seq: 1, seat: 'P2', intent_json: '{"type":"resign"}' },
    ]);
  });

  it('applies Glicko updates only for rated matches with both seats logged in', () => {
    const alice = createUser({ provider: 'magic-link', providerSub: 'a', email: 'alice@ex.com', username: 'alice' });
    const bob = createUser({ provider: 'magic-link', providerSub: 'b', email: 'bob@ex.com', username: 'bob' });

    recordFinishedMatch({
      code: 'RATED',
      users: { P1: alice.id, P2: bob.id },
      winnerSeat: 'P1',
      resultKind: 'resign',
      timeControl: { totalMs: 60_000, incrementMs: 0 },
      rated: true,
      startedAt: 1_000,
      endedAt: 2_000,
      initialState: makeInitialState(),
      moves: [],
    });
    const aR = getRating(alice.id);
    const bR = getRating(bob.id);
    expect(aR.rating).toBeGreaterThan(1500);
    expect(bR.rating).toBeLessThan(1500);
    expect(aR.gamesPlayed).toBe(1);
    expect(bR.gamesPlayed).toBe(1);
  });

  it('casual matches leave ratings alone but still persist the row', () => {
    const a = createUser({ provider: 'magic-link', providerSub: 'a', email: 'alice@ex.com', username: 'alice' });
    const b = createUser({ provider: 'magic-link', providerSub: 'b', email: 'bob@ex.com', username: 'bob' });
    recordFinishedMatch({
      code: 'CASUAL',
      users: { P1: a.id, P2: b.id },
      winnerSeat: 'P2',
      resultKind: 'resign',
      timeControl: null,
      rated: false,
      startedAt: 1,
      endedAt: 2,
      initialState: makeInitialState(),
      moves: [],
    });
    expect(getRating(a.id).rating).toBe(1500);
    expect(getRating(a.id).gamesPlayed).toBe(0);
  });

  it('guest vs logged-in is stored but never updates ratings', () => {
    const a = createUser({ provider: 'magic-link', providerSub: 'a', email: 'alice@ex.com', username: 'alice' });
    recordFinishedMatch({
      code: 'GUEST',
      users: { P1: a.id, P2: null },
      winnerSeat: 'P1',
      resultKind: 'regulation',
      timeControl: { totalMs: 60_000, incrementMs: 0 },
      rated: true, // even if the caller said rated, nulls guard the update
      startedAt: 1,
      endedAt: 2,
      initialState: makeInitialState(),
      moves: [],
    });
    expect(getRating(a.id).rating).toBe(1500);
  });

  it('recentMatchesForUser returns a newest-first list with opponent + viewer result', () => {
    const a = createUser({ provider: 'magic-link', providerSub: 'a', email: 'alice@ex.com', username: 'alice' });
    const b = createUser({ provider: 'magic-link', providerSub: 'b', email: 'bob@ex.com', username: 'bob' });

    recordFinishedMatch({
      code: 'OLD',
      users: { P1: a.id, P2: b.id },
      winnerSeat: 'P2',
      resultKind: 'resign',
      timeControl: { totalMs: 60_000, incrementMs: 0 },
      rated: true,
      startedAt: 10,
      endedAt: 20,
      initialState: makeInitialState(),
      moves: [],
    });
    recordFinishedMatch({
      code: 'NEW',
      users: { P1: b.id, P2: a.id }, // a sits as P2 this time
      winnerSeat: 'P2',
      resultKind: 'regulation',
      timeControl: { totalMs: 60_000, incrementMs: 0 },
      rated: true,
      startedAt: 100,
      endedAt: 200,
      initialState: makeInitialState(),
      moves: [],
    });

    const rows = recentMatchesForUser(a.id);
    expect(rows).toHaveLength(2);
    expect(rows[0].code).toBe('NEW'); // newest first
    expect(rows[0].viewerSeat).toBe('P2');
    expect(rows[0].viewerResult).toBe('win');
    expect(rows[0].opponentUsername).toBe('bob');
    expect(rows[1].viewerResult).toBe('loss');
  });

  it('loadMatchById returns the full deal + intent log for replay', () => {
    const a = createUser({ provider: 'magic-link', providerSub: 'a', email: 'alice@ex.com', username: 'alice' });
    const b = createUser({ provider: 'magic-link', providerSub: 'b', email: 'bob@ex.com', username: 'bob' });
    const initial = makeInitialState();
    const result = recordFinishedMatch({
      code: 'REPLY',
      users: { P1: a.id, P2: b.id },
      winnerSeat: 'P1',
      resultKind: 'resign',
      timeControl: { totalMs: 60_000, incrementMs: 0 },
      rated: false,
      startedAt: 1,
      endedAt: 2,
      initialState: initial,
      moves: [
        { seat: 'P1', intent: { type: 'play', cardIndexInHand: 0, laneId: 1 }, timestamp: 1 },
        { seat: 'P2', intent: { type: 'resign' }, timestamp: 2 },
      ],
    });
    const replay = loadMatchById(result.matchId);
    expect(replay).not.toBeNull();
    expect(replay?.code).toBe('REPLY');
    expect(replay?.players.P1.username).toBe('alice');
    expect(replay?.players.P2.username).toBe('bob');
    expect(replay?.moves).toHaveLength(2);
    expect(replay?.initialState?.deck.length).toBe(initial.deck.length);
    expect(loadMatchById('does-not-exist-1234567890aa')).toBeNull();
  });
});
