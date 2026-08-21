/**
 * Per-variant leaderboards. Ranks logged-in accounts by their Glicko rating
 * in a variant, excluding provisional players (RD still wide) and anyone with
 * zero rated games, so the board reflects settled, active competitors rather
 * than a wall of 1500s. Guests never appear (they have no rating row).
 *
 * Win counts come from the `matches` table (rated wins in that variant); the
 * rest comes from the per-variant `ratings` row.
 */

import { db } from './db.ts';
import type { GameVariant } from '../game/types.ts';
import type {
  LeaderboardEntry,
  LeaderboardResponse,
  LeaderboardSelf,
} from '../protocol/types.ts';

/** RD at/below which a rating is considered settled (matches the `?`
 *  provisional threshold used in the UI). */
const SETTLED_RD = 110;
export const LEADERBOARD_PAGE_SIZE = 25;

/** SQL fragment: rated wins for a user in a variant. Legacy matches with no
 *  variant recorded in their initial state count as classic. */
const WINS_SUBQUERY = `
  (SELECT COUNT(*) FROM matches m
     WHERE m.rated = 1 AND m.winner_id = @userCol
       AND COALESCE(json_extract(m.initial_state_json, '$.config.variant'), 'classic') = @variant)`;

export function getLeaderboard(
  variant: GameVariant,
  page: number,
  viewerUserId: string | null,
): LeaderboardResponse {
  const pageSize = LEADERBOARD_PAGE_SIZE;
  const safePage = Number.isFinite(page) && page > 0 ? Math.floor(page) : 0;
  const offset = safePage * pageSize;

  const total = (
    db
      .prepare(
        `SELECT COUNT(*) AS c FROM ratings
          WHERE variant = ? AND rd <= ? AND games_played > 0`,
      )
      .get(variant, SETTLED_RD) as { c: number }
  ).c;

  const rows = db
    .prepare(
      `SELECT u.id AS userId, u.username AS username, u.avatar_url AS avatarUrl,
              r.rating AS rating, r.games_played AS gamesPlayed,
              ${WINS_SUBQUERY.replace('@userCol', 'u.id')} AS wins
         FROM ratings r
         JOIN users u ON u.id = r.user_id
        WHERE r.variant = @variant AND r.rd <= @rd AND r.games_played > 0
        ORDER BY r.rating DESC, u.username ASC
        LIMIT @limit OFFSET @offset`,
    )
    .all({ variant, rd: SETTLED_RD, limit: pageSize, offset }) as Array<{
      userId: string;
      username: string;
      avatarUrl: string | null;
      rating: number;
      gamesPlayed: number;
      wins: number;
    }>;

  const entries: LeaderboardEntry[] = rows.map((r, i) => ({
    rank: offset + i + 1,
    userId: r.userId,
    username: r.username,
    avatarUrl: r.avatarUrl,
    rating: Math.round(r.rating),
    gamesPlayed: r.gamesPlayed,
    wins: r.wins,
  }));

  return {
    variant,
    entries,
    total,
    page: safePage,
    pageSize,
    you: viewerUserId ? getSelf(variant, viewerUserId) : null,
  };
}

function getSelf(variant: GameVariant, userId: string): LeaderboardSelf {
  const row = db
    .prepare(
      `SELECT rating, rd, games_played AS gamesPlayed
         FROM ratings WHERE user_id = ? AND variant = ?`,
    )
    .get(userId, variant) as
    | { rating: number; rd: number; gamesPlayed: number }
    | undefined;
  const wins = (
    db
      .prepare(
        `SELECT COUNT(*) AS c FROM matches m
          WHERE m.rated = 1 AND m.winner_id = ?
            AND COALESCE(json_extract(m.initial_state_json, '$.config.variant'), 'classic') = ?`,
      )
      .get(userId, variant) as { c: number }
  ).c;
  const ranked = !!row && row.rd <= SETTLED_RD && row.gamesPlayed > 0;
  let rank: number | null = null;
  if (ranked && row) {
    const above = (
      db
        .prepare(
          `SELECT COUNT(*) AS c FROM ratings
            WHERE variant = ? AND rd <= ? AND games_played > 0 AND rating > ?`,
        )
        .get(variant, SETTLED_RD, row.rating) as { c: number }
    ).c;
    rank = above + 1;
  }
  return {
    ranked,
    rank,
    rating: row ? Math.round(row.rating) : 1500,
    gamesPlayed: row ? row.gamesPlayed : 0,
    wins,
  };
}
