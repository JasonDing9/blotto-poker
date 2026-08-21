-- Split ratings per game variant.
--
-- Classic and Category Registry are genuinely different games, so a single
-- shared rating conflated two skills. Re-key `ratings` on (user_id, variant)
-- so each player has an independent Glicko-2 rating per variant.
--
-- SQLite can't change a PRIMARY KEY in place, so rebuild the table. Existing
-- rows are migrated to the `classic` variant (that's where almost all rated
-- play has happened, and registry bots/rated play weren't shipped yet). Then
-- backfill a default row for every user × variant combination that's still
-- missing, so every account has an explicit row for both variants.
CREATE TABLE ratings_new (
  user_id        TEXT    NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  variant        TEXT    NOT NULL,
  rating         REAL    NOT NULL DEFAULT 1500,
  rd             REAL    NOT NULL DEFAULT 350,
  volatility     REAL    NOT NULL DEFAULT 0.06,
  games_played   INTEGER NOT NULL DEFAULT 0,
  last_played_at INTEGER,
  PRIMARY KEY (user_id, variant)
);

-- Carry every existing rating over as the player's classic rating.
INSERT INTO ratings_new
  (user_id, variant, rating, rd, volatility, games_played, last_played_at)
SELECT user_id, 'classic', rating, rd, volatility, games_played, last_played_at
  FROM ratings;

DROP TABLE ratings;
ALTER TABLE ratings_new RENAME TO ratings;

-- Backfill default rows so every user has an explicit (classic + registry)
-- pair. `INSERT OR IGNORE` skips users who already have the row from the copy
-- above.
INSERT OR IGNORE INTO ratings (user_id, variant)
  SELECT id, 'classic' FROM users;
INSERT OR IGNORE INTO ratings (user_id, variant)
  SELECT id, 'category-registry' FROM users;
