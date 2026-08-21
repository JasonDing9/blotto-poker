-- Initial schema for accounts, sessions, ratings, matches, and move history.
-- Forward-only: any schema change ships as a new NNN_*.sql file that runs
-- after this one.

-- Player accounts. `provider` is the OAuth provider id ("magic-link",
-- "google", "discord", ...), `provider_sub` is the stable subject from that
-- provider (email for magic-link, sub claim for OIDC). A user may have
-- multiple OAuth logins over time; we key on (provider, provider_sub) for
-- uniqueness but keep a separate `users.id` so account merges down the line
-- don't require rewriting foreign keys.
CREATE TABLE users (
  id             TEXT PRIMARY KEY,
  created_at     INTEGER NOT NULL,
  email          TEXT,                    -- may be NULL for OAuth-only
  username       TEXT NOT NULL UNIQUE,
  avatar_url     TEXT,
  provider       TEXT NOT NULL,
  provider_sub   TEXT NOT NULL
);
CREATE UNIQUE INDEX idx_users_provider ON users(provider, provider_sub);
CREATE INDEX idx_users_email ON users(email);

-- Login sessions. Cookies carry the session `id`; everything else (user,
-- expiry, last-seen) is looked up server-side on each authenticated request.
CREATE TABLE sessions (
  id           TEXT PRIMARY KEY,
  user_id      TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  created_at   INTEGER NOT NULL,
  expires_at   INTEGER NOT NULL,
  user_agent   TEXT,
  ip           TEXT
);
CREATE INDEX idx_sessions_user ON sessions(user_id);
CREATE INDEX idx_sessions_expires ON sessions(expires_at);

-- Magic-link challenges. A short-lived, single-use token that, when visited,
-- upgrades a browser to a signed-in session. We scrub consumed + expired rows
-- on a lazy cron; the `consumed_at` column doubles as the "has been used"
-- flag (non-null = burned).
CREATE TABLE magic_links (
  token        TEXT PRIMARY KEY,
  email        TEXT NOT NULL,
  created_at   INTEGER NOT NULL,
  expires_at   INTEGER NOT NULL,
  consumed_at  INTEGER,
  ip           TEXT
);
CREATE INDEX idx_magic_links_email ON magic_links(email);
CREATE INDEX idx_magic_links_expires ON magic_links(expires_at);

-- Glicko-2 rating state, one row per user. Seeded at account creation with
-- defaults (1500, 350, 0.06). Rating period = end of each rated match.
CREATE TABLE ratings (
  user_id        TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
  rating         REAL NOT NULL DEFAULT 1500,
  rd             REAL NOT NULL DEFAULT 350,
  volatility     REAL NOT NULL DEFAULT 0.06,
  games_played   INTEGER NOT NULL DEFAULT 0,
  last_played_at INTEGER
);

-- Completed matches. `result_kind` distinguishes normal-win vs timeout vs
-- resign vs disconnect-adjudicated claim vs abort (which never writes a row,
-- so really this column is one of the four "real outcome" values). `rated`
-- captures the Rated/Casual toggle at the time of match creation — if either
-- seat was a guest, or the time control was untimed, `rated` is false.
CREATE TABLE matches (
  id                 TEXT PRIMARY KEY,
  code               TEXT NOT NULL,
  p1_id              TEXT REFERENCES users(id) ON DELETE SET NULL,
  p2_id              TEXT REFERENCES users(id) ON DELETE SET NULL,
  winner_id          TEXT REFERENCES users(id) ON DELETE SET NULL,
  winner_seat        TEXT CHECK (winner_seat IN ('P1','P2','Draw')),
  result_kind        TEXT NOT NULL CHECK (
                       result_kind IN ('regulation','timeout','resign','adjudicated')
                     ),
  time_control_json  TEXT,        -- null for untimed; otherwise JSON of {totalMs,incrementMs}
  rated              INTEGER NOT NULL DEFAULT 0,
  started_at         INTEGER NOT NULL,
  ended_at           INTEGER NOT NULL
);
CREATE INDEX idx_matches_p1 ON matches(p1_id);
CREATE INDEX idx_matches_p2 ON matches(p2_id);
CREATE INDEX idx_matches_ended ON matches(ended_at);

-- Move-by-move history. One row per intent that was actually applied to the
-- authoritative state. Lets the profile page reconstruct a replay without
-- keeping the whole GameState around per match.
CREATE TABLE match_moves (
  match_id     TEXT NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
  seq          INTEGER NOT NULL,
  seat         TEXT NOT NULL CHECK (seat IN ('P1','P2')),
  intent_json  TEXT NOT NULL,
  timestamp    INTEGER NOT NULL,
  PRIMARY KEY (match_id, seq)
);
