-- Make `signup_intents.email` nullable.
--
-- OAuth sign-ins (Google) deliberately store NO email: we key the account on
-- the provider `sub` only, so a DB breach can't map accounts to email
-- addresses. The signup-intent row that bridges "OAuth verified" → "user
-- picked a username" therefore needs to allow a NULL email.
--
-- SQLite has no `ALTER COLUMN`, so rebuild the table with the relaxed column
-- and copy the rows over. `signup_intents` has no foreign keys (in or out) and
-- nothing references it, so a plain rebuild inside the migration transaction is
-- safe. Magic-link intents (email NOT NULL in practice) copy over unchanged.
CREATE TABLE signup_intents_new (
  id              TEXT PRIMARY KEY,
  email           TEXT,
  provider        TEXT NOT NULL,
  provider_sub    TEXT NOT NULL,
  created_at      INTEGER NOT NULL,
  expires_at      INTEGER NOT NULL,
  user_agent      TEXT,
  ip              TEXT
);

INSERT INTO signup_intents_new
  (id, email, provider, provider_sub, created_at, expires_at, user_agent, ip)
SELECT id, email, provider, provider_sub, created_at, expires_at, user_agent, ip
  FROM signup_intents;

DROP TABLE signup_intents;
ALTER TABLE signup_intents_new RENAME TO signup_intents;
CREATE INDEX idx_signup_intents_expires ON signup_intents(expires_at);
