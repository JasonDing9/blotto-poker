-- Adds the data the new "pick your username" signup flow and the
-- profile-page username-change feature need.
--
-- 1. `signup_intents` is a short-lived row inserted after a magic link is
--    successfully verified for an email that doesn't yet have an account.
--    The row holds the verified identity (provider + sub + email) along
--    with a token that the client carries in a cookie until the user
--    chooses a username and posts it back. Once the username is committed
--    we delete the intent, create the real `users` row, and mint a session
--    in a single transaction.
--
-- 2. `users.username_changed_at` powers the 60-day cooldown on voluntary
--    username changes. NULL = never changed (initial signup pick).
CREATE TABLE signup_intents (
  id              TEXT PRIMARY KEY,
  email           TEXT NOT NULL,
  provider        TEXT NOT NULL,
  provider_sub    TEXT NOT NULL,
  created_at      INTEGER NOT NULL,
  expires_at      INTEGER NOT NULL,
  user_agent      TEXT,
  ip              TEXT
);
CREATE INDEX idx_signup_intents_expires ON signup_intents(expires_at);

ALTER TABLE users ADD COLUMN username_changed_at INTEGER;
