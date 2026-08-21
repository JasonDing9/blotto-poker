#!/bin/sh
# Container entrypoint. If Litestream is configured (LITESTREAM_R2_BUCKET set
# via Fly secrets), restore the DB from R2 when the local copy is missing,
# then run the server under Litestream so every write is replicated. If it is
# not configured, just run the server, so the app still boots in dev or before
# the R2 secrets are set.
set -e

DB_PATH="${BLOTTO_DB_PATH:-/data/blotto.sqlite3}"
APP_CMD="./node_modules/.bin/tsx server/server.ts"

if [ -n "$LITESTREAM_R2_BUCKET" ]; then
  echo "[entrypoint] Litestream configured; restoring if needed, then replicating."
  # Only restores when the local DB is absent AND a replica exists, so an
  # existing volume DB is never overwritten.
  litestream restore -if-db-not-exists -if-replica-exists "$DB_PATH"
  # Litestream becomes PID 1: it forwards signals to the server and flushes
  # the final WAL to R2 on shutdown (SIGTERM from Fly).
  exec litestream replicate -exec "$APP_CMD"
else
  echo "[entrypoint] LITESTREAM_R2_BUCKET unset; starting without backup."
  exec $APP_CMD
fi
