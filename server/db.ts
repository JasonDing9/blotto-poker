/**
 * SQLite plumbing. We use `better-sqlite3` for synchronous, transaction-safe
 * access inside the single-process Node server — no async overhead, no
 * connection pooling to reason about, and WAL mode keeps reads parallel to
 * writes. The DB path is configurable so dev runs against `data/blotto.sqlite3`
 * in the repo while production mounts `/data/` as a Fly volume.
 *
 * Migrations are plain SQL files dropped into `server/migrations/` with a
 * `NNN_*.sql` prefix. On startup we apply every migration whose version hasn't
 * been recorded in the `_migrations` table, in filename order. There is no
 * rollback primitive — forward-only — because any revert is handled by a new
 * migration that undoes the change.
 */

import Database from 'better-sqlite3';
import { readdirSync, readFileSync, mkdirSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

/**
 * Resolve the DB path:
 *   1. `BLOTTO_DB_PATH` env override (tests, ad-hoc).
 *   2. `/data/blotto.sqlite3` when the `/data` mount is present (Fly volume).
 *   3. `data/blotto.sqlite3` under the repo root for local dev.
 *
 * The `data/` directory is created on first run so a fresh checkout doesn't
 * need any filesystem setup before `npm run dev` succeeds.
 */
function resolveDbPath(): string {
  const override = process.env.BLOTTO_DB_PATH;
  if (override && override.length > 0) {
    // `:memory:` is the SQLite in-memory DB sentinel — resolving it would
    // turn it into a real filename, so preserve it verbatim (used by tests).
    if (override === ':memory:') return override;
    return path.resolve(override);
  }

  // On Fly.io we mount a volume at `/data`. If it exists, land the DB there
  // so writes survive VM restarts.
  try {
    const stat = statSync('/data');
    if (stat && stat.isDirectory()) {
      return path.join('/data', 'blotto.sqlite3');
    }
  } catch {
    /* no volume — use local */
  }

  const localDir = path.resolve(__dirname, '../data');
  try {
    mkdirSync(localDir, { recursive: true });
  } catch {
    /* directory may already exist, which is fine */
  }
  return path.join(localDir, 'blotto.sqlite3');
}

export const db: Database.Database = new Database(resolveDbPath());
// WAL keeps readers non-blocking while writes commit — a big win for the
// match-move insert path, which is hot.
db.pragma('journal_mode = WAL');
// Foreign keys are opt-in in SQLite; every table here relies on them.
db.pragma('foreign_keys = ON');

// Apply migrations at startup. Doing it inline (rather than in a separate
// binary) keeps `npm start` a single command on Fly.
applyMigrations();

function applyMigrations() {
  db.exec(`
    CREATE TABLE IF NOT EXISTS _migrations (
      version TEXT PRIMARY KEY,
      applied_at INTEGER NOT NULL
    );
  `);

  const applied = new Set(
    db
      .prepare(`SELECT version FROM _migrations`)
      .all()
      .map((r) => (r as { version: string }).version),
  );

  const dir = path.resolve(__dirname, 'migrations');
  let entries: string[];
  try {
    entries = readdirSync(dir).filter((f) => f.endsWith('.sql')).sort();
  } catch {
    // No migrations directory → nothing to apply. Happens in tests where the
    // entire server is mocked; production always ships with migrations.
    return;
  }

  const insert = db.prepare(
    `INSERT INTO _migrations (version, applied_at) VALUES (?, ?)`,
  );
  const runAll = db.transaction((pending: string[]) => {
    for (const file of pending) {
      const sql = readFileSync(path.join(dir, file), 'utf8');
      // Each migration file is run as a single exec (multiple statements
      // welcome). Throwing here rolls back the outer transaction, which is
      // exactly what we want — half-applied migrations should never persist.
      db.exec(sql);
      insert.run(file, Date.now());
      console.log(`[blotto-db] applied migration ${file}`);
    }
  });

  const pending = entries.filter((f) => !applied.has(f));
  if (pending.length === 0) return;
  runAll(pending);
}

/** Graceful shutdown — flush the WAL and close the handle. Called from the
 *  server's SIGTERM handler so a `fly deploy` doesn't drop an open DB. */
export function closeDb() {
  try {
    db.close();
  } catch {
    /* ignore double-close */
  }
}
