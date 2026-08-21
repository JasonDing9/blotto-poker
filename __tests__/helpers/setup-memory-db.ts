/**
 * Vitest setup file (via `setupFiles` in `vitest.config.ts`). Runs before
 * each test file so `process.env.BLOTTO_DB_PATH` is `:memory:` BEFORE any
 * `server/db.ts` import — it's important the env var is set before the
 * module is first evaluated, since `resolveDbPath()` runs at import time.
 */
process.env.BLOTTO_DB_PATH = ':memory:';
