import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    include: ['**/*.test.ts'],
    // DOM tests aren't a priority yet — the UI surface is rendered by
    // hand-written code, so we're focused on the pure logic / server
    // behaviour. Flip to 'jsdom' later when we want to unit-test
    // `ui/*` components.
    environment: 'node',
    // Allow tests to import .ts with explicit extensions (matches the rest
    // of the codebase, which uses `import '../foo.ts'` because we run the
    // server under tsx/Node ESM).
    globals: false,
    // Any test that imports `server/db.ts` (directly or transitively) will
    // land in an in-memory SQLite via this setup file — no test ever touches
    // the on-disk `data/blotto.sqlite3`.
    setupFiles: ['./__tests__/helpers/setup-memory-db.ts'],
    testTimeout: 10_000
  },
});
