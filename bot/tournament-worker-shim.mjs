// Worker entrypoint: registers the tsx ESM loader on the worker's
// own module loader before importing the real `.ts` worker module.
//
// We can't rely on the parent process's `--import` reaching here:
// `--import` flags don't propagate to worker threads, and trying to
// pass them via `execArgv` is brittle (varies by Node version + tsx
// version, and on some Node 22.x point releases tsx/esm fails to
// register without an explicit programmatic call).
//
// The `tsx/esm/api` module exports `register()` which installs the
// loader and returns a handle. Calling it here means the worker can
// import `./tournament-worker.ts` directly afterwards regardless of
// how it was spawned.
import { register } from 'tsx/esm/api';
register();
await import('./tournament-worker.ts');
