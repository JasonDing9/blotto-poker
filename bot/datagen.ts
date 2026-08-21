/**
 * Self-play data generator (single-process CLI).
 *
 * Runs N games of bot-vs-bot in this process, capturing at every
 * decision point:
 *   - the public-view game state from the seat-to-move's perspective
 *     (this becomes the network input at training time)
 *   - the MCTS root visit distribution (the policy target)
 *   - the side-to-move and game id
 *
 * On game end, logs the winner so the value target (+1 / 0 / -1 from
 * each seat's perspective) can be filled in by the training script.
 *
 * For multi-process runs use `bot/datagen-launcher.ts` — it spawns N
 * `bot/datagen-worker.ts` IPC workers and serializes their output into
 * a single JSONL file. This file remains the canonical reference for
 * the JSONL contract (manifest → decisions → game_ends) and is what
 * drives the integration tests.
 *
 * Output format: append-only JSONL. Each line is one of:
 *   { type: 'manifest',  config, configHash, baseSeed, ... }
 *   { type: 'decision',  gameId, turn, seat, state, rootVisits, played }
 *   { type: 'game_end',  gameId, winner, turns, durationMs }
 *
 * --- Resume / crash safety ---
 *
 * Three guarantees:
 *
 * 1. **Atomic per-game commits.** Every record from a single game is
 *    buffered in memory while the game plays, then appended to the
 *    output in one `fs.appendFileSync` call. Either the entire game
 *    appears in the file or none of it does — `appendFileSync` is
 *    atomic for buffer sizes < pipe buffer (4-64 KiB on most systems);
 *    a single Blotto game's records are well under that.
 *
 * 2. **Idempotent restart.** Game seeds are derived deterministically
 *    from `(baseSeed, gameId)`. On startup we scan the output for
 *    `game_end` records and skip those gameIds. Re-running the same
 *    command picks up exactly where it left off and produces a
 *    bit-identical continuation of the previous run.
 *
 * 3. **Config drift detection.** A `manifest` record at the top of
 *    the file pins the BotConfig used. Resuming with a mismatched
 *    config (different difficulty, budget, exploration) refuses to
 *    proceed unless `--force` is passed, so we don't silently mix
 *    incompatible training data.
 *
 * SIGINT / SIGTERM are handled gracefully: the in-flight game finishes
 * its flush, then the process exits.
 *
 * --- Run ---
 *
 *   npx tsx bot/datagen.ts --games 100 --out bot/data/selfplay-test.jsonl
 *   npx tsx bot/datagen.ts --games 100000 --difficulty medium \
 *       --budget-ms 200 --exploration-moves 12 \
 *       --out bot/data/selfplay-gen0.jsonl
 *
 * Resume an interrupted run by re-running the same command.
 */
import * as fs from 'node:fs';
import * as path from 'node:path';
import type { GameVariant } from '../game/types.ts';
import type { BotConfig, BotDifficulty } from './types.ts';
import { PRESETS } from './types.ts';
import {
  type AnyRecord,
  type ManifestRecord,
  configHash,
  gameSeed,
  mulberry32,
  playOneGame,
  scanForResume,
} from './datagen-core.ts';

// --- CLI ---

interface ParsedArgs {
  games: number;
  out: string;
  difficulty: BotDifficulty;
  budgetMs?: number;
  explorationMoves: number;
  baseSeed: number;
  progressEvery: number;
  force: boolean;
  maxTurns: number;
  variant: GameVariant;
}

function parseArgs(argv: string[]): ParsedArgs {
  let games = 1000;
  let out = 'bot/data/selfplay.jsonl';
  let difficulty: BotDifficulty = 'medium';
  let budgetMs: number | undefined;
  let explorationMoves = 10;
  let baseSeed = 1;
  let progressEvery = 25;
  let force = false;
  let maxTurns = 400;
  let variant: GameVariant = 'classic';
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--games') games = Number(argv[++i]) || games;
    else if (a === '--out') out = argv[++i] ?? out;
    else if (a === '--difficulty') {
      const d = argv[++i];
      if (d === 'easy' || d === 'medium' || d === 'hard') difficulty = d;
      else throw new Error(`unknown difficulty ${d}`);
    } else if (a === '--budget-ms') budgetMs = Number(argv[++i]) || budgetMs;
    else if (a === '--exploration-moves')
      explorationMoves = Number(argv[++i]) || explorationMoves;
    else if (a === '--seed') baseSeed = Number(argv[++i]) || baseSeed;
    else if (a === '--progress-every')
      progressEvery = Number(argv[++i]) || progressEvery;
    else if (a === '--max-turns') maxTurns = Number(argv[++i]) || maxTurns;
    else if (a === '--force') force = true;
    else if (a === '--variant') {
      const v = argv[++i];
      if (v === 'classic' || v === 'category-registry') variant = v;
      else throw new Error(`unknown variant ${v}`);
    } else if (a === '--help' || a === '-h') {
      printHelp();
      process.exit(0);
    } else {
      console.error(`unknown arg: ${a}`);
      process.exit(2);
    }
  }
  return {
    games,
    out,
    difficulty,
    budgetMs,
    explorationMoves,
    baseSeed,
    progressEvery,
    force,
    maxTurns,
    variant,
  };
}

function printHelp(): void {
  // eslint-disable-next-line no-console
  console.log(
    [
      'Self-play data generator for Blotto Poker (single process).',
      '',
      'Usage: npx tsx bot/datagen.ts [options]',
      '',
      'Options:',
      '  --games N              total games to generate (default 1000)',
      '  --out FILE             output JSONL (default bot/data/selfplay.jsonl)',
      "  --difficulty LEVEL     'easy' | 'medium' | 'hard' (default medium)",
      '  --budget-ms N          override per-decision budget (default: difficulty preset)',
      '  --exploration-moves N  sample first N moves from MCTS visits for variety (default 10)',
      '  --seed N               base seed; used to derive each game seed (default 1)',
      '  --progress-every N     log progress every N games (default 25)',
      '  --max-turns N          safety limit on game length (default 400)',
      "  --variant V            'classic' | 'category-registry' (default classic)",
      '  --force                overwrite-mismatched-manifest (resume safety bypass)',
      '',
      'Resume: re-run the same command — completed games are skipped.',
      'For parallel data gen across many CPU cores, see bot/datagen-launcher.ts.',
    ].join('\n'),
  );
}

// --- Output sink ---

function ensureDir(p: string): void {
  fs.mkdirSync(path.dirname(p), { recursive: true });
}

function appendRecords(file: string, records: AnyRecord[]): void {
  // Single appendFileSync is atomic for our small per-game payload —
  // the kernel's write(2) is atomic for sizes under PIPE_BUF (typically
  // 4-64 KiB). A whole game's worth of records is well under that, so
  // we never see a half-written game in the file.
  let buf = '';
  for (const r of records) buf += JSON.stringify(r) + '\n';
  fs.appendFileSync(file, buf);
}

// --- Main ---

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  const preset = PRESETS[args.difficulty];
  const config: BotConfig = {
    ...preset,
    budgetMs: args.budgetMs ?? preset.budgetMs,
  };
  const ch = configHash(config, args.explorationMoves, args.baseSeed, args.variant);
  ensureDir(args.out);

  const scan = await scanForResume(args.out);
  const isFreshFile = !fs.existsSync(args.out) || fs.statSync(args.out).size === 0;

  if (!isFreshFile) {
    if (!scan.manifest) {
      console.error(
        `output ${args.out} exists but has no manifest line; refusing to append. ` +
          `Use --out a different file or delete this one.`,
      );
      process.exit(2);
    }
    if (scan.manifest.configHash !== ch && !args.force) {
      console.error(
        `manifest mismatch in ${args.out}: existing configHash ${scan.manifest.configHash} ` +
          `≠ this run's ${ch}. Re-run with --force to bypass (NOT recommended — mixed config ` +
          `produces incompatible training data) or use a different --out.`,
      );
      process.exit(3);
    }
    if (scan.truncatedTail) {
      fs.truncateSync(args.out, scan.validBytes);
      console.warn(
        `note: ${args.out} ended with a partially-written record. Truncated ${
          fs.statSync(args.out).size === scan.validBytes ? 'cleanly' : 'with residue'
        } at byte ${scan.validBytes}; the affected game will be regenerated deterministically from its seed.`,
      );
    }
    if (scan.orphanDecisions > 0) {
      console.warn(
        `note: ${scan.orphanDecisions} decision record(s) had no matching game_end ` +
          `(crash mid-game). These are ignored on resume; the games will replay.`,
      );
    }
    console.log(
      `resuming ${args.out} — ${scan.completedGameIds.size} games already complete, ` +
        `${scan.completedDecisions} decisions logged.`,
    );
  } else {
    const manifest: ManifestRecord = {
      type: 'manifest',
      configHash: ch,
      config,
      explorationMoves: args.explorationMoves,
      baseSeed: args.baseSeed,
      difficulty: args.difficulty,
      variant: args.variant,
      createdAt: new Date().toISOString(),
    };
    appendRecords(args.out, [manifest]);
    console.log(
      `fresh run — manifest written to ${args.out} (variant=${args.variant})`,
    );
  }

  let stopRequested = false;
  for (const sig of ['SIGINT', 'SIGTERM']) {
    process.on(sig, () => {
      if (stopRequested) {
        console.error(`\n${sig} received twice — hard exit; active game buffer dropped.`);
        process.exit(130);
      }
      stopRequested = true;
      console.error(`\n${sig} received — finishing current game then stopping. ^C again to abort.`);
    });
  }

  const stats = {
    p1Wins: 0,
    p2Wins: 0,
    draws: 0,
    decisions: 0,
    iterations: 0,
    decisionMs: 0,
    games: 0,
    skippedTurns: 0,
  };
  const t0 = Date.now();
  let lastProgressAt = Date.now();

  for (let gameId = 0; gameId < args.games; gameId++) {
    if (stopRequested) {
      console.log(`stopping at gameId=${gameId} (graceful).`);
      break;
    }
    if (scan.completedGameIds.has(gameId)) continue;

    const seed = gameSeed(args.baseSeed, gameId);
    const rng = mulberry32(seed);
    const result = await playOneGame(
      gameId,
      config,
      {
        maxTurns: args.maxTurns,
        explorationMoves: args.explorationMoves,
        variant: args.variant,
      },
      rng,
    );
    appendRecords(args.out, result.records);

    stats.games++;
    stats.skippedTurns += result.skippedTurns;
    if (result.winner === 'P1') stats.p1Wins++;
    else if (result.winner === 'P2') stats.p2Wins++;
    else stats.draws++;
    for (const r of result.records) {
      if (r.type === 'decision') {
        stats.decisions++;
        stats.iterations += r.iterations;
        stats.decisionMs += r.decisionMs;
      }
    }

    if (stats.games % args.progressEvery === 0) {
      const elapsed = (Date.now() - t0) / 1000;
      const sinceLast = (Date.now() - lastProgressAt) / 1000;
      lastProgressAt = Date.now();
      const remaining = args.games - (gameId + 1);
      const ratePerGame = elapsed / stats.games;
      const eta = ratePerGame * remaining;
      console.log(
        [
          `[gameId=${gameId}]`,
          `done ${stats.games}/${args.games}`,
          `(${stats.p1Wins}/${stats.p2Wins}/${stats.draws}` +
            ` w/l/d, ${(stats.decisionMs / Math.max(1, stats.decisions)).toFixed(0)}ms/move,` +
            ` ${(stats.iterations / Math.max(1, stats.decisions)).toFixed(0)} iters/move,` +
            ` ${stats.skippedTurns} skipped)`,
          `last ${args.progressEvery} took ${sinceLast.toFixed(1)}s`,
          `ETA ${formatSeconds(eta)}`,
        ].join(' '),
      );
    }
  }

  const totalSec = (Date.now() - t0) / 1000;
  console.log(
    [
      'done.',
      `wrote ${stats.games} games (${stats.decisions} decisions, ${stats.skippedTurns} skipped turns)`,
      `in ${totalSec.toFixed(1)}s`,
      `(avg ${(totalSec / Math.max(1, stats.games)).toFixed(1)}s/game)`,
      `→ ${args.out}`,
    ].join(' '),
  );
}

function formatSeconds(s: number): string {
  if (s < 60) return `${s.toFixed(0)}s`;
  if (s < 3600) return `${(s / 60).toFixed(1)}m`;
  if (s < 86400) return `${(s / 3600).toFixed(1)}h`;
  return `${(s / 86400).toFixed(1)}d`;
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
