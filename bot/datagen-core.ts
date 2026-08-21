/**
 * Shared self-play data-generation core.
 *
 * Pure compute + record types, with no file I/O and no CLI surface.
 * Three call sites consume it:
 *
 *   - `bot/datagen.ts`          — single-process CLI (small / smoke runs).
 *   - `bot/datagen-worker.ts`   — IPC worker spawned by the parallel launcher.
 *   - `bot/datagen-launcher.ts` — uses the record types and the resume
 *                                  scanner; never plays games itself.
 *
 * Splitting the pure logic out keeps each file small and removes any
 * temptation to import from `datagen.ts` (which would side-effect into
 * its `main()` invocation). Tests against the core run without spawning
 * processes; tests against the CLI / launcher exercise the full
 * pipeline.
 */
import * as crypto from 'node:crypto';
import * as fs from 'node:fs';
import * as readline from 'node:readline';
import { applyMove, applyDraw, applyMulligan, createNewGame } from '../game/engine.ts';
import { applyClaim, canClaimTower } from '../game/claim.ts';
import { VARIANT_RULES } from '../game/variants/index.ts';
import type {
  Card,
  GameState,
  GameVariant,
  HandCategory,
  PlayerId,
} from '../game/types.ts';
import type { BotConfig, BotDifficulty } from './types.ts';
import { BotSession } from './session.ts';
import type { Move } from './moves.ts';
import { moveKey, moveToIntent } from './moves.ts';
import { buildPublicView } from './observer.ts';

// ---------------------------------------------------------------------------
// Record types
// ---------------------------------------------------------------------------

export interface ManifestRecord {
  type: 'manifest';
  configHash: string;
  config: BotConfig;
  explorationMoves: number;
  baseSeed: number;
  difficulty: BotDifficulty;
  /** Game-rule variant the run was generated against. Folded into the
   *  configHash so resuming with a different `--variant` is rejected
   *  (mixing classic and registry decisions in one dataset would
   *  produce inconsistent training signal). Optional in the on-disk
   *  type so legacy pre-variant manifest lines still parse — we
   *  default to 'classic' on read. */
  variant?: GameVariant;
  /** Present on NN-driven self-play runs (gen ≥ 1). Captures the
   *  weights file and inference backend used to produce this dataset.
   *  Heuristic-actor runs (the entire gen0 corpus) leave this
   *  undefined so legacy JSONL files keep their pre-NN manifest
   *  shape. */
  nnFingerprint?: NnFingerprint;
  createdAt: string;
}

export interface CardLite {
  s: 'C' | 'D' | 'H' | 'S';
  r: number;
}

function liteCard(c: Card): CardLite {
  return { s: c.suit[0] as CardLite['s'], r: c.rank as unknown as number };
}

function liteCards(cs: Card[]): CardLite[] {
  return cs.map(liteCard);
}

export interface PublicStateRecord {
  myHand: CardLite[];
  knownInOpponentHand: CardLite[];
  faceUp: CardLite | null;
  lanes: Array<{
    id: number;
    owner: 'P1' | 'P2' | 'None';
    me: CardLite[];
    opp: CardLite[];
  }>;
  deckSize: number;
  oppHandSize: number;
  phase: 'play' | 'draw';
  turn: number;
  /** Category-registry variant only. Per-player count of how many
   *  times each face-value `HandCategory` has been claimed (i.e. the
   *  registry "burn count"). Oriented from the seat-to-move's
   *  perspective: `me` = current player's burns, `opp` = opponent's.
   *  Omitted entirely for the classic variant — the encoder reads it
   *  conditionally on the manifest's variant flag. */
  registryBurns?: {
    me: Partial<Record<HandCategory, number>>;
    opp: Partial<Record<HandCategory, number>>;
  };
  /** Category-registry variant only. Multi-slot face-up pool (3 slots).
   *  Each entry is a card or null (empty slot). Omitted for classic. */
  faceUpCards?: (CardLite | null)[];
  /** Category-registry variant only. Per-slot remaining timer (turns
   *  until the card expires and rotates). Omitted for classic. */
  faceUpTimers?: number[];
  /** Category-registry variant only. Mulligans remaining for each
   *  player, from seat-to-move's perspective. */
  mulligansLeft?: { me: number; opp: number };
}

export interface DecisionRecord {
  type: 'decision';
  gameId: number;
  turn: number;
  seat: PlayerId;
  state: PublicStateRecord;
  rootVisits: Array<{ m: Move; v: number; q: number }>;
  iterations: number;
  played: Move;
  /** Whether this decision sampled from visits (true) or argmax'd (false).
   *  Useful at training time to optionally drop exploration moves from
   *  the policy targets, or to weight them differently. */
  sampled: boolean;
  decisionMs: number;
}

export interface GameEndRecord {
  type: 'game_end';
  gameId: number;
  winner: PlayerId | 'Draw' | null;
  turns: number;
  durationMs: number;
}

export type AnyRecord = ManifestRecord | DecisionRecord | GameEndRecord;

// ---------------------------------------------------------------------------
// Deterministic RNG / seeding
// ---------------------------------------------------------------------------

/** Mulberry32 — same xorshift the tournament harness uses. Seeded from
 *  (baseSeed, gameId) so resuming reproduces identical games. */
export function mulberry32(seed: number): () => number {
  let a = seed | 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function gameSeed(baseSeed: number, gameId: number): number {
  // Mix base + id with a multiplier that gives good spread for low
  // gameIds. Same scheme tournament-worker uses.
  return ((baseSeed * 1_000_003) ^ (gameId * 2_654_435_761)) | 0;
}

// ---------------------------------------------------------------------------
// State serialization
// ---------------------------------------------------------------------------

function buildStateRecord(state: GameState, seat: PlayerId, config: BotConfig): PublicStateRecord {
  const view = buildPublicView(state, seat, config);
  const opp: PlayerId = seat === 'P1' ? 'P2' : 'P1';
  const record: PublicStateRecord = {
    myHand: liteCards(state.players[seat].hand),
    knownInOpponentHand: liteCards(view.knownInOpponentHand),
    faceUp: state.faceUpCard ? liteCard(state.faceUpCard) : null,
    lanes: state.lanes.map((l) => ({
      id: l.id,
      owner: l.owner,
      me: liteCards(l.sides[seat].cards),
      opp: liteCards(l.sides[opp].cards),
    })),
    deckSize: state.deck.length,
    oppHandSize: state.players[opp].hand.length,
    phase: state.phase,
    turn: state.turnNumber,
  };
  // Registry-variant only: emit per-player category burn counts from
  // the seat-to-move's perspective. The classic ruleset never mutates
  // `claimedCategories`, so for classic games the entries are always
  // empty arrays and `registryBurns` would just be 16 zeros — we
  // omit the field entirely there to keep classic JSONL backwards
  // compatible with pre-variant readers.
  if (state.config?.variant === 'category-registry') {
    record.registryBurns = {
      me: countBurns(state.claimedCategories?.[seat] ?? []),
      opp: countBurns(state.claimedCategories?.[opp] ?? []),
    };
    record.faceUpCards = (state.faceUpCards ?? []).map((c) => (c ? liteCard(c) : null));
    record.faceUpTimers = state.faceUpTimers ?? [];
    record.mulligansLeft = {
      me: state.mulligansLeft?.[seat] ?? 0,
      opp: state.mulligansLeft?.[opp] ?? 0,
    };
  }
  return record;
}

function countBurns(
  entries: Array<{ category: HandCategory }>,
): Partial<Record<HandCategory, number>> {
  const out: Partial<Record<HandCategory, number>> = {};
  for (const e of entries) {
    out[e.category] = (out[e.category] ?? 0) + 1;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Move sampling for exploration phase
// ---------------------------------------------------------------------------

/** Pick a move from the visit distribution, with temperature 1 sampling
 *  (probability proportional to visit count). Used during the early
 *  "exploration" portion of self-play games so the dataset has variety
 *  rather than identical openings every game.
 *
 *  Returns the chosen move plus a flag indicating whether it was the
 *  argmax (so the recorder can flag exploration vs committed moves
 *  separately for the training pipeline). */
function sampleFromVisits(
  rootVisits: Array<{ move: Move; visits: number }>,
  rng: () => number,
): { move: Move; argmax: boolean } {
  if (rootVisits.length === 0) {
    throw new Error('sampleFromVisits called with empty distribution');
  }
  let total = 0;
  for (const r of rootVisits) total += r.visits;
  if (total <= 0) {
    return { move: rootVisits[0].move, argmax: true };
  }
  const argmax = rootVisits.reduce((a, b) => (b.visits > a.visits ? b : a));
  let r = rng() * total;
  for (const stat of rootVisits) {
    r -= stat.visits;
    if (r <= 0) {
      return {
        move: stat.move,
        argmax: stat.move === argmax.move || moveKey(stat.move) === moveKey(argmax.move),
      };
    }
  }
  return { move: rootVisits[rootVisits.length - 1].move, argmax: false };
}

function applyMoveToState(state: GameState, seat: PlayerId, move: Move): GameState {
  const intent = moveToIntent(move, state, seat);
  switch (intent.type) {
    case 'play':
      return applyMove(state, {
        player: seat,
        cardIndexInHand: intent.cardIndexInHand,
        laneId: intent.laneId,
      });
    case 'draw':
      // Pass the slot through when present — the bot's policy now
      // picks the lowest non-empty face-up slot (see moveToIntent),
      // which is essential in registry mode where slot 0 can empty
      // out before slots 1/2. Without forwarding `slot` the engine
      // would default to slot 0 and throw "slot 0 is empty".
      return applyDraw(state, {
        player: seat,
        source: intent.source,
        ...(intent.source === 'faceUp' && intent.slot !== undefined
          ? { slot: intent.slot }
          : {}),
      });
    case 'claim': {
      const result = canClaimTower(state, seat, intent.laneId);
      if (!result.canClaim) throw new Error(`illegal claim on lane ${intent.laneId}`);
      return applyClaim(state, {
        player: seat,
        laneId: intent.laneId,
        cardsToReveal: result.cardsToReveal,
      });
    }
    case 'mid-mulligan':
      return applyMulligan(state, { player: seat });
    default:
      throw new Error(`unsupported intent ${(intent as { type: string }).type}`);
  }
}

// ---------------------------------------------------------------------------
// playOneGame — the core compute kernel
// ---------------------------------------------------------------------------

export interface PlayResult {
  records: AnyRecord[];
  durationMs: number;
  winner: GameState['winner'];
  turns: number;
  /** Turns where ISMCTS ran out of budget before completing a single
   *  iteration — we played the heuristic-fallback move but did NOT
   *  emit a training record for that turn. Surfaced in progress logs
   *  so a high rate is visible (it usually means the budget is too
   *  low for the current parallelism / hardware). */
  skippedTurns: number;
}

export interface PlayOneGameOptions {
  maxTurns: number;
  explorationMoves: number;
  /** Game-rule variant to play. Defaults to 'classic' so existing
   *  callers (and the classic-only training loop) keep working
   *  unchanged. The bot itself is variant-blind — every engine call
   *  inside `playOneGame` already dispatches via
   *  `game/variants/index.ts`, so flipping this is the only thing
   *  needed to switch the dataset's ruleset. */
  variant?: GameVariant;
}

/** Play one full game and produce its complete record buffer (decisions
 *  + game_end). Returns the buffer for the caller to flush atomically.
 *
 *  Each seat has its own BotSession so tree reuse compounds across
 *  decisions, mirroring the production worker's behaviour and giving
 *  the training data the same character as live games.
 *
 *  No file I/O is done here — the caller is responsible for committing
 *  the returned records to disk (or shipping them over IPC to a
 *  dedicated writer).
 */
export async function playOneGame(
  gameId: number,
  config: BotConfig,
  options: PlayOneGameOptions,
  rng: () => number,
): Promise<PlayResult> {
  const startedPlayer: PlayerId = rng() < 0.5 ? 'P1' : 'P2';
  const variant: GameVariant = options.variant ?? 'classic';
  let state = createNewGame(
    {
      startingHandSize: VARIANT_RULES[variant].startingHandSize,
      lanes: 5,
      variant,
    },
    startedPlayer,
  );

  const sessions: Record<PlayerId, BotSession> = {
    P1: new BotSession(),
    P2: new BotSession(),
  };

  const records: AnyRecord[] = [];
  const start = Date.now();
  let turns = 0;
  let skippedTurns = 0;

  while (!state.winner && turns < options.maxTurns) {
    const seat = state.currentPlayer;
    const t0 = Date.now();
    const result = await sessions[seat].decide(state, seat, config, rng);
    const decisionMs = Date.now() - t0;

    // The MCTS root distribution gives us:
    //   - the policy target (visit-count distribution)
    //   - the action to play (argmax of visits, optionally sampled
    //     during the early exploration phase)
    //
    // Edge case: under heavy CPU contention (many parallel shards
    // fighting for cores) the search can occasionally fail to
    // complete a single iteration within the budget, in which case
    // ismcts.ts returns `rootStats: []` and a fallback `bestMove`
    // from a one-shot heuristic. We must NOT try to sample from an
    // empty distribution, AND we must NOT record this turn into the
    // training data — an empty visit distribution gives the policy
    // head nothing to learn from and would produce a NaN loss in the
    // masked-softmax in train.py. The bot still PLAYS the fallback
    // move so the game continues; we just skip writing the decision.
    const useExploration = turns < options.explorationMoves;
    let played: Move = result.bestMove;
    let sampled = false;
    const haveSearchSignal = result.rootStats.length > 0;
    if (useExploration && haveSearchSignal) {
      const movesForSampling = result.rootStats.map((s) => ({
        move: s.move,
        visits: s.visits,
      }));
      const choice = sampleFromVisits(movesForSampling, rng);
      played = choice.move;
      sampled = !choice.argmax;
    }

    if (haveSearchSignal) {
      const rootVisits = result.rootStats.map((s) => ({
        m: s.move,
        v: s.visits,
        q: s.meanValue,
      }));
      const stateRecord = buildStateRecord(state, seat, config);
      records.push({
        type: 'decision',
        gameId,
        turn: turns,
        seat,
        state: stateRecord,
        rootVisits,
        iterations: result.iterations,
        played,
        sampled,
        decisionMs,
      });
    } else {
      skippedTurns++;
    }

    state = applyMoveToState(state, seat, played);
    turns++;
  }

  const durationMs = Date.now() - start;
  records.push({
    type: 'game_end',
    gameId,
    winner: state.winner,
    turns,
    durationMs,
  });

  return {
    records,
    durationMs,
    winner: state.winner,
    turns,
    skippedTurns,
  };
}

// ---------------------------------------------------------------------------
// Manifest hashing — used to detect config drift on resume
// ---------------------------------------------------------------------------

export interface NnFingerprint {
  /** Resolved absolute path of the NN weights JSON sidecar. Going into
   *  the hash means a resume with a different weights file is rejected
   *  the same way a difficulty change would be. */
  weightsPath: string;
  /** 'pure-ts' or 'ort'. Backends are numerically equivalent in
   *  steady-state, but tracking which one produced the data is useful
   *  for downstream debugging if a discrepancy is ever observed. */
  backend: string;
}

export function configHash(
  config: BotConfig,
  explorationMoves: number,
  baseSeed: number,
  variant: GameVariant = 'classic',
  nnFingerprint?: NnFingerprint,
): string {
  // Variant is included in the hash for non-classic runs so a
  // `--variant category-registry` resume against a classic file is
  // rejected up front. We deliberately don't include it for the
  // classic default — that keeps the hash byte-identical to the
  // pre-variant scheme and lets existing classic JSONL files resume
  // with the new launcher without needing a rehash.
  // Same logic for nnFingerprint: heuristic-actor runs (the entire
  // gen0 corpus) leave it undefined so existing JSONL files keep
  // their original hash.
  const payload: Record<string, unknown> = { config, explorationMoves, baseSeed };
  if (variant !== 'classic') payload.variant = variant;
  if (nnFingerprint) payload.nn = nnFingerprint;
  return crypto.createHash('sha256').update(JSON.stringify(payload)).digest('hex').slice(0, 16);
}

// ---------------------------------------------------------------------------
// Resume scanning — shared between the standalone CLI and the launcher
// ---------------------------------------------------------------------------

export interface ScanResult {
  manifest: ManifestRecord | null;
  completedGameIds: Set<number>;
  /** Number of decision records seen for games that DID finish (not
   *  including any orphans from a partial last game). Useful for
   *  reporting resume status. */
  completedDecisions: number;
  /** Number of orphan decisions — decisions whose game_end never
   *  appeared. Logged on startup as a sanity check; we don't trust
   *  these so the corresponding gameId will be re-rolled. */
  orphanDecisions: number;
  /** True if the file ended with a partially-written line (no trailing
   *  newline on the last record). Indicates a process that was killed
   *  mid-flush. The orphan tail is ignored on resume; the affected
   *  game replays. */
  truncatedTail: boolean;
  /** Byte offset of the first byte after the last complete record's
   *  trailing newline. On resume, the file is truncated to this
   *  offset before new records are appended, so a half-written line
   *  can't fuse with the first new record. Equal to file size when
   *  the tail is clean. */
  validBytes: number;
}

export async function scanForResume(out: string): Promise<ScanResult> {
  const result: ScanResult = {
    manifest: null,
    completedGameIds: new Set(),
    completedDecisions: 0,
    orphanDecisions: 0,
    truncatedTail: false,
    validBytes: 0,
  };
  if (!fs.existsSync(out)) return result;

  // We track the running byte offset ourselves rather than relying on
  // readline, which doesn't expose stream positions. Each parseable
  // line advances `lastNewlineEnd`; a final unparseable fragment
  // leaves it pointing at the last good newline so we can truncate
  // the trailing garbage.
  const stream = fs.createReadStream(out, { encoding: 'utf8' });
  const rl = readline.createInterface({ input: stream, crlfDelay: Infinity });
  const pending = new Map<number, number>();
  let runningOffset = 0;
  let lastNewlineEnd = 0;
  let lastLineParseable = true;
  for await (const line of rl) {
    const chunkBytes = Buffer.byteLength(line, 'utf8') + 1;
    runningOffset += chunkBytes;
    if (!line) {
      lastNewlineEnd = runningOffset;
      continue;
    }
    let rec: AnyRecord | null = null;
    try {
      rec = JSON.parse(line) as AnyRecord;
      lastLineParseable = true;
      lastNewlineEnd = runningOffset;
    } catch {
      lastLineParseable = false;
      continue;
    }
    if (rec.type === 'manifest') {
      result.manifest = rec;
    } else if (rec.type === 'decision') {
      pending.set(rec.gameId, (pending.get(rec.gameId) ?? 0) + 1);
    } else if (rec.type === 'game_end') {
      result.completedGameIds.add(rec.gameId);
      result.completedDecisions += pending.get(rec.gameId) ?? 0;
      pending.delete(rec.gameId);
    }
  }
  for (const [, count] of pending) result.orphanDecisions += count;

  const realSize = fs.statSync(out).size;
  if (realSize < runningOffset) {
    result.truncatedTail = !lastLineParseable;
    result.validBytes = lastNewlineEnd;
  } else {
    result.validBytes = realSize;
    result.truncatedTail = !lastLineParseable;
  }
  return result;
}
