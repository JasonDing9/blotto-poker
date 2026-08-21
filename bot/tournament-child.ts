/**
 * Child-process tournament worker. Spawned by tournament.ts as a
 * subprocess (not a worker_thread) so it has its own V8 isolate AND
 * its own event loop — ORT completion callbacks don't queue behind
 * other workers.
 *
 * Protocol (JSON-over-stdio, same shape as datagen-worker):
 *   Parent → Child (stdin):  { type: 'init', ...config }
 *   Child → Parent (stdout): { type: 'ready' }
 *   Parent → Child (stdin):  { type: 'task', gameIndex, seed }
 *   Child → Parent (stdout): { type: 'result', gameIndex, game, ...stats }
 *   Parent → Child (stdin):  { type: 'done' }
 *   Child exits.
 */
import * as readline from 'node:readline';
import * as path from 'node:path';
import * as fs from 'node:fs';
import { createNewGame, applyMove, applyDraw, applyMulligan } from '../game/engine.ts';
import { canClaimTower, applyClaim } from '../game/claim.ts';
import type { GameState, GameVariant, PlayerId } from '../game/types.ts';
import type { Intent } from '../protocol/types.ts';
import type { BotConfig, BotDifficulty } from './types.ts';
import { PRESETS } from './types.ts';
import { chooseActionWithConfig } from './player.ts';
import { BotSession } from './session.ts';
import { VARIANT_RULES } from '../game/variants/index.ts';
import type { VariantFlags, NnSideConfig } from './tournament-worker.ts';
import type { INNBackend } from './nn-backend.ts';
import { BlottoNN, type BlottoNNBundle } from './nn-eval.ts';

function backendFromJson(text: string): INNBackend {
  const bundle = JSON.parse(text) as BlottoNNBundle;
  const nn = new BlottoNN(bundle);
  return {
    evaluate: (state, seat, known, legal) => Promise.resolve(nn.evaluate(state, seat, known, legal)),
    policyPriors: (state, seat, known, legal) => Promise.resolve(nn.policyPriors(state, seat, known, legal)),
    variant: nn.variant,
    dispose: undefined,
  } as INNBackend;
}

interface InitMessage {
  type: 'init';
  pair: [BotDifficulty, BotDifficulty];
  variants: [VariantFlags, VariantFlags];
  budgetMsOverride?: number;
  budgetMsPerSeatOverride?: [number | undefined, number | undefined];
  gameVariant?: GameVariant;
  nnWeightsPath?: string;
  nnBackend?: 'pure-ts' | 'ort';
  nnPerSide?: { P1?: NnSideConfig; P2?: NnSideConfig };
}

interface TaskMessage {
  type: 'task';
  gameIndex: number;
  seed: number;
}

type InMessage = InitMessage | TaskMessage | { type: 'done' };

function send(msg: Record<string, unknown>): void {
  process.stdout.write(JSON.stringify(msg) + '\n');
}

function mulberry32(seed: number): () => number {
  let a = seed | 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function configFor(
  d: BotDifficulty,
  flags: VariantFlags,
  budgetMsOverride?: number,
  nn?: INNBackend,
): BotConfig {
  const preset = PRESETS[d];
  if (d === 'easy') {
    return { ...preset, enhancedHeuristic: flags.enhancedHeuristic ?? preset.enhancedHeuristic };
  }
  const budgetMs = budgetMsOverride ?? preset.budgetMs;
  const useNnPolicy = nn !== undefined && (flags.useNnPolicy ?? false);
  const nnValueBlend = nn !== undefined ? (flags.nnValueBlend ?? 0) : 0;
  const nnRolloutPolicy = nn !== undefined && (flags.nnRolloutPolicy ?? false);
  const anyNnUse = useNnPolicy || nnValueBlend > 0 || nnRolloutPolicy;
  return {
    ...preset,
    informedSampling: flags.informedSampling,
    useMctsSolver: flags.mctsSolver,
    usePuct: flags.puct,
    enhancedHeuristic: flags.enhancedHeuristic ?? preset.enhancedHeuristic,
    budgetMs,
    nn: anyNnUse ? nn : undefined,
    useNnPolicy,
    nnValueBlend,
    nnRolloutPolicy,
    disableRollouts: flags.disableRollouts ?? false,
  };
}

async function loadNn(
  weightsPath: string,
  backend: 'pure-ts' | 'ort',
): Promise<INNBackend> {
  if (backend === 'ort') {
    const dir = path.dirname(weightsPath);
    const base = path.basename(weightsPath, path.extname(weightsPath));
    const candidates = [
      path.join(dir, `${base}.onnx`),
      path.join(dir, 'model.onnx'),
    ];
    const onnxPath = candidates.find((p) => fs.existsSync(p));
    if (!onnxPath) {
      throw new Error(
        `--nn-backend ort requires an .onnx file alongside ${weightsPath} ` +
        `(looked for: ${candidates.join(', ')}). ` +
        `Re-run bot/training/export.py to emit it (or pass --nn-backend pure-ts).`,
      );
    }
    const mod = await import('./nn-eval-ort.ts');
    const text = fs.readFileSync(weightsPath, 'utf8');
    const sidecar = new BlottoNN(JSON.parse(text) as BlottoNNBundle);
    return mod.loadOrtFromPath(onnxPath, {
      variant: sidecar.variant,
      hidden: sidecar.hidden,
      headHidden: sidecar.headHidden,
      trainedAtEpoch: (sidecar as unknown as { meta: { trainedAtEpoch?: number } }).meta?.trainedAtEpoch,
      valLoss: (sidecar as unknown as { meta: { valLoss?: number } }).meta?.valLoss,
    });
  }
  const text = fs.readFileSync(weightsPath, 'utf8');
  return backendFromJson(text);
}

function applyIntent(state: GameState, seat: PlayerId, intent: Intent): GameState {
  switch (intent.type) {
    case 'play':
      return applyMove(state, { player: seat, cardIndexInHand: intent.cardIndexInHand, laneId: intent.laneId });
    case 'draw':
      return applyDraw(state, { player: seat, source: intent.source, ...(intent.slot !== undefined ? { slot: intent.slot } : {}) });
    case 'claim': {
      const result = canClaimTower(state, seat, intent.laneId);
      if (!result.canClaim) throw new Error(`illegal claim on lane ${intent.laneId}`);
      return applyClaim(state, { player: seat, laneId: intent.laneId, cardsToReveal: result.cardsToReveal });
    }
    case 'mid-mulligan':
      return applyMulligan(state, { player: seat });
    default:
      throw new Error(`unsupported intent ${(intent as Intent).type}`);
  }
}

let initConfig: InitMessage | null = null;
let nnP1: INNBackend | undefined;
let nnP2: INNBackend | undefined;

function resolveNnSource(msg: InitMessage, seatIdx: number): NnSideConfig | undefined {
  const variant = msg.variants[seatIdx];
  const needsNn = variant.useNnPolicy === true || (variant.nnValueBlend ?? 0) > 0 || variant.nnRolloutPolicy === true;
  if (!needsNn) return undefined;
  const seat = seatIdx === 0 ? 'P1' : 'P2';
  const explicit = msg.nnPerSide?.[seat as 'P1' | 'P2'];
  if (explicit) return explicit;
  if (msg.nnWeightsPath) return { weightsPath: msg.nnWeightsPath, backend: msg.nnBackend ?? 'pure-ts' };
  return undefined;
}

async function handleInit(msg: InitMessage): Promise<void> {
  initConfig = msg;
  const p1Source = resolveNnSource(msg, 0);
  const p2Source = resolveNnSource(msg, 1);
  const cache = new Map<string, INNBackend>();
  async function getBackend(src: NnSideConfig | undefined): Promise<INNBackend | undefined> {
    if (!src) return undefined;
    const key = `${src.weightsPath}|${src.backend}`;
    if (cache.has(key)) return cache.get(key);
    const nn = await loadNn(src.weightsPath, src.backend);
    cache.set(key, nn);
    return nn;
  }
  nnP1 = await getBackend(p1Source);
  nnP2 = await getBackend(p2Source);
  send({ type: 'ready' });
}

async function handleTask(msg: TaskMessage): Promise<void> {
  if (!initConfig) throw new Error('task before init');
  const { pair, variants, budgetMsOverride, budgetMsPerSeatOverride, gameVariant } = initConfig;
  const variant: GameVariant = gameVariant ?? 'classic';
  const rng = mulberry32(msg.seed);
  const startedPlayer: PlayerId = rng() < 0.5 ? 'P1' : 'P2';
  let state = createNewGame(
    { startingHandSize: VARIANT_RULES[variant].startingHandSize, lanes: 5, variant },
    startedPlayer,
  );

  const sessions: Record<PlayerId, BotSession> = { P1: new BotSession(), P2: new BotSession() };
  const stats = {
    totalDecisionMs: { P1: 0, P2: 0 },
    totalDecisions: { P1: 0, P2: 0 },
    totalIterations: { P1: 0, P2: 0 },
    maxDecisionMs: { P1: 0, P2: 0 },
  };
  const maxTurns = 400;
  let turns = 0;
  const start = Date.now();

  while (!state.winner && turns < maxTurns) {
    const seat = state.currentPlayer;
    const seatIdx = seat === 'P1' ? 0 : 1;
    const seatBudgetOverride = budgetMsPerSeatOverride?.[seatIdx] ?? budgetMsOverride;
    const nn = seatIdx === 0 ? nnP1 : nnP2;
    const config = configFor(pair[seatIdx], variants[seatIdx], seatBudgetOverride, nn);
    const decisionCtx = seatBudgetOverride ? { hardCapMs: seatBudgetOverride } : {};
    const t0 = Date.now();
    const decision = await chooseActionWithConfig(state, seat, config, rng, decisionCtx, sessions[seat]);
    const dt = Date.now() - t0;
    stats.totalDecisionMs[seat] += dt;
    stats.totalDecisions[seat]++;
    stats.totalIterations[seat] += decision.iterations;
    if (dt > stats.maxDecisionMs[seat]) stats.maxDecisionMs[seat] = dt;
    state = applyIntent(state, seat, decision.intent);
    turns++;
  }

  send({
    type: 'result',
    gameIndex: msg.gameIndex,
    game: { winner: state.winner, turns, durationMs: Date.now() - start },
    totalDecisionMs: stats.totalDecisionMs,
    totalDecisions: stats.totalDecisions,
    totalIterations: stats.totalIterations,
    maxDecisionMs: stats.maxDecisionMs,
  });
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', async (line: string) => {
  if (!line) return;
  let msg: InMessage;
  try { msg = JSON.parse(line); } catch { return; }
  try {
    if (msg.type === 'init') await handleInit(msg as InitMessage);
    else if (msg.type === 'task') await handleTask(msg as TaskMessage);
    else if (msg.type === 'done') process.exit(0);
  } catch (err) {
    send({ type: 'error', message: err instanceof Error ? err.message : String(err) });
    process.exit(1);
  }
});
