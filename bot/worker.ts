/// <reference lib="webworker" />

import type { GameState, PlayerId } from '../game/types.ts';
import type { Intent } from '../protocol/types.ts';
import { BotSession, chooseAction, chooseActionWithConfig } from './player.ts';
import type { BotAction, BotConfig, BotDecisionContext, BotDifficulty } from './types.ts';
import { PRESETS } from './types.ts';
import { loadFromJson } from './nn-eval.ts';
import { backendForBlottoNN } from './nn-backend.ts';
import type { INNBackend } from './nn-backend.ts';

export interface BotWorkerDecideRequest {
  type: 'decide';
  requestId: number;
  state: GameState;
  seat: PlayerId;
  difficulty: BotDifficulty;
  decisionCtx?: BotDecisionContext;
}

export interface BotWorkerResetRequest {
  type: 'reset';
  requestId: number;
}

export type BotWorkerRequest = BotWorkerDecideRequest | BotWorkerResetRequest;

export interface BotWorkerSuccess {
  type: 'result';
  requestId: number;
  intent: Intent;
  action: BotAction;
  elapsedMs: number;
  effectiveBudgetMs?: number;
  iterations?: number;
  rootValue?: number;
}

export interface BotWorkerResetAck {
  type: 'reset-ack';
  requestId: number;
}

export interface BotWorkerError {
  type: 'error';
  requestId: number;
  message: string;
}

export type BotWorkerResponse =
  | BotWorkerSuccess
  | BotWorkerResetAck
  | BotWorkerError;

const ctx = self as unknown as DedicatedWorkerGlobalScope;

// One session per worker, persisted across decide() calls. The session
// owns the ISMCTS tree and re-roots it after each move so we don't throw
// away the prior decision's search work on every turn. The session
// auto-resets when it sees the moveLog regress (game restart) and we
// also accept an explicit "reset" message for game-over / dispose paths.
const session = new BotSession();

let nnBackend: INNBackend | null = null;

async function getNN(): Promise<INNBackend> {
  if (nnBackend) return nnBackend;
  const resp = await fetch('/models/gen3/weights.json');
  const text = await resp.text();
  const nn = loadFromJson(text);
  nnBackend = backendForBlottoNN(nn);
  return nnBackend;
}

ctx.addEventListener('message', (event: MessageEvent<BotWorkerRequest>) => {
  const req = event.data;
  if (!req) return;

  if (req.type === 'reset') {
    session.reset();
    const ack: BotWorkerResetAck = { type: 'reset-ack', requestId: req.requestId };
    ctx.postMessage(ack);
    return;
  }

  if (req.type !== 'decide') return;
  // chooseAction is async (the NN backend may be ORT-backed even
  // though the in-browser worker currently only runs the heuristic
  // path). We post results from the resolved/rejected promise rather
  // than blocking the message handler.
  void (async () => {
    try {
      let decision;
      if (req.difficulty === 'expert') {
        const nn = await getNN();
        const config: BotConfig = { ...PRESETS.expert, nn };
        decision = await chooseActionWithConfig(
          req.state, req.seat, config, undefined, req.decisionCtx ?? {}, session,
        );
      } else {
        decision = await chooseAction(
          req.state, req.seat, req.difficulty, undefined, req.decisionCtx, session,
        );
      }
      const bestScore = decision.considered.length > 0
        ? decision.considered.reduce((best, c) => c.score > best ? c.score : best, -Infinity)
        : undefined;
      const response: BotWorkerSuccess = {
        type: 'result',
        requestId: req.requestId,
        intent: decision.intent,
        action: decision.action,
        elapsedMs: decision.elapsedMs,
        effectiveBudgetMs: decision.effectiveBudgetMs,
        iterations: decision.iterations,
        rootValue: bestScore,
      };
      ctx.postMessage(response);
    } catch (err) {
      const response: BotWorkerError = {
        type: 'error',
        requestId: req.requestId,
        message: err instanceof Error ? err.message : String(err),
      };
      ctx.postMessage(response);
    }
  })();
});
