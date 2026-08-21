import type { GameState, PlayerId } from '../game/types.ts';
import type { Intent } from '../protocol/types.ts';
import type { BotAction, BotConfig, BotDecisionContext, BotDifficulty } from './types.ts';
import { PRESETS } from './types.ts';
import type {
  BotWorkerRequest,
  BotWorkerResponse,
} from './worker.ts';
import { BotSession, chooseAction, chooseActionWithConfig } from './player.ts';
import type { INNBackend } from './nn-backend.ts';

export interface BotResult {
  intent: Intent;
  action: BotAction;
  elapsedMs: number;
  effectiveBudgetMs?: number;
  iterations?: number;
  rootValue?: number;
}

/** Browser-side interface to the bot worker. Falls back to running the bot
 *  on the main thread when Web Workers aren't available (e.g. SSR, very
 *  old browsers, or test environments). The fallback path means the
 *  orchestrator never has to special-case "no worker" — every caller can
 *  treat `decide()` as an async function. */
export class BotWorkerClient {
  private worker: Worker | null = null;
  private nextRequestId = 1;
  private pending = new Map<number, (r: BotResult | Error) => void>();
  private disposed = false;
  /** Session used only for the main-thread fallback path. The worker
   *  has its own session living inside the worker globalScope; we never
   *  use this one when `worker` is non-null. */
  private fallbackSession = new BotSession();
  private fallbackNN: INNBackend | null = null;

  constructor() {
    if (typeof Worker !== 'undefined') {
      try {
        this.worker = new Worker(new URL('./worker.ts', import.meta.url), {
          type: 'module',
        });
        this.worker.addEventListener('message', (event: MessageEvent<BotWorkerResponse>) => {
          const msg = event.data;
          // 'reset-ack' messages are fire-and-forget bookkeeping with
          // no awaiting resolver; ignore them so we don't accidentally
          // reject a future decide() call that reuses the requestId.
          if (msg.type === 'reset-ack') return;
          const resolver = this.pending.get(msg.requestId);
          if (!resolver) return;
          this.pending.delete(msg.requestId);
          if (msg.type === 'result') {
            resolver({
              intent: msg.intent,
              action: msg.action,
              elapsedMs: msg.elapsedMs,
              effectiveBudgetMs: msg.effectiveBudgetMs,
              iterations: msg.iterations,
              rootValue: msg.rootValue,
            });
          } else {
            resolver(new Error(msg.message));
          }
        });
        this.worker.addEventListener('error', () => {
          // The worker died: reject every outstanding request and fall back
          // to main-thread compute for any future calls.
          for (const [, resolver] of this.pending) {
            resolver(new Error('bot worker crashed'));
          }
          this.pending.clear();
          this.worker = null;
        });
      } catch {
        this.worker = null;
      }
    }
  }

  decide(
    state: GameState,
    seat: PlayerId,
    difficulty: BotDifficulty,
    decisionCtx?: BotDecisionContext,
  ): Promise<BotResult> {
    if (this.disposed) return Promise.reject(new Error('bot worker disposed'));

    if (!this.worker) {
      // Async fallback. Main-thread compute for easy/medium is
      // ~50-150ms, which is acceptable when workers are unavailable.
      // The fallback session keeps tree-reuse working even off-worker.
      return (async () => {
        try {
          let decision;
          if (difficulty === 'expert') {
            if (!this.fallbackNN) {
              const { loadFromJson } = await import('./nn-eval.ts');
              const { backendForBlottoNN } = await import('./nn-backend.ts');
              const resp = await fetch('/models/gen3/weights.json');
              const text = await resp.text();
              this.fallbackNN = backendForBlottoNN(loadFromJson(text));
            }
            const config: BotConfig = { ...PRESETS.expert, nn: this.fallbackNN };
            decision = await chooseActionWithConfig(
              state, seat, config, undefined, decisionCtx ?? {}, this.fallbackSession,
            );
          } else {
            decision = await chooseAction(
              state, seat, difficulty, undefined, decisionCtx, this.fallbackSession,
            );
          }
          return {
            intent: decision.intent,
            action: decision.action,
            elapsedMs: decision.elapsedMs,
            effectiveBudgetMs: decision.effectiveBudgetMs,
          };
        } catch (err) {
          throw err instanceof Error ? err : new Error(String(err));
        }
      })();
    }

    const requestId = this.nextRequestId++;
    return new Promise<BotResult>((resolve, reject) => {
      this.pending.set(requestId, (r) => {
        if (r instanceof Error) reject(r);
        else resolve(r);
      });
      const req: BotWorkerRequest = {
        type: 'decide',
        requestId,
        state,
        seat,
        difficulty,
        decisionCtx,
      };
      this.worker!.postMessage(req);
    });
  }

  /** Tell the worker (and the main-thread fallback) to drop its
   *  persistent ISMCTS tree. Call when starting a new game/match so
   *  the prior game's search residue doesn't bias the next one. */
  reset(): void {
    if (this.disposed) return;
    this.fallbackSession.reset();
    if (!this.worker) return;
    const requestId = this.nextRequestId++;
    // Fire-and-forget — we don't need to wait for the ack, the worker
    // processes messages in order so any subsequent decide() call will
    // see the post-reset session.
    this.worker.postMessage({ type: 'reset', requestId });
  }

  dispose(): void {
    this.disposed = true;
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    for (const [, resolver] of this.pending) {
      resolver(new Error('bot worker disposed'));
    }
    this.pending.clear();
  }
}
