import type { GameState, MoveLogEntry, PlayerId } from '../game/types.ts';
import type { BotConfig } from './types.ts';
import { ISNode, runISMCTSFromRoot, type ISMCTSResult } from './ismcts.ts';
import { type Move, moveKey } from './moves.ts';

/**
 * Persistent ISMCTS session for a single bot, across decisions in one
 * game. The point is **tree reuse**: when the bot is asked to make its
 * Nth decision, the search tree built for decision N-1 already contains
 * a subtree corresponding to "what happens after the move I picked
 * last time, and the moves the opponent then made." Throwing that work
 * away forces every decision to start from zero visits.
 *
 * Approach (standard MCTS reuse):
 *
 *   1. After a decision, we keep `root` and remember `lastMoveLogLen` —
 *      the length of `state.moveLog` at the moment the decision was
 *      requested.
 *   2. On the next decision, we look at the moves that have been
 *      appended to the log since we last saw it. For each move, we walk
 *      `root = root.children.get(moveKey(entry))`. The first miss
 *      collapses the tree (we lost the line) and we start fresh; this
 *      happens when an opponent plays a move that ISMCTS never expanded
 *      under any determinization.
 *   3. The walked-down `root` carries forward all visit counts and
 *      action stats from the prior search. New iterations refine it
 *      further — this is the classical AlphaZero-style "warm-start"
 *      that gives MCTS a 2-5x effective speedup per move.
 *
 * Caveats:
 *
 *   - The action stats in a re-rooted tree were accumulated under
 *     determinizations sampled from a *prior* information set. Those
 *     determinizations are no longer fully consistent with what the bot
 *     now knows (e.g. a card the bot just drew is now in its hand;
 *     prior iterations assumed it was unseen). This makes the prior
 *     stats slightly biased, not wrong — they're a strong prior that
 *     fresh iterations correct in proportion to how much new search we
 *     can do. In practice this is exactly the trade-off ISMCTS papers
 *     have validated empirically.
 *   - Re-rooting after a deck draw uses the move key `d:deck`, which is
 *     world-independent (we don't know which card was drawn on this
 *     iteration vs. the actual game). The action stats still track the
 *     average value over many possible draws, which is what we want.
 */
export class BotSession {
  private root: ISNode | null = null;
  private lastMoveLogLen = 0;
  private lastSeat: PlayerId | null = null;

  /** Run ISMCTS for the bot's next move, reusing the tree from the
   *  prior decision when possible. Always picks the most-visited child
   *  at the (possibly walked-down) root.
   *
   *  Async because the NN backend may be ORT-backed (genuinely async).
   *  Sessions without a configured NN still resolve immediately. */
  async decide(
    state: GameState,
    seat: PlayerId,
    config: BotConfig,
    rng: () => number = Math.random,
  ): Promise<ISMCTSResult> {
    this.maybeReroot(state, seat);
    if (this.root === null) this.root = new ISNode();

    const result = await runISMCTSFromRoot(this.root, state, seat, config, rng);

    // Walk one more step so the *next* decision starts under the
    // chosen move. We do this even when the chosen child doesn't yet
    // exist (e.g. the fallback branch), in which case the next decision
    // will rebuild from scratch via `maybeReroot`.
    const nextRoot = this.root.children.get(moveKey(result.bestMove));
    this.root = nextRoot ?? null;
    this.lastMoveLogLen = state.moveLog.length + 1;
    this.lastSeat = seat;
    return result;
  }

  /** Drop the persistent tree. Call when the game ends, the user
   *  rematches, or the seat the bot is playing changes. */
  reset(): void {
    this.root = null;
    this.lastMoveLogLen = 0;
    this.lastSeat = null;
  }

  /** Visible visits at the current root, including any that survived a
   *  re-root from a prior decision. Used by telemetry. */
  rootVisitCount(): number {
    return this.root?.visits ?? 0;
  }

  /** Walk the persisted root forward through every move log entry that
   *  appeared since the prior decision. If we lose the line (a move was
   *  played that the prior search never expanded) we reset to a fresh
   *  root — the new decision starts cold. We also reset on game-state
   *  resets (moveLog regression) or when the bot's seat has changed. */
  private maybeReroot(state: GameState, seat: PlayerId): void {
    if (this.lastSeat !== null && this.lastSeat !== seat) {
      this.reset();
      return;
    }
    if (state.moveLog.length < this.lastMoveLogLen) {
      // The log got shorter — game was reset/replayed. Start over.
      this.reset();
      return;
    }
    if (this.root === null) {
      this.lastMoveLogLen = state.moveLog.length;
      return;
    }

    const newEntries = state.moveLog.slice(this.lastMoveLogLen);
    for (const entry of newEntries) {
      const move = moveLogEntryToMove(entry);
      // `undefined` means "this log entry is not a player-attributed
      // move the ISMCTS tree ever expanded on" (e.g. a face-up slot
      // expiry/replenishment which the engine emits as a chance
      // event, or a mid-game mulligan which the bot policy doesn't
      // yet model). Skip without invalidating the tree — the tree's
      // determinizations already cover the resulting state-space.
      // `null` means "this would be a move but it's unrecognised by
      // the tree" → invalidate.
      if (move === undefined) continue;
      if (move === null) {
        this.root = null;
        break;
      }
      const node: ISNode = this.root;
      const child: ISNode | undefined = node.children.get(moveKey(move));
      if (!child) {
        this.root = null;
        break;
      }
      this.root = child;
    }
    this.lastMoveLogLen = state.moveLog.length;
  }
}

/** Convert an engine `MoveLogEntry` (which records the actual outcome)
 *  to the `Move` descriptor ISMCTS uses for tree keys. The card *value*
 *  drawn from the deck is not part of the move key — `d:deck` matches
 *  any deck-draw — so we can always reconstruct a key.
 *
 *  Returns:
 *   - `Move` for player-action entries that the tree expanded on
 *     (play/draw/claim). The caller descends to the matching child.
 *   - `undefined` for engine-attributed entries the tree does NOT
 *     expand on: face-up slot rotations (chance events the
 *     determinizations already cover) and mid-game mulligans (not yet
 *     modelled by the bot policy). The caller should skip these
 *     without invalidating the tree, otherwise *every* face-up draw
 *     would nuke the tree (the engine now emits a follow-up
 *     `face_up_replenished` after every face-up draw, even in
 *     classic mode).
 *   - `null` is reserved for "would be a move but unrecognised by the
 *     tree"; currently no entry type returns it, but the caller
 *     handles it as a tree-invalidation signal for future-proofing.
 */
export function moveLogEntryToMove(entry: MoveLogEntry): Move | null | undefined {
  switch (entry.type) {
    case 'play':
      return {
        kind: 'play',
        suit: entry.card.suit,
        rank: entry.card.rank,
        laneId: entry.laneId,
      };
    case 'draw':
      return { kind: 'draw', source: entry.source };
    case 'claim':
      return { kind: 'claim', laneId: entry.laneId };
    case 'mulligan':
    case 'face_up_expired':
    case 'face_up_replenished':
      return undefined;
  }
}
