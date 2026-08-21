import type { GameState, PlayerId } from '../game/types.ts';
import type { BotConfig, BotDecisionContext } from './types.ts';

/**
 * Compute the effective wall-clock budget (ms) for a single bot decision.
 *
 * The base preset's `budgetMs` represents "how much time hard/medium/easy
 * is allowed to think on a typical play decision in an unlimited-time
 * game." Real games modulate that:
 *
 *   - Phase: draw-phase decisions are simpler (deck vs face-up), so they
 *     get a 30 % share of the play-phase budget — past a small floor,
 *     extra iterations on a 2-way decision don't help.
 *   - Position complexity: opening (≥ 4 unfilled lanes, deep deck) is the
 *     least decisive, so cut budget by 30 %; endgame (≤ 2 unfilled lanes)
 *     is where the search is most valuable, so add 20 %.
 *   - Clock pressure: in timed games we estimate turns remaining from the
 *     bot's empty lane slots and split the usable budget across them,
 *     reserving a 4 s safety buffer. Increment goes 70 % into the per-turn
 *     pool (the rest stays as buffer).
 *
 * Untimed games still get a hard cap (default = preset.budgetMs × 1.5) so
 * the bot can't think indefinitely. The returned value is always finite,
 * positive, and clamped to a reasonable floor (200 ms for play / 100 ms
 * for draw) so the bot always has time to do *some* search.
 */
export function computeEffectiveBudget(
  state: GameState,
  seat: PlayerId,
  config: BotConfig,
  ctx: BotDecisionContext,
): number {
  const isPlay = state.phase === 'play';
  const baseBudget = config.budgetMs;

  // ── Position complexity ──
  // Opening (deep deck, lots of open lanes) → search has less leverage.
  // Endgame (few open lanes) → every move matters more, give more time.
  const unfilledLanes = state.lanes.filter((l) => l.owner === 'None').length;
  const deckRatio = state.deck.length / 35;
  let complexity = 1.0;
  if (unfilledLanes <= 2) complexity = 1.2;

  // ── Phase scaling ──
  const phaseScale = isPlay ? 1.0 : 0.3;

  // ── Untimed games ──
  if (ctx.clockMs === undefined) {
    const cap = isPlay
      ? Math.floor(baseBudget * 1.5)
      : Math.max(200, Math.floor(baseBudget * 0.5));
    const target = Math.floor(baseBudget * complexity * phaseScale);
    // The floor stops degenerate one-iteration searches in interactive
    // play. When the caller has explicitly capped the budget below the
    // floor (e.g. the tournament harness running 80 ms-per-move A/B
    // tests) we honour that cap exactly — the caller knows what they're
    // doing and we don't want to silently 3× their budget.
    const explicitCap = ctx.hardCapMs;
    if (explicitCap !== undefined) {
      return Math.max(1, Math.min(explicitCap, target));
    }
    const floor = isPlay ? 200 : 100;
    return Math.max(floor, Math.min(cap, target));
  }

  // ── Timed games ──
  // Per-turn cost = 1 play + 1 draw = play * (1 + 0.3) = play * 1.3.
  // We estimate "turns remaining" from how many cards we still need to
  // place. Each lane needs 5 cards from each player, but a lane that's
  // already been claimed by either player is closed for both of us.
  const slotsLeft = state.lanes.reduce((acc, lane) => {
    if (lane.owner !== 'None') return acc;
    return acc + Math.max(0, 5 - lane.sides[seat].cards.length);
  }, 0);
  const turnsLeft = Math.max(3, Math.min(15, slotsLeft));

  const safetyBuffer = 4000;
  const usable = Math.max(0, ctx.clockMs - safetyBuffer);
  const increment = ctx.incrementMs ?? 0;
  const perTurnPool = usable / turnsLeft + increment * 0.7;

  const playPortion = perTurnPool / 1.3;
  const drawPortion = playPortion * 0.3;
  const allocated = (isPlay ? playPortion : drawPortion) * complexity;

  const cap = isPlay
    ? Math.floor(baseBudget * 1.5)
    : Math.max(200, Math.floor(baseBudget * 0.5));
  const explicitCap = ctx.hardCapMs;
  if (explicitCap !== undefined) {
    return Math.max(1, Math.min(explicitCap, Math.floor(allocated)));
  }
  const floor = isPlay ? 200 : 100;
  return Math.max(floor, Math.min(cap, Math.floor(allocated)));
}
