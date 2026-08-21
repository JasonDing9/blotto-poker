/**
 * Variant dispatch table.
 *
 * The single seam between variant-blind callers (engine, server, UI,
 * bot) and variant-specific rulesets. Every code path that could
 * differ between variants — claim eligibility, claim application,
 * deck-out resolution, and (in future) play / draw validation — looks
 * up its hook here, indexed by `state.config.variant`.
 *
 * Adding a new variant:
 *
 *   1. Drop a new file in `game/variants/<name>-<aspect>.ts` with
 *      pure functions implementing the hooks you care about.
 *   2. Register it below.
 *   3. Add the variant key to `GameVariant` in `game/types.ts`.
 *
 * Optional hooks fall back to sensible defaults when the variant
 * doesn't override them — `determineDeckOutWinner` for instance is
 * present only on variants that need an end-of-deck tiebreaker, and
 * the engine treats `undefined` as "use the existing behaviour".
 *
 * Hooks are intentionally narrow: each one takes the full `GameState`
 * and returns a value or a new state. Variant code never holds private
 * state of its own — that keeps the dispatch reusable across server,
 * client, replays, and the bot's lookahead without any coordination.
 */
import type {
  ClaimAction,
  ClaimResult,
  GameState,
  GameVariant,
  PlayerId,
} from '../types.ts';
import { classicCanClaim, classicApplyClaim } from './classic-claim.ts';
import {
  registryCanClaim,
  registryApplyClaim,
  registryDeckOutWinner,
} from './registry-claim.ts';

export interface VariantRules {
  /** Required. "Can `player` claim `laneId` right now, and if so, with
   *  what (if any) hand-card reveal?" Variants may attach
   *  variant-specific extras via `ClaimResult.registryClaim`. */
  canClaim(state: GameState, player: PlayerId, laneId: number): ClaimResult;

  /** Required. Apply a successful claim, mutating any
   *  variant-specific bookkeeping (e.g. the registry) as a side effect
   *  of the returned new state. */
  applyClaim(state: GameState, action: ClaimAction): GameState;

  /** Optional. Called by the engine when the deck is empty and neither
   *  player has met a regulation win condition (1+3+5 or 2-adjacent).
   *  Variants that want to add a tower-points-style fallback (e.g. the
   *  registry variant, where late-game stalemates are rarer but still
   *  possible) override this. Returning `null` falls back to the
   *  engine's default behaviour (existing `resolveFinalWinner` logic).
   */
  determineDeckOutWinner?(state: GameState): PlayerId | 'Draw' | null;

  /** Whether the engine should auto-decide a tower's owner the instant
   *  both sides hit 5 cards (classic Blotto behaviour: higher hand wins
   *  the lane immediately). Variants where the *choice* of claim
   *  category carries strategic weight (category-registry) keep this
   *  `false` so the player retains control of which slot to burn —
   *  unclaimed full towers stay `'None'` until manually claimed, and
   *  the deck-out fallback handles any that are still open at game
   *  end without burning a category.
   */
  autoResolveOnFull: boolean;

  /** Whether a claim consumes the player's turn the same way a card
   *  play does. When `true`, a claim transitions the state into the
   *  `'draw'` phase and the player can't *also* play (or claim again)
   *  on the same turn — they get the draw, growing their hand by one
   *  net card instead of zero. Classic keeps this `false` so claims
   *  remain free side-actions; the category-registry variant uses
   *  `true` so the *timing* of a claim is itself a strategic choice
   *  (do I lock that tower now, or play another card and claim later
   *  while my opponent burns categories?).
   */
  claimReplacesPlay: boolean;

  /** How many mid-game mulligans each player gets at game start.
   *  Read by `createNewGame` to seed `GameState.mulligansLeft`, and by
   *  `applyMulligan` to reject the action when the variant disables it
   *  entirely (`0`). Classic is `0` (no mulligan mechanic); the
   *  category-registry variant uses `3`. The per-turn cap (max one
   *  mulligan per turn) is enforced unconditionally by the engine —
   *  this flag only controls the per-game budget.
   */
  mulligansPerPlayer: number;

  /** Number of face-up "draft pool" slots beside the deck. Classic = 1
   *  (the single legacy face-up card); category-registry = 3 (a richer
   *  pool so players can swap into hand combinations more
   *  strategically). Read by `createNewGame` to size both `faceUpCards`
   *  and `faceUpTimers` arrays, and by `applyDraw` to validate the
   *  caller's `slot` argument.
   */
  faceUpPoolSize: number;

  /** How many turns each face-up slot lives before it expires and
   *  rotates back into the deck. `null` disables the timer entirely
   *  (classic — its single slot only changes when a player draws it).
   *  Category-registry uses `5` so a slot lasts roughly five turns
   *  (decremented at the end of every player's turn, so cards see
   *  alternating sides of the board and no one seat hogs "fresh"
   *  cards). Engine ignores timers for variants with `null`.
   */
  faceUpTimerTurns: number | null;

  /** Starting hand size for this variant. The mode setup files
   *  (bot-mode, local-mode, online-mode/server) read this when
   *  bootstrapping `createNewGame`, and the mulligan re-deal
   *  (`applyMulligan` / `applyStartingMulligan`) refills back up to
   *  this size. Classic stays at the original 5; the
   *  category-registry variant uses 4 to cut the per-hand
   *  engineering buffer — with one fewer "save slot," players have
   *  less ability to wait for the perfect card to assemble premium
   *  hands (straight flush, quads), which forces more mid-tier
   *  claims (trips, two pair) into the rotation and breaks the
   *  "always burn the top 3 categories" meta the larger hand
   *  enabled.
   */
  startingHandSize: number;
}

/**
 * Concrete dispatch table. Indexed by the variant string on
 * `state.config.variant`. The classic entry is just the existing
 * pre-refactor logic, relocated. Other variants land here as their
 * dedicated modules go in.
 */
export const VARIANT_RULES: Record<GameVariant, VariantRules> = {
  classic: {
    canClaim: classicCanClaim,
    applyClaim: classicApplyClaim,
    autoResolveOnFull: true,
    // Classic claims are free side-actions — the lane lock is purely
    // proof-based, the player gets nothing strategic from delaying it.
    claimReplacesPlay: false,
    // Classic doesn't have a mid-game mulligan mechanic — the engine
    // refuses the action when this is 0 regardless of `mulligansLeft`.
    mulligansPerPlayer: 0,
    // Classic uses the original single-slot face-up card and never
    // rotates it on a timer; the slot only changes when a player
    // explicitly draws it. Pool-size 1 + timer null preserves the
    // historical behavior exactly.
    faceUpPoolSize: 1,
    faceUpTimerTurns: null,
    // Original Blotto hand size — keeping it at 5 so classic plays
    // exactly as it always has.
    startingHandSize: 5,
  },
  'category-registry': {
    canClaim: registryCanClaim,
    applyClaim: registryApplyClaim,
    determineDeckOutWinner: registryDeckOutWinner,
    // Registry claims must be manual — the player chooses which
    // category slot to burn, and an engine-side auto-resolve would
    // silently make that choice for them (and skip burning entirely
    // in the current `compareHands`-based path).
    autoResolveOnFull: false,
    // Registry claims consume the turn: claiming locks a tower and
    // ends the play phase, then the player draws (no card placement
    // this turn). This caps "sweep-and-claim" greedy lines, gives the
    // opponent a window to react between claims, and turns the
    // *timing* of each claim into its own strategic decision.
    claimReplacesPlay: true,
    // 2 mid-game mulligans per player. A free step before play/claim
    // that reshuffles the hand back into the deck and redeals to
    // `startingHandSize`. We started at 3 (paired with the 5-card
    // hand) and saw players reliably engineer top-tier hands for all
    // three premium registry slots — the ceiling was always reachable,
    // and the strategic question collapsed to "which premium slots
    // did I plan?" rather than "what's the best I can do with what I
    // drew?". 1 mulligan turned out too stingy with the new 4-card
    // hand — players hoarded it as a panic button instead of using it
    // as a tactical reset. 2 mulligans gives "free starting-hand
    // redraw (always offered when this is > 0) + 2 mid-game pivots,"
    // which reads as a real strategic resource without restoring the
    // brute-force engineering of premium hands the smaller hand
    // already caps.
    //
    // Note: the free starting-hand mulligan is separate. It's offered
    // unconditionally to both players whenever this value is > 0, and
    // does NOT consume from the budget — it's a pre-game setup
    // choice, only the mid-game `applyMulligan` decrements the
    // counter.
    mulligansPerPlayer: 2,
    // 3-slot face-up draft pool so players can compose their hand
    // from a *visible* set of options rather than betting on the
    // hidden deck. Combined with the 5-turn timer it forces a soft
    // "use it or lose it" pressure: each visible card has a finite
    // window before it rotates back into the deck and disappears,
    // so good cards in the pool are a contested resource and a
    // mediocre slot isn't worth waiting on.
    faceUpPoolSize: 3,
    faceUpTimerTurns: 5,
    // 4-card hand (vs classic's 5) to cap the in-hand planning
    // buffer. With one less "save slot" players have less ability
    // to wait for the perfect card across multiple draws to
    // assemble premium hands (a 4-card straight flush attempt
    // means committing the entire hand to one tower's hopes), so
    // mid-tier claims (trips, two pair) become the natural lock
    // type early-mid game and the meta diversifies away from
    // "burn the top 3 categories every game."
    startingHandSize: 4,
  },
};

/**
 * Read the rules for the given state's variant. Centralised so callers
 * don't have to remember the property path or worry about missing
 * variants — the dispatch is total and falls back to classic if a
 * malformed state somehow lands here without a known variant tag.
 */
export function rulesFor(state: GameState): VariantRules {
  const v: GameVariant = state.config?.variant ?? 'classic';
  return VARIANT_RULES[v] ?? VARIANT_RULES.classic;
}
