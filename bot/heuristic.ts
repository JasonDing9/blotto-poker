import type {
  Card,
  GameState,
  PlayerId,
  LaneState,
} from '../game/types.ts';
import type { BotConfig, BotAction, ScoredAction, PublicView } from './types.ts';
import { canClaimTower } from '../game/claim.ts';
import { estimateSideEquity, deltaEquity } from './equity.ts';
import { buildPublicView } from './observer.ts';

/** Score every legal action available to `seat` in the given state and
 *  return them sorted highest-first. Pure heuristic — no PIMC. The PIMC
 *  layer wraps this and averages scores across sampled worlds.
 *
 *  This function never reads `state.players[opponent].hand` or `state.deck`
 *  contents directly: it only consults the public projection produced by
 *  `buildPublicView`, plus its own seat's hand. That keeps the policy
 *  honest when called on the real (unredacted) state.
 */
export function scoreAllActions(
  state: GameState,
  seat: PlayerId,
  config: BotConfig,
  rng: () => number = Math.random,
): ScoredAction[] {
  const view = buildPublicView(state, seat, config);
  const scored: ScoredAction[] = [];

  if (state.phase === 'play') {
    for (const a of legalPlayActions(state, seat)) {
      const score = scorePlay(view, a, config, rng);
      scored.push({ action: a, score });
    }
    for (const a of legalClaimActions(state, seat, config)) {
      const score = scoreClaimAction(state, view, a, config);
      scored.push({ action: a, score });
    }
    if (state.mulligansLeft[seat] > 0) {
      // Mirror the engine's "at most one mulligan per turn" rule
      // (see `game/engine.ts` applyMulligan). Without this check the
      // bot could pick mulligan a second time within the same turn,
      // causing applyIntent to throw and the bot to get stuck (it
      // had already mulliganed once, the heuristic re-scored and
      // mulligan tied with the other low-value options, then the
      // bot tried to commit it). The engine detects the dupe by
      // looking at the most-recent log entry, so we replicate the
      // same check here as a pre-filter.
      const lastEntry = state.moveLog[state.moveLog.length - 1];
      const alreadyMulliganedThisTurn =
        !!lastEntry && lastEntry.type === 'mulligan' && lastEntry.player === seat;
      // Skip mid-game mulligan if NO cards have been played yet —
      // this avoids an embarrassing first-turn flip-flop where the
      // bot just declined the starting-hand mulligan (whose
      // heuristic is `handQualityScore`, evaluating rank/suit/pair
      // synergy) and then immediately mulligans on turn 1 because
      // `scoreMulligan`'s lane-fit signal is uniformly zero against
      // empty lanes. Without any lane structure to evaluate, the
      // mid-game heuristic has nothing meaningful to add over the
      // starting-window decision, so we let the starting decision
      // stand until at least one play has actually happened.
      const anyCardsPlayed = state.moveLog.some((e) => e.type === 'play');
      if (!alreadyMulliganedThisTurn && anyCardsPlayed) {
        const score = scoreMulligan(view, config, rng);
        scored.push({ action: { kind: 'mulligan' }, score });
      }
    }
  } else if (state.phase === 'draw') {
    for (const a of legalDrawActions(state)) {
      const score = scoreDraw(view, a, config, rng);
      scored.push({ action: a, score });
    }
  }

  scored.sort((a, b) => b.score - a.score);
  return scored;
}

type PlayAction = Extract<BotAction, { kind: 'play' }>;
type DrawAction = Extract<BotAction, { kind: 'draw' }>;
type ClaimAction = Extract<BotAction, { kind: 'claim' }>;
type MulliganAction = Extract<BotAction, { kind: 'mulligan' }>;

function legalPlayActions(state: GameState, seat: PlayerId): PlayAction[] {
  const out: PlayAction[] = [];
  const hand = state.players[seat].hand;
  for (let i = 0; i < hand.length; i++) {
    const card = hand[i];
    for (const lane of state.lanes) {
      // The engine allows placing into a lane that's already been claimed —
      // those cards just don't matter anymore — and at end-game it can be
      // the only legal placement (every unowned lane already full on my
      // side). Score handles the "this is a wasted card" penalty so the
      // bot only picks owned lanes when there's nowhere else to put it.
      if (lane.sides[seat].cards.length >= 5) continue;
      out.push({ kind: 'play', cardIndexInHand: i, laneId: lane.id, card });
    }
  }
  return out;
}

function legalDrawActions(state: GameState): DrawAction[] {
  const out: DrawAction[] = [];
  for (let i = 0; i < state.faceUpCards.length; i++) {
    if (state.faceUpCards[i] !== null) {
      out.push({ kind: 'draw', source: 'faceUp', slot: i });
    }
  }
  if (state.deck.length > 0) out.push({ kind: 'draw', source: 'deck' });
  return out;
}

function legalClaimActions(
  state: GameState,
  seat: PlayerId,
  config: BotConfig,
): ClaimAction[] {
  const out: ClaimAction[] = [];
  for (const lane of state.lanes) {
    if (lane.owner !== 'None') continue;
    // Same partial-side gate as `bot/moves.ts → legalMoves`: the bot's
    // action space is full-side claims only, even when the engine
    // would accept a 3- or 4-card registry-variant claim. Keeps the
    // heuristic's claim sweep cheap (no partial-side worst-case
    // enumeration) and aligns the heuristic with the search tree.
    if (lane.sides[seat].cards.length < 5) continue;
    const result = canClaimTower(state, seat, lane.id);
    if (!result.canClaim) continue;
    if (result.cardsToReveal.length > config.maxClaimReveals) continue;
    out.push({ kind: 'claim', laneId: lane.id });
  }
  return out;
}

function scorePlay(
  view: PublicView,
  action: PlayAction,
  config: BotConfig,
  rng: () => number,
): number {
  const { state, seat, opponent, unseenPool } = view;
  const lane = state.lanes.find((l) => l.id === action.laneId)!;
  const mySide = lane.sides[seat].cards;
  const oppSide = lane.sides[opponent].cards;

  // Playing into a lane whose tower is already settled is a "discard." It
  // accomplishes nothing strategically; the score should be a large
  // negative so this only gets picked when there's literally no other
  // legal move (end-of-deck cleanup turn).
  if (lane.owner !== 'None') {
    return -1 - action.card.rank * 0.001;
  }

  // Primary signal: how much does this card improve my chance of winning
  // this lane?
  const delta = deltaEquity(
    mySide,
    oppSide,
    action.card,
    unseenPool,
    config.equitySamples,
    rng,
  );

  // Secondary signal: how *close* is this lane to mattering? A tower that's
  // 4-of-5 filled by either side is about to resolve — we should weight
  // moves there higher than moves into a brand-new lane that's still 0/0.
  const fillFactor = (mySide.length + oppSide.length + 1) / 10; // 0.1..1.0

  // Tertiary signal: avoid placing high cards on lanes I'm already losing
  // badly. If my current side equity is < 0.25 and the new card is high
  // (J+), apply a penalty proportional to its rank.
  const currentEquity = estimateSideEquity(
    mySide,
    oppSide,
    unseenPool,
    Math.max(8, Math.floor(config.equitySamples / 2)),
    rng,
  );
  let wastePenalty = 0;
  if (currentEquity < 0.25 && action.card.rank >= 11) {
    wastePenalty = (action.card.rank - 10) * 0.04;
  }

  // Win-plan bonus: if owning this lane would directly produce a win
  // condition, reward it sharply.
  const planBonus = config.winPlanAware
    ? winPlanBonus(state, seat, opponent, action.laneId)
    : 0;

  // Lane-side completion bonus: filling the 5th card on my side locks in
  // whatever equity I have — it can't get worse from here.
  const completionBonus = mySide.length === 4 ? currentEquity * 0.15 : 0;

  // --- Enhanced heuristic terms (synergy, followup, rank potential) ---
  //
  // The MC-based `deltaEquity` is sensitive to small N: at 16-24 samples
  // its standard deviation (~5pp) is the same order as the genuine signal
  // from "this card pairs with one already on this lane." That noise is
  // exactly why the bot would split a pair across lanes — both options
  // looked identical to within sampling error. These terms inject the
  // deterministic part of those signals directly so the bot stops
  // gambling on noise:
  //
  //   - synergyBonus: rank/suit collision with cards already on my side.
  //     Pairs/trips/flushes are concrete equity wins.
  //   - handFollowupBonus: lookahead at the rest of my hand — committing
  //     the *first* of a pair I hold to this lane is worth more than
  //     splitting, because the second copy can extend it next turn.
  //   - rankPotential: precomputed prior on the intrinsic value of
  //     placing a high vs low card on a mostly-empty lane.
  //
  // Gated behind `enhancedHeuristic` so the tournament harness can A/B
  // the upgrade against the prior evaluator.
  let syn = 0;
  let followup = 0;
  let rankPrior = 0;
  if (config.enhancedHeuristic) {
    syn = synergyBonus(mySide, action.card);
    followup = handFollowupBonus(state, seat, lane.id, action);
    rankPrior = rankPotential(action.card.rank) * (1 - fillFactor) * 0.6;
  }

  return (
    delta * (0.6 + 0.6 * fillFactor) +
    syn +
    followup +
    rankPrior +
    planBonus +
    completionBonus -
    wastePenalty
  );
}

/**
 * Bonus for placing `card` on a lane that already shares a rank or suit
 * with one of my cards on the same side. The values are calibrated to
 * sit between "small noise" (~0.02) and "decisive" (~0.30):
 *
 *   forming a pair   → +0.10 (clear positive signal)
 *   forming trips    → +0.20 (substantial)
 *   forming quads    → +0.30 (mostly redundant; you only need 5 cards
 *                              on a tower, but the third + fourth copy
 *                              still locks in the rank if opp pairs too)
 *
 * Suit synergy is smaller because flushes require all 5 cards suited
 * (not just "some"), so 2-3 same-suit only matters as a partial draw.
 *
 * High pairs are slightly preferred over low pairs (a pair of aces beats
 * a pair of fives at showdown), via a small rank scaling factor.
 */
function synergyBonus(mySide: Card[], card: Card): number {
  let rankMatches = 0;
  let suitMatches = 0;
  for (const c of mySide) {
    if (c.rank === card.rank) rankMatches++;
    if (c.suit === card.suit) suitMatches++;
  }

  let rankSyn = 0;
  if (rankMatches === 1) rankSyn = 0.10;
  else if (rankMatches === 2) rankSyn = 0.20;
  else if (rankMatches === 3) rankSyn = 0.30;
  // 0.88 .. 1.12 — a pair of aces beats a pair of 5s at showdown, so
  // upweight the high pair fractionally without going wild.
  if (rankSyn > 0) {
    const rankFactor = 1 + ((card.rank as unknown as number) - 8) * 0.02;
    rankSyn *= Math.max(0.5, rankFactor);
  }

  let suitSyn = 0;
  if (suitMatches === 2) suitSyn = 0.03;
  else if (suitMatches === 3) suitSyn = 0.08;
  else if (suitMatches === 4) suitSyn = 0.18;

  return rankSyn + suitSyn;
}

/**
 * Lookahead at the rest of my hand: when this play commits the *first*
 * (or extends the second) copy of a multi-copy rank I hold, give it a
 * bonus reflecting that I can plausibly extend the pattern on this same
 * lane next turn.
 *
 * Why this exists: without it, the bot would happily split a pair of 5s
 * across two lanes because each play scored the same in isolation — the
 * MC sampler doesn't see "the rest of my hand" when computing equity for
 * a single placement. This term is the cheap way to encode "commit
 * paired/suited cards together."
 *
 * We deliberately don't *also* bump the score of the second copy when
 * it lands on the same lane — `synergyBonus` already does that. The two
 * terms compose: the first copy gets a follow-up bonus, the second gets
 * the matched-rank synergy bonus, and splitting gets neither.
 */
function handFollowupBonus(
  state: GameState,
  seat: PlayerId,
  laneId: number,
  action: PlayAction,
): number {
  const myHand = state.players[seat].hand;
  // Count siblings remaining in my hand (excluding the card being played).
  let sameRank = 0;
  let sameSuit = 0;
  for (let i = 0; i < myHand.length; i++) {
    if (i === action.cardIndexInHand) continue;
    const c = myHand[i];
    if (c.rank === action.card.rank) sameRank++;
    if (c.suit === action.card.suit) sameSuit++;
  }

  const lane = state.lanes.find((l) => l.id === laneId)!;
  const mySide = lane.sides[seat].cards;
  let onSideRank = 0;
  let onSideSuit = 0;
  for (const c of mySide) {
    if (c.rank === action.card.rank) onSideRank++;
    if (c.suit === action.card.suit) onSideSuit++;
  }

  // Future rank concentration: how many of this rank could end up here?
  const projectedRank = onSideRank + 1 + sameRank;
  let rankFollow = 0;
  if (projectedRank >= 4) rankFollow = 0.15;
  else if (projectedRank >= 3) rankFollow = 0.10;
  else if (projectedRank >= 2 && onSideRank === 0 && sameRank >= 1) {
    // Specifically the "commit first of a pair" case the user noticed.
    rankFollow = 0.07;
  }

  // Future suit concentration: 5-card flush is strong; 4 same-suit cards
  // already on the lane plus 1 in hand puts us very close to it.
  const projectedSuit = onSideSuit + 1 + sameSuit;
  let suitFollow = 0;
  if (projectedSuit >= 5) suitFollow = 0.08;
  else if (projectedSuit >= 4) suitFollow = 0.04;

  return rankFollow + suitFollow;
}

/**
 * Precomputed (offline-tuned) "intrinsic value" of holding a single
 * card of rank R on an otherwise-random 5-card showdown. Centered on
 * zero so it doesn't bias the absolute score of any move — only the
 * *relative* preference between high vs low cards on early lanes.
 *
 * Calibration: from offline 200k-trial Monte Carlo of "lane with single
 * card of rank R + 4 random fills" vs "5 random fills" (no opp side),
 * average win rates ranged from 0.46 (rank 2) to 0.58 (rank 14). This
 * table is the centered (rate − 0.5) value, scaled so the heuristic
 * weight matches the synergy term magnitude. Used only when the lane
 * is mostly empty (fillFactor low); on resolved lanes the equity
 * sampler is already accurate.
 */
function rankPotential(rank: number): number {
  switch (rank) {
    case 2: return -0.04;
    case 3: return -0.035;
    case 4: return -0.03;
    case 5: return -0.025;
    case 6: return -0.02;
    case 7: return -0.01;
    case 8: return 0.0;
    case 9: return 0.01;
    case 10: return 0.02;
    case 11: return 0.03;
    case 12: return 0.04;
    case 13: return 0.05;
    case 14: return 0.07;
    default: return 0;
  }
}

function scoreDraw(
  view: PublicView,
  action: DrawAction,
  config: BotConfig,
  rng: () => number,
): number {
  if (action.source === 'deck') {
    return 0;
  }

  const slot = action.slot ?? 0;
  const faceUp = view.state.faceUpCards[slot];
  if (!faceUp) return -100;

  // Timer urgency: cards about to expire get a bonus ("grab it or lose it").
  // timer === 1 means "expires after this turn-end" (classic has timer=0
  // which means no timer, so the bonus never fires there).
  const timer = view.state.faceUpTimers[slot] ?? 0;
  const urgencyBonus = timer === 1 ? 0.15 : 0;

  // For each unfilled lane on my side, would adding this face-up card to
  // it improve my equity meaningfully? Take the best across lanes.
  const { state, seat, opponent, unseenPool } = view;
  let bestGain = 0;
  for (const lane of state.lanes) {
    if (lane.owner !== 'None' && lane.sides[seat].cards.length >= 5) continue;
    const mySide = lane.sides[seat].cards;
    if (mySide.length >= 5) continue;
    const oppSide = lane.sides[opponent].cards;
    const gain = deltaEquity(
      mySide,
      oppSide,
      faceUp,
      unseenPool,
      Math.max(8, Math.floor(config.equitySamples / 2)),
      rng,
    );
    if (gain > bestGain) bestGain = gain;
  }

  // High cards have intrinsic value even if no current lane benefits — they
  // give us flexibility on future turns.
  const intrinsic = (faceUp.rank - 8) * 0.01;

  // --- Denial value (enhanced heuristic only) ---
  //
  // Even when the face-up card doesn't help me, taking it strips it from
  // the deck so the opponent can't grab it next turn. This matters most
  // when:
  //   - opp has cards on a lane that synergize with this rank/suit
  //     (so they'd happily place a matching card to make a pair / extend
  //     a flush)
  //   - opp has revealed they hold same-rank cards in hand (face-up grabs
  //     they previously took), making rank-stacking very likely
  //
  // We only consult denial when the bot has the right information level
  // (`cardCounting === 'all'` for hand-revealed cards; opp's lane sides
  // are public regardless). Denial is upweighted on hard.
  const denial = config.enhancedHeuristic ? denialValue(view, faceUp, config) : 0;

  // Information-leak penalty: hard difficulty knows that taking face-up
  // tells the opponent exactly what we now hold. Easy/medium ignores this.
  // Denial wins beat leak losses — if we're denying meaningfully, the
  // opponent already cares about this card.
  const leakPenalty = config.cardCounting === 'all' && denial < 0.04 ? 0.05 : 0;

  return bestGain * 1.2 + denial + intrinsic - leakPenalty + urgencyBonus;
}

function scoreMulligan(
  view: PublicView,
  config: BotConfig,
  rng: () => number,
): number {
  const { state, seat } = view;

  // Never mulligan if fewer than 3 unfilled lanes — late-game mulligans
  // are wasteful because hand quality matters less.
  const unfilledLanes = state.lanes.filter(
    (l) => l.owner === 'None' && l.sides[seat].cards.length < 5,
  );
  if (unfilledLanes.length < 3) return -1;

  // Evaluate how well each card in hand fits the open lanes.
  // If the average "best delta equity" across hand cards is low,
  // the hand is misaligned and mulliganing is attractive.
  const hand = state.players[seat].hand;
  if (hand.length === 0) return -1;

  let totalBestFit = 0;
  for (const card of hand) {
    let bestDelta = 0;
    for (const lane of unfilledLanes) {
      const mySide = lane.sides[seat].cards;
      const oppSide = lane.sides[state.currentPlayer === 'P1' ? 'P2' : 'P1'].cards;
      const delta = deltaEquity(
        mySide, oppSide, card, view.unseenPool,
        Math.max(6, Math.floor(config.equitySamples / 3)), rng,
      );
      if (delta > bestDelta) bestDelta = delta;
    }
    totalBestFit += bestDelta;
  }
  const avgFit = totalBestFit / hand.length;

  // Scale threshold by remaining mulligans: more aggressive with 3 left,
  // conservative with 1 left.
  const remaining = state.mulligansLeft[seat];
  const threshold = remaining >= 3 ? 0.08 : remaining === 2 ? 0.06 : 0.04;

  if (avgFit >= threshold) return -0.5; // hand is fine, don't mulligan
  return (threshold - avgFit) * 3; // worse hand = higher mulligan score
}

/**
 * Estimate how much taking the face-up card hurts the opponent. Sums the
 * best-case synergy the opponent would have realized by placing this
 * card on one of their existing lane sides, plus a smaller term for
 * pairing with cards we know are in their hand.
 *
 * The values are tuned to the same scale as `scorePlay`'s synergy term:
 * a denial that prevents an opponent pair on a key lane is worth ~0.10,
 * a denial that completes a flush draw they already had is ~0.18.
 *
 * Important: this never reads `state.players[opponent].hand` — only the
 * public lane sides plus `view.knownInOpponentHand` (which `buildPublicView`
 * already gates on `cardCounting === 'all'`).
 */
function denialValue(
  view: PublicView,
  faceUp: Card,
  config: BotConfig,
): number {
  const { state, opponent, knownInOpponentHand } = view;

  // Best on-tower synergy the opponent would have gotten.
  let bestOnTower = 0;
  for (const lane of state.lanes) {
    if (lane.owner !== 'None') continue;
    const oppSide = lane.sides[opponent].cards;
    if (oppSide.length >= 5) continue;
    let oppRank = 0;
    let oppSuit = 0;
    for (const c of oppSide) {
      if (c.rank === faceUp.rank) oppRank++;
      if (c.suit === faceUp.suit) oppSuit++;
    }
    let rankGain = 0;
    if (oppRank === 1) rankGain = 0.10;
    else if (oppRank === 2) rankGain = 0.18;
    else if (oppRank === 3) rankGain = 0.25;
    let suitGain = 0;
    if (oppSuit === 3) suitGain = 0.07;
    else if (oppSuit === 4) suitGain = 0.15;
    const total = rankGain + suitGain;
    if (total > bestOnTower) bestOnTower = total;
  }

  // Pairing potential vs known-in-hand cards (only meaningful when we
  // can see them, which requires `cardCounting === 'all'`).
  let inHandSynergy = 0;
  if (config.cardCounting === 'all') {
    for (const c of knownInOpponentHand) {
      if (c.rank === faceUp.rank) inHandSynergy += 0.04;
      if (c.suit === faceUp.suit) inHandSynergy += 0.01;
    }
  }
  // Cap so a wildly-revealed hand doesn't make the bot grab everything.
  inHandSynergy = Math.min(0.15, inHandSynergy);

  // Hard difficulty values denial more aggressively (it's the kind of
  // play a strong human would consciously make). Easy ignores it
  // entirely so it doesn't feel suspiciously prescient.
  const weight = config.cardCounting === 'all' ? 1.0 : config.cardCounting === 'played' ? 0.5 : 0;

  return (bestOnTower + inHandSynergy) * weight;
}

function scoreClaim(view: PublicView, action: ClaimAction): number {
  // Among non-winning claims, slightly prefer claiming lanes that
  // contribute to the cheaper win plan (so we don't waste a claim on
  // lane 4 when lanes 1 and 5 are already ours). Used only as the
  // legacy/baseline scorer when `enhancedHeuristic` is off.
  const { state, seat, opponent } = view;
  const lane = state.lanes.find((l) => l.id === action.laneId)!;
  const planValue = winPlanBonus(state, seat, opponent, lane.id);
  return planValue;
}

/**
 * Final score returned by `scoreAllActions` for a legal claim.
 *
 * Two regimes:
 *
 *  1. **Enhanced heuristic on (default for medium/hard).** Claims are
 *     binary: either claiming wins the game outright, or it's a free
 *     gift to the opponent.
 *
 *      • Game-rule property: `canClaimTower` only returns `canClaim:
 *        true` when our 5-card hand provably beats every possible
 *        opponent fill from the unseen pool. So whenever a claim is
 *        legal, we are 100% guaranteed to win that lane.
 *      • Game-engine property: in classic, `resolveFinalWinner`
 *        auto-resolves any unclaimed full lane at game end to
 *        whoever has the better 5-card hand. In `category-registry`
 *        the engine doesn't auto-resolve at 5v5, but
 *        `registryDeckOutWinner` still credits unclaimed completed
 *        lanes to whoever has the better hand at deck-out. Either
 *        way: claiming early is *not* required to actually own the
 *        lane at game end.
 *      • Monotonicity: once `canClaimTower` is true it stays true for
 *        the rest of the game. The opponent's worst-case fill can
 *        only get more constrained (= weaker) as more cards become
 *        visible, never less. So delaying a claim never costs us the
 *        ability to claim later. (Holds for both variants — registry
 *        downrank only ever caps the opponent more strictly.)
 *
 *     Combine those three and the optimal policy is simply: **claim
 *     iff the act of claiming wins the game right now.** Otherwise,
 *     don't claim — we keep flexibility, don't reveal our exact
 *     5-card composition, and don't waste a turn that could play a
 *     card.
 *
 *     **Variant note (category-registry):** the registry variant adds
 *     two new costs to a non-winning claim, both of which reinforce
 *     "don't claim unless you win":
 *
 *      • Burning a category slot weakens future claim eligibility at
 *        that face-value (and walks its downrank chain).
 *      • A registry claim *replaces* the player's card-play this turn
 *        (`claimReplacesPlay: true` in `game/variants/index.ts`) — you
 *        still draw, so claim+draw nets +1 hand size vs. play+draw's
 *        zero, but you give up the placement opportunity. Pure tempo
 *        loss when the lane wasn't winning the game anyway.
 *
 *     Both costs make non-game-winning claims *strictly worse* under
 *     registry than under classic, so the same -50 score
 *     (claim-only-as-last-resort) remains the correct answer for the
 *     bot's current heuristic. A registry-trained network may find
 *     turn-positive non-winning claims (e.g. claim a tower to grow
 *     the hand by one card while denying the opponent a tower-point),
 *     but expressing that requires move-time policy lookahead beyond
 *     what this scorer does. The engine still picks the
 *     cheapest-burning interpretation when several lock, preserving
 *     stronger categories for future use.
 *
 *  2. **Enhanced heuristic off (legacy / A-B baseline).** Reproduces
 *     the previous behavior — every legal claim gets +100 plus a
 *     small win-plan nudge. Kept around so the tournament harness can
 *     measure the impact of the upgrade against the old policy.
 */
function scoreClaimAction(
  state: GameState,
  view: PublicView,
  action: ClaimAction,
  config: BotConfig,
): number {
  if (!config.enhancedHeuristic) {
    return scoreClaim(view, action) + 100;
  }
  const { seat } = view;
  if (claimWouldWinGame(state, seat, action.laneId)) {
    return 1000 + winPlanBonus(state, seat, view.opponent, action.laneId);
  }

  // Registry-specific: non-winning claims have real positive value
  // that the classic "-50" verdict misses. Specifically:
  //
  //   1. Tempo: a registry claim REPLACES the player's card-play
  //      (`claimReplacesPlay: true`) but still draws, so the turn
  //      nets +1 hand size vs. play+draw's 0. When in-hand cards
  //      aren't great plays, claiming a winnable tower banks tempo
  //      instead of burning a card on a junk play.
  //   2. Cheapest-burn auto-pick: the variant's `canClaim` already
  //      walks categories weakest-first and picks the cheapest
  //      face-value that locks (see `pickAutoClaim` in
  //      `game/variants/registry-claim.ts`). Most opportunistic
  //      claims burn a low-tier slot (HighCard / OnePair / TwoPair)
  //      which the player would have burned eventually anyway. The
  //      score should reflect that cost rather than treating every
  //      burn as equally expensive.
  //   3. Lock denial: once a tower is owned, the opponent CAN'T
  //      claim it themselves. With the engine's recent fix to keep
  //      the game alive while claims are possible, the opponent
  //      gets more chances to lock unclaimed towers — leaving a
  //      winnable tower unclaimed is no longer a free credit at
  //      deck-out.
  //
  // The original `-50` reasoning ("the deck-out resolver awards it
  // anyway") still holds at the deck-out boundary, but it misses
  // these turn-by-turn benefits. The replacement below keeps "claim
  // to win the game" as the dominant signal (1000) and adds a small
  // positive baseline (+5) penalized by the tier of the burned
  // category — so claims with cheap auto-categories are competitive
  // with mediocre plays, while claims that burn a premium slot
  // (Quads, Straight Flush, Full House) stay slightly negative
  // unless they win.
  //
  // Classic stays at -50 because its claims are free side-actions
  // (no tempo, no burn) and the auto-resolve at 5v5 already credits
  // the lane without needing a manual claim.
  if (state.config.variant === 'category-registry') {
    const result = canClaimTower(state, seat, action.laneId);
    const cat = result.registryClaim?.autoCategory;
    // Tier 0 = cheap / abundant; Tier 1 = mid; Tier 2 = premium.
    // The tier reflects future scarcity of the burn — premium slots
    // are harder to come back to, so burning one carries a real cost.
    const tier =
      cat === 'StraightFlush' || cat === 'FourOfAKind' || cat === 'FullHouse'
        ? 2
        : cat === 'Flush' || cat === 'Straight' || cat === 'ThreeOfAKind'
          ? 1
          : 0;
    return 5 - tier * 8;
  }

  // Classic: strongly negative (only ever picked when no plays/draws
  // remain legal — essentially never happens during the play phase).
  return -50;
}

/**
 * Would owning `laneId` (in addition to lanes I already own) satisfy
 * any of the game's winning combinations? Pure set arithmetic — no
 * state cloning needed.
 */
function claimWouldWinGame(
  state: GameState,
  seat: PlayerId,
  laneId: number,
): boolean {
  const myTowers = new Set<number>();
  for (const lane of state.lanes) {
    if (lane.owner === seat) myTowers.add(lane.id);
  }
  myTowers.add(laneId);
  const winningCombos: ReadonlyArray<readonly number[]> = [
    [1, 2],
    [2, 3],
    [3, 4],
    [4, 5],
    [1, 3, 5],
  ];
  for (const combo of winningCombos) {
    let all = true;
    for (const id of combo) {
      if (!myTowers.has(id)) { all = false; break; }
    }
    if (all) return true;
  }
  return false;
}

/** How much does owning `laneId` advance `seat` toward a win condition,
 *  relative to the current board? Returns a small positive bonus
 *  (typically 0.0 .. 0.5) used to nudge the bot's preferences without
 *  dominating raw equity gain.
 */
function winPlanBonus(
  state: GameState,
  seat: PlayerId,
  opponent: PlayerId,
  laneId: number,
): number {
  const myTowers = new Set<number>();
  const oppTowers = new Set<number>();
  for (const l of state.lanes) {
    if (l.owner === seat) myTowers.add(l.id);
    else if (l.owner === opponent) oppTowers.add(l.id);
  }

  // Plan A: adjacent pair. Owning a lane next to one I already own is
  // immediately winning; owning a lane that creates a new "could complete"
  // adjacent pair is also valuable.
  let adjacentBonus = 0;
  for (const adj of [laneId - 1, laneId + 1]) {
    if (myTowers.has(adj)) adjacentBonus += 0.5; // game-winning if this completes
    else if (!oppTowers.has(adj) && adj >= 1 && adj <= 5) adjacentBonus += 0.05;
  }

  // Plan B: 1/3/5. Worth pursuing when at least one of {1, 3, 5} is mine
  // and none are blocked by the opponent.
  let oddsBonus = 0;
  if (laneId === 1 || laneId === 3 || laneId === 5) {
    const odds = [1, 3, 5];
    const oppHasOdd = odds.some((id) => oppTowers.has(id));
    const myOddCount = odds.filter((id) => myTowers.has(id)).length;
    if (!oppHasOdd) {
      // Each additional odd lane is more valuable than the last — the third
      // one wins the game outright.
      oddsBonus = myOddCount === 2 ? 0.5 : myOddCount === 1 ? 0.15 : 0.05;
    }
  }

  return adjacentBonus + oddsBonus;
}

export function laneById(state: GameState, id: number): LaneState {
  const lane = state.lanes.find((l) => l.id === id);
  if (!lane) throw new Error(`Unknown lane ${id}`);
  return lane;
}

/** Cheap public-info "value" of a state from `seat`'s perspective, used by
 *  the ISMCTS layer at the end of a rollout. Returns a value in roughly
 *  [-1, 1] where +1 is "I'm winning everything" and -1 is "I've lost."
 *
 *  Why win-condition aware?
 *
 *  The earlier evaluator summed per-lane equities independently and added
 *  small "win-plan bonuses." That gives the search the *wrong* direction
 *  when winning lanes are non-additive: in Blotto, owning lanes 1+2 wins
 *  the game whereas owning lanes 1+4 doesn't. A bot that maximizes "sum
 *  of lane equity" will happily trade a 60%-equity lane 2 for a 65%-equity
 *  lane 4 even though the trade strictly hurts its win probability.
 *
 *  This evaluator instead estimates `P(I complete a winning combination)`
 *  by computing per-lane ownership probabilities once, then multiplying
 *  them out across the five winning combinations and taking the max:
 *
 *    {1,2}, {2,3}, {3,4}, {4,5}, {1,3,5}
 *
 *  Final value = P(I win) - P(opponent wins). The independence
 *  assumption between lanes is a known approximation (filling cards are
 *  drawn from the same shared pool), but it preserves the combinatorial
 *  structure of the win conditions, which is what previously caused the
 *  bot to miss "obvious" gains. */
export function evaluateState(
  state: GameState,
  seat: PlayerId,
  config: BotConfig,
  rng: () => number = Math.random,
): number {
  if (state.winner === seat) return 1;
  if (state.winner && state.winner !== 'Draw') return -1;
  if (state.winner === 'Draw') return 0;

  const opponent: PlayerId = seat === 'P1' ? 'P2' : 'P1';
  const view = buildPublicView(state, seat, config);
  const samples = Math.max(6, Math.floor(config.equitySamples / 3));

  const myLaneProb = laneOwnershipProbabilities(state, seat, view.unseenPool, samples, rng);
  const oppLaneProb = invertProbabilities(myLaneProb, state);

  const myWinProb = winConditionProbability(myLaneProb);
  const oppWinProb = winConditionProbability(oppLaneProb);

  // P(I win) - P(opp wins) lives in [-1, 1] naturally.
  return myWinProb - oppWinProb;
}

/** For each lane id, return P(`seat` owns it at game end). Lanes already
 *  owned return 1 or 0 deterministically. Unowned lanes are scored by
 *  the existing equity sampler (which is also seat-symmetric, so we
 *  derive the opponent's probabilities by complement). */
function laneOwnershipProbabilities(
  state: GameState,
  seat: PlayerId,
  unseenPool: Card[],
  samples: number,
  rng: () => number,
): Map<number, number> {
  const opponent: PlayerId = seat === 'P1' ? 'P2' : 'P1';
  const out = new Map<number, number>();
  for (const lane of state.lanes) {
    if (lane.owner === seat) {
      out.set(lane.id, 1);
    } else if (lane.owner === opponent) {
      out.set(lane.id, 0);
    } else {
      const eq = estimateSideEquity(
        lane.sides[seat].cards,
        lane.sides[opponent].cards,
        unseenPool,
        samples,
        rng,
      );
      out.set(lane.id, eq);
    }
  }
  return out;
}

/** Given `seat`'s per-lane ownership probabilities, derive the
 *  opponent's by complement. Already-claimed lanes flip exactly; unowned
 *  lanes use (1 - p) under the simplification that ties go to neither
 *  side (close enough for leaf evaluation). */
function invertProbabilities(
  myProb: Map<number, number>,
  state: GameState,
): Map<number, number> {
  const out = new Map<number, number>();
  for (const lane of state.lanes) {
    const p = myProb.get(lane.id) ?? 0.5;
    if (lane.owner === 'None') {
      out.set(lane.id, 1 - p);
    } else {
      out.set(lane.id, p === 1 ? 0 : 1);
    }
  }
  return out;
}

/** P(at least one winning combination is completed) given per-lane
 *  ownership probabilities. Approximated as `1 - prod(1 - P(condition_i))`
 *  treating each condition as independent. This is the noisy-OR
 *  approximation; it's a slight over-estimate when conditions overlap
 *  (e.g. {1,2} and {2,3} share lane 2) but is a much tighter signal
 *  than max-of-products, which collapses the search to a single
 *  condition and ignores backup plans.
 *
 *  Worked example with my owning lane 2 and lanes 1/3/5 each at 50%:
 *    max-of-products → 0.5  (just {1,2} or {2,3})
 *    noisy-OR        → 0.78 (acknowledges multiple plans)
 *    exact (incl-excl) → 0.75
 *  The noisy-OR formula tracks the truth closely for ~10× less code. */
function winConditionProbability(laneProb: Map<number, number>): number {
  const conditions: number[][] = [
    [1, 2],
    [2, 3],
    [3, 4],
    [4, 5],
    [1, 3, 5],
  ];
  let lossProduct = 1;
  for (const cond of conditions) {
    let p = 1;
    for (const id of cond) {
      p *= laneProb.get(id) ?? 0.5;
      if (p === 0) break;
    }
    lossProduct *= 1 - p;
  }
  return 1 - lossProduct;
}
