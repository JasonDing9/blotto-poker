import type { Card, GameState, PlayerId } from '../game/types.ts';
import { createOrderedDeck } from '../game/deck.ts';
import type { BotConfig, PublicView } from './types.ts';

function cardKey(c: Card): string {
  return `${c.suit}-${c.rank}`;
}

function subtract(from: Card[], remove: Iterable<Card>): Card[] {
  const removeKeys = new Set<string>();
  for (const c of remove) removeKeys.add(cardKey(c));
  return from.filter((c) => !removeKeys.has(cardKey(c)));
}

/** Build the bot's information-set view of the game.
 *
 *  All fields are derived strictly from public state + the bot's own hand:
 *  cards on towers, the face-up card, discard, the move log, and any cards
 *  the opponent has explicitly revealed (face-up grabs they made or claim
 *  reveals). Nothing in this function reads `state.players[opponent].hand`
 *  or `state.deck` contents — only `.length` and ordering-irrelevant facts.
 */
export function buildPublicView(
  state: GameState,
  seat: PlayerId,
  config: BotConfig,
): PublicView {
  const opponent: PlayerId = seat === 'P1' ? 'P2' : 'P1';

  const ownHand = state.players[seat].hand;

  const onTowers: Card[] = [];
  for (const lane of state.lanes) {
    onTowers.push(...lane.sides.P1.cards);
    onTowers.push(...lane.sides.P2.cards);
  }

  const visible: Card[] = [...ownHand, ...onTowers, ...state.discard];
  if (state.faceUpCard) visible.push(state.faceUpCard);

  // What does the bot know about cards specifically in the opponent's hand?
  // The engine records every face-up grab in `revealedToOpponent`; we strip
  // out anything the opponent has since played to a tower (those are now
  // public + subtracted via `onTowers`).
  let knownInOpponentHand: Card[] = [];
  if (config.cardCounting === 'all') {
    const oppRevealed = state.revealedToOpponent[opponent] ?? [];
    const oppPlayedKeys = new Set<string>();
    for (const lane of state.lanes) {
      for (const c of lane.sides[opponent].cards) {
        oppPlayedKeys.add(cardKey(c));
      }
    }
    const seenKeys = new Set<string>();
    for (const c of oppRevealed) {
      const k = cardKey(c);
      if (oppPlayedKeys.has(k) || seenKeys.has(k)) continue;
      knownInOpponentHand.push(c);
      seenKeys.add(k);
    }
  }

  // The unseen pool excludes everything visible AND the cards we know are
  // in opponent's hand (those aren't drawable from the deck).
  const fullDeck = createOrderedDeck();
  const unseenPool = subtract(
    subtract(fullDeck, visible),
    knownInOpponentHand,
  );

  return {
    state,
    seat,
    opponent,
    knownInOpponentHand,
    unseenPool,
    opponentHandSize: state.players[opponent].hand.length,
    deckSize: state.deck.length,
  };
}

/** Sample one plausible "world": a concrete (opponent_hand, deck_order)
 *  consistent with the bot's PublicView. The opponent's hand starts with
 *  any cards the bot is certain they hold, then is filled to its true size
 *  by drawing from the unseen pool (uniformly by default, biased by
 *  observed opponent play-strength when `informed` is true).
 *
 *  Returns a shallow-rebuilt GameState — the original is untouched.
 */
export function sampleWorld(
  view: PublicView,
  rng: () => number = Math.random,
  informed: boolean = false,
): GameState {
  const oppHand: Card[] = view.knownInOpponentHand.slice();
  const needed = Math.max(0, view.opponentHandSize - oppHand.length);

  // Build the candidate pool. The "deck" is whatever's left after we
  // pull `needed` cards out for the hand.
  const pool = view.unseenPool.slice();
  if (informed && pool.length > 0 && needed > 0) {
    // Weighted-without-replacement draw using a rank-bias prior derived
    // from the opponent's play history. See `computeRankBias`.
    const weights = computeCardWeights(pool, view);
    for (let i = 0; i < needed; i++) {
      const idx = weightedPick(weights, rng);
      if (idx < 0) break;
      oppHand.push(pool[idx]);
      pool.splice(idx, 1);
      weights.splice(idx, 1);
    }
    // Remaining pool is the deck — order doesn't matter for the engine
    // (deck.shift is the only deck access during simulation), so we
    // shuffle for any deck-draw branches that follow.
    shuffleInPlace(pool, rng);
  } else {
    shuffleInPlace(pool, rng);
    for (let i = 0; i < needed; i++) {
      const c = pool.pop();
      if (!c) break;
      oppHand.push(c);
    }
  }

  const deck = pool.slice(0, view.deckSize);

  // We keep references to existing arrays where possible — we only swap
  // out the two fields the bot can't actually see, so the engine's other
  // invariants stay intact.
  const next: GameState = {
    ...view.state,
    deck,
    players: {
      ...view.state.players,
      [view.opponent]: {
        ...view.state.players[view.opponent],
        hand: oppHand,
      },
    },
  };
  return next;
}

/**
 * Compute a per-card weight for each entry in the unseen pool, biased
 * by the opponent's observed play history.
 *
 * Premise: in Blotto Poker (like most card games) players hoard high
 * cards for valuable lanes and burn low cards as filler. If we've seen
 * the opponent play mostly low cards so far, the strong cards they
 * drew are statistically more likely to still be in their hand than
 * uniform sampling would suggest. Conversely, an opponent who has
 * already played multiple aces and kings is unlikely to have a queen
 * left.
 *
 * The bias is bounded — we don't want the bot to overconfidently rule
 * cards in or out, just nudge ISMCTS determinizations toward the more
 * informative half of the distribution.
 */
function computeCardWeights(pool: Card[], view: PublicView): number[] {
  const bias = computeRankBias(view);
  // Map rank to a weight multiplier centered around 1.0.
  // bias > 0 → opp is hoarding strong cards → upweight high ranks.
  // bias < 0 → opp is using strong cards eagerly → upweight low ranks.
  const weights = new Array<number>(pool.length);
  for (let i = 0; i < pool.length; i++) {
    const r = pool[i].rank as unknown as number;
    // Center rank at 8 (~average of 2..14) and normalize to ±1.
    const centered = (r - 8) / 6;
    weights[i] = Math.exp(bias * centered);
  }
  return weights;
}

/**
 * Returns a "rank bias" in roughly [-2, +2]:
 *   +2 = opp has been playing very weak cards (strong cards likely in hand)
 *    0 = no signal (or opp playing balanced)
 *   -2 = opp has been playing very strong cards (weak cards likely in hand)
 */
function computeRankBias(view: PublicView): number {
  const opp = view.opponent;
  let count = 0;
  let sum = 0;
  for (const e of view.state.moveLog) {
    if (e.type !== 'play') continue;
    if (e.player !== opp) continue;
    sum += e.card.rank as unknown as number;
    count++;
  }
  if (count < 2) return 0; // not enough plays to be informative
  const meanPlayed = sum / count;
  const meanAll = 8; // average of [2..14]
  // Positive when opp played below-average cards.
  const raw = meanAll - meanPlayed;
  // Clamp so any single-game artefact can't dominate sampling.
  return Math.max(-2, Math.min(2, raw / 2));
}

/** Index-returning weighted pick from a weights array. */
function weightedPick(weights: number[], rng: () => number): number {
  let total = 0;
  for (const w of weights) total += w;
  if (total <= 0 || weights.length === 0) return -1;
  let r = rng() * total;
  for (let i = 0; i < weights.length; i++) {
    r -= weights[i];
    if (r <= 0) return i;
  }
  return weights.length - 1;
}

function shuffleInPlace<T>(arr: T[], rng: () => number): void {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
}
