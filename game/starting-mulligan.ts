import type { GameState, PlayerId } from './types.ts';
import { shuffleDeck } from './deck.ts';

/**
 * Apply a starting-hand mulligan ("pre-game mulligan") for one or both
 * seats. Each accepting seat's hand is returned to the deck, the deck
 * is shuffled, then each accepting seat redraws to
 * `config.startingHandSize`.
 *
 * Semantics deliberately match the simultaneous-decision flow used by
 * the server (`server/match.ts`) and bot mode (`modes/bot-mode.ts`):
 *
 *   - Decisions are collected for both seats *before* any change is
 *     applied, so neither seat's mulligan affects the other's view of
 *     the deck. (In sequential pass-and-play, the orchestrator
 *     collects P1's then P2's decision and calls this once with
 *     both.)
 *   - All accepting hands are pushed into the deck FIRST, then a
 *     single shuffle, then redraw. This way both seats see the same
 *     fairness guarantee — neither one gets to "see" the other seat's
 *     shuffled-in cards before drawing.
 *   - Face-up cards / pool slots and lanes are untouched. The
 *     starting mulligan is a hand-only reshuffle.
 *
 * Returns a new GameState (the input is treated as immutable). Empty
 * `decisions` (no accepting seat) is a no-op clone — callers can
 * always pass through `applyStartingMulligan(s, {P1: false, P2:
 * false})` and get a logically equivalent state without branching.
 *
 * Note: this is intentionally NOT a `MoveLogEntry` producer — the
 * starting mulligan is a pre-game setup choice, not a turn-defining
 * move, and it doesn't make sense to render it as a step in the
 * move-by-move history. The renderer reads the starting mulligan
 * outcome from `mulliganDecisions` on the snapshot (and the
 * synthesized `dealState`) instead.
 */
export function applyStartingMulligan(
  state: GameState,
  decisions: Record<PlayerId, boolean>,
): GameState {
  const next: GameState = {
    ...state,
    players: {
      P1: { ...state.players.P1, hand: [...state.players.P1.hand] },
      P2: { ...state.players.P2, hand: [...state.players.P2.hand] },
    },
    deck: [...state.deck],
  };
  const seats: PlayerId[] = ['P1', 'P2'];
  for (const seat of seats) {
    if (!decisions[seat]) continue;
    next.deck.push(...next.players[seat].hand);
    next.players[seat].hand = [];
  }
  next.deck = shuffleDeck(next.deck);
  for (const seat of seats) {
    if (!decisions[seat]) continue;
    next.players[seat].hand = next.deck.splice(0, next.config.startingHandSize);
  }
  return next;
}
