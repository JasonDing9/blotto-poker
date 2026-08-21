import type { Card, GameState, PlayerId } from '../game/types.ts';

/**
 * Sentinel placeholder for hidden cards. We use an invalid `rank: 0`
 * that the engine and renderer can detect cleanly — `Card` declares
 * `rank: 2|3|...|14`, so a `0` is structurally invalid and can never
 * collide with a real card the engine would deal.
 *
 * Exported alongside `isPlaceholderCard` so the renderer can guard
 * face-up display paths: defense-in-depth means a logic bug that lets
 * a filtered state slip into a "reveal everything" code path renders
 * a card-back instead of a literal 2♠.
 *
 * The cast through `unknown` is intentional — the engine never compares
 * sentinels against real cards, and any code that *did* would now
 * produce a clean test failure rather than silently treating the
 * sentinel as a real low-rank spade.
 */
export const HIDDEN_PLACEHOLDER: Card = { suit: 'Spades', rank: 0 as unknown as Card['rank'] };

export function isPlaceholderCard(card: Card | null | undefined): boolean {
  return !!card && (card.rank as unknown as number) === 0;
}

function placeholderArray(length: number): Card[] {
  return Array.from({ length }, () => ({ ...HIDDEN_PLACEHOLDER }));
}

/**
 * Build a redacted `GameState` for `seat` that is safe to send over the wire.
 *
 * MUST run on the server before broadcasting; this is the only thing that
 * keeps the opponent's hidden cards out of the client's memory.
 *
 * `opts.redactOwnHand` additionally hides the seat's *own* hand, the lanes'
 * face-up card, the current player, and the starting player. Used during
 * the pre-deal `awaiting_ready` phase so a host can't keep recreating
 * matches until they get a hand they like or a favourable seat.
 */
export function filterStateForPlayer(
  state: GameState,
  seat: PlayerId,
  opts: { redactOwnHand?: boolean } = {},
): GameState {
  const opp: PlayerId = seat === 'P1' ? 'P2' : 'P1';
  const gameOver = !!state.winner;
  const hideAll = !!opts.redactOwnHand;

  const oppRevealed = state.revealedToOpponent?.[opp] ?? [];
  const oppRevealedKeys = new Set(oppRevealed.map((c) => `${c.suit}-${c.rank}`));

  const filteredPlayers: Record<PlayerId, { id: PlayerId; hand: Card[] }> = {
    P1: state.players.P1,
    P2: state.players.P2,
  };
  filteredPlayers[seat] = {
    id: seat,
    hand: hideAll
      ? placeholderArray(state.players[seat].hand.length)
      : state.players[seat].hand.map((c) => ({ ...c })),
  };
  filteredPlayers[opp] = {
    id: opp,
    hand: hideAll
      ? placeholderArray(state.players[opp].hand.length)
      : gameOver
        ? // Once the game is over, both hands are public (mirrors the
          // chess-end-of-game showdown). Without this branch the post-game
          // banner would still hide unrevealed opponent cards, which makes
          // the "X wins" copy feel arbitrary — players want to see what
          // their opponent was holding when claims/automatic resolutions
          // happened.
          state.players[opp].hand.map((c) => ({ ...c }))
        : state.players[opp].hand.map((c) =>
            oppRevealedKeys.has(`${c.suit}-${c.rank}`) ? { ...c } : { ...HIDDEN_PLACEHOLDER },
          ),
  };

  // Face-up cards are public information by definition (every player
  // can see the draft pool sitting beside the deck), so they go
  // through untouched in the normal case. Pre-deal (`hideAll`)
  // replaces them with redaction placeholders so the lobby never
  // leaks "what the opening face-up would be" before both players
  // have committed.
  const filteredFaceUpCards = state.faceUpCards.map((c) =>
    hideAll ? (c ? { ...HIDDEN_PLACEHOLDER } : null) : c,
  );

  return {
    ...state,
    deck: placeholderArray(state.deck.length),
    players: filteredPlayers,
    faceUpCard: filteredFaceUpCards[0] ?? null,
    faceUpCards: filteredFaceUpCards,
    // Timers are public — same justification as faceUpCards above.
    // No redaction needed; just pass through.
    faceUpTimers: [...state.faceUpTimers],
    currentPlayer: hideAll ? seat : state.currentPlayer,
    moveLog: state.moveLog.map((entry) => {
      if (
        entry.type === 'draw' &&
        entry.source === 'deck' &&
        entry.player === opp &&
        !gameOver
      ) {
        return { ...entry, card: null };
      }
      return entry;
    }),
  };
}
