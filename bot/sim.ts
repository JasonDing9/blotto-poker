import type {
  Card,
  ClaimAction,
  DrawChoice,
  GameState,
  LaneState,
  Move,
  PlayerId,
} from '../game/types.ts';
import { determineWinner, resolveFinalWinner } from '../game/engine.ts';
import { rulesFor } from '../game/variants/index.ts';
import { compareHandsFast as compareHands } from './hand-eval-fast.ts';

/**
 * Bot-only fast game simulator. Functionally identical to `game/engine.ts`
 * but ~15× faster per `applyMove` because it skips JSON.parse / stringify.
 *
 * Why this exists separately from the engine:
 *
 *   - The production engine returns a fresh `GameState` from each call so
 *     the renderer / UI / replay system can hold onto past states without
 *     worrying about mutation. That's the right contract for the live
 *     game (the cost is paid once per real human move, ~hours apart).
 *   - ISMCTS, by contrast, applies hundreds of moves per *millisecond* of
 *     budget, on disposable states it owns end-to-end. JSON deep-clone
 *     dominated the inner loop — measurement showed roughly half of hard
 *     difficulty's 2.5 s budget was spent in `JSON.parse(JSON.stringify(state))`.
 *
 * The contract here is "caller owns the state and may mutate freely."
 * `cloneStateForSim` produces a state with no shared mutable references
 * to its source; subsequent `applyMoveInPlace` / `applyDrawInPlace` /
 * `applyClaimInPlace` calls mutate that owned state directly.
 *
 * If you ever need to *return* a state from a sim function (e.g. to
 * persist as part of the tree), wrap the call with another
 * `cloneStateForSim` to detach again. ISMCTS doesn't need this — each
 * iteration starts from a fresh `sampleWorld(view)` and the resulting
 * mutations are scoped to that iteration.
 */

/** Structural clone that owns every mutable field. */
export function cloneStateForSim(state: GameState): GameState {
  return {
    config: state.config,
    deck: state.deck.slice(),
    discard: state.discard.slice(),
    faceUpCard: state.faceUpCard ? { ...state.faceUpCard } : null,
    // Detach the multi-slot pool too (independent from the legacy
    // `faceUpCard` mirror — both live side-by-side now). Each slot
    // gets its own card object so subsequent in-place mutations
    // (which we permit in sim) don't leak back to the source state.
    faceUpCards: state.faceUpCards
      ? state.faceUpCards.map((c) => (c ? { ...c } : null))
      : [state.faceUpCard ? { ...state.faceUpCard } : null],
    faceUpTimers: state.faceUpTimers ? state.faceUpTimers.slice() : [0],
    lanes: state.lanes.map(cloneLane),
    players: {
      P1: { id: 'P1', hand: state.players.P1.hand.slice() },
      P2: { id: 'P2', hand: state.players.P2.hand.slice() },
    },
    currentPlayer: state.currentPlayer,
    phase: state.phase,
    turnNumber: state.turnNumber,
    winner: state.winner,
    revealedToOpponent: {
      P1: state.revealedToOpponent.P1.slice(),
      P2: state.revealedToOpponent.P2.slice(),
    },
    claimedCategories: {
      P1: state.claimedCategories?.P1 ? state.claimedCategories.P1.slice() : [],
      P2: state.claimedCategories?.P2 ? state.claimedCategories.P2.slice() : [],
    },
    // Mulligan budget is per-player scalar state; clone the record so
    // sim mutations don't leak back into the caller's GameState. The
    // bot doesn't currently make mulligan moves (mulligan isn't in
    // `legalMoves` yet), but the field must still be present and
    // detached for downstream rulesFor() lookups not to throw.
    mulligansLeft: {
      P1: state.mulligansLeft?.P1 ?? 0,
      P2: state.mulligansLeft?.P2 ?? 0,
    },
    moveLog: state.moveLog.slice(),
  };
}

function cloneLane(lane: LaneState): LaneState {
  return {
    id: lane.id,
    sides: {
      P1: {
        cards: lane.sides.P1.cards.slice(),
        completedAtTurn: lane.sides.P1.completedAtTurn,
      },
      P2: {
        cards: lane.sides.P2.cards.slice(),
        completedAtTurn: lane.sides.P2.completedAtTurn,
      },
    },
    owner: lane.owner,
  };
}

export function applyMoveInPlace(state: GameState, move: Move): void {
  if (state.winner) throw new Error('Game is already over');
  if (state.phase !== 'play') throw new Error('Not in play phase');
  if (move.player !== state.currentPlayer) {
    throw new Error("Not this player's turn");
  }

  const playerState = state.players[move.player];
  if (move.cardIndexInHand < 0 || move.cardIndexInHand >= playerState.hand.length) {
    throw new Error('Invalid card index');
  }
  const lane = state.lanes.find((l) => l.id === move.laneId);
  if (!lane) throw new Error('Invalid lane');
  const side = lane.sides[move.player];
  if (side.cards.length >= 5) throw new Error('Lane side is already full');

  const [card] = playerState.hand.splice(move.cardIndexInHand, 1);
  side.cards.push(card);
  if (side.cards.length === 5 && side.completedAtTurn == null) {
    side.completedAtTurn = state.turnNumber;
  }

  state.moveLog.push({ type: 'play', player: move.player, card, laneId: move.laneId });

  resolveTowersInPlace(state);
  state.winner = determineWinner(state, move.player);

  if (!state.winner) {
    // Use the multi-slot pool check (any slot has a card), not just
    // the slot-0 alias. In registry mode slot 0 can be empty while
    // slots 1/2 still hold draftable cards — checking only `faceUpCard`
    // would skip the draw phase entirely in that case and diverge
    // from the production engine, which uses `hasAnyFaceUp`.
    if (state.deck.length > 0 || state.faceUpCards.some((c) => c !== null)) {
      state.phase = 'draw';
    } else {
      advanceToNextPlayerInPlace(state);
    }
  }
}

export function applyDrawInPlace(state: GameState, choice: DrawChoice): void {
  if (state.phase !== 'draw') throw new Error('Not in draw phase');
  if (choice.player !== state.currentPlayer) {
    throw new Error("Not this player's turn");
  }
  const playerState = state.players[choice.player];

  if (choice.source === 'faceUp') {
    // Bot only emits `{source:'faceUp'}` without a slot index (it
    // treats the pool as a single take-anything action — see
    // bot/moves.ts legalMoves), so default the slot to the lowest
    // non-empty one. This keeps the sim's evolution parity-locked
    // with the production engine in registry mode, where slot 0 can
    // be empty (deck ran dry, slot 0 didn't refill) while slots 1/2
    // still have cards. If the bot ever gains slot-aware policy
    // we'll respect an explicit `choice.slot`.
    let slot = choice.slot ?? -1;
    if (slot < 0) {
      slot = state.faceUpCards.findIndex((c) => c !== null);
      if (slot < 0) throw new Error('No face-up card available');
    }
    const taken = state.faceUpCards[slot];
    if (!taken) throw new Error(`Face-up slot ${slot} is empty`);
    playerState.hand.push(taken);
    const existing = state.revealedToOpponent[choice.player] ?? [];
    state.revealedToOpponent[choice.player] = [...existing, taken];
    state.moveLog.push({
      type: 'draw',
      player: choice.player,
      source: 'faceUp',
      card: taken,
      slot,
    });
    const replenishment = state.deck.length > 0 ? state.deck.shift()! : null;
    state.faceUpCards[slot] = replenishment;
    // Keep the legacy alias in sync on slot-0 changes so downstream
    // sim code that still reads `faceUpCard` (heuristic, endgame, nn-
    // encode) sees the same card it would in the production engine.
    if (slot === 0) state.faceUpCard = replenishment;
  } else {
    if (state.deck.length === 0) throw new Error('Deck is empty');
    const drawn = state.deck.shift()!;
    playerState.hand.push(drawn);
    state.moveLog.push({
      type: 'draw',
      player: choice.player,
      source: 'deck',
      card: drawn,
    });
  }

  advanceToNextPlayerInPlace(state);
}

/** In-place version of `game/claim.ts → applyClaim`.
 *
 *  Note: the engine's `applyClaim` calls `canClaimTower` defensively to
 *  validate the action. We assume the caller has already confirmed
 *  legality (ISMCTS only proposes moves from `legalMoves(state, seat)`)
 *  and skip the re-check for speed. If you wire this into a path that
 *  doesn't pre-validate, do the check first.
 *
 *  This path is also responsible for the post-claim phase advance in
 *  variants where claim consumes the turn (mirrors the dispatch logic
 *  in `game/claim.ts`). The ISMCTS rollout would otherwise see a
 *  state still in the `'play'` phase after a claim and propose another
 *  illegal play/claim, breaking parity with the production engine.
 *
 *  The classic-bot fast path doesn't write registry entries here — the
 *  current bot is classic-only and registry burns aren't part of its
 *  state model. If/when registry-aware bot training comes online, this
 *  function needs to mirror `registryApplyClaim`'s `claimedCategories`
 *  push as well.
 */
export function applyClaimInPlace(state: GameState, action: ClaimAction): void {
  if (state.winner) throw new Error('Game is already over');
  const rules = rulesFor(state);
  if (rules.claimReplacesPlay && state.phase !== 'play') {
    throw new Error('Cannot claim outside the play phase');
  }
  const lane = state.lanes.find((l) => l.id === action.laneId);
  if (!lane) throw new Error('Invalid lane');
  if (lane.owner !== 'None') throw new Error('Lane already owned');

  lane.owner = action.player;
  state.moveLog.push({
    type: 'claim',
    player: action.player,
    laneId: action.laneId,
    revealed: action.cardsToReveal,
  });

  if (action.cardsToReveal.length > 0) {
    const existing = state.revealedToOpponent[action.player] ?? [];
    state.revealedToOpponent[action.player] = [...existing, ...action.cardsToReveal];
  }

  state.winner = determineWinner(state, action.player);

  if (rules.claimReplacesPlay && !state.winner) {
    // Same multi-slot reasoning as `applyMoveInPlace` above —
    // claim-replaces-play (registry) must consider all face-up slots
    // when deciding whether to enter the draw phase.
    if (state.deck.length > 0 || state.faceUpCards.some((c) => c !== null)) {
      state.phase = 'draw';
    } else {
      advanceToNextPlayerInPlace(state);
    }
  }
}

/** Mid-game mulligan: discard hand, shuffle back into deck, redraw.
 *  Stays in play phase (player still owes a play/claim after mulligan). */
export function applyMulliganInPlace(state: GameState, seat: PlayerId): void {
  const player = state.players[seat];
  const discarded = player.hand.splice(0, player.hand.length);
  // Put discarded cards back into deck
  state.deck.push(...discarded);
  // Shuffle deck (Fisher-Yates in place)
  for (let i = state.deck.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [state.deck[i], state.deck[j]] = [state.deck[j], state.deck[i]];
  }
  // Deal new hand
  const handSize = state.config.startingHandSize;
  const drawn: Card[] = [];
  for (let i = 0; i < handSize && state.deck.length > 0; i++) {
    const card = state.deck.pop()!;
    player.hand.push(card);
    drawn.push(card);
  }
  state.mulligansLeft[seat]--;
  state.moveLog.push({
    type: 'mulligan',
    player: seat,
    discarded,
    drawn,
    remaining: state.mulligansLeft[seat],
  });
}

function advanceToNextPlayerInPlace(state: GameState): void {
  state.currentPlayer = state.currentPlayer === 'P1' ? 'P2' : 'P1';
  state.turnNumber += 1;
  state.phase = 'play';

  const current = state.players[state.currentPlayer];
  const hasCard = current.hand.length > 0;
  const hasSpace = state.lanes.some(
    (l) => l.sides[state.currentPlayer].cards.length < 5,
  );

  if (!(hasCard && hasSpace)) {
    const other: PlayerId = state.currentPlayer === 'P1' ? 'P2' : 'P1';
    const otherHasCard = state.players[other].hand.length > 0;
    const otherHasSpace = state.lanes.some(
      (l) => l.sides[other].cards.length < 5,
    );
    if (!(otherHasCard && otherHasSpace)) {
      state.winner = resolveFinalWinner(state);
    } else {
      state.currentPlayer = other;
    }
  }
}

function resolveTowersInPlace(state: GameState): void {
  for (const lane of state.lanes) {
    if (lane.owner !== 'None') continue;
    const s1 = lane.sides.P1;
    const s2 = lane.sides.P2;
    if (s1.cards.length !== 5 || s2.cards.length !== 5) continue;
    const cmp = compareHands(s1.cards, s2.cards);
    if (cmp > 0) {
      lane.owner = 'P1';
    } else if (cmp < 0) {
      lane.owner = 'P2';
    } else if (s1.completedAtTurn != null && s2.completedAtTurn != null) {
      if (s1.completedAtTurn < s2.completedAtTurn) lane.owner = 'P1';
      else if (s2.completedAtTurn < s1.completedAtTurn) lane.owner = 'P2';
    }
  }
}

/** Reusable helper for callers (e.g. heuristic state evaluator) that
 *  want one combined "is this state terminal? what's the value?"
 *  check. Returns `null` if the game is not over. */
export function maybeTerminalValue(
  state: GameState,
  rootSeat: PlayerId,
): number | null {
  if (!state.winner) return null;
  if (state.winner === rootSeat) return 1;
  if (state.winner === 'Draw') return 0;
  return -1;
}
