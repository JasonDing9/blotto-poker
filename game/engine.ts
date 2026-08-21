import type {
  Card,
  PlayerId,
  GameConfig,
  GameState,
  LaneState,
  Move,
  DrawChoice,
  MulliganAction,
} from './types.ts';
import { createOrderedDeck, shuffleDeck } from './deck.ts';
import { compareHands } from './hand-eval.ts';
import { rulesFor, VARIANT_RULES } from './variants/index.ts';

export function createNewGame(config: GameConfig, startingPlayer: PlayerId = 'P1'): GameState {
  const fullDeck = shuffleDeck(createOrderedDeck());
  const deck = fullDeck.slice();

  const players: Record<PlayerId, { id: PlayerId; hand: Card[] }> = {
    P1: { id: 'P1', hand: [] },
    P2: { id: 'P2', hand: [] },
  };

  for (let i = 0; i < config.startingHandSize; i++) {
    for (const pid of ['P1', 'P2'] as PlayerId[]) {
      const card = deck.shift();
      if (!card) {
        throw new Error('Deck exhausted during initial deal');
      }
      players[pid].hand.push(card);
    }
  }

  const lanes: LaneState[] = [];
  for (let i = 1; i <= config.lanes; i++) {
    lanes.push({
      id: i,
      sides: {
        P1: { cards: [] },
        P2: { cards: [] },
      },
      owner: 'None',
    });
  }

  // Look up variant-specific config before assembling the state — the
  // face-up pool size and mulligan budget both come from here. Reading
  // VARIANT_RULES directly (rather than `rulesFor(state)`) sidesteps
  // the chicken-and-egg of building a state to look up the rules that
  // configure the state.
  const variantRules = VARIANT_RULES[config.variant] ?? VARIANT_RULES.classic;
  const mulliganBudget = variantRules.mulligansPerPlayer;
  const poolSize = Math.max(1, variantRules.faceUpPoolSize);
  const timerDefault = variantRules.faceUpTimerTurns ?? 0;

  // Deal N face-up slots in order; if the deck runs dry mid-deal the
  // remaining slots are null and stay that way until something refills
  // them (in practice this is unreachable from a fresh deck — 52 cards
  // is plenty for the maximum 5 lanes × 5 cards × 2 sides + 10 hand +
  // 3 face-ups).
  const faceUpCards: (Card | null)[] = [];
  for (let i = 0; i < poolSize; i++) {
    faceUpCards.push(deck.shift() ?? null);
  }
  // Initialize timers — same number per slot since they're dealt
  // simultaneously. Variants with `faceUpTimerTurns: null` get
  // zero-filled timers and the engine ignores them (see
  // `tickFaceUpTimers`).
  const faceUpTimers: number[] = faceUpCards.map(() => timerDefault);

  return {
    config,
    deck,
    discard: [],
    // Legacy alias mirrors slot 0; everything downstream that reads
    // `state.faceUpCard` continues to see the same single card it
    // always did. New slot-aware code reads `faceUpCards` directly.
    faceUpCard: faceUpCards[0] ?? null,
    faceUpCards,
    faceUpTimers,
    lanes,
    players,
    currentPlayer: startingPlayer,
    phase: 'play' as const,
    turnNumber: 1,
    winner: null,
    revealedToOpponent: { P1: [], P2: [] },
    moveLog: [],
    // Always present in the state shape so variant code never has to
    // null-check; the classic ruleset never mutates it.
    claimedCategories: { P1: [], P2: [] },
    mulligansLeft: { P1: mulliganBudget, P2: mulliganBudget },
  };
}

/**
 * Single source of truth for "does the draw phase have anything to
 * offer?" — replaces the old `deck.length > 0 || faceUpCard` checks,
 * which silently missed the case where slot 0 is empty but a later
 * slot still has a card. The draw phase should fire as long as at
 * least one slot or the deck has something the player can take.
 */
function hasAnyFaceUp(state: GameState): boolean {
  for (const c of state.faceUpCards) {
    if (c) return true;
  }
  return false;
}

/**
 * Maintain the legacy `faceUpCard === faceUpCards[0] ?? null`
 * invariant after a mutation to the face-up pool. All engine paths
 * that touch `faceUpCards` should call this immediately after to keep
 * the alias consistent.
 */
function syncFaceUpAlias(state: GameState): void {
  state.faceUpCard = state.faceUpCards[0] ?? null;
}

/**
 * End-of-turn timer tick for the face-up pool. Decrements every slot
 * whose card is non-null, then for any slot whose timer hits 0:
 *   - Shuffles the expired card back into the deck (so it can come
 *     back later, by either an explicit draw or another deal).
 *   - Refills the slot from the (now-bigger) deck and resets the
 *     timer to `faceUpTimerTurns`.
 *   - Logs `face_up_expired` + `face_up_replenished` entries so the
 *     history shows the rotation clearly.
 *
 * Slots that are `null` (just drawn out by the current player) are
 * skipped entirely — they're not "alive" any more to tick, and the
 * subsequent `refillEmptyFaceUpSlots` step will give them a fresh
 * card with a full timer. This keeps drawn-slot replenishments
 * starting at the variant's max lifespan, matching the expiry path
 * and matching player intuition ("a brand-new card has N turns left
 * to live, not N-1").
 *
 * Variants with `faceUpTimerTurns: null` skip the entire tick — their
 * slots are static (the classic single face-up has always behaved
 * this way).
 */
function tickFaceUpTimers(state: GameState): void {
  const rules = rulesFor(state);
  const timerTurns = rules.faceUpTimerTurns;
  if (timerTurns === null) return;

  for (let slot = 0; slot < state.faceUpCards.length; slot++) {
    if (!state.faceUpCards[slot]) continue;
    state.faceUpTimers[slot] -= 1;
    if (state.faceUpTimers[slot] > 0) continue;

    // Expiry path: card rotates back into the deck and the slot is
    // refilled. Order matters — we have to push the expired card
    // before shuffling so it can land anywhere in the new deck
    // (including potentially the top), and we have to pull the
    // replenishment AFTER the shuffle so it's a fresh draw rather
    // than the card we just put back.
    const expired = state.faceUpCards[slot] as Card;
    state.deck.push(expired);
    state.deck = shuffleDeck(state.deck);
    state.moveLog.push({ type: 'face_up_expired', slot, expiredCard: expired });

    const replacement = state.deck.shift() ?? null;
    state.faceUpCards[slot] = replacement;
    state.faceUpTimers[slot] = replacement ? timerTurns : 0;
    state.moveLog.push({
      type: 'face_up_replenished',
      slot,
      card: replacement,
      cause: 'expired',
    });
  }
  syncFaceUpAlias(state);
}

/**
 * Refill any face-up slot that's currently `null` by drawing the top
 * of the deck and giving it the variant's full turn lifespan. Called
 * after `tickFaceUpTimers` in `advanceToNextPlayer` so a slot the
 * current player just drew out gets a brand-new card with a full
 * timer (not a card that's already been ticked down by one turn it
 * was never alive for). For classic and other timer-less variants
 * the timer logic is a no-op; only the deck shift + alias sync run.
 */
function refillEmptyFaceUpSlots(state: GameState): void {
  const timerTurns = rulesFor(state).faceUpTimerTurns;
  let touched = false;
  for (let slot = 0; slot < state.faceUpCards.length; slot++) {
    if (state.faceUpCards[slot] !== null) continue;
    const card = state.deck.length > 0 ? state.deck.shift()! : null;
    state.faceUpCards[slot] = card;
    if (timerTurns !== null) {
      state.faceUpTimers[slot] = card ? timerTurns : 0;
    }
    state.moveLog.push({
      type: 'face_up_replenished',
      slot,
      card,
      cause: 'drawn',
    });
    touched = true;
  }
  if (touched) syncFaceUpAlias(state);
}

function getNextPlayer(player: PlayerId): PlayerId {
  return player === 'P1' ? 'P2' : 'P1';
}

/**
 * Shared post-turn-action transition: after a play (or a claim, in
 * variants where claim consumes the turn), advance the state to the
 * draw phase if there are any cards available, otherwise hand the turn
 * to the next player. Mutates `state` in place — used after both
 * `applyMove` and a claim-replaces-play `applyClaim`. Skipped when the
 * action already produced a winner so we don't overwrite it.
 */
export function advanceAfterTurnAction(state: GameState): void {
  if (state.winner) return;
  if (state.deck.length > 0 || hasAnyFaceUp(state)) {
    state.phase = 'draw';
  } else {
    advanceToNextPlayer(state);
  }
}

/**
 * Does `player` have any legal action available right now? A legal
 * action is either:
 *   - Playing a card: hand non-empty AND at least one unowned lane
 *     with a non-full side for this player.
 *   - Claiming a tower (registry-style variants where the player
 *     manually locks completed towers via the variant's `canClaim`
 *     hook): any unowned lane where `canClaim(player)` returns
 *     `canClaim: true`. Claims complete a turn even when the deck
 *     and face-up pool are both empty (the post-claim transition
 *     skips the draw phase in that case), so the *presence* of a
 *     claimable tower keeps the game alive even when no plays are
 *     possible.
 *
 * Used by `advanceToNextPlayer` to decide whether to skip a stuck
 * player or end the game. The old check only considered plays, which
 * caused registry games to end prematurely whenever all sides filled
 * up but unclaimed completed towers were still on the board —
 * neither player got the chance to lock them with claims.
 */
function hasLegalAction(state: GameState, player: PlayerId): boolean {
  if (state.players[player].hand.length > 0) {
    const canPlay = state.lanes.some(
      (l) => l.owner === 'None' && l.sides[player].cards.length < 5,
    );
    if (canPlay) return true;
  }
  const rules = rulesFor(state);
  for (const lane of state.lanes) {
    if (lane.owner !== 'None') continue;
    if (rules.canClaim(state, player, lane.id).canClaim) return true;
  }
  return false;
}

function advanceToNextPlayer(state: GameState): void {
  // End-of-turn face-up timer tick: the previous player has just
  // finished their turn (either via draw, claim-replaces-play, or a
  // skipped draw phase), so every visible face-up card has spent one
  // more turn alive. Variants with no timer skip silently. Run BEFORE
  // we flip `currentPlayer` so the timestamps in the move log read in
  // the natural "P1 played + drew, slot 2 expired, now P2's turn"
  // order rather than "now P2's turn, oh wait P1's slot 2 just
  // expired". Refill any slot the draw left empty AFTER the tick so
  // those replenishments come in with a full timer.
  tickFaceUpTimers(state);
  refillEmptyFaceUpSlots(state);

  state.currentPlayer = getNextPlayer(state.currentPlayer);
  state.turnNumber += 1;
  state.phase = 'play';

  if (!hasLegalAction(state, state.currentPlayer)) {
    const other = getNextPlayer(state.currentPlayer);
    if (!hasLegalAction(state, other)) {
      state.winner = resolveFinalWinner(state);
    } else {
      state.currentPlayer = other;
    }
  }
}

function resolveTowers(state: GameState): void {
  // Variants where the claim *category* matters (category-registry)
  // never auto-resolve: silently flipping `lane.owner` would skip the
  // registry burn and rob the player of the strategic choice over which
  // slot to spend. Those variants leave fully-completed towers at
  // `'None'` and rely on a manual claim path.
  if (!rulesFor(state).autoResolveOnFull) return;
  for (const laneState of state.lanes) {
    if (laneState.owner === 'None') {
      const s1 = laneState.sides.P1;
      const s2 = laneState.sides.P2;
      if (s1.cards.length === 5 && s2.cards.length === 5) {
        const cmp = compareHands(s1.cards, s2.cards);
        if (cmp > 0) {
          laneState.owner = 'P1';
        } else if (cmp < 0) {
          laneState.owner = 'P2';
        } else {
          if (s1.completedAtTurn != null && s2.completedAtTurn != null) {
            if (s1.completedAtTurn < s2.completedAtTurn) {
              laneState.owner = 'P1';
            } else if (s2.completedAtTurn < s1.completedAtTurn) {
              laneState.owner = 'P2';
            } else {
              laneState.owner = 'None';
            }
          }
        }
      }
    }
  }
}

export function applyMove(state: GameState, move: Move): GameState {
  if (state.winner) throw new Error('Game is already over');
  if (state.phase !== 'play') throw new Error('Not in play phase');
  if (move.player !== state.currentPlayer) throw new Error('Not this player\'s turn');

  const playerState = state.players[move.player];
  if (move.cardIndexInHand < 0 || move.cardIndexInHand >= playerState.hand.length) {
    throw new Error('Invalid card index');
  }

  const lane = state.lanes.find(l => l.id === move.laneId);
  if (!lane) throw new Error('Invalid lane');
  const side = lane.sides[move.player];
  if (side.cards.length >= 5) throw new Error('Lane side is already full');

  const next: GameState = JSON.parse(JSON.stringify(state)) as GameState;
  const nextPlayerState = next.players[move.player];
  const nextLane = next.lanes.find(l => l.id === move.laneId)!;
  const nextSide = nextLane.sides[move.player];

  const [card] = nextPlayerState.hand.splice(move.cardIndexInHand, 1);
  nextSide.cards.push(card);
  if (nextSide.cards.length === 5 && nextSide.completedAtTurn == null) {
    nextSide.completedAtTurn = next.turnNumber;
  }

  next.moveLog.push({ type: 'play', player: move.player, card, laneId: move.laneId });

  resolveTowers(next);
  next.winner = determineWinner(next, move.player);

  advanceAfterTurnAction(next);

  return next;
}

/**
 * Mid-game mulligan: free step at the start of the player's turn that
 * reshuffles their hand back into the deck and redeals to
 * `config.startingHandSize`. Stays in the `'play'` phase — the player
 * still owes a play or claim (or another action) on this turn.
 *
 * Enforcement layered top-down:
 *
 *   1. `winner` must be null — no actions on a finished game.
 *   2. Phase must be `'play'` — mulligan slots in before play/claim,
 *      never during draw.
 *   3. Acting seat must be `currentPlayer` (no off-turn mulligans).
 *   4. Variant must allow mulligans (`rules.mulligansPerPlayer > 0`).
 *      Classic rejects regardless of `mulligansLeft`.
 *   5. Player must have budget remaining on `mulligansLeft`.
 *   6. At most one mulligan per turn — detected by checking whether
 *      the most recent log entry is a mulligan by the same player.
 *      Because mulligans stay in `'play'` phase and the only other
 *      `'play'`-phase actions transition out, an unbroken mulligan
 *      chain by the same player must be on the same turn.
 *
 * On success we mutate via the standard JSON-roundtrip clone so the
 * caller's state stays untouched on success or throw.
 */
export function applyMulligan(state: GameState, action: MulliganAction): GameState {
  if (state.winner) throw new Error('Game is already over');
  if (state.phase !== 'play') throw new Error('Mulligan only allowed during the play phase');
  if (action.player !== state.currentPlayer) throw new Error("Not this player's turn");

  const rules = rulesFor(state);
  if (rules.mulligansPerPlayer <= 0) {
    throw new Error('Mulligans are disabled in this variant');
  }

  const remaining = state.mulligansLeft[action.player] ?? 0;
  if (remaining <= 0) throw new Error('No mulligans left');

  const lastEntry = state.moveLog[state.moveLog.length - 1];
  if (lastEntry && lastEntry.type === 'mulligan' && lastEntry.player === action.player) {
    throw new Error('Only one mulligan per turn');
  }

  const next: GameState = JSON.parse(JSON.stringify(state)) as GameState;
  const ps = next.players[action.player];

  // Capture the original hand for the log entry. Spread to detach from
  // the post-mutation array — we want what the player held *before* we
  // wiped it, not whatever remains afterwards.
  const discarded = ps.hand.slice();

  // Send the entire hand back into the deck, then shuffle so the cards
  // aren't trivially predictable from the position they re-entered at.
  // Note: we don't touch the face-up card. That's a deliberate design
  // choice — a player's mulligan shouldn't affect the other player's
  // visible draft pool.
  next.deck.push(...discarded);
  next.deck = shuffleDeck(next.deck);
  ps.hand = [];

  // Refill to startingHandSize (not to the player's previous hand
  // size). This is the mechanism that gives mulligan a real late-game
  // cost: a player with a 7-card hand from prior claims drops to 5,
  // capping the "rich get richer" snowball that "preserve hand size"
  // mulligans would create.
  const targetSize = next.config.startingHandSize;
  const drawn: Card[] = [];
  while (ps.hand.length < targetSize && next.deck.length > 0) {
    const card = next.deck.shift()!;
    ps.hand.push(card);
    drawn.push(card);
  }

  next.mulligansLeft[action.player] = remaining - 1;
  next.moveLog.push({
    type: 'mulligan',
    player: action.player,
    discarded,
    drawn,
    remaining: next.mulligansLeft[action.player],
  });

  // Stay in 'play' phase, same player. The mulligan is a setup step,
  // not the turn-defining action — the player still owes a play or
  // claim before we advance to draw.
  return next;
}

export function applyDraw(state: GameState, choice: DrawChoice): GameState {
  if (state.phase !== 'draw') throw new Error('Not in draw phase');
  if (choice.player !== state.currentPlayer) throw new Error('Not this player\'s turn');

  const next: GameState = JSON.parse(JSON.stringify(state)) as GameState;
  const playerState = next.players[choice.player];

  if (choice.source === 'faceUp') {
    // Default to slot 0 so all pre-pool callers (single-slot classic
    // games, bot policy that doesn't yet know about the pool) keep
    // working. New slot-aware callers (multi-pool UI) explicitly pass
    // the chosen slot.
    const slot = choice.slot ?? 0;
    if (slot < 0 || slot >= next.faceUpCards.length) {
      throw new Error(`Face-up slot ${slot} out of range`);
    }
    const taken = next.faceUpCards[slot];
    if (!taken) throw new Error(`Face-up slot ${slot} is empty`);

    playerState.hand.push(taken);
    const existing = next.revealedToOpponent[choice.player] ?? [];
    next.revealedToOpponent[choice.player] = [...existing, taken];
    next.moveLog.push({
      type: 'draw',
      player: choice.player,
      source: 'faceUp',
      card: taken,
      slot,
    });

    // Leave the slot empty for now. `advanceToNextPlayer` ticks the
    // remaining (still-alive) slots first and then `refillEmptyFaceUpSlots`
    // brings this slot back with a fresh card at full timer — so a
    // drawn slot's new card shows the variant's max lifespan, matching
    // both the expiry path and player intuition. Doing it the other
    // way around (replenish here, tick after) would shave one turn off
    // every drawn replenishment.
    next.faceUpCards[slot] = null;
    const timerTurns = rulesFor(next).faceUpTimerTurns;
    if (timerTurns !== null) {
      next.faceUpTimers[slot] = 0;
    }
    syncFaceUpAlias(next);
  } else {
    if (next.deck.length === 0) throw new Error('Deck is empty');
    const drawn = next.deck.shift()!;
    playerState.hand.push(drawn);
    next.moveLog.push({ type: 'draw', player: choice.player, source: 'deck', card: drawn });
  }

  advanceToNextPlayer(next);
  return next;
}

export function determineWinner(state: GameState, lastMover: PlayerId): GameState['winner'] {
  const p1Towers = state.lanes.filter(l => l.owner === 'P1').map(l => l.id);
  const p2Towers = state.lanes.filter(l => l.owner === 'P2').map(l => l.id);

  const hasTwoAdjacent = (towers: number[]): boolean => {
    const set = new Set(towers);
    return (
      (set.has(1) && set.has(2)) ||
      (set.has(2) && set.has(3)) ||
      (set.has(3) && set.has(4)) ||
      (set.has(4) && set.has(5))
    );
  };

  const has135 = (towers: number[]): boolean => {
    const set = new Set(towers);
    return set.has(1) && set.has(3) && set.has(5);
  };

  const p1Wins = hasTwoAdjacent(p1Towers) || has135(p1Towers);
  const p2Wins = hasTwoAdjacent(p2Towers) || has135(p2Towers);

  if (p1Wins && !p2Wins) return 'P1';
  if (p2Wins && !p1Wins) return 'P2';
  if (!p1Wins && !p2Wins) return null;

  return 'Draw';
}

export function resolveFinalWinner(state: GameState): GameState['winner'] {
  const rules = rulesFor(state);

  // For classic-style variants the deck-out tiebreaker double-dips on
  // auto-resolution: any unclaimed full lane gets owner-assigned via
  // simple compare so the 1+3+5 / 2-adjacent / majority checks below
  // see them as owned. Variants that disable `autoResolveOnFull`
  // (category-registry) keep unclaimed lanes as `'None'` here too —
  // their own `determineDeckOutWinner` does the tower-points tally
  // without burning a category for the awarded lane.
  if (rules.autoResolveOnFull) {
    for (const lane of state.lanes) {
      if (lane.owner === 'None') {
        const s1 = lane.sides.P1;
        const s2 = lane.sides.P2;
        if (s1.cards.length === 5 && s2.cards.length === 5) {
          const cmp = compareHands(s1.cards, s2.cards);
          if (cmp > 0) {
            lane.owner = 'P1';
          } else if (cmp < 0) {
            lane.owner = 'P2';
          } else if (s1.completedAtTurn != null && s2.completedAtTurn != null) {
            if (s1.completedAtTurn < s2.completedAtTurn) {
              lane.owner = 'P1';
            } else if (s2.completedAtTurn < s1.completedAtTurn) {
              lane.owner = 'P2';
            }
          }
        }
      }
    }
  }

  const winNow = determineWinner(state, state.currentPlayer);
  if (winNow) return winNow;

  // Variants may override the deck-out tiebreaker (e.g. category-registry
  // adds a tower-points fallback so games where neither side reached
  // 1+3+5 / 2-adjacent still resolve sensibly). Variants that don't
  // override return undefined here and we fall through to the classic
  // simple-majority count below.
  const variantWinner = rules.determineDeckOutWinner?.(state);
  if (variantWinner) return variantWinner;

  const p1Count = state.lanes.filter(l => l.owner === 'P1').length;
  const p2Count = state.lanes.filter(l => l.owner === 'P2').length;
  if (p1Count > p2Count) return 'P1';
  if (p2Count > p1Count) return 'P2';
  return 'Draw';
}
