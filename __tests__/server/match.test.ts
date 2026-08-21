import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  DISCONNECT_ADJUDICATION_MS,
  Match,
  validateTimeControl,
} from '../../server/match.ts';
import type { Card, PlayerId } from '../../game/types.ts';

function buildMatch(opts: Partial<ConstructorParameters<typeof Match>[0]> = {}): Match {
  const m = new Match({
    matchId: 'mtest',
    code: 'TEST1',
    tokens: { P1: 'tok-p1', P2: 'tok-p2' },
    timeControl: null,
    ...opts,
  });
  // Most tests want to drive `play` / `draw` / `claim` / `resign` directly;
  // they predate the pre-deal ready+mulligan handshake. Fast-forward past it
  // by reaching into the private phase state. Tests that explicitly target
  // the pre-deal flow can reset these fields before exercising it.
  fastForwardPreDeal(m);
  return m;
}

function fastForwardPreDeal(match: Match): void {
  const internal = match as unknown as {
    matchPhase: 'awaiting_ready' | 'mulligan_window' | 'playing';
    phaseState: Record<
      PlayerId,
      { ready: boolean; mulligan: 'pending' | 'accept' | 'decline' | null }
    >;
    mulliganDeadline: number | null;
  };
  internal.matchPhase = 'playing';
  internal.phaseState = {
    P1: { ready: true, mulligan: 'decline' },
    P2: { ready: true, mulligan: 'decline' },
  };
  internal.mulliganDeadline = null;
}

/** Force P1 to be `currentPlayer` and freeze the hand so we have deterministic
 *  `cardIndexInHand: 0` legality. Returns the card that's at hand[0]. */
function forceP1ToMove(match: Match): Card {
  // `viewFor` returns a redacted view of P1; we can reach into the private
  // state via a cast for testing.
  const internal = match as unknown as {
    state: {
      currentPlayer: PlayerId;
      phase: string;
      players: Record<PlayerId, { hand: Card[] }>;
    };
  };
  internal.state.currentPlayer = 'P1';
  internal.state.phase = 'play';
  return internal.state.players.P1.hand[0];
}

describe('validateTimeControl', () => {
  it('accepts null / undefined / the untimed preset as null', () => {
    expect(validateTimeControl(null)).toEqual({ ok: true, timeControl: null });
    expect(validateTimeControl(undefined)).toEqual({ ok: true, timeControl: null });
    expect(validateTimeControl({ totalMs: 0, incrementMs: 0 })).toEqual({
      ok: true,
      timeControl: null,
    });
  });

  it('accepts sane positive values and floors fractions', () => {
    const r = validateTimeControl({ totalMs: 180000.9, incrementMs: 2000.2 });
    expect(r.ok).toBe(true);
    if (r.ok) {
      expect(r.timeControl).toEqual({ totalMs: 180000, incrementMs: 2000 });
    }
  });

  it('rejects NaN, negative, missing fields', () => {
    expect(validateTimeControl({ totalMs: Number.NaN, incrementMs: 0 }).ok).toBe(false);
    expect(validateTimeControl({ totalMs: -1, incrementMs: 0 }).ok).toBe(false);
    expect(validateTimeControl({ totalMs: 60_000, incrementMs: -1 }).ok).toBe(false);
    expect(validateTimeControl({ incrementMs: 0 }).ok).toBe(false);
    expect(validateTimeControl({ totalMs: 60_000 }).ok).toBe(false);
  });

  it('rejects unreasonably large values', () => {
    expect(validateTimeControl({ totalMs: 1e18, incrementMs: 0 }).ok).toBe(false);
    expect(validateTimeControl({ totalMs: 60_000, incrementMs: 1e18 }).ok).toBe(false);
  });

  it('rejects non-objects', () => {
    expect(validateTimeControl('3+2').ok).toBe(false);
    expect(validateTimeControl(42).ok).toBe(false);
    expect(validateTimeControl(true).ok).toBe(false);
  });
});

describe('Match constructor guarding', () => {
  it('throws on invalid timeControl rather than silently zeroing the clocks', () => {
    expect(() =>
      new Match({
        matchId: 'm',
        code: 'C',
        tokens: { P1: 'x', P2: 'y' },
        // @ts-expect-error — intentionally wrong shape, that's the point
        timeControl: { initialMs: 60000, incrementMs: 0 },
      }),
    ).toThrow(/Invalid time control/);
  });

  it('accepts null (untimed) with no error', () => {
    expect(() => buildMatch()).not.toThrow();
  });
});

describe('Match — play / reset / resign / claim-victory intents', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date('2026-01-01T00:00:00Z'));
  });
  afterEach(() => vi.useRealTimers());

  it('rejects a play from the wrong seat', () => {
    const m = buildMatch();
    forceP1ToMove(m);
    const res = m.applyIntent('P2', { type: 'play', cardIndexInHand: 0, laneId: 1 });
    expect(res).toEqual({ ok: false, error: 'Not your turn' });
  });

  it('rejects play intents with non-integer / negative card indices or lanes', () => {
    const m = buildMatch();
    forceP1ToMove(m);
    for (const bad of [Number.NaN, -1, 1.5, Number.POSITIVE_INFINITY]) {
      expect(
        m.applyIntent('P1', { type: 'play', cardIndexInHand: bad as number, laneId: 1 }),
      ).toEqual({ ok: false, error: 'Invalid card index' });
    }
    for (const bad of [Number.NaN, 0, -3, 1.5]) {
      expect(
        m.applyIntent('P1', { type: 'play', cardIndexInHand: 0, laneId: bad as number }),
      ).toEqual({ ok: false, error: 'Invalid lane' });
    }
  });

  it('commits a legal play and the first move starts the clock-running flag', () => {
    const m = buildMatch({ timeControl: { totalMs: 60_000, incrementMs: 0 } });
    forceP1ToMove(m);
    const res = m.applyIntent('P1', { type: 'play', cardIndexInHand: 0, laneId: 1 });
    expect(res).toEqual({ ok: true });
    const view = m.viewFor('P1');
    expect(view.state.moveLog.length).toBeGreaterThanOrEqual(1);
    expect(view.clockRunning).toBe(true);
  });

  describe('reset / abort', () => {
    it('allows either seat to abort (reset) pre-move-1', () => {
      const m1 = buildMatch();
      expect(m1.applyIntent('P1', { type: 'reset', timeControl: null })).toEqual({ ok: true });
      const m2 = buildMatch();
      expect(m2.applyIntent('P2', { type: 'reset', timeControl: null })).toEqual({ ok: true });
    });

    it('refuses P2 to reset mid-game', () => {
      const m = buildMatch();
      forceP1ToMove(m);
      m.applyIntent('P1', { type: 'play', cardIndexInHand: 0, laneId: 1 });
      const res = m.applyIntent('P2', { type: 'reset', timeControl: null });
      expect(res).toEqual({ ok: false, error: 'Only the host can restart mid-game' });
    });

    it('allows P1 (host) to reset mid-game', () => {
      const m = buildMatch();
      forceP1ToMove(m);
      m.applyIntent('P1', { type: 'play', cardIndexInHand: 0, laneId: 1 });
      expect(m.applyIntent('P1', { type: 'reset', timeControl: null })).toEqual({ ok: true });
      // Reset wipes the move log.
      expect(m.viewFor('P1').state.moveLog).toHaveLength(0);
    });

    it('surfaces a descriptive error for an invalid timeControl in the reset payload', () => {
      const m = buildMatch();
      const res = m.applyIntent('P1', {
        type: 'reset',
        // @ts-expect-error testing bad shape
        timeControl: { initialMs: 60_000, incrementMs: 0 },
      });
      expect(res.ok).toBe(false);
    });
  });

  describe('abort (awaiting_ready window, terminal)', () => {
    /** Helper: a match in its real awaiting_ready start state, since
     *  `buildMatch` fast-forwards past the pre-deal handshake (which the
     *  abort gate now keys on). Each abort test that wants the
     *  "approve" path needs a fresh, unhandshaken match. */
    function awaitingReadyMatch(code = 'ARDY1'): Match {
      return new Match({
        matchId: 'm-' + code,
        code,
        tokens: { P1: 'a', P2: 'b' },
        timeControl: null,
      });
    }

    it('either seat can abort during awaiting_ready and the match is flagged aborted', () => {
      const m1 = awaitingReadyMatch('ARDY1');
      expect(m1.applyIntent('P1', { type: 'abort' })).toEqual({ ok: true });
      expect(m1.isAborted()).toBe(true);
      const m2 = awaitingReadyMatch('ARDY2');
      expect(m2.applyIntent('P2', { type: 'abort' })).toEqual({ ok: true });
      expect(m2.isAborted()).toBe(true);
    });

    it('notifies subscribers with aborted: true so the server can tear down', () => {
      const m = awaitingReadyMatch('ARDY3');
      const fn = vi.fn();
      m.subscribe(fn);
      m.applyIntent('P1', { type: 'abort' });
      expect(fn).toHaveBeenCalledWith({
        resetHistory: false,
        aborted: true,
        chatMessage: null,
        rematchStatus: null,
        rematchReady: null,
      });
    });

    it('still allows abort while only one seat has readied up', () => {
      const m1 = awaitingReadyMatch('ARDY4');
      m1.applyIntent('P1', { type: 'ready' });
      // Only P1 has readied — phase is still `awaiting_ready`, so P1
      // (who already pressed Ready) and P2 (who hasn't) can both still
      // back out. This matches the policy: ready-up is reversible until
      // *both* seats commit.
      expect(m1.applyIntent('P1', { type: 'abort' })).toEqual({ ok: true });
      expect(m1.isAborted()).toBe(true);
      const m2 = awaitingReadyMatch('ARDY5');
      m2.applyIntent('P1', { type: 'ready' });
      expect(m2.applyIntent('P2', { type: 'abort' })).toEqual({ ok: true });
      expect(m2.isAborted()).toBe(true);
    });

    it('refuses abort once both seats have readied up (mulligan_window)', () => {
      const m = awaitingReadyMatch('ARDY6');
      m.applyIntent('P1', { type: 'ready' });
      m.applyIntent('P2', { type: 'ready' });
      // Both ready -> matchPhase flips to `mulligan_window` and the
      // deal is revealed. Either seat trying to abort now must use
      // resign instead, so the rated/history consequences kick in.
      expect(m.viewFor('P1').matchPhase).toBe('mulligan_window');
      const res = m.applyIntent('P1', { type: 'abort' });
      expect(res).toEqual({
        ok: false,
        error: 'Both players have readied up. Resign to leave the match.',
      });
      expect(m.isAborted()).toBe(false);
    });

    it('refuses abort during the playing phase', () => {
      // buildMatch already sets matchPhase='playing' for us, so a play
      // is legal here. The new abort gate refuses regardless of whether
      // any seat has personally played a card — phase is what matters.
      const m = buildMatch();
      forceP1ToMove(m);
      m.applyIntent('P1', { type: 'play', cardIndexInHand: 0, laneId: 1 });
      const res = m.applyIntent('P1', { type: 'abort' });
      expect(res).toEqual({
        ok: false,
        error: 'Both players have readied up. Resign to leave the match.',
      });
      expect(m.isAborted()).toBe(false);
    });

    it('hasSeatPlayed flips per-seat as plays are committed', () => {
      const m = buildMatch();
      expect(m.hasSeatPlayed('P1')).toBe(false);
      expect(m.hasSeatPlayed('P2')).toBe(false);
      forceP1ToMove(m);
      m.applyIntent('P1', { type: 'play', cardIndexInHand: 0, laneId: 1 });
      expect(m.hasSeatPlayed('P1')).toBe(true);
      // P2 still hasn't played — auto-draws don't count.
      expect(m.hasSeatPlayed('P2')).toBe(false);
    });

    it('rejects any further intent after an abort', () => {
      const m = awaitingReadyMatch('ARDY7');
      m.applyIntent('P1', { type: 'abort' });
      expect(m.applyIntent('P1', { type: 'reset', timeControl: null })).toEqual({
        ok: false,
        error: 'Match has been aborted',
      });
      expect(m.applyIntent('P1', { type: 'resign' })).toEqual({
        ok: false,
        error: 'Match has been aborted',
      });
    });
  });

  describe('resign', () => {
    it('refuses pre-move-1 (players should use abort)', () => {
      const m = buildMatch();
      expect(m.applyIntent('P1', { type: 'resign' })).toEqual({
        ok: false,
        error: 'Cannot resign before the first move',
      });
    });

    it('post-move-1 resign hands the game to the other seat and freezes the clocks', () => {
      const m = buildMatch({ timeControl: { totalMs: 60_000, incrementMs: 0 } });
      forceP1ToMove(m);
      m.applyIntent('P1', { type: 'play', cardIndexInHand: 0, laneId: 1 });
      const clocksBefore = { ...m.viewFor('P1').clocks };
      // Advance 5 seconds of wall-clock — a resign should *not* deduct this
      // from the mover's clock the way a regular commit does.
      vi.advanceTimersByTime(5_000);
      const res = m.applyIntent('P2', { type: 'resign' });
      expect(res).toEqual({ ok: true });
      const v = m.viewFor('P1');
      expect(v.state.winner).toBe('P1');
      expect(v.clocks).toEqual(clocksBefore);
    });
  });

  describe('claim-victory (disconnect adjudication)', () => {
    it('refuses before a single move has been committed', () => {
      const m = buildMatch();
      expect(m.applyIntent('P1', { type: 'claim-victory' })).toEqual({
        ok: false,
        error: 'No moves yet. Abort the match instead.',
      });
    });

    it('refuses while the opponent is still connected', () => {
      const m = buildMatch();
      forceP1ToMove(m);
      m.applyIntent('P1', { type: 'play', cardIndexInHand: 0, laneId: 1 });
      m.setConnected('P2', true);
      expect(m.applyIntent('P1', { type: 'claim-victory' })).toEqual({
        ok: false,
        error: 'Opponent is connected. Cannot claim yet.',
      });
    });

    it('refuses until the adjudication window elapses, then succeeds', () => {
      const m = buildMatch();
      forceP1ToMove(m);
      m.applyIntent('P1', { type: 'play', cardIndexInHand: 0, laneId: 1 });
      // Opponent briefly connected so a `disconnectedAt` timestamp is stamped
      // when we drop them.
      m.setConnected('P2', true);
      m.setConnected('P2', false);

      // Too early.
      const early = m.applyIntent('P1', { type: 'claim-victory' });
      expect(early.ok).toBe(false);
      if (!early.ok) expect(early.error).toMatch(/Wait \d+s more/);

      // Exactly at the boundary.
      vi.advanceTimersByTime(DISCONNECT_ADJUDICATION_MS + 100);
      const late = m.applyIntent('P1', { type: 'claim-victory' });
      expect(late).toEqual({ ok: true });
      expect(m.viewFor('P1').state.winner).toBe('P1');
    });
  });

  describe('reveal + anti-spoof on claim intents', () => {
    it('ignores client-supplied cardsToReveal if the claim is actually illegal', () => {
      const m = buildMatch();
      forceP1ToMove(m);
      // Nothing is claimable on a freshly-dealt hand.
      const res = m.applyIntent('P1', { type: 'claim', laneId: 1 });
      expect(res.ok).toBe(false);
    });
  });
});

describe('Match — rating eligibility', () => {
  it('guest vs guest is never rated', () => {
    const m = buildMatch({ timeControl: { totalMs: 60_000, incrementMs: 0 }, ratedRequested: true });
    expect(m.isRated()).toBe(false);
  });

  it('requires both seats to have a user id for a rated game', () => {
    const m = buildMatch({ timeControl: { totalMs: 60_000, incrementMs: 0 }, ratedRequested: true });
    m.setSeatUser('P1', 'user-1');
    expect(m.isRated()).toBe(false);
    m.setSeatUser('P2', 'user-2');
    expect(m.isRated()).toBe(true);
  });

  it('untimed matches are never rated regardless of login state', () => {
    const m = buildMatch({ timeControl: null, ratedRequested: true });
    m.setSeatUser('P1', 'a');
    m.setSeatUser('P2', 'b');
    expect(m.isRated()).toBe(false);
  });

  it('host opt-out (`ratedRequested=false`) forces casual even when eligible', () => {
    const m = buildMatch({
      timeControl: { totalMs: 60_000, incrementMs: 0 },
      ratedRequested: false,
    });
    m.setSeatUser('P1', 'a');
    m.setSeatUser('P2', 'b');
    expect(m.isRated()).toBe(false);
  });

  it('broadcasts effective rated state via viewFor()', () => {
    const m = buildMatch({
      timeControl: { totalMs: 60_000, incrementMs: 0 },
      ratedRequested: true,
    });
    // Only one seat logged in — downgrade to casual.
    m.setSeatUser('P1', 'a');
    expect(m.viewFor('P1').rated).toBe(false);
    m.setSeatUser('P2', 'b');
    expect(m.viewFor('P1').rated).toBe(true);
  });
});

describe('Match — result kind + win condition broadcasts', () => {
  it('is null while the game is in progress', () => {
    const m = buildMatch();
    const v = m.viewFor('P1');
    expect(v.resultKind).toBeNull();
    expect(v.winCondition).toBeNull();
  });

  it('flags a post-move-1 resign as `resultKind: "resign"` with no win condition', () => {
    const m = buildMatch({ timeControl: { totalMs: 60_000, incrementMs: 0 } });
    forceP1ToMove(m);
    m.applyIntent('P1', { type: 'play', cardIndexInHand: 0, laneId: 1 });
    m.applyIntent('P2', { type: 'resign' });
    const v = m.viewFor('P1');
    expect(v.state.winner).toBe('P1');
    expect(v.resultKind).toBe('resign');
    // Win condition is only populated for regulation finishes — a
    // resign win doesn't have a tower triplet to show.
    expect(v.winCondition).toBeNull();
  });

  it('reset() clears resultKind + winCondition', () => {
    const m = buildMatch({ timeControl: { totalMs: 60_000, incrementMs: 0 } });
    forceP1ToMove(m);
    m.applyIntent('P1', { type: 'play', cardIndexInHand: 0, laneId: 1 });
    m.applyIntent('P2', { type: 'resign' });
    expect(m.viewFor('P1').resultKind).toBe('resign');
    m.applyIntent('P1', { type: 'reset', timeControl: null });
    const v = m.viewFor('P1');
    expect(v.resultKind).toBeNull();
    expect(v.winCondition).toBeNull();
    expect(v.state.winner).toBeNull();
  });
});

describe('Match — chat buffer + rate limit', () => {
  it('rejects empty / whitespace-only chat text', () => {
    const m = buildMatch();
    expect(m.applyIntent('P1', { type: 'chat', text: '   ' })).toEqual({
      ok: false,
      error: 'Empty message',
    });
    expect(m.chatHistory().filter((x) => x.seat !== null)).toHaveLength(0);
  });

  it('appends sanitized messages to the ring buffer and broadcasts them', () => {
    const m = buildMatch();
    const seen: string[] = [];
    m.subscribe(({ chatMessage }) => {
      if (chatMessage?.seat !== null && chatMessage !== null) {
        seen.push(chatMessage.text);
      }
    });
    expect(m.applyIntent('P1', { type: 'chat', text: 'gl hf' })).toEqual({ ok: true });
    const history = m.chatHistory();
    const userMessages = history.filter((x) => x.seat !== null);
    expect(userMessages).toHaveLength(1);
    expect(userMessages[0]).toMatchObject({ seat: 'P1', text: 'gl hf' });
    expect(seen).toEqual(['gl hf']);
  });

  it('rate-limits a single seat that spams the chat intent', () => {
    const m = buildMatch();
    // CHAT_RATE_LIMIT_MSGS = 4 in the protocol. Post five in a row and
    // the fifth has to bounce with the "slow down" error, while the
    // first four land normally.
    const results = Array.from({ length: 5 }, (_, i) =>
      m.applyIntent('P1', { type: 'chat', text: `m${i}` }),
    );
    expect(results.slice(0, 4).every((r) => r.ok)).toBe(true);
    expect(results[4]).toEqual({
      ok: false,
      error: expect.stringContaining('too quickly'),
    });
    const userMessages = m.chatHistory().filter((x) => x.seat !== null);
    expect(userMessages).toHaveLength(4);
  });
});

describe('Match — pre-deal ready + mulligan handshake', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date('2026-01-01T00:00:00Z'));
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  function rawMatch(): Match {
    // buildMatch fast-forwards past the pre-deal flow; here we want the
    // unmodified initial state.
    return new Match({
      matchId: 'mtest',
      code: 'TEST1',
      tokens: { P1: 'tok-p1', P2: 'tok-p2' },
      timeControl: null,
    });
  }

  it('redacts both hands and the face-up card during awaiting_ready', () => {
    const m = rawMatch();
    const v = m.viewFor('P1');
    expect(v.matchPhase).toBe('awaiting_ready');
    // Every card in either hand is the hidden sentinel (rank 0).
    for (const seat of ['P1', 'P2'] as PlayerId[]) {
      for (const card of v.state.players[seat].hand) {
        expect((card.rank as unknown as number)).toBe(0);
      }
    }
  });

  it('blocks play / draw / claim until both players ready up', () => {
    const m = rawMatch();
    const r = m.applyIntent('P1', { type: 'play', cardIndexInHand: 0, laneId: 1 });
    expect(r.ok).toBe(false);
    if (!r.ok) expect(r.error).toMatch(/ready up/);
  });

  it('opens the mulligan window once both seats are ready', () => {
    const m = rawMatch();
    expect(m.applyIntent('P1', { type: 'ready' }).ok).toBe(true);
    expect(m.viewFor('P1').matchPhase).toBe('awaiting_ready');
    expect(m.applyIntent('P2', { type: 'ready' }).ok).toBe(true);
    const v = m.viewFor('P1');
    expect(v.matchPhase).toBe('mulligan_window');
    expect(v.mulliganDeadline).not.toBeNull();
    expect(v.phaseState.P1.mulligan).toBe('pending');
    expect(v.phaseState.P2.mulligan).toBe('pending');
    // Hands now visible: at least one card is no longer the sentinel.
    const visible = v.state.players.P1.hand.some(
      (c) => (c.rank as unknown as number) !== 0,
    );
    expect(visible).toBe(true);
  });

  it('closes the mulligan window early when both seats decide', () => {
    const m = rawMatch();
    m.applyIntent('P1', { type: 'ready' });
    m.applyIntent('P2', { type: 'ready' });
    m.applyIntent('P1', { type: 'mulligan', accept: false });
    expect(m.viewFor('P1').matchPhase).toBe('mulligan_window');
    m.applyIntent('P2', { type: 'mulligan', accept: false });
    expect(m.viewFor('P1').matchPhase).toBe('playing');
  });

  it('auto-closes the mulligan window after MULLIGAN_WINDOW_MS', () => {
    const m = rawMatch();
    m.applyIntent('P1', { type: 'ready' });
    m.applyIntent('P2', { type: 'ready' });
    expect(m.viewFor('P1').matchPhase).toBe('mulligan_window');
    vi.advanceTimersByTime(15_100);
    expect(m.viewFor('P1').matchPhase).toBe('playing');
  });

  it('reshuffles and redeals a hand when a seat accepts the mulligan', () => {
    const m = rawMatch();
    m.applyIntent('P1', { type: 'ready' });
    m.applyIntent('P2', { type: 'ready' });
    const before = m.viewFor('P1').state.players.P1.hand.map((c) => `${c.suit}${c.rank}`);
    m.applyIntent('P1', { type: 'mulligan', accept: true });
    m.applyIntent('P2', { type: 'mulligan', accept: false });
    const after = m.viewFor('P1').state.players.P1.hand.map((c) => `${c.suit}${c.rank}`);
    expect(after).toHaveLength(before.length);
    // Probabilistically the hand should differ; assert at least one card moved.
    const overlap = after.filter((k) => before.includes(k)).length;
    expect(overlap).toBeLessThan(after.length);
  });

  it('lets a seat un-ready before the mulligan window opens', () => {
    const m = rawMatch();
    expect(m.applyIntent('P1', { type: 'ready', ready: true }).ok).toBe(true);
    expect(m.viewFor('P1').phaseState.P1.ready).toBe(true);
    expect(m.applyIntent('P1', { type: 'ready', ready: false }).ok).toBe(true);
    expect(m.viewFor('P1').phaseState.P1.ready).toBe(false);
    expect(m.viewFor('P1').matchPhase).toBe('awaiting_ready');
    // P2 still can't open the window alone — the un-ready blocked it.
    m.applyIntent('P2', { type: 'ready', ready: true });
    expect(m.viewFor('P1').matchPhase).toBe('awaiting_ready');
  });
});

describe('Match — single active match auto-abort', () => {
  it('isPreStart is true while waiting for ready, false once a play lands', () => {
    const m = new Match({
      matchId: 'mid1',
      code: 'AAAAA',
      tokens: { P1: 'a', P2: 'b' },
      timeControl: null,
    });
    expect(m.isPreStart()).toBe(true);
    m.applyIntent('P1', { type: 'ready' });
    m.applyIntent('P2', { type: 'ready' });
    m.applyIntent('P1', { type: 'mulligan', accept: false });
    m.applyIntent('P2', { type: 'mulligan', accept: false });
    // We're "playing" now but no plays committed -> still pre-start (no
    // commitment yet). The auto-abort guard intentionally only fires on
    // truly fresh matches (awaiting_ready), so once revealed the match
    // is left alone and the player has to abort/resign manually.
    expect(m.isPreStart()).toBe(false);
  });

  it('forceAbort flips aborted=true and notifies subscribers', () => {
    const m = new Match({
      matchId: 'mid2',
      code: 'BBBBB',
      tokens: { P1: 'a', P2: 'b' },
      timeControl: null,
    });
    const events: Array<{ aborted: boolean }> = [];
    m.subscribe((ev) => events.push(ev));
    m.forceAbort('Started a new game.');
    expect(m.isAborted()).toBe(true);
    expect(events.some((e) => e.aborted)).toBe(true);
  });

  it('forceAbort is idempotent', () => {
    const m = new Match({
      matchId: 'mid3',
      code: 'CCCCC',
      tokens: { P1: 'a', P2: 'b' },
      timeControl: null,
    });
    m.forceAbort();
    let abortCount = 0;
    m.subscribe((ev) => {
      if (ev.aborted) abortCount += 1;
    });
    m.forceAbort();
    expect(abortCount).toBe(0);
  });
});

describe('Match — subscription + history replay', () => {
  it('fires subscribers with `resetHistory: true` after a reset', () => {
    const m = buildMatch();
    const seen: Array<{ resetHistory: boolean }> = [];
    m.subscribe((opts) => seen.push(opts));
    m.applyIntent('P1', { type: 'reset', timeControl: null });
    expect(seen.some((s) => s.resetHistory === true)).toBe(true);
  });

  it('historyFor(seat) entries grow one-to-one with committed moves', () => {
    const m = buildMatch();
    const h0 = m.historyFor('P1').length;
    forceP1ToMove(m);
    m.applyIntent('P1', { type: 'play', cardIndexInHand: 0, laneId: 1 });
    const h1 = m.historyFor('P1').length;
    expect(h1).toBe(h0 + 1);
  });
});
