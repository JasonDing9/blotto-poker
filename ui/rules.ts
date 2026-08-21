/**
 * Static "How to play" page. Mounted at `/rules` and linked from both the
 * lobby and from the in-game history panel so new players have an escape
 * hatch when the felt is more confusing than obvious.
 *
 * Deliberately text + small card-preview heavy rather than full interactive
 * tutorial. This is the v1 rules reference; an interactive walkthrough can
 * be layered on later (see Tier 6.2 in the roadmap).
 */

import { createCardEl } from './cards.ts';
import type { Card } from '../game/types.ts';

let rulesStylesInjected = false;

export function renderRulesPage(app: HTMLElement): void {
  injectRulesStyles();
  app.innerHTML = '';

  const wrap = document.createElement('div');
  wrap.className = 'rules-wrap';

  const backBtn = document.createElement('a');
  backBtn.href = '/';
  backBtn.className = 'rules-back';
  backBtn.textContent = '← Back to lobby';

  const card = document.createElement('div');
  card.className = 'rules-card';
  // Which variant's specifics are shown. CSS hides the non-matching
  // [data-variant] blocks; the toggle below flips this.
  card.dataset.activeVariant = 'classic';

  card.innerHTML = `
    <div class="rules-tagline">How to play</div>
    <h1 class="rules-heading">Blotto Poker</h1>
    <p class="rules-intro">
      Five towers. One deck. Two players racing to build better poker hands
      faster than their opponent. Win the right combination of towers and
      the match is yours.
    </p>

    <div class="rules-variant-toggle" role="radiogroup" aria-label="Which variant to read">
      <span class="rules-variant-toggle-label">Rules for</span>
      <button type="button" class="rules-variant-toggle-pill rules-variant-toggle-pill--selected" data-variant-select="classic">Classic</button>
      <button type="button" class="rules-variant-toggle-pill" data-variant-select="category-registry">Category Registry</button>
    </div>

    <!-- Shared basics: identical for both variants. -->
    <section class="rules-section">
      <h2>The board</h2>
      <p>
        The board has <strong>five towers</strong>, each with two sides, one
        for each player. Every side holds up to <strong>five cards</strong>,
        dealt one at a time. Think of every tower as its own mini poker hand.
        Both variants share this board, the hand ranking below, and the win
        conditions; the toggle above swaps everything else.
      </p>
    </section>

    <section class="rules-section">
      <h2>Poker hand ranking (best to worst)</h2>
      <ol class="rules-ranking">
        <li><strong>Royal flush</strong>: A-K-Q-J-10, same suit; the best hand</li>
        <li><strong>Straight flush</strong>: five in sequence, same suit</li>
        <li><strong>Four of a kind</strong>: four cards of the same rank</li>
        <li><strong>Full house</strong>: three of a kind plus a pair</li>
        <li><strong>Flush</strong>: five of the same suit</li>
        <li><strong>Straight</strong>: five in sequence, mixed suits</li>
        <li><strong>Three of a kind</strong></li>
        <li><strong>Two pair</strong></li>
        <li><strong>One pair</strong></li>
        <li><strong>High card</strong>: none of the above; highest card wins</li>
      </ol>
      <div class="rules-hand-demo" data-demo="hand"></div>
    </section>

    <section class="rules-section">
      <h2>How you win</h2>
      <p>The match ends the instant either of these happens:</p>
      <ul class="rules-list rules-list--win">
        <li>You hold <strong>two adjacent towers</strong>: 1+2, 2+3, 3+4, or 4+5.</li>
        <li>You hold all three <strong>odd towers (1, 3, and 5)</strong>.</li>
      </ul>
      <p class="rules-aside">
        These are checked after every move, so you can win mid-game without
        filling every tower. You also win immediately if your opponent runs
        out of time, resigns, or disconnects and doesn't return (once the
        adjudication timer expires). What happens if the deck runs out with no
        winner depends on the variant, covered below.
      </p>
    </section>

    <!-- Classic: complete ruleset for the Classic variant. -->
    <div class="rules-variant-block" data-variant="classic">
      <section class="rules-section">
        <h2>Your turn</h2>
        <p>You start with a hand of <strong>5 cards</strong>. A turn has two phases, in order:</p>
        <ol class="rules-steps">
          <li><strong>Play.</strong> Drop one card from your hand onto one of your five tower sides. Not onto a full side, and not onto a claimed tower.</li>
          <li><strong>Draw.</strong> Refill your hand with one card, from the blind face-down deck or by taking the visible face-up card (which flips a new one up).</li>
        </ol>
        <p class="rules-aside">
          Drawing from the deck is blind; taking the face-up is <strong>fully public</strong>, your opponent learns its exact rank and suit, the same as cards you reveal to prove a claim. Claiming a tower is a <strong>free side-action</strong> in Classic, you can play a card and claim on the same turn.
        </p>
      </section>

      <section class="rules-section">
        <h2>Claiming towers</h2>
        <p>A tower locks in your colour two ways:</p>
        <ol class="rules-steps">
          <li><strong>Early claim.</strong> When your side forms a hand your opponent <em>can't beat</em> no matter what they draw next, the Claim button lights up. The engine checks every card still unseen, not just the deck; sometimes you'll reveal a few of your own held cards to prove it (that removes them from what your opponent could still draw), and the game tells you which. A side needs <strong>at least 3 cards</strong> before a claim is considered.</li>
          <li><strong>Showdown.</strong> If both sides fill all five slots with no early claim, the tower <strong>auto-resolves</strong>: the better five-card hand wins. An exact tie goes to whoever completed their side first. No tower is left in limbo at 5v5.</li>
        </ol>
      </section>

      <section class="rules-section">
        <h2>Mulligan</h2>
        <p>Before the first card, both players get one blind, simultaneous <strong>starting-hand mulligan</strong>: each decides whether to reshuffle and redraw before either choice is revealed, so neither sees the other's cards first. That is the only mulligan in Classic, there are no mid-game mulligans.</p>
      </section>

      <section class="rules-section">
        <h2>The face-up card</h2>
        <p>Classic keeps a <strong>single face-up card</strong> beside the deck, with no timer. It only changes when a player takes it, and the deck flips a new one into its place.</p>
      </section>

      <section class="rules-section">
        <h2>If the deck runs out</h2>
        <p>If nobody has met a win condition by the time neither player can move (no card left to play and no tower to claim, which usually means the deck is empty), every unclaimed full tower is awarded to the better five-card hand (an exact tie there goes to whoever completed their side first). Then whoever holds <strong>more towers</strong> wins. If both hold the same number of towers, the match is a <strong>draw</strong>.</p>
      </section>
    </div>

    <!-- Category Registry: complete ruleset for the Registry variant. -->
    <div class="rules-variant-block" data-variant="category-registry">
      <section class="rules-section">
        <h2>Your turn</h2>
        <p>You start with a hand of <strong>4 cards</strong>. On your turn you may first take an optional <strong>mulligan</strong> (see below), then do one of:</p>
        <ol class="rules-steps">
          <li><strong>Play</strong> one card onto a tower side, or</li>
          <li><strong>Claim</strong> a tower, which <em>replaces</em> your play for the turn.</li>
        </ol>
        <p>Either way you then <strong>draw</strong>, from the blind deck or the face-up pool. Because a claim replaces your play but you still draw, a claim turn nets your hand <strong>+1 card</strong> versus a normal play turn.</p>
        <p class="rules-aside">Drawing from the deck is blind; taking a face-up card is <strong>fully public</strong>, your opponent learns its exact rank and suit, the same as cards revealed to prove a claim.</p>
      </section>

      <section class="rules-section">
        <h2>The registry &amp; burning categories</h2>
        <p>Each player has an 8-slot <strong>registry</strong> of poker categories (Straight Flush down to One Pair). Claiming a tower <em>burns</em> the hand's face-value category. Royal Flush isn't a separate slot, a Royal burns the Straight Flush slot, exactly as poker treats Royal as the highest straight flush. High&nbsp;Card is the unbounded floor; you can claim with high card any number of times.</p>
        <p>On a <strong>repeat</strong> claim of a burned category, the hand <em>downranks</em> for the lock check:</p>
        <ul class="rules-list rules-variant-chains">
          <li>Straight Flush → Flush → High Card <em>(Royals burn here too)</em></li>
          <li>Four of a Kind → Three of a Kind → One Pair → High Card</li>
          <li>Full House → Three of a Kind → One Pair → High Card</li>
          <li>Flush → High Card</li>
          <li>Straight → High Card</li>
          <li>Three of a Kind → One Pair → High Card</li>
          <li>Two Pair → One Pair → High Card</li>
          <li>One Pair → High Card</li>
        </ul>
        <p>Your opponent's registry constrains <em>their</em> best-case completion in your lock check the same way, so mid-tier hands like Two Pair and Three of a Kind become genuinely lockable once both registries have burned through their high categories. When you claim, the system <strong>auto-picks the cheapest burning interpretation</strong> that still locks (e.g. claiming a full house as Three of a Kind if that's enough to win); you can override in the dialog to burn a higher category deliberately.</p>
      </section>

      <section class="rules-section">
        <h2>Claiming towers</h2>
        <p>As in Classic, you claim early when your side forms a hand your opponent <em>can't beat</em>, and the engine proves it against every reachable card (registry-aware: the opponent's burned categories cap their best case too). A side usually needs at least <strong>3 cards</strong> before a claim is possible. Very late, when few cards remain unseen, the engine can also confirm rarer locks from smaller sides.</p>
        <p>Unlike Classic, 5v5 towers <strong>do not auto-resolve</strong>, each claim is a deliberate move. If both sides hit 5 cards with exactly equal scores, either side may claim it; in practice the <strong>first-completer gets the first chance</strong> (the second-completer used their play to fill it and can't claim the same turn). A burned category is committed the moment you click Claim, so your opponent gets the in-between turns to react, burn matching categories, or sneak claims of their own.</p>
      </section>

      <section class="rules-section">
        <h2>Mulligans</h2>
        <p>A free pre-game <strong>starting-hand mulligan</strong> (simultaneous and blind, as in Classic) <em>plus</em> <strong>two mid-game mulligans</strong> per player. A mid-game mulligan is a setup step at the start of your turn: it shuffles your hand back into the deck and redeals up to 4 cards, and you still owe a play or claim that turn. At most one mulligan per turn, and only during the play phase, never after you've drawn.</p>
      </section>

      <section class="rules-section">
        <h2>The face-up pool</h2>
        <p>Instead of one face-up card, Registry has a <strong>3-slot pool</strong>. Each slot expires after <strong>5 turn-ends</strong> (timers tick at the end of every player's turn, not just yours); the expired card is shuffled back into the deck and the slot refills from the top. A slot just drawn out gets a brand-new card with a fresh full timer. Mulligans never touch the pool, only your own hand is reshuffled.</p>
      </section>

      <section class="rules-section">
        <h2>If the deck runs out</h2>
        <p>Once neither player can move (no card to play and no tower to claim, usually because the deck is empty), if nobody has met a win condition the match falls back to a <strong>tower-points</strong> tiebreaker:</p>
        <ul class="rules-list">
          <li>Each claimed tower scores 1 point for its owner.</li>
          <li>For an unclaimed tower, a side that has filled all five cards scores 1 point. If <em>both</em> sides are full, the better five-card hand takes the point and an exact tie scores nothing for either. If only <em>one</em> side is full, that side takes the point outright.</li>
          <li>Towers where neither side is full score nothing.</li>
        </ul>
        <p>Highest total wins; equal totals are a <strong>draw</strong>.</p>
      </section>
    </div>

    <div class="rules-actions">
      <a href="/" class="rules-action rules-action--primary">Back to lobby</a>
    </div>
  `;

  wrap.appendChild(backBtn);
  wrap.appendChild(card);
  app.appendChild(wrap);

  // Render a tiny live hand demo so the poker-hand talk has a concrete
  // visual. A flush in hearts is instantly recognisable and unambiguous.
  const demo = card.querySelector('[data-demo="hand"]') as HTMLElement | null;
  if (demo) {
    const sample: Card[] = [
      { suit: 'Hearts', rank: 14 },
      { suit: 'Hearts', rank: 11 },
      { suit: 'Hearts', rank: 9 },
      { suit: 'Hearts', rank: 5 },
      { suit: 'Hearts', rank: 2 },
    ];
    const label = document.createElement('div');
    label.className = 'rules-hand-demo-label';
    label.textContent = 'Example · Flush (♥)';
    demo.appendChild(label);
    const row = document.createElement('div');
    row.className = 'rules-hand-demo-row';
    for (const c of sample) row.appendChild(createCardEl(c));
    demo.appendChild(row);
  }

  // Variant toggle: flip which variant's specifics are shown (CSS hides the
  // non-matching [data-variant] blocks). Fundamentals stay visible for both.
  const toggle = card.querySelector<HTMLElement>('.rules-variant-toggle');
  toggle?.querySelectorAll<HTMLButtonElement>('[data-variant-select]').forEach((btn) => {
    btn.addEventListener('click', () => {
      card.dataset.activeVariant = btn.dataset.variantSelect ?? 'classic';
      toggle
        .querySelectorAll<HTMLButtonElement>('[data-variant-select]')
        .forEach((b) =>
          b.classList.toggle('rules-variant-toggle-pill--selected', b === btn),
        );
    });
  });
}

function injectRulesStyles() {
  if (rulesStylesInjected) return;
  rulesStylesInjected = true;
  const style = document.createElement('style');
  style.id = 'blotto-rules-styles';
  style.textContent = RULES_CSS;
  document.head.appendChild(style);
}

const RULES_CSS = `
.rules-wrap {
  max-width: 760px;
  margin: 0 auto;
  padding: 24px 20px 64px;
  color: var(--text, #e8e6e3);
  font-family: 'DM Sans', system-ui, sans-serif;
}
.rules-back {
  display: inline-block;
  margin-bottom: 16px;
  color: var(--text-dim, #8a9bb0);
  font-size: 13px;
  letter-spacing: 0.02em;
  text-decoration: none;
  transition: color 0.15s;
}
.rules-back:hover {
  color: var(--gold, #d4a74a);
}
/* Variant toggle at the top of the page + show/hide rules for the active
   variant. Fundamentals (no [data-variant]) always show. */
.rules-variant-toggle {
  display: flex;
  align-items: center;
  gap: 8px;
  margin: 4px 0 22px;
  flex-wrap: wrap;
}
.rules-variant-toggle-label {
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--text-dim, #8a9bb0);
}
.rules-variant-toggle-pill {
  font: inherit;
  font-size: 13px;
  font-weight: 600;
  letter-spacing: 0.02em;
  padding: 6px 14px;
  border-radius: 999px;
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  background: rgba(255,255,255,0.04);
  color: var(--text-dim, #8a9bb0);
  cursor: pointer;
  transition: background 0.15s, color 0.15s, border-color 0.15s;
}
.rules-variant-toggle-pill:hover { color: var(--text, #e8e6e3); }
.rules-variant-toggle-pill--selected {
  background: linear-gradient(140deg, #d4a74a 0%, #b88a2c 100%);
  color: #1a1208;
  border-color: rgba(212,167,74,0.6);
}
.rules-card[data-active-variant="classic"] [data-variant="category-registry"] { display: none; }
.rules-card[data-active-variant="category-registry"] [data-variant="classic"] { display: none; }
.rules-card {
  background: linear-gradient(165deg, #131c34 0%, #0d1426 100%);
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  border-radius: 18px;
  padding: 40px 36px 32px;
  box-shadow: 0 24px 56px rgba(0,0,0,0.45), inset 0 1px 0 rgba(255,255,255,0.04);
}
.rules-tagline {
  font-size: 12px;
  letter-spacing: 0.2em;
  text-transform: uppercase;
  color: var(--gold, #d4a74a);
  margin-bottom: 4px;
}
.rules-heading {
  font-family: 'Playfair Display', serif;
  font-size: 36px;
  margin: 0 0 12px;
  line-height: 1.1;
  color: var(--text, #e8e6e3);
}
.rules-intro {
  font-size: 15px;
  line-height: 1.55;
  color: var(--text-dim, #8a9bb0);
  margin: 0 0 28px;
  max-width: 60ch;
}
.rules-section {
  margin-top: 28px;
  padding-top: 22px;
  border-top: 1px solid var(--border-subtle, rgba(255,255,255,0.08));
}
.rules-section:first-of-type {
  border-top: 0;
  margin-top: 0;
  padding-top: 0;
}
.rules-section h2 {
  font-family: 'Playfair Display', serif;
  font-size: 22px;
  color: var(--gold, #d4a74a);
  margin: 0 0 12px;
  font-weight: 700;
  letter-spacing: 0.01em;
}
.rules-section p,
.rules-section li {
  font-size: 14.5px;
  line-height: 1.6;
  color: var(--text, #e8e6e3);
}
.rules-section p {
  margin: 0 0 10px;
}
.rules-section p:last-child { margin-bottom: 0; }
.rules-section strong { color: var(--text, #e8e6e3); font-weight: 700; }
.rules-section em { color: var(--gold, #d4a74a); font-style: normal; font-weight: 600; }
.rules-aside {
  font-size: 13.5px !important;
  color: var(--text-dim, #8a9bb0) !important;
  border-left: 2px solid var(--gold-dim, rgba(212,167,74,0.35));
  padding-left: 12px;
  margin: 10px 0 !important;
}
.rules-steps, .rules-list, .rules-ranking {
  padding-left: 22px;
  margin: 0 0 10px;
}
.rules-steps li, .rules-list li, .rules-ranking li {
  margin-bottom: 6px;
}
/* The two win conditions are the most important paragraph in the rules —
 * give them a slightly bolder, gold-tinted bullet treatment so they read
 * as the takeaway and not a casual aside. */
.rules-list--win {
  list-style: none;
  padding-left: 0;
  margin-top: 4px;
}
.rules-list--win li {
  position: relative;
  padding: 8px 12px 8px 32px;
  background: rgba(212, 167, 74, 0.06);
  border: 1px solid rgba(212, 167, 74, 0.18);
  border-radius: 8px;
  margin-bottom: 8px;
  line-height: 1.5;
}
.rules-list--win li::before {
  content: '★';
  position: absolute;
  left: 12px;
  top: 8px;
  color: var(--gold, #d4a74a);
  font-size: 14px;
}
.rules-ranking {
  counter-reset: rank;
  list-style: none;
  padding-left: 0;
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 4px 16px;
}
.rules-ranking li {
  counter-increment: rank;
  font-size: 13px;
  color: var(--text-dim, #8a9bb0);
  line-height: 1.4;
}
.rules-ranking li::before {
  content: counter(rank) ". ";
  color: var(--gold-dim, rgba(212,167,74,0.55));
  font-weight: 700;
  margin-right: 2px;
}
.rules-variant-heading {
  font-family: 'Playfair Display', serif;
  font-size: 17px;
  color: var(--text, #e8e6e3);
  margin: 18px 0 6px;
  letter-spacing: 0.02em;
}
.rules-variant-chains {
  list-style: none;
  padding-left: 0;
  margin: 6px 0 12px;
  display: flex;
  flex-direction: column;
  gap: 3px;
}
.rules-variant-chains li {
  font-size: 13.5px !important;
  font-family: 'JetBrains Mono', 'IBM Plex Mono', monospace;
  letter-spacing: 0.01em;
  color: var(--text-dim, #8a9bb0) !important;
  padding: 3px 8px;
  background: rgba(255, 255, 255, 0.03);
  border-left: 2px solid rgba(212, 167, 74, 0.3);
  border-radius: 3px;
}
.rules-ranking li strong {
  color: var(--text, #e8e6e3);
}
.rules-subheading {
  font-weight: 700;
  margin-top: 16px !important;
}
.rules-hand-demo {
  margin-top: 18px;
  padding: 16px;
  background: rgba(0,0,0,0.2);
  border-radius: 10px;
  border: 1px solid var(--border-subtle, rgba(255,255,255,0.08));
}
.rules-hand-demo-label {
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--gold, #d4a74a);
  margin-bottom: 10px;
  text-align: center;
}
.rules-hand-demo-row {
  display: flex;
  gap: 6px;
  justify-content: center;
  flex-wrap: wrap;
}
.rules-hand-demo-row .card {
  width: 56px;
  height: 78px;
}
.rules-tips {
  background: rgba(212, 167, 74, 0.04);
  margin: 32px -20px 0;
  padding: 24px 28px;
  border-radius: 10px;
  border: 1px solid var(--gold-dim, rgba(212,167,74,0.35));
}
.rules-tips h2 {
  margin-top: 0;
}
.rules-actions {
  margin-top: 32px;
  display: flex;
  justify-content: center;
}
.rules-action {
  display: inline-block;
  padding: 12px 28px;
  border-radius: 10px;
  font-size: 14px;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  text-decoration: none;
  transition: background 0.15s, border-color 0.15s, color 0.15s;
  cursor: pointer;
}
.rules-action--primary {
  background: var(--gold, #d4a74a);
  border: 1px solid var(--gold, #d4a74a);
  color: #131c34;
}
.rules-action--primary:hover {
  background: #e8bc61;
  border-color: #e8bc61;
}

@media (max-width: 640px) {
  .rules-wrap { padding: 16px 12px 48px; }
  .rules-card { padding: 28px 20px 24px; }
  .rules-heading { font-size: 28px; }
  .rules-section h2 { font-size: 18px; }
  .rules-ranking { grid-template-columns: 1fr; }
  .rules-tips { margin-left: -6px; margin-right: -6px; padding: 20px 16px; }
}
`;
