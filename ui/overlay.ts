import type { Card, GameState } from '../game/types.ts';
import { SUITS, RANKS, cardKey, createCardEl } from './cards.ts';

type CardStatus =
  | 'on-tower'
  | 'in-hand'
  | 'face-up'
  | 'deck'
  | 'opponent-known'
  | 'opponent-unknown';

function getCardStatus(state: GameState, card: Card): CardStatus {
  const key = cardKey(card);
  const me = state.currentPlayer;
  const opp = me === 'P1' ? 'P2' : 'P1';
  const inDeck = state.deck.some(c => cardKey(c) === key);
  const inOurHand = state.players[me].hand.some(c => cardKey(c) === key);
  const inAnyLane = state.lanes.some(
    l => l.sides.P1.cards.some(c => cardKey(c) === key) || l.sides.P2.cards.some(c => cardKey(c) === key)
  );
  const isFaceUp = state.faceUpCards.some(
    (c) => c != null && cardKey(c) === key,
  );
  if (inAnyLane) return 'on-tower';
  if (inOurHand) return 'in-hand';
  if (isFaceUp) return 'face-up';
  if (inDeck) return 'deck';
  const revealed = state.revealedToOpponent?.[opp] ?? [];
  const known = revealed.some(c => cardKey(c) === key);
  return known ? 'opponent-known' : 'opponent-unknown';
}

function buildGrid(state: GameState): HTMLElement {
  const grid = document.createElement('div');
  grid.className = 'overlay-grid';
  for (const suit of SUITS) {
    for (const rank of RANKS) {
      const card: Card = { suit, rank };
      const status = getCardStatus(state, card);
      const wrap = document.createElement('div');
      wrap.className = 'card-wrap';
      if (status === 'on-tower') wrap.classList.add('card-on-tower');
      if (status === 'in-hand') wrap.classList.add('card-in-hand');
      if (status === 'face-up') wrap.classList.add('card-faceup');
      if (status === 'opponent-known') wrap.classList.add('card-revealed');
      wrap.appendChild(createCardEl(card));
      grid.appendChild(wrap);
    }
  }
  return grid;
}

/** Inline side panel (always-visible variant) shown in the game layout. */
export function renderDeckOverviewPanel(
  state: GameState,
  onClose: () => void,
): HTMLElement {
  const panel = document.createElement('aside');
  panel.className = 'deck-overview-panel';

  const header = document.createElement('div');
  header.className = 'deck-overview-header';

  const heading = document.createElement('div');
  heading.className = 'deck-overview-heading';
  heading.textContent = 'Deck & opponent';
  header.appendChild(heading);

  const closeBtn = document.createElement('button');
  closeBtn.className = 'deck-overview-close';
  closeBtn.type = 'button';
  closeBtn.textContent = '×';
  closeBtn.title = 'Hide deck & opponent overview';
  closeBtn.setAttribute('aria-label', 'Hide deck and opponent overview');
  closeBtn.onclick = onClose;
  header.appendChild(closeBtn);

  panel.appendChild(header);

  const legend = document.createElement('p');
  legend.className = 'deck-overview-legend';
  legend.innerHTML =
    '<span class="legend-swatch swatch-on-tower"></span> On tower '
    + '<span class="legend-swatch swatch-in-hand"></span> In your hand '
    + '<span class="legend-swatch swatch-live"></span> In deck or opp hand '
    + '<span class="legend-swatch swatch-faceup"></span> Face-up '
    + '<span class="legend-swatch swatch-known"></span> Revealed to you';
  panel.appendChild(legend);

  panel.appendChild(buildGrid(state));

  return panel;
}
