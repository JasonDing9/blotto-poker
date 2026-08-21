import type { Card } from '../game/types.ts';
import { isPlaceholderCard } from '../protocol/filter.ts';

export const SUITS: Card['suit'][] = ['Clubs', 'Diamonds', 'Hearts', 'Spades'];
export const RANKS: Card['rank'][] = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];

let fourColorEnabled = false;

export function setFourColorEnabled(enabled: boolean): void {
  fourColorEnabled = enabled;
  if (typeof document !== 'undefined' && document.body) {
    document.body.classList.toggle('four-color', enabled);
  }
}

export function getFourColorEnabled(): boolean {
  return fourColorEnabled;
}

export function cardKey(c: Card): string {
  return `${c.suit}-${c.rank}`;
}

export function cardToText(card: Card) {
  const rankMap: Record<number, string> = { 11: 'J', 12: 'Q', 13: 'K', 14: 'A' };
  const r = rankMap[card.rank] ?? String(card.rank);
  const suitMap: Record<string, string> = { Hearts: '♥', Diamonds: '♦', Clubs: '♣', Spades: '♠' };
  const s = suitMap[card.suit];
  return { rank: r, suit: s, isRed: card.suit === 'Hearts' || card.suit === 'Diamonds' };
}

export function createCardEl(card: Card) {
  // Defense-in-depth: if a sentinel/placeholder somehow flows into a path
  // that wants to render face-up, render a card back instead.
  if (isPlaceholderCard(card)) return createCardBackEl();
  const { rank, suit, isRed } = cardToText(card);
  const div = document.createElement('div');
  div.className = 'card' + (isRed ? ' red' : '');
  div.dataset.suit = card.suit.toLowerCase();
  div.innerHTML = `
    <div class="card-corner card-corner-tl"><div class="card-rank">${rank}</div></div>
    <div class="card-suit-mark card-suit-tr">${suit}</div>
    <div class="card-pip">${suit}</div>
    <div class="card-suit-mark card-suit-bl">${suit}</div>
    <div class="card-corner card-corner-br"><div class="card-rank">${rank}</div></div>
  `;
  return div;
}

export function createCardBackEl() {
  const div = document.createElement('div');
  div.className = 'card card-back';
  div.innerHTML = '<div class="card-back-pattern"></div>';
  return div;
}

export function shortCard(c: Card): string {
  const t = cardToText(c);
  return `${t.rank}${t.suit}`;
}
