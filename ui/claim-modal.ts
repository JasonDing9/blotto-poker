/**
 * Tower-claim confirmation modal.
 *
 * Replaces the previous `window.confirm()` flow which surfaced as a
 * jarring browser-native dialog with no card visuals. The modal:
 *   1. shows the lane being claimed,
 *   2. renders the cards that will be revealed to the opponent as
 *      real face-up `createCardEl` components (not text codes),
 *   3. makes the trade-off explicit ("opponent will see these cards
 *      in your hand for the rest of the game").
 *
 * Mirrors `ui/abort-modal.ts` for layout / styling — backdrop overlay
 * with a single dialog, Esc cancels, Enter confirms, focus on the
 * primary CTA. Auto-claims (no reveal) skip the modal entirely; the
 * `confirm()` was only ever reached when `needsReveal` was true.
 *
 * We deliberately don't name the resulting hand ("Three of a Kind
 * beats opponent's pair") — the engine's claim gate uses worst-case
 * fill scoring, which doesn't map cleanly to a single human-readable
 * "your hand vs theirs" comparison when either side still has slots
 * to fill. The card row + the simple "this will lock the lane"
 * subtitle communicates the commitment without overpromising
 * specifics the engine can't guarantee.
 */
import type { Card, ClaimResult, HandCategory } from '../game/types.ts';
import { createCardEl } from './cards.ts';

const HAND_LABELS: Record<HandCategory, string> = {
  RoyalFlush: 'Royal Flush',
  StraightFlush: 'Straight Flush',
  FourOfAKind: 'Four of a Kind',
  FullHouse: 'Full House',
  Flush: 'Flush',
  Straight: 'Straight',
  ThreeOfAKind: 'Three of a Kind',
  TwoPair: 'Two Pair',
  OnePair: 'One Pair',
  HighCard: 'High Card',
};

export interface ClaimModalOpts {
  laneId: number;
  /** The 1–N cards from the claimant's hand that will be flipped face
   *  up to the opponent for the rest of the game. May be empty when
   *  the claim doesn't require any reveal but the modal is still shown
   *  for the registry-variant override picker. */
  cardsToReveal: Card[];
  /** Registry-variant payload from `canClaimTower`. When present, the
   *  modal renders the auto-min interpretation as the default and
   *  lists the alternates as radio buttons; the player's selection is
   *  passed back through `onConfirm`. Absent → classic-mode reveal
   *  modal with no picker. */
  registryClaim?: ClaimResult['registryClaim'];
  /** Confirm callback — caller commits the claim. Receives the chosen
   *  face-value category for registry variants (undefined for
   *  classic). The modal closes itself before invoking. */
  onConfirm: (chosenCategory?: HandCategory) => void;
  /** Cancel callback — caller dismisses any selection state. The
   *  modal closes itself before invoking. */
  onCancel: () => void;
}

export function renderClaimModal(opts: ClaimModalOpts): HTMLElement {
  injectStyles();

  const backdrop = document.createElement('div');
  backdrop.className = 'claim-modal-backdrop';
  backdrop.setAttribute('role', 'dialog');
  backdrop.setAttribute('aria-modal', 'true');
  backdrop.setAttribute('aria-labelledby', 'claim-modal-title');

  const dialog = document.createElement('div');
  dialog.className = 'claim-modal';
  backdrop.appendChild(dialog);

  const title = document.createElement('div');
  title.id = 'claim-modal-title';
  title.className = 'claim-modal__title';
  title.textContent = `Claim Tower ${opts.laneId}`;
  dialog.appendChild(title);

  const subtitle = document.createElement('div');
  subtitle.className = 'claim-modal__subtitle';
  subtitle.textContent = 'This will lock the lane in your favor.';
  dialog.appendChild(subtitle);

  // Registry-variant picker: lists every legal interpretation of the
  // claim with the auto-min pre-selected. Players can pick a stronger
  // interpretation to "burn" a higher category from their registry,
  // which is useful when they expect the cheaper category to come up
  // again later (saving it for a tower they can't otherwise lock).
  let chosenCategory: HandCategory | undefined = opts.registryClaim?.autoCategory;
  if (opts.registryClaim) {
    const picker = document.createElement('div');
    picker.className = 'claim-modal__picker';

    const pickerLabel = document.createElement('div');
    pickerLabel.className = 'claim-modal__picker-label';
    pickerLabel.textContent = 'Claim with…';
    picker.appendChild(pickerLabel);

    type PickerOption = { category: HandCategory; effectiveCategory: HandCategory };
    const options: PickerOption[] = [
      {
        category: opts.registryClaim.autoCategory,
        effectiveCategory: opts.registryClaim.effectiveCategory,
      },
      ...opts.registryClaim.alternates,
    ];

    for (const option of options) {
      const row = document.createElement('label');
      row.className = 'claim-modal__picker-row';

      const radio = document.createElement('input');
      radio.type = 'radio';
      radio.name = 'claim-category';
      radio.value = option.category;
      radio.checked = option.category === chosenCategory;
      radio.onchange = () => {
        if (radio.checked) chosenCategory = option.category;
      };
      row.appendChild(radio);

      const label = document.createElement('span');
      label.className = 'claim-modal__picker-text';
      const downranked = option.effectiveCategory !== option.category;
      label.innerHTML = downranked
        ? `<strong>${HAND_LABELS[option.category]}</strong> ` +
          `<span class="claim-modal__downrank-arrow">&rarr;</span> ` +
          `<em>${HAND_LABELS[option.effectiveCategory]}</em>` +
          ` <span class="claim-modal__downrank-note">(downranked)</span>`
        : `<strong>${HAND_LABELS[option.category]}</strong>`;
      row.appendChild(label);

      picker.appendChild(row);
    }

    const pickerNote = document.createElement('p');
    pickerNote.className = 'claim-modal__picker-note';
    pickerNote.textContent =
      'Each interpretation burns its category in your registry. Burned categories downrank on repeat.';
    picker.appendChild(pickerNote);

    // Registry-variant claims consume the turn — surface that in the
    // confirmation modal so the player knows clicking "Claim" means
    // "skip my play this turn." Without this the hand going
    // uninteractive immediately after a claim feels like a bug.
    const turnCost = document.createElement('p');
    turnCost.className = 'claim-modal__picker-note claim-modal__picker-note--turn-cost';
    turnCost.textContent =
      'Claiming ends your turn, so you\u2019ll draw instead of playing a card.';
    picker.appendChild(turnCost);

    dialog.appendChild(picker);
  }

  if (opts.cardsToReveal.length > 0) {
    const reveal = document.createElement('div');
    reveal.className = 'claim-modal__reveal';
    const revealLabel = document.createElement('div');
    revealLabel.className = 'claim-modal__reveal-label';
    revealLabel.textContent =
      opts.cardsToReveal.length === 1
        ? 'You\u2019ll reveal this card from your hand:'
        : `You\u2019ll reveal these ${opts.cardsToReveal.length} cards from your hand:`;
    reveal.appendChild(revealLabel);

    const cardsRow = document.createElement('div');
    cardsRow.className = 'claim-modal__cards';
    for (const c of opts.cardsToReveal) {
      const wrap = document.createElement('div');
      wrap.className = 'claim-modal__card-wrap';
      wrap.appendChild(createCardEl(c));
      cardsRow.appendChild(wrap);
    }
    reveal.appendChild(cardsRow);

    const fineprint = document.createElement('p');
    fineprint.className = 'claim-modal__fineprint';
    fineprint.textContent =
      'Your opponent will see these in your hand for the rest of the game.';
    reveal.appendChild(fineprint);

    dialog.appendChild(reveal);
  }

  const actions = document.createElement('div');
  actions.className = 'claim-modal__actions';

  const cancel = document.createElement('button');
  cancel.type = 'button';
  cancel.className = 'claim-modal__btn claim-modal__btn--secondary';
  cancel.textContent = 'Cancel';
  cancel.onclick = () => {
    dismiss();
    opts.onCancel();
  };
  actions.appendChild(cancel);

  const primary = document.createElement('button');
  primary.type = 'button';
  primary.className = 'claim-modal__btn claim-modal__btn--primary';
  primary.textContent = `Claim Tower ${opts.laneId}`;
  primary.onclick = () => {
    dismiss();
    opts.onConfirm(chosenCategory);
  };
  actions.appendChild(primary);

  dialog.appendChild(actions);
  document.body.appendChild(backdrop);

  function dismiss() {
    if (backdrop.parentElement) backdrop.parentElement.removeChild(backdrop);
  }

  // Esc cancels, Enter confirms. Doc-level so the keys work regardless
  // of which child has focus; the handler removes itself once the
  // modal is detached from the DOM.
  const onKey = (e: KeyboardEvent) => {
    if (e.key === 'Escape') {
      e.stopPropagation();
      e.preventDefault();
      dismiss();
      opts.onCancel();
    } else if (e.key === 'Enter') {
      e.stopPropagation();
      e.preventDefault();
      dismiss();
      opts.onConfirm(chosenCategory);
    }
  };
  document.addEventListener('keydown', onKey);
  const observer = new MutationObserver(() => {
    if (!document.body.contains(backdrop)) {
      document.removeEventListener('keydown', onKey);
      observer.disconnect();
    }
  });
  observer.observe(document.body, { childList: true, subtree: false });

  // Click outside the dialog body cancels — same semantics as Esc.
  backdrop.addEventListener('click', (e) => {
    if (e.target === backdrop) {
      dismiss();
      opts.onCancel();
    }
  });

  queueMicrotask(() => primary.focus());

  return backdrop;
}

let stylesInjected = false;
function injectStyles() {
  if (stylesInjected) return;
  stylesInjected = true;
  const style = document.createElement('style');
  style.id = 'blotto-claim-modal-styles';
  style.textContent = CSS;
  document.head.appendChild(style);
}

const CSS = `
.claim-modal-backdrop {
  position: fixed;
  inset: 0;
  z-index: 80;
  background: rgba(8, 12, 22, 0.55);
  backdrop-filter: blur(2px);
  -webkit-backdrop-filter: blur(2px);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 24px;
  animation: claim-modal-backdrop-in 0.18s ease-out;
}
.claim-modal {
  position: relative;
  width: min(440px, 100%);
  background: linear-gradient(165deg, #161f37 0%, #0e1628 100%);
  border: 1px solid rgba(212, 167, 74, 0.45);
  border-radius: 14px;
  padding: 26px 32px 22px;
  box-shadow: 0 24px 60px rgba(0, 0, 0, 0.6),
              inset 0 1px 0 rgba(255, 255, 255, 0.06);
  text-align: center;
  color: var(--text, #e8eaf1);
  animation: claim-modal-in 0.22s cubic-bezier(0.22, 0.85, 0.25, 1);
}
.claim-modal__title {
  font-family: 'Playfair Display', Georgia, serif;
  font-size: 22px;
  font-weight: 700;
  color: var(--gold, #d4a74a);
  letter-spacing: 0.5px;
  margin-bottom: 4px;
}
.claim-modal__subtitle {
  font-size: 13px;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: rgba(232, 234, 241, 0.75);
  margin-bottom: 18px;
}
.claim-modal__reveal {
  background: rgba(255, 255, 255, 0.04);
  border: 1px solid rgba(255, 255, 255, 0.08);
  border-radius: 10px;
  padding: 14px 14px 12px;
  margin-bottom: 18px;
}
.claim-modal__reveal-label {
  font-size: 12px;
  letter-spacing: 0.03em;
  color: rgba(232, 234, 241, 0.7);
  margin-bottom: 10px;
}
.claim-modal__cards {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
  justify-content: center;
  margin-bottom: 10px;
}
.claim-modal__card-wrap {
  width: 56px;
  height: 78px;
  flex-shrink: 0;
}
.claim-modal__fineprint {
  font-size: 11.5px;
  color: rgba(255, 138, 122, 0.85);
  letter-spacing: 0.02em;
  margin-top: 4px;
}
.claim-modal__picker {
  background: rgba(255, 255, 255, 0.04);
  border: 1px solid rgba(255, 255, 255, 0.08);
  border-radius: 10px;
  padding: 14px 14px 12px;
  margin-bottom: 16px;
  text-align: left;
}
.claim-modal__picker-label {
  font-size: 12px;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: rgba(232, 234, 241, 0.7);
  margin-bottom: 10px;
}
.claim-modal__picker-row {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 6px 8px;
  border-radius: 6px;
  cursor: pointer;
  transition: background 0.12s;
}
.claim-modal__picker-row:hover {
  background: rgba(255, 255, 255, 0.05);
}
.claim-modal__picker-text strong {
  font-weight: 600;
  color: var(--text, #e8eaf1);
}
.claim-modal__picker-text em {
  font-style: normal;
  color: rgba(232, 234, 241, 0.65);
}
.claim-modal__downrank-arrow {
  color: rgba(212, 167, 74, 0.65);
  margin: 0 4px;
}
.claim-modal__downrank-note {
  font-size: 11px;
  color: rgba(212, 167, 74, 0.7);
  margin-left: 4px;
}
.claim-modal__picker-note {
  font-size: 11px;
  color: rgba(232, 234, 241, 0.6);
  margin-top: 8px;
  margin-bottom: 0;
  line-height: 1.45;
}
.claim-modal__picker-note--turn-cost {
  color: rgba(255, 138, 122, 0.85);
  font-weight: 600;
}
.claim-modal__actions {
  display: flex;
  gap: 10px;
  justify-content: flex-end;
}
.claim-modal__btn {
  font: inherit;
  font-size: 13px;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  padding: 9px 18px;
  border-radius: 999px;
  cursor: pointer;
  transition: background 0.15s, border-color 0.15s, transform 0.05s;
}
.claim-modal__btn--secondary {
  background: transparent;
  color: rgba(232, 234, 241, 0.78);
  border: 1px solid rgba(255, 255, 255, 0.18);
}
.claim-modal__btn--secondary:hover {
  background: rgba(255, 255, 255, 0.06);
  color: var(--text, #e8eaf1);
}
.claim-modal__btn--primary {
  background: var(--gold, #d4a74a);
  color: #1a1408;
  border: 1px solid var(--gold, #d4a74a);
}
.claim-modal__btn--primary:hover { filter: brightness(1.08); }
.claim-modal__btn:active { transform: translateY(1px); }
@keyframes claim-modal-backdrop-in {
  from { opacity: 0; }
  to { opacity: 1; }
}
@keyframes claim-modal-in {
  from { opacity: 0; transform: translateY(8px) scale(0.98); }
  to { opacity: 1; transform: translateY(0) scale(1); }
}
`;
