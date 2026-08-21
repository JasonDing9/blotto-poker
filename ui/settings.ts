import type { PlayerId } from '../game/types.ts';

export const TIME_PRESETS: { label: string; totalMs: number; incMs: number }[] = [
  { label: 'Untimed', totalMs: 0, incMs: 0 },
  { label: '1+2', totalMs: 60000, incMs: 2000 },
  { label: '3+0', totalMs: 180000, incMs: 0 },
  { label: '3+2', totalMs: 180000, incMs: 2000 },
  { label: '5+0', totalMs: 300000, incMs: 0 },
  { label: '5+3', totalMs: 300000, incMs: 3000 },
  { label: '10+0', totalMs: 600000, incMs: 0 },
  { label: '10+5', totalMs: 600000, incMs: 5000 },
  { label: '15+10', totalMs: 900000, incMs: 10000 },
];

export interface SettingsCallbacks {
  onStart: (
    timeControl: { totalMs: number; incrementMs: number } | null,
    animationsEnabled: boolean,
    fourColorEnabled: boolean,
  ) => void;
  onCancel: () => void;
  onAnimationsToggle?: (enabled: boolean) => void;
  onFourColorToggle?: (enabled: boolean) => void;
}

export type SettingsMode = 'new-game' | 'preferences';

function buildToggle(
  initialValue: boolean,
  title: string,
  sub: string,
  ariaLabel: string,
  onToggle: (enabled: boolean) => void,
): { row: HTMLElement; getValue: () => boolean } {
  let value = initialValue;
  const row = document.createElement('div');
  row.className = 'settings-toggle-row';
  const text = document.createElement('div');
  text.className = 'toggle-text';
  const titleEl = document.createElement('div');
  titleEl.className = 'toggle-title';
  titleEl.textContent = title;
  const subEl = document.createElement('div');
  subEl.className = 'toggle-sub';
  subEl.textContent = sub;
  text.appendChild(titleEl);
  text.appendChild(subEl);
  const sw = document.createElement('button');
  sw.type = 'button';
  sw.className = 'toggle-switch' + (value ? ' on' : '');
  sw.setAttribute('aria-label', ariaLabel);
  sw.setAttribute('aria-pressed', String(value));
  sw.onclick = () => {
    value = !value;
    sw.classList.toggle('on', value);
    sw.setAttribute('aria-pressed', String(value));
    onToggle(value);
  };
  row.appendChild(text);
  row.appendChild(sw);
  return { row, getValue: () => value };
}

export function renderSettingsModal(
  currentTimeControl: { totalMs: number; incrementMs: number } | null,
  currentAnimationsEnabled: boolean,
  currentFourColorEnabled: boolean,
  callbacks: SettingsCallbacks,
  mode: SettingsMode = 'new-game',
): HTMLElement {
  const backdrop = document.createElement('div');
  backdrop.className = 'settings-backdrop';

  const modal = document.createElement('div');
  modal.className = 'settings-modal';

  const title = document.createElement('h2');
  title.textContent = mode === 'new-game' ? 'New Game' : 'Preferences';
  modal.appendChild(title);

  let selectedPreset = 0;
  if (currentTimeControl) {
    const idx = TIME_PRESETS.findIndex(
      p => p.totalMs === currentTimeControl.totalMs && p.incMs === currentTimeControl.incrementMs,
    );
    if (idx >= 0) selectedPreset = idx;
  }

  if (mode === 'new-game') {
    const section = document.createElement('div');
    section.className = 'settings-section';
    const label = document.createElement('div');
    label.className = 'settings-label';
    label.textContent = 'Time Control';
    section.appendChild(label);

    const presetGrid = document.createElement('div');
    presetGrid.className = 'time-presets';

    TIME_PRESETS.forEach((preset, i) => {
      const btn = document.createElement('button');
      btn.className = 'time-preset' + (i === selectedPreset ? ' selected' : '');
      btn.textContent = preset.label;
      btn.onclick = () => {
        selectedPreset = i;
        presetGrid.querySelectorAll('.time-preset').forEach((b, j) => {
          b.classList.toggle('selected', j === i);
        });
      };
      presetGrid.appendChild(btn);
    });

    section.appendChild(presetGrid);
    modal.appendChild(section);
  }

  // Animations + 4-color belong to the player's persistent preferences, not
  // to the per-match start screen. Surface them only in 'preferences' mode
  // (reachable from the in-game gear icon) so the New Game dialog stays a
  // focused "pick a time control and go" affordance.
  if (mode === 'preferences') {
    const prefsSection = document.createElement('div');
    prefsSection.className = 'settings-section';
    const prefsLabel = document.createElement('div');
    prefsLabel.className = 'settings-label';
    prefsLabel.textContent = 'Display';
    prefsSection.appendChild(prefsLabel);

    const animToggle = buildToggle(
      currentAnimationsEnabled,
      'Animations',
      'Card flight, hand spread, and replay flips',
      'Toggle animations',
      (enabled) => callbacks.onAnimationsToggle?.(enabled),
    );
    prefsSection.appendChild(animToggle.row);

    const fourColorToggle = buildToggle(
      currentFourColorEnabled,
      '4-color deck',
      'Show clubs in green and diamonds in blue',
      'Toggle 4-color deck',
      (enabled) => callbacks.onFourColorToggle?.(enabled),
    );
    prefsSection.appendChild(fourColorToggle.row);
    modal.appendChild(prefsSection);
  }

  const actions = document.createElement('div');
  actions.className = 'settings-actions';

  if (mode === 'new-game') {
    const startBtn = document.createElement('button');
    startBtn.className = 'btn-start-game';
    startBtn.textContent = 'Start Game';
    startBtn.onclick = () => {
      const preset = TIME_PRESETS[selectedPreset];
      const tc = preset.totalMs === 0 ? null : { totalMs: preset.totalMs, incrementMs: preset.incMs };
      // Pass the prefs through verbatim — the Display toggles only exist
      // in 'preferences' mode now, so New Game's "start" inherits whatever
      // the user already had set globally.
      callbacks.onStart(tc, currentAnimationsEnabled, currentFourColorEnabled);
    };
    actions.appendChild(startBtn);

    const cancelBtn = document.createElement('button');
    cancelBtn.className = 'btn-cancel';
    cancelBtn.textContent = 'Cancel';
    cancelBtn.onclick = callbacks.onCancel;
    actions.appendChild(cancelBtn);
  } else {
    const closeBtn = document.createElement('button');
    closeBtn.className = 'btn-start-game';
    closeBtn.textContent = 'Done';
    closeBtn.onclick = callbacks.onCancel;
    actions.appendChild(closeBtn);
  }

  modal.appendChild(actions);
  backdrop.appendChild(modal);
  backdrop.onclick = (e) => {
    if (e.target === backdrop) callbacks.onCancel();
  };

  return backdrop;
}

/**
 * Per-seat starting-mulligan prompt overlay for local pass-and-play.
 * Floats above the live board (which renders normally underneath so
 * the player can see their actual hand) and forces a Keep / Mulligan
 * decision before the game proceeds. Used only for variants that
 * enable the starting-mulligan flow (today: category-registry); the
 * orchestrator already gates rendering on `getStartingMulliganPhase`,
 * so this helper does no variant check of its own.
 *
 * The two callbacks are wired straight to the LocalGameMode's
 * decision API — the overlay self-removes when re-render fires after
 * onChange propagates.
 */
export function renderStartingMulliganPrompt(opts: {
  seat: PlayerId;
  onKeep: () => void;
  onMulligan: () => void;
}): HTMLElement {
  const backdrop = document.createElement('div');
  backdrop.className = 'starting-mulligan-backdrop';

  const card = document.createElement('div');
  card.className = 'starting-mulligan-card';

  const heading = document.createElement('div');
  heading.className = 'starting-mulligan-heading';
  heading.textContent = `${opts.seat}: starting hand`;

  const body = document.createElement('div');
  body.className = 'starting-mulligan-body';
  body.textContent =
    "Keep this hand, or shuffle it back and redraw? You can only mulligan your starting hand once.";

  const btnRow = document.createElement('div');
  btnRow.className = 'starting-mulligan-btn-row';

  const keepBtn = document.createElement('button');
  keepBtn.type = 'button';
  keepBtn.className = 'starting-mulligan-keep';
  keepBtn.textContent = 'Keep hand';
  keepBtn.onclick = opts.onKeep;

  const mullBtn = document.createElement('button');
  mullBtn.type = 'button';
  mullBtn.className = 'starting-mulligan-mulligan';
  mullBtn.textContent = '↺ Mulligan';
  mullBtn.onclick = opts.onMulligan;

  btnRow.appendChild(keepBtn);
  btnRow.appendChild(mullBtn);

  card.appendChild(heading);
  card.appendChild(body);
  card.appendChild(btnRow);
  backdrop.appendChild(card);

  return backdrop;
}

export function renderTransitionScreen(
  nextPlayer: PlayerId,
  app: HTMLElement,
  onReady: () => void
): void {
  app.innerHTML = '';
  const screen = document.createElement('div');
  screen.className = 'transition-screen';

  const icon = document.createElement('div');
  icon.className = 'transition-icon';
  icon.textContent = '🔄';

  const msg = document.createElement('div');
  msg.className = 'transition-message';
  msg.textContent = `Pass device to ${nextPlayer}`;

  const sub = document.createElement('div');
  sub.className = 'transition-sub';
  sub.textContent = 'Don\'t peek at the opponent\'s hand!';

  const btn = document.createElement('button');
  btn.className = 'transition-ready-btn';
  btn.textContent = `I'm ${nextPlayer}, Ready`;
  btn.onclick = onReady;

  screen.appendChild(icon);
  screen.appendChild(msg);
  screen.appendChild(sub);
  screen.appendChild(btn);
  app.appendChild(screen);
}
