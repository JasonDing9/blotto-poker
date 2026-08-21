import type { TimeControlConfig } from '../protocol/types.ts';
import type { BotDifficulty } from '../bot/types.ts';
import type { GameVariant } from '../game/types.ts';

/**
 * Dedicated config page for "Play vs Bot."
 *
 * Lichess and Chess.com both isolate computer-play behind its own page
 * rather than letting it compete with create/join controls — bot play is
 * a fundamentally different product (no opponent matchmaking, no rated
 * impact, instant start, optional mulligan / first-mover overrides).
 *
 * The config form serializes itself into the URL query so the resulting
 * `/play/bot/game?bot=easy&...` link is shareable and the back button
 * restores the previous form state.
 */
export function renderBotConfigPage(app: HTMLElement): void {
  injectBotConfigStyles();

  const params = new URLSearchParams(window.location.search);
  // Bot play is classic-only for now — the registry bots aren't strong enough
  // to ship, so we don't expose the variant choice here at all. AlphaBlotto
  // (the NN) is the default opponent so the marquee bot is front-and-centre.
  const initialDifficulty: BotDifficulty =
    parseDifficulty(params.get('difficulty')) ?? 'expert';
  const initialMulligan = params.get('mulligan') !== 'off';
  const initialFirst = parseFirst(params.get('first')) ?? 'random';

  app.innerHTML = '';

  const wrap = document.createElement('div');
  wrap.className = 'bot-config';
  wrap.innerHTML = `
    <div class="bot-config-topbar">
      <a href="/" class="bot-config-back" aria-label="Back to lobby">&larr; Back</a>
    </div>

    <div class="bot-config-card">
      <div class="bot-config-eyebrow">Solo practice</div>
      <h1 class="bot-config-title">Play vs Bot</h1>
      <p class="bot-config-subtitle">
        Single-player against an in-browser opponent. Nothing leaves your device.
      </p>

      <section class="bot-config-section">
        <h2 class="bot-config-section-title">Variant</h2>
        <div class="bot-config-variant" role="radiogroup" aria-label="Variant">
          <label class="bot-config-variant-pill bot-config-variant-pill--selected" data-value="classic">
            <input type="radio" name="bot-config-variant" value="classic" checked />
            <span>Classic</span>
          </label>
          <label class="bot-config-variant-pill bot-config-variant-pill--disabled" data-value="category-registry" aria-disabled="true">
            <input type="radio" name="bot-config-variant" value="category-registry" disabled />
            <span>Category Registry</span>
            <span class="bot-config-variant-badge">Coming soon</span>
          </label>
        </div>
        <div class="bot-config-variant-hint">
          Bot play is Classic only for now, the Category Registry bots aren’t ready yet.
        </div>
      </section>

      <section class="bot-config-section">
        <h2 class="bot-config-section-title">Difficulty</h2>
        <div class="bot-config-difficulty" role="radiogroup" aria-label="Difficulty">
          ${renderDifficultyCard('expert', 'AlphaBlotto', 'Neural network + tree search. The strongest opponent, trained via self-play.', initialDifficulty, { featured: true })}
          <div class="bot-config-difficulty-row">
            ${renderDifficultyCard('easy', 'Easy', 'Learning the game. Doesn\u2019t track played cards or claim aggressively.', initialDifficulty)}
            ${renderDifficultyCard('medium', 'Medium', 'Reasonable opponent. Tree search with ~0.8s of thinking per move.', initialDifficulty)}
            ${renderDifficultyCard('hard', 'Hard', 'Counts every visible card. Tree search with ~2.5s of thinking and full claim search.', initialDifficulty)}
          </div>
        </div>
      </section>

      <section class="bot-config-section">
        <h2 class="bot-config-section-title">Options</h2>

        <div class="bot-config-option">
          <label class="bot-config-option-label" for="bot-config-first">Who moves first</label>
          <select id="bot-config-first" class="bot-config-select">
            <option value="random"${initialFirst === 'random' ? ' selected' : ''}>Random (matches online)</option>
            <option value="human"${initialFirst === 'human' ? ' selected' : ''}>I move first</option>
            <option value="bot"${initialFirst === 'bot' ? ' selected' : ''}>Bot moves first</option>
          </select>
        </div>

        <div class="bot-config-option bot-config-option--checkbox">
          <label class="bot-config-checkbox-label">
            <input type="checkbox" id="bot-config-mulligan" ${initialMulligan ? 'checked' : ''} />
            <span class="bot-config-checkbox-text">
              <strong>Mulligan window</strong>
              <span class="bot-config-checkbox-hint">
                Look at your starting hand and choose whether to redeal once.
                Both decisions are simultaneous and hidden until you submit.
              </span>
            </span>
          </label>
        </div>
      </section>

      <div class="bot-config-actions">
        <button type="button" class="bot-config-start" data-action="start">
          Start game
        </button>
      </div>
    </div>
  `;

  app.appendChild(wrap);

  // Click anywhere on a difficulty card flips its hidden radio so users
  // don't have to hit the small native control. We listen at the group
  // level for both keyboard (radio change) and pointer events.
  const diffGroup = wrap.querySelector<HTMLElement>('.bot-config-difficulty')!;
  diffGroup.addEventListener('click', (e) => {
    const card = (e.target as HTMLElement).closest<HTMLElement>('.bot-config-diff-card');
    if (!card) return;
    if (card.classList.contains('bot-config-diff-card--disabled')) return;
    const value = card.dataset.value;
    if (!value) return;
    const input = card.querySelector<HTMLInputElement>('input[type="radio"]');
    if (input) input.checked = true;
    diffGroup
      .querySelectorAll('.bot-config-diff-card')
      .forEach((c) => c.classList.toggle('bot-config-diff-card--selected', c === card));
  });

  const startBtn = wrap.querySelector<HTMLButtonElement>('[data-action="start"]')!;
  startBtn.addEventListener('click', () => {
    const difficulty = readSelectedDifficulty(diffGroup) ?? initialDifficulty;
    const first = (wrap.querySelector('#bot-config-first') as HTMLSelectElement)
      .value as 'random' | 'human' | 'bot';
    const mulligan = (wrap.querySelector('#bot-config-mulligan') as HTMLInputElement)
      .checked;

    const url = new URLSearchParams();
    url.set('bot', difficulty);
    if (!mulligan) url.set('mulligan', 'off');
    if (first !== 'random') url.set('first', first);
    window.location.assign(`/play/bot/game?${url.toString()}`);
  });
}

function renderDifficultyCard(
  value: BotDifficulty,
  label: string,
  description: string,
  initial: BotDifficulty,
  opts: { featured?: boolean } = {},
): string {
  const checked = value === initial;
  const classes = [
    'bot-config-diff-card',
    opts.featured ? 'bot-config-diff-card--featured' : '',
    checked ? 'bot-config-diff-card--selected' : '',
  ]
    .filter(Boolean)
    .join(' ');
  return `
    <label class="${classes}" data-value="${value}">
      <input type="radio" name="bot-config-difficulty" value="${value}" ${checked ? 'checked' : ''} />
      <div class="bot-config-diff-label">${label}</div>
      <div class="bot-config-diff-desc">${description}</div>
    </label>
  `;
}

function readSelectedDifficulty(group: HTMLElement): BotDifficulty | null {
  const checked = group.querySelector<HTMLInputElement>(
    'input[type="radio"]:checked',
  );
  if (!checked) return null;
  return parseDifficulty(checked.value);
}

function parseDifficulty(value: string | null): BotDifficulty | null {
  if (value === 'easy' || value === 'medium' || value === 'hard' || value === 'expert') return value;
  return null;
}

function parseFirst(value: string | null): 'random' | 'human' | 'bot' | null {
  if (value === 'random' || value === 'human' || value === 'bot') return value;
  return null;
}

/** Resolves the URL query into the actual values BotGameMode needs. Used
 *  by main.ts when booting `/play/bot/game?bot=...`. */
export function parseBotPlayParams(params: URLSearchParams): {
  difficulty: BotDifficulty;
  timeControl: TimeControlConfig;
  mulligan: boolean;
  first: 'random' | 'human' | 'bot';
  variant: GameVariant;
} {
  // Bot play is classic-only and always untimed for now; stale bookmarks
  // carrying `?variant=` or `?tc=` are ignored.
  const difficulty = parseDifficulty(params.get('bot')) ?? 'expert';
  const timeControl: TimeControlConfig = null;
  const mulligan = params.get('mulligan') !== 'off';
  const first = parseFirst(params.get('first')) ?? 'random';
  return { difficulty, timeControl, mulligan, first, variant: 'classic' };
}

let stylesInjected = false;
function injectBotConfigStyles(): void {
  if (stylesInjected) return;
  stylesInjected = true;
  const style = document.createElement('style');
  style.textContent = `
.bot-config {
  max-width: 640px;
  margin: 32px auto;
  padding: 0 16px;
  color: var(--text, #e6ecf3);
}
.bot-config-topbar {
  margin-bottom: 16px;
}
.bot-config-back {
  color: var(--text-dim, #8a9bb0);
  text-decoration: none;
  font-size: 14px;
  font-weight: 600;
}
.bot-config-back:hover { color: var(--text, #e6ecf3); }

.bot-config-card {
  background: var(--surface, rgba(255,255,255,0.04));
  border: 1px solid var(--border-subtle, rgba(255,255,255,0.08));
  border-radius: 14px;
  padding: 28px;
}
.bot-config-eyebrow {
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--text-dim, #8a9bb0);
  margin-bottom: 6px;
}
.bot-config-title {
  font-size: 28px;
  font-weight: 700;
  margin: 0 0 6px;
}
.bot-config-subtitle {
  margin: 0 0 24px;
  color: var(--text-dim, #8a9bb0);
  font-size: 14px;
}
.bot-config-section { margin-top: 24px; }
.bot-config-section:first-of-type { margin-top: 0; }
.bot-config-section-title {
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--text-dim, #8a9bb0);
  margin: 0 0 10px;
}

.bot-config-difficulty {
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.bot-config-difficulty-row {
  display: grid;
  grid-template-columns: 1fr;
  gap: 10px;
}
@media (min-width: 540px) {
  .bot-config-difficulty-row { grid-template-columns: 1fr 1fr 1fr; }
}
.bot-config-diff-card {
  position: relative;
  display: block;
  padding: 14px;
  border: 1px solid var(--border-subtle, rgba(255,255,255,0.1));
  border-radius: 10px;
  background: rgba(0,0,0,0.18);
  cursor: pointer;
  transition: border-color 0.15s, background 0.15s, transform 0.05s;
}
/* Featured (AlphaBlotto) card: full-width hero above the rest, accented so
   the marquee NN bot reads as the headline option. */
.bot-config-diff-card--featured {
  background: linear-gradient(140deg, rgba(108,182,255,0.14) 0%, rgba(108,182,255,0.04) 100%);
  border-color: rgba(108,182,255,0.4);
}
.bot-config-diff-card--featured .bot-config-diff-label { font-size: 18px; }
.bot-config-diff-card:hover {
  border-color: rgba(255,255,255,0.22);
  background: rgba(0,0,0,0.28);
}
.bot-config-diff-card--selected {
  border-color: var(--accent, #6cb6ff);
  background: rgba(108,182,255,0.10);
}
.bot-config-diff-card--disabled {
  cursor: not-allowed;
  opacity: 0.45;
}
.bot-config-diff-card--disabled:hover {
  border-color: var(--border-subtle, rgba(255,255,255,0.1));
  background: rgba(0,0,0,0.18);
}
.bot-config-diff-card input[type="radio"] {
  position: absolute;
  opacity: 0;
  pointer-events: none;
}
.bot-config-diff-badge {
  display: inline-block;
  margin-left: 8px;
  padding: 1px 6px;
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: var(--text-dim, #8a9bb0);
  background: rgba(255,255,255,0.06);
  border: 1px solid var(--border-subtle, rgba(255,255,255,0.1));
  border-radius: 4px;
  vertical-align: middle;
}
.bot-config-diff-badge[hidden] { display: none; }

.bot-config-variant {
  display: inline-flex;
  gap: 0;
  border: 1px solid var(--border-subtle, rgba(255,255,255,0.12));
  border-radius: 8px;
  padding: 3px;
  background: rgba(0,0,0,0.25);
}
.bot-config-variant-pill {
  position: relative;
  padding: 6px 14px;
  font-size: 13px;
  font-weight: 600;
  color: var(--text-dim, #8a9bb0);
  border-radius: 5px;
  cursor: pointer;
  transition: color 0.12s, background 0.12s;
}
.bot-config-variant-pill input[type="radio"] {
  position: absolute;
  opacity: 0;
  pointer-events: none;
}
.bot-config-variant-pill:hover { color: var(--text, #e6ecf3); }
.bot-config-variant-pill--selected {
  background: var(--accent, #6cb6ff);
  color: #0c1320;
}
.bot-config-variant-pill--selected:hover { color: #0c1320; }
.bot-config-variant-pill--disabled {
  opacity: 0.5;
  cursor: not-allowed;
}
.bot-config-variant-pill--disabled:hover { color: var(--text-dim, #8a9bb0); }
.bot-config-variant-badge {
  margin-left: 6px;
  padding: 1px 6px;
  font-size: 9.5px;
  font-weight: 700;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: var(--text-dim, #8a9bb0);
  background: rgba(255,255,255,0.08);
  border: 1px solid var(--border-subtle, rgba(255,255,255,0.12));
  border-radius: 4px;
  vertical-align: middle;
}
.bot-config-variant-hint {
  margin-top: 8px;
  font-size: 12px;
  color: var(--text-dim, #8a9bb0);
  line-height: 1.45;
}
.bot-config-diff-label {
  font-size: 16px;
  font-weight: 700;
  margin-bottom: 4px;
}
.bot-config-diff-desc {
  font-size: 12px;
  color: var(--text-dim, #8a9bb0);
  line-height: 1.45;
}

.bot-config-option { margin-bottom: 14px; }
.bot-config-option:last-child { margin-bottom: 0; }
.bot-config-option-label {
  display: block;
  font-size: 13px;
  font-weight: 600;
  margin-bottom: 4px;
}
.bot-config-option-hint {
  margin-top: 4px;
  font-size: 12px;
  color: var(--text-dim, #8a9bb0);
}
.bot-config-select {
  width: 100%;
  font-size: 14px;
  padding: 8px 28px 8px 12px;
  background-color: rgba(0,0,0,0.25);
  background-image: linear-gradient(45deg, transparent 50%, var(--text-dim, #8a9bb0) 50%),
    linear-gradient(135deg, var(--text-dim, #8a9bb0) 50%, transparent 50%);
  background-position: calc(100% - 14px) 50%, calc(100% - 9px) 50%;
  background-size: 5px 5px;
  background-repeat: no-repeat;
  border: 1px solid var(--border-subtle, rgba(255,255,255,0.12));
  border-radius: 6px;
  color: inherit;
  appearance: none;
  -webkit-appearance: none;
}

.bot-config-option--checkbox {
  border-top: 1px solid var(--border-subtle, rgba(255,255,255,0.06));
  padding-top: 14px;
  margin-top: 4px;
}
.bot-config-checkbox-label {
  display: flex;
  gap: 10px;
  align-items: flex-start;
  cursor: pointer;
}
.bot-config-checkbox-label input[type="checkbox"] {
  margin-top: 3px;
  flex-shrink: 0;
}
.bot-config-checkbox-text { display: block; }
.bot-config-checkbox-text strong {
  display: block;
  font-size: 14px;
  font-weight: 600;
  margin-bottom: 2px;
}
.bot-config-checkbox-hint {
  display: block;
  font-size: 12px;
  color: var(--text-dim, #8a9bb0);
  line-height: 1.45;
}

.bot-config-actions {
  margin-top: 28px;
  display: flex;
  justify-content: flex-end;
}
.bot-config-start {
  font: inherit;
  font-size: 15px;
  font-weight: 700;
  padding: 12px 24px;
  border: 0;
  border-radius: 8px;
  background: var(--accent, #6cb6ff);
  color: #0c1320;
  cursor: pointer;
  transition: opacity 0.15s, transform 0.05s;
}
.bot-config-start:hover { opacity: 0.92; }
.bot-config-start:active { transform: translateY(1px); }
`;
  document.head.appendChild(style);
}
