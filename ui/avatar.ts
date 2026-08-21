/**
 * Deterministic, image-free avatars: a card suit on a per-user color.
 *
 * By default both the suit and the color are derived from a stable seed (the
 * user id), so an account always shows the same token in the header, profile,
 * lobby, and in-game player bar, with no uploads, hosting, or licensing.
 * Users can override the default by picking a suit + color in Settings; the
 * choice is stored as a `gen:<suit>:<color>` spec (see `avatarSpec`) in the
 * account's `avatarUrl` field and resolved by {@link resolveAvatar}.
 *
 * Suits are Unicode glyphs with a trailing U+FE0E (text presentation selector)
 * so ♥/♦ render as flat text, not color emoji, and all four look uniform.
 */

// Trailing ︎ forces text (non-emoji) presentation across platforms.
export const SUIT_GLYPHS = ['♠︎', '♥︎', '♦︎', '♣︎']; // ♠ ♥ ♦ ♣

// Curated so a white glyph reads clearly on the app's dark navy theme.
export const AVATAR_BGS = [
  '#c9503e', // red
  '#e0872f', // orange
  '#b8902f', // gold
  '#3f8f5a', // green
  '#2fa39b', // teal
  '#3b82c4', // blue
  '#8b5cc4', // purple
  '#c74f8a', // pink
  '#2b3244', // charcoal (a border is added at render so it reads on the dark theme)
];

/** Steel graphite reserved for bot avatars, so a bot token reads as "the
 *  machine" and never collides with a human's colorful pick. Bots pass a
 *  `bot:<glyph>` spec (see resolveAvatar); AlphaBlotto uses "α", the heuristic
 *  bots use their difficulty initial. */
const BOT_BG = '#3b4457';

/** Background colors dark enough to blend into the app chrome, so avatars
 *  using them get a subtle ring to stay visible. */
const BORDERED_BGS = new Set(['#2b3244', BOT_BG]);

/** Whether an avatar background needs a ring to read against the dark UI. */
export function avatarNeedsBorder(bg: string): boolean {
  return BORDERED_BGS.has(bg);
}

/** FNV-1a string hash → unsigned 32-bit int. Stable across runs/machines. */
function hashSeed(seed: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < seed.length; i++) {
    h ^= seed.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

export interface GeneratedAvatar {
  suit: string;
  bg: string;
}

/** The default (hash-derived) avatar for a seed, typically the user id. */
export function generatedAvatar(seed: string): GeneratedAvatar {
  const h = hashSeed(seed || '?');
  return {
    suit: SUIT_GLYPHS[h % SUIT_GLYPHS.length],
    // Higher bits for the color so suit and color aren't correlated.
    bg: AVATAR_BGS[(h >>> 4) % AVATAR_BGS.length],
  };
}

/** Encode a chosen (suit, color) as the stored spec string. */
export function avatarSpec(suitIndex: number, colorIndex: number): string {
  return `gen:${suitIndex}:${colorIndex}`;
}

/** Parse a stored spec back to indices, or null if it isn't a valid spec. */
export function parseAvatarSpec(
  spec: string | null | undefined,
): { suitIndex: number; colorIndex: number } | null {
  if (!spec) return null;
  const m = /^gen:(\d{1,2}):(\d{1,2})$/.exec(spec);
  if (!m) return null;
  const suitIndex = Number(m[1]);
  const colorIndex = Number(m[2]);
  if (suitIndex >= SUIT_GLYPHS.length || colorIndex >= AVATAR_BGS.length) {
    return null;
  }
  return { suitIndex, colorIndex };
}

/** Resolve the (suit, color) indices to show: the user's chosen spec if
 *  valid, else the deterministic default derived from the seed. Used by the
 *  Settings picker to highlight the current selection. */
/** Bot avatars: a `bot:<glyph>` spec renders the glyph on the reserved bot
 *  graphite (e.g. `bot:α` for AlphaBlotto, `bot:H` for the Hard bot). */
export function parseBotAvatar(spec: string | null | undefined): GeneratedAvatar | null {
  if (typeof spec === 'string' && spec.startsWith('bot:')) {
    return { suit: spec.slice(4) || '♠', bg: BOT_BG };
  }
  return null;
}

export function resolveAvatarIndices(
  seed: string,
  spec: string | null | undefined,
): { suitIndex: number; colorIndex: number } {
  const parsed = parseAvatarSpec(spec);
  if (parsed) return parsed;
  const h = hashSeed(seed || '?');
  return {
    suitIndex: h % SUIT_GLYPHS.length,
    colorIndex: (h >>> 4) % AVATAR_BGS.length,
  };
}

/** Resolve the avatar to show: the user's chosen spec if valid, else the
 *  deterministic default derived from the seed. */
export function resolveAvatar(
  seed: string,
  spec: string | null | undefined,
): GeneratedAvatar {
  const bot = parseBotAvatar(spec);
  if (bot) return bot;
  const { suitIndex, colorIndex } = resolveAvatarIndices(seed, spec);
  return { suit: SUIT_GLYPHS[suitIndex], bg: AVATAR_BGS[colorIndex] };
}

/** Canonical `gen:<suit>:<color>` spec for whatever {@link resolveAvatar}
 *  would show for (seed, spec). Lets a caller reproduce a user's exact avatar
 *  under a different seed (e.g. a synthetic seat id) so it stays consistent
 *  with the header/profile. */
export function avatarSpecFor(seed: string, spec: string | null | undefined): string {
  const { suitIndex, colorIndex } = resolveAvatarIndices(seed, spec);
  return avatarSpec(suitIndex, colorIndex);
}

/** Inline CSS (`background`, `color`, and a ring for dark backgrounds) for a
 *  resolved avatar, for use in HTML template strings. */
export function avatarInlineStyle(av: GeneratedAvatar): string {
  const border = avatarNeedsBorder(av.bg)
    ? 'border:1px solid rgba(255,255,255,0.35);'
    : '';
  return `background:${av.bg};color:#ffffff;${border}`;
}

/** Style an existing round avatar element as the resolved suit token. The
 *  element's own CSS handles size, shape, and centering. */
export function applyAvatar(
  el: HTMLElement,
  seed: string,
  spec?: string | null,
): void {
  const { suit, bg } = resolveAvatar(seed, spec);
  el.textContent = suit;
  el.style.background = bg;
  el.style.color = '#ffffff';
  el.style.border = avatarNeedsBorder(bg) ? '1px solid rgba(255,255,255,0.35)' : '';
}
