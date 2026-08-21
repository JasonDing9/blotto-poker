import type { PlayerId } from '../game/types.ts';
import type { ChatMessage, PlayerProfileView } from '../protocol/types.ts';
import { CHAT_TEXT_MAX_LEN } from '../protocol/types.ts';

/**
 * In-match chat panel.
 *
 * Design choices:
 *   - Always-mounted side panel (below the history on wide layouts; at the
 *     bottom of the stacked layout on narrow ones). Not a modal — players
 *     want to glance at chat without losing the board.
 *   - Collapsible header with an unread badge. Collapsed panels swallow
 *     incoming messages (we just increment the badge); unread resets to
 *     zero whenever the panel is visible AND scrolled to the bottom.
 *   - Auto-scroll to the latest message unless the user has scrolled up
 *     more than `AUTO_SCROLL_EPSILON_PX` — in that case a "↓ N new" chip
 *     appears and clicking it jumps to the tail.
 *
 * State ownership: the panel is rendered idempotently by the caller on
 * every `onChatChange`. We persist per-match view state (collapsed flag,
 * last-seen id) in a small module-level `chatUiState` map keyed by match
 * code so the panel survives full re-renders without losing scroll /
 * read state.
 */

const AUTO_SCROLL_EPSILON_PX = 24;

export interface ChatState {
  collapsed: boolean;
  /** Id of the most recent message the user has "seen" (i.e. was in view
   *  while the panel was open). Everything with `id > lastSeenId` counts
   *  toward the unread badge. */
  lastSeenId: number;
  /** Pending input text. Preserved across re-renders so a half-typed
   *  message doesn't vanish when the opponent plays a card. */
  draft: string;
  /** Set by the submit handler to request focus on the input element of
   *  the *next* render. The panel is fully rebuilt every time a chat
   *  broadcast arrives, so naive focus restoration would race against
   *  the unmount of the old input; this flag survives the rebuild. */
  pendingInputFocus: boolean;
}

const chatStates = new Map<string, ChatState>();

function getChatState(matchKey: string): ChatState {
  let s = chatStates.get(matchKey);
  if (!s) {
    s = { collapsed: false, lastSeenId: 0, draft: '', pendingInputFocus: false };
    chatStates.set(matchKey, s);
  }
  return s;
}

/** Drop per-match chat UI state (e.g. after Return-to-lobby). Safe to
 *  call redundantly. */
export function resetChatState(matchKey: string): void {
  chatStates.delete(matchKey);
}

export interface ChatPanelOpts {
  /** Key under which per-panel UI state is memoized. For online matches
   *  use the match code; for local mode this would be ignored because
   *  chat isn't rendered. */
  matchKey: string;
  messages: ReadonlyArray<ChatMessage>;
  /** Which seat the local player is — drives "me" vs "opponent" colour.
   *  `null` when the panel is shown pre-first-view (it isn't, but we
   *  guard anyway). */
  localSeat: PlayerId | null;
  /** Profile per seat for username + avatar. Falls back to "P1"/"P2"
   *  when null (guest). */
  playerProfiles: Record<PlayerId, PlayerProfileView | null>;
  /** True while the opponent socket is still absent. We disable the
   *  input (with a placeholder message) until both sides are present to
   *  avoid messages disappearing into the void. */
  opponentConnected: boolean;
  /** Send handler. Returns true if the message was actually dispatched
   *  (the mode may reject empty text before it hits the wire). */
  onSend: (text: string) => boolean;
}

export function renderChatPanel(opts: ChatPanelOpts): HTMLElement {
  injectStyles();
  const state = getChatState(opts.matchKey);

  const panel = document.createElement('div');
  panel.className = 'chat-panel' + (state.collapsed ? ' chat-panel--collapsed' : '');

  // --- Header ---
  const header = document.createElement('button');
  header.type = 'button';
  header.className = 'chat-panel__header';
  header.setAttribute('aria-expanded', String(!state.collapsed));
  const unread = countUnread(opts.messages, state.lastSeenId);

  const title = document.createElement('span');
  title.className = 'chat-panel__title';
  title.textContent = 'Chat';
  header.appendChild(title);

  // Only surface the unread badge when the panel is collapsed. With the
  // panel open the user can already see incoming messages flowing in
  // (auto-scroll keeps the latest in view), so a badge would be a
  // duplicate notification that requires a collapse-then-expand to
  // dismiss. We still maintain `lastSeenId` from `markAllSeen` paths
  // below so the badge stays accurate the moment the panel is collapsed.
  if (state.collapsed && unread > 0) {
    const badge = document.createElement('span');
    badge.className = 'chat-panel__badge';
    badge.textContent = unread > 99 ? '99+' : String(unread);
    header.appendChild(badge);
  }

  const chevron = document.createElement('span');
  chevron.className = 'chat-panel__chevron';
  chevron.textContent = state.collapsed ? '▸' : '▾';
  chevron.setAttribute('aria-hidden', 'true');
  header.appendChild(chevron);

  panel.appendChild(header);

  // --- Body (message list + input) ---
  const body = document.createElement('div');
  body.className = 'chat-panel__body';
  panel.appendChild(body);

  const list = document.createElement('div');
  list.className = 'chat-panel__list';
  list.setAttribute('role', 'log');
  list.setAttribute('aria-live', 'polite');
  body.appendChild(list);
  renderMessageList(list, opts);

  const jumpChip = document.createElement('button');
  jumpChip.type = 'button';
  jumpChip.className = 'chat-panel__jump';
  jumpChip.hidden = true;
  jumpChip.textContent = 'Jump to latest ↓';
  body.appendChild(jumpChip);

  const form = document.createElement('form');
  form.className = 'chat-panel__form';
  form.autocomplete = 'off';
  body.appendChild(form);

  const input = document.createElement('input');
  input.type = 'text';
  input.className = 'chat-panel__input';
  input.maxLength = CHAT_TEXT_MAX_LEN;
  input.value = state.draft;
  input.placeholder = opts.opponentConnected
    ? 'Say something…'
    : 'Waiting for opponent to connect…';
  input.disabled = !opts.opponentConnected;
  input.addEventListener('input', () => {
    state.draft = input.value;
  });
  form.appendChild(input);

  const sendBtn = document.createElement('button');
  sendBtn.type = 'submit';
  sendBtn.className = 'chat-panel__send';
  sendBtn.textContent = 'Send';
  sendBtn.disabled = !opts.opponentConnected;
  form.appendChild(sendBtn);

  form.addEventListener('submit', (e) => {
    e.preventDefault();
    const text = input.value;
    if (!text.trim()) return;
    const ok = opts.onSend(text);
    if (!ok) return;
    // Optimistically clear the input — the actual message will arrive
    // as a `chat-message` broadcast that appends to the list on the
    // next render. Rate-limit / validation failures come back through
    // the existing `error` ServerMsg path.
    input.value = '';
    state.draft = '';
    // The broadcast will rebuild this panel and unmount the input we
    // just submitted from. Carry the focus through that rebuild so the
    // user can fire off follow-up messages without re-clicking.
    state.pendingInputFocus = true;
  });

  // --- Collapse toggle ---
  header.addEventListener('click', () => {
    state.collapsed = !state.collapsed;
    panel.classList.toggle('chat-panel--collapsed', state.collapsed);
    chevron.textContent = state.collapsed ? '▸' : '▾';
    header.setAttribute('aria-expanded', String(!state.collapsed));
    if (!state.collapsed) {
      // Opening the panel: scroll to bottom and mark everything as seen.
      // Defer the scroll to the next frame so the un-hidden body has its
      // measurements settled.
      requestAnimationFrame(() => {
        list.scrollTop = list.scrollHeight;
        markAllSeen(opts.messages, state);
        // Re-render to clear the badge; parents own the panel's DOM
        // position so we dispatch a custom event they can listen to if
        // they want. For v1 we just strip the badge from the current
        // header in place — that matches what the next render will do.
        panel.querySelector('.chat-panel__badge')?.remove();
      });
    }
  });

  // --- Scroll behaviour ---
  // Initial scroll: when not collapsed, always start at the latest
  // message. Defer so the list has dimensions.
  if (!state.collapsed) {
    requestAnimationFrame(() => {
      list.scrollTop = list.scrollHeight;
      markAllSeen(opts.messages, state);
    });
  }

  // Restore focus that was carried over from the previous render's
  // submit. We do this after the panel is fully attached and the
  // refresh has settled — focusing too early can race with the
  // surrounding game-board re-render and lose the focus.
  if (state.pendingInputFocus && !state.collapsed && opts.opponentConnected) {
    state.pendingInputFocus = false;
    requestAnimationFrame(() => {
      // Re-query in case `input` has been reparented; document.activeElement
      // bookkeeping aside, the dom node we hold a reference to should
      // still be the live one because we just appended it above.
      input.focus();
    });
  } else if (state.pendingInputFocus) {
    // Couldn't focus this render (panel collapsed, or input disabled).
    // Drop the request rather than carry it forward indefinitely.
    state.pendingInputFocus = false;
  }

  list.addEventListener('scroll', () => {
    const atBottom =
      list.scrollHeight - list.scrollTop - list.clientHeight <=
      AUTO_SCROLL_EPSILON_PX;
    jumpChip.hidden = atBottom;
    if (atBottom) markAllSeen(opts.messages, state);
  });
  jumpChip.onclick = () => {
    list.scrollTop = list.scrollHeight;
    jumpChip.hidden = true;
    markAllSeen(opts.messages, state);
  };

  return panel;
}

function renderMessageList(
  list: HTMLElement,
  opts: Pick<ChatPanelOpts, 'messages' | 'localSeat' | 'playerProfiles'>,
): void {
  list.innerHTML = '';
  if (opts.messages.length === 0) {
    const empty = document.createElement('div');
    empty.className = 'chat-panel__empty';
    empty.textContent = 'No messages yet. Say hi!';
    list.appendChild(empty);
    return;
  }
  let lastDay: string | null = null;
  for (const msg of opts.messages) {
    const day = formatDay(msg.ts);
    if (day !== lastDay) {
      const sep = document.createElement('div');
      sep.className = 'chat-panel__day';
      sep.textContent = day;
      list.appendChild(sep);
      lastDay = day;
    }
    list.appendChild(renderMessageRow(msg, opts));
  }
}

function renderMessageRow(
  msg: ChatMessage,
  opts: Pick<ChatPanelOpts, 'localSeat' | 'playerProfiles'>,
): HTMLElement {
  const row = document.createElement('div');
  if (msg.seat === null) {
    row.className = 'chat-panel__row chat-panel__row--system';
    const text = document.createElement('span');
    text.className = 'chat-panel__system-text';
    text.textContent = msg.text;
    row.appendChild(text);
    return row;
  }
  const isMe = msg.seat === opts.localSeat;
  row.className =
    'chat-panel__row chat-panel__row--' + (isMe ? 'me' : 'them') +
    ' chat-panel__row--' + (msg.seat === 'P1' ? 'p1' : 'p2');

  const author = document.createElement('span');
  author.className = 'chat-panel__author';
  const profile = opts.playerProfiles[msg.seat];
  author.textContent = profile?.username ?? msg.seat;
  author.title = new Date(msg.ts).toLocaleTimeString();
  row.appendChild(author);

  const body = document.createElement('span');
  body.className = 'chat-panel__text';
  body.textContent = msg.text;
  row.appendChild(body);

  return row;
}

function countUnread(
  messages: ReadonlyArray<ChatMessage>,
  lastSeenId: number,
): number {
  let n = 0;
  for (const m of messages) {
    if (m.id > lastSeenId) n += 1;
  }
  return n;
}

function markAllSeen(messages: ReadonlyArray<ChatMessage>, state: ChatState): void {
  if (messages.length === 0) return;
  state.lastSeenId = Math.max(
    state.lastSeenId,
    messages[messages.length - 1].id,
  );
}

function formatDay(ts: number): string {
  const d = new Date(ts);
  const today = new Date();
  const sameDay =
    d.getFullYear() === today.getFullYear() &&
    d.getMonth() === today.getMonth() &&
    d.getDate() === today.getDate();
  if (sameDay) return 'Today';
  const yesterday = new Date();
  yesterday.setDate(today.getDate() - 1);
  const isYesterday =
    d.getFullYear() === yesterday.getFullYear() &&
    d.getMonth() === yesterday.getMonth() &&
    d.getDate() === yesterday.getDate();
  if (isYesterday) return 'Yesterday';
  return d.toLocaleDateString(undefined, {
    month: 'short',
    day: 'numeric',
  });
}

let stylesInjected = false;
function injectStyles() {
  if (stylesInjected) return;
  stylesInjected = true;
  const style = document.createElement('style');
  style.id = 'blotto-chat-styles';
  style.textContent = CSS;
  document.head.appendChild(style);
}

const CSS = `
.chat-panel {
  display: flex;
  flex-direction: column;
  width: 100%;
  max-width: 280px;
  border-radius: 16px;
  background: rgba(14, 20, 36, 0.75);
  border: 1px solid var(--border-subtle, rgba(255,255,255,0.08));
  overflow: hidden;
  min-height: 0;
}
.chat-panel__header {
  all: unset;
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 12px 14px;
  cursor: pointer;
  border-bottom: 1px solid var(--border-subtle, rgba(255,255,255,0.08));
  font-family: 'Playfair Display', Georgia, serif;
  font-size: 14px;
  font-weight: 700;
  color: var(--text-dim, #8a9bb0);
}
.chat-panel__header:hover { color: var(--text, #e8eaf1); }
.chat-panel__title { flex: 1 1 auto; min-width: 0; }
.chat-panel__badge {
  flex: 0 0 auto;
  padding: 1px 7px;
  background: var(--gold, #d4a74a);
  color: #1a1a2e;
  border-radius: 999px;
  font-family: 'DM Sans', system-ui, sans-serif;
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.02em;
}
.chat-panel__chevron {
  flex: 0 0 auto;
  font-size: 11px;
  color: rgba(232, 234, 241, 0.45);
}
.chat-panel--collapsed .chat-panel__header {
  border-bottom-color: transparent;
}
.chat-panel--collapsed .chat-panel__body {
  display: none;
}
.chat-panel__body {
  display: flex;
  flex-direction: column;
  min-height: 0;
  max-height: 320px;
}
.chat-panel__list {
  flex: 1 1 auto;
  min-height: 120px;
  max-height: 240px;
  overflow-y: auto;
  padding: 10px 12px;
  display: flex;
  flex-direction: column;
  gap: 6px;
  scrollbar-width: thin;
  scrollbar-color: rgba(255,255,255,0.12) transparent;
}
.chat-panel__list::-webkit-scrollbar { width: 6px; }
.chat-panel__list::-webkit-scrollbar-thumb {
  background: rgba(255,255,255,0.12);
  border-radius: 6px;
}
.chat-panel__empty {
  color: rgba(232, 234, 241, 0.45);
  font-size: 12px;
  font-style: italic;
  text-align: center;
  padding: 12px 0;
}
.chat-panel__day {
  align-self: center;
  font-size: 10px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: rgba(232, 234, 241, 0.35);
  margin: 6px 0 2px;
}
.chat-panel__row {
  display: flex;
  flex-direction: column;
  gap: 1px;
  line-height: 1.35;
  font-size: 13px;
  padding: 2px 0;
}
.chat-panel__row--system {
  align-self: center;
  flex-direction: row;
  gap: 6px;
  color: rgba(232, 234, 241, 0.4);
  font-size: 11px;
  font-style: italic;
  padding: 4px 0;
}
.chat-panel__row--me { align-items: flex-end; text-align: right; }
.chat-panel__row--them { align-items: flex-start; text-align: left; }
.chat-panel__author {
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: rgba(232, 234, 241, 0.5);
  cursor: help;
}
.chat-panel__row--p1 .chat-panel__author { color: var(--p1, #4ea1ff); }
.chat-panel__row--p2 .chat-panel__author { color: var(--p2, #ff8aa2); }
.chat-panel__text {
  display: inline-block;
  max-width: 100%;
  padding: 6px 10px;
  border-radius: 10px;
  background: rgba(255, 255, 255, 0.06);
  color: var(--text, #e8eaf1);
  word-break: break-word;
  overflow-wrap: anywhere;
}
.chat-panel__row--me .chat-panel__text {
  background: rgba(78, 161, 255, 0.18);
  border: 1px solid rgba(78, 161, 255, 0.24);
}
.chat-panel__row--them .chat-panel__text {
  background: rgba(255, 138, 162, 0.14);
  border: 1px solid rgba(255, 138, 162, 0.24);
}
.chat-panel__row--p2.chat-panel__row--me .chat-panel__text {
  background: rgba(255, 138, 162, 0.18);
  border-color: rgba(255, 138, 162, 0.28);
}
.chat-panel__row--p1.chat-panel__row--them .chat-panel__text {
  background: rgba(78, 161, 255, 0.14);
  border-color: rgba(78, 161, 255, 0.24);
}
.chat-panel__jump {
  align-self: center;
  margin: 4px 0;
  padding: 3px 10px;
  font-size: 11px;
  font-weight: 600;
  border: 1px solid rgba(212, 167, 74, 0.5);
  background: rgba(212, 167, 74, 0.18);
  color: var(--gold, #d4a74a);
  border-radius: 999px;
  cursor: pointer;
}
.chat-panel__form {
  display: flex;
  gap: 6px;
  padding: 10px 12px;
  border-top: 1px solid var(--border-subtle, rgba(255,255,255,0.08));
  background: rgba(10, 14, 24, 0.5);
}
.chat-panel__input {
  flex: 1 1 auto;
  min-width: 0;
  padding: 6px 10px;
  font: inherit;
  font-size: 13px;
  background: rgba(0, 0, 0, 0.25);
  border: 1px solid rgba(255, 255, 255, 0.1);
  border-radius: 8px;
  color: var(--text, #e8eaf1);
}
.chat-panel__input:focus {
  outline: none;
  border-color: rgba(212, 167, 74, 0.55);
  box-shadow: 0 0 0 2px rgba(212, 167, 74, 0.15);
}
.chat-panel__input:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}
.chat-panel__send {
  flex: 0 0 auto;
  padding: 6px 12px;
  font: inherit;
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: #1a1a2e;
  background: var(--gold, #d4a74a);
  border: 1px solid var(--gold, #d4a74a);
  border-radius: 8px;
  cursor: pointer;
  transition: background 0.15s, border-color 0.15s;
}
.chat-panel__send:hover:not(:disabled) {
  background: #e3bc66;
  border-color: #e3bc66;
}
.chat-panel__send:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}
`;
