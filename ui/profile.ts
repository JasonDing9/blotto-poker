/**
 * Profile page (`/u/:username`). Renders the server's `/api/users/:username`
 * payload: player card with rating, recent-match table, and a small
 * breadcrumb back to the lobby.
 *
 * Fully static from the client's point of view — no WebSockets, no live
 * updates. Reloading picks up any newly-finished matches.
 *
 * If the viewer is the profile owner, an "Edit" affordance next to the
 * username opens a modal that talks to `POST /api/users/me/username`.
 */

import { getCurrentUser, type AuthUserDto } from './auth-client.ts';
import { resolveAvatar, avatarInlineStyle } from './avatar.ts';

export interface ProfilePayload {
  user: {
    id: string;
    username: string;
    avatarUrl: string | null;
    createdAt: number;
  };
  ratings: Record<
    'classic' | 'category-registry',
    {
      rating: number;
      rd: number;
      volatility: number;
      gamesPlayed: number;
      lastPlayedAt: number | null;
    } | null
  >;
  matches: Array<{
    id: string;
    code: string;
    winnerSeat: 'P1' | 'P2' | 'Draw' | null;
    resultKind: 'regulation' | 'timeout' | 'resign' | 'adjudicated';
    rated: boolean;
    variant: 'classic' | 'category-registry';
    startedAt: number;
    endedAt: number;
    opponentUsername: string | null;
    opponentId: string | null;
    viewerSeat: 'P1' | 'P2';
    viewerResult: 'win' | 'loss' | 'draw';
  }>;
}

export async function renderProfilePage(app: HTMLElement, username: string): Promise<void> {
  injectProfileStyles();
  app.innerHTML = '';
  const wrap = document.createElement('div');
  wrap.className = 'profile';
  wrap.innerHTML = `
    <a class="profile-back" href="/">← Back to lobby</a>
    <div class="profile-body" data-role="body">
      <div class="profile-loading">Loading profile…</div>
    </div>
  `;
  app.appendChild(wrap);

  // Fire profile fetch + the viewer's `/api/me` lookup in parallel; the
  // viewer check is what tells us whether to show the "Edit" button on the
  // username (only the owner sees it).
  const [profileRes, viewer] = await Promise.all([
    fetch(`/api/users/${encodeURIComponent(username)}`).catch(() => null),
    getCurrentUser(),
  ]);

  if (!profileRes) {
    renderError(wrap, 'Could not reach the server.');
    return;
  }
  if (profileRes.status === 404) {
    renderNotFound(wrap, username);
    return;
  }
  if (!profileRes.ok) {
    renderError(wrap, `Server returned HTTP ${profileRes.status}`);
    return;
  }

  let payload: ProfilePayload;
  try {
    payload = (await profileRes.json()) as ProfilePayload;
  } catch (err) {
    renderError(wrap, err instanceof Error ? err.message : String(err));
    return;
  }

  renderProfile(wrap, payload, viewer);
}

function renderProfile(
  wrap: HTMLElement,
  data: ProfilePayload,
  viewer: AuthUserDto | null,
): void {
  const body = wrap.querySelector<HTMLElement>('[data-role="body"]');
  if (!body) return;

  // One rating per variant, shown side by side. Provisional once RD > 110 —
  // Glicko's "still settling" threshold, matching the in-game player bar.
  const ratingBlock = (
    label: string,
    r: ProfilePayload['ratings']['classic'],
  ): string => {
    if (!r) {
      return `<div class="profile-rating profile-rating--unrated">
                <span class="profile-rating-value">Unrated</span>
                <span class="profile-rating-label">${label}</span>
              </div>`;
    }
    const provisional = r.rd > 110;
    const provMark = provisional
      ? `<span class="profile-rating-prov" title="Provisional, this rating is still settling. It firms up (and the ? disappears) after a handful of rated games.">?</span>`
      : '';
    return `<div class="profile-rating">
              <span class="profile-rating-value">${Math.round(r.rating)}${provMark}</span>
              <span class="profile-rating-label">${label} · ${r.gamesPlayed} games</span>
            </div>`;
  };
  const ratingNode = `<div class="profile-ratings">
      ${ratingBlock('Classic', data.ratings.classic)}
      ${ratingBlock('Category Registry', data.ratings['category-registry'])}
    </div>`;

  const winCount = data.matches.filter((m) => m.viewerResult === 'win').length;
  const lossCount = data.matches.filter((m) => m.viewerResult === 'loss').length;
  const drawCount = data.matches.filter((m) => m.viewerResult === 'draw').length;

  const matchRows = data.matches.length
    ? data.matches
        .map((m) => matchRowHtml(m))
        .join('')
    : `<tr><td colspan="6" class="profile-matches-empty">No matches played yet.</td></tr>`;

  const isOwner = viewer !== null && viewer.id === data.user.id;
  // The profile is the public view; account edits (username, avatar, sign-in)
  // live in Settings. Owners get a link there rather than an inline editor.
  const ownerActions = isOwner
    ? `<a class="profile-action" href="/settings" style="text-decoration:none">Edit in settings</a>`
    : '';

  body.innerHTML = `
    <header class="profile-header">
      <div class="profile-avatar" aria-hidden="true" style="${avatarInlineStyle(resolveAvatar(data.user.id, data.user.avatarUrl))}">${resolveAvatar(data.user.id, data.user.avatarUrl).suit}</div>
      <div class="profile-identity">
        <h1 class="profile-username">${escapeHtml(data.user.username)}</h1>
        <div class="profile-meta">
          Joined ${formatDate(data.user.createdAt)}
        </div>
        ${ownerActions ? `<div class="profile-actions">${ownerActions}</div>` : ''}
      </div>
      ${ratingNode}
    </header>

    <section class="profile-summary">
      <div class="profile-stat">
        <span class="profile-stat-value profile-stat-value--win">${winCount}</span>
        <span class="profile-stat-label">W</span>
      </div>
      <div class="profile-stat">
        <span class="profile-stat-value profile-stat-value--loss">${lossCount}</span>
        <span class="profile-stat-label">L</span>
      </div>
      <div class="profile-stat">
        <span class="profile-stat-value profile-stat-value--draw">${drawCount}</span>
        <span class="profile-stat-label">D</span>
      </div>
    </section>

    <section class="profile-matches">
      <h2 class="profile-matches-title">Recent matches</h2>
      <table class="profile-matches-table">
        <thead>
          <tr>
            <th>Result</th>
            <th>Opponent</th>
            <th>Variant</th>
            <th>Kind</th>
            <th>Ended</th>
            <th></th>
          </tr>
        </thead>
        <tbody>
          ${matchRows}
        </tbody>
      </table>
    </section>
  `;

}

function matchRowHtml(m: ProfilePayload['matches'][number]): string {
  const resultClass = `profile-match-result--${m.viewerResult}`;
  const resultLabel =
    m.viewerResult === 'win' ? 'Win' : m.viewerResult === 'loss' ? 'Loss' : 'Draw';
  const opp = m.opponentUsername
    ? `<a href="/u/${encodeURIComponent(m.opponentUsername)}" class="profile-match-opponent">${escapeHtml(m.opponentUsername)}</a>`
    : `<span class="profile-match-opponent profile-match-opponent--guest">Guest</span>`;
  const ratedBadge = m.rated
    ? '<span class="profile-match-badge profile-match-badge--rated">Rated</span>'
    : '<span class="profile-match-badge">Casual</span>';
  const variantBadge =
    m.variant === 'category-registry'
      ? '<span class="profile-match-variant profile-match-variant--registry">Registry</span>'
      : '<span class="profile-match-variant profile-match-variant--classic">Classic</span>';
  // Replay link is per-row so middle-click / new-tab work without any
  // JS routing. The viewer at `/replay/:id` is a public read-only page,
  // mirroring the chess.com / lichess pattern of shareable game pages.
  const replayLink = `<a href="/replay/${encodeURIComponent(m.id)}" class="profile-match-replay" title="Watch this match">Replay</a>`;
  return `
    <tr>
      <td class="profile-match-result ${resultClass}">${resultLabel}</td>
      <td>${opp}</td>
      <td>${variantBadge}</td>
      <td>${humanKind(m.resultKind)} ${ratedBadge}</td>
      <td class="profile-match-ended">${formatRelative(m.endedAt)}</td>
      <td class="profile-match-actions">${replayLink}</td>
    </tr>
  `;
}

function humanKind(kind: ProfilePayload['matches'][number]['resultKind']): string {
  switch (kind) {
    case 'regulation':
      return 'Standard';
    case 'timeout':
      return 'Timeout';
    case 'resign':
      return 'Resign';
    case 'adjudicated':
      return 'Adjudicated';
  }
}

function renderNotFound(wrap: HTMLElement, username: string): void {
  const body = wrap.querySelector<HTMLElement>('[data-role="body"]');
  if (!body) return;
  body.innerHTML = `
    <div class="profile-empty">
      <h2>No one here by that name</h2>
      <p>We couldn't find a user called "${escapeHtml(username)}". Check the spelling or head back to the lobby.</p>
    </div>
  `;
}

function renderError(wrap: HTMLElement, msg: string): void {
  const body = wrap.querySelector<HTMLElement>('[data-role="body"]');
  if (!body) return;
  body.innerHTML = `
    <div class="profile-empty">
      <h2>Couldn't load this profile</h2>
      <p>${escapeHtml(msg)}</p>
    </div>
  `;
}

function formatDate(ms: number): string {
  return new Date(ms).toLocaleDateString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
  });
}

function formatRelative(ms: number): string {
  const diff = Date.now() - ms;
  const m = Math.floor(diff / 60_000);
  if (m < 1) return 'just now';
  if (m < 60) return `${m}m ago`;
  const h = Math.floor(m / 60);
  if (h < 24) return `${h}h ago`;
  const d = Math.floor(h / 24);
  if (d < 30) return `${d}d ago`;
  return formatDate(ms);
}

function escapeHtml(s: string): string {
  return s.replace(/[&<>"']/g, (ch) => {
    switch (ch) {
      case '&': return '&amp;';
      case '<': return '&lt;';
      case '>': return '&gt;';
      case '"': return '&quot;';
      case "'": return '&#39;';
      default: return ch;
    }
  });
}

let profileStylesInjected = false;
function injectProfileStyles() {
  if (profileStylesInjected) return;
  profileStylesInjected = true;
  const style = document.createElement('style');
  style.id = 'blotto-profile-styles';
  style.textContent = PROFILE_CSS;
  document.head.appendChild(style);
}

const PROFILE_CSS = `
.profile {
  max-width: 720px;
  margin: 24px auto;
  padding: 0 16px 60px;
  color: var(--text, #e8e6e3);
}
.profile-back {
  display: inline-block;
  margin-bottom: 18px;
  font-size: 13px;
  color: var(--text-dim, #8a9bb0);
  text-decoration: none;
  letter-spacing: 0.02em;
  transition: color 0.15s;
}
.profile-back:hover { color: var(--gold, #d4a74a); }
.profile-loading {
  padding: 40px;
  text-align: center;
  color: var(--text-dim, #8a9bb0);
}
.profile-empty {
  background: linear-gradient(165deg, #131c34 0%, #0d1426 100%);
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  border-radius: 12px;
  padding: 32px;
  text-align: center;
}
.profile-empty h2 {
  margin: 0 0 10px;
  font-family: 'Playfair Display', serif;
  font-weight: 700;
  font-size: 22px;
}
.profile-empty p { margin: 0; color: var(--text-dim, #8a9bb0); }

.profile-header {
  display: grid;
  grid-template-columns: auto 1fr auto;
  gap: 18px;
  align-items: center;
  background: linear-gradient(165deg, #131c34 0%, #0d1426 100%);
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  border-radius: 14px;
  padding: 22px;
}
.profile-avatar {
  width: 56px;
  height: 56px;
  border-radius: 50%;
  background: var(--gold, #d4a74a);
  color: #1a1208;
  font-weight: 700;
  font-size: 24px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}
.profile-identity { min-width: 0; }
.profile-username {
  margin: 0 0 4px;
  font-family: 'Playfair Display', serif;
  font-weight: 700;
  font-size: 26px;
  letter-spacing: 0.01em;
}
.profile-meta {
  font-size: 12px;
  color: var(--text-dim, #8a9bb0);
  letter-spacing: 0.04em;
}
.profile-ratings {
  display: flex;
  gap: 20px;
  align-items: flex-start;
}
.profile-rating {
  display: flex;
  flex-direction: column;
  align-items: flex-end;
  min-width: 110px;
}
.profile-rating-value {
  font-family: 'Playfair Display', serif;
  font-size: 28px;
  font-weight: 700;
  color: var(--gold, #d4a74a);
}
.profile-rating-label {
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--text-dim, #8a9bb0);
}
.profile-rating--unrated {
  color: var(--text-dim, #8a9bb0);
  font-size: 13px;
  letter-spacing: 0.04em;
}

.profile-summary {
  margin-top: 16px;
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 12px;
}
.profile-stat {
  background: rgba(255,255,255,0.04);
  border: 1px solid var(--border-subtle, rgba(255,255,255,0.08));
  border-radius: 12px;
  padding: 14px;
  text-align: center;
}
.profile-stat-value {
  display: block;
  font-family: 'Playfair Display', serif;
  font-size: 26px;
  font-weight: 700;
}
.profile-stat-value--win { color: #6fdc8c; }
.profile-stat-value--loss { color: #ff8a7a; }
.profile-stat-value--draw { color: var(--text-dim, #8a9bb0); }
.profile-stat-label {
  display: block;
  margin-top: 2px;
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  color: var(--text-dim, #8a9bb0);
}

.profile-matches {
  margin-top: 28px;
}
.profile-matches-title {
  font-family: 'Playfair Display', serif;
  font-size: 18px;
  font-weight: 700;
  margin: 0 0 10px;
}
.profile-matches-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}
.profile-matches-table th,
.profile-matches-table td {
  padding: 10px 8px;
  text-align: left;
  border-bottom: 1px solid var(--border-subtle, rgba(255,255,255,0.06));
}
.profile-matches-table th {
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--text-dim, #8a9bb0);
  font-weight: 600;
}
.profile-match-result { font-weight: 700; }
.profile-match-result--win { color: #6fdc8c; }
.profile-match-result--loss { color: #ff8a7a; }
.profile-match-result--draw { color: var(--text-dim, #8a9bb0); }
.profile-match-opponent {
  color: var(--text, #e8e6e3);
  text-decoration: none;
  font-weight: 600;
}
.profile-match-opponent:hover { color: var(--gold, #d4a74a); }
.profile-match-opponent--guest { color: var(--text-dim, #8a9bb0); font-weight: 400; font-style: italic; }
.profile-match-ended { color: var(--text-dim, #8a9bb0); }
.profile-match-badge {
  display: inline-block;
  font-size: 10px;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  padding: 2px 6px;
  margin-left: 6px;
  border-radius: 999px;
  border: 1px solid var(--border-subtle, rgba(255,255,255,0.08));
  color: var(--text-dim, #8a9bb0);
}
.profile-match-badge--rated {
  color: var(--gold, #d4a74a);
  border-color: rgba(212,167,74,0.4);
}
.profile-match-variant {
  display: inline-block;
  font-size: 10px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  font-weight: 700;
  padding: 2px 7px;
  border-radius: 999px;
  border: 1px solid transparent;
  white-space: nowrap;
}
.profile-match-variant--classic {
  background: rgba(110, 168, 255, 0.12);
  border-color: rgba(110, 168, 255, 0.35);
  color: #8fc0ff;
}
.profile-match-variant--registry {
  background: rgba(180, 140, 255, 0.12);
  border-color: rgba(180, 140, 255, 0.35);
  color: #c3a6ff;
}
.profile-match-actions {
  text-align: right;
  white-space: nowrap;
}
.profile-match-replay {
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  padding: 4px 10px;
  border-radius: 999px;
  background: rgba(212,167,74,0.12);
  border: 1px solid rgba(212,167,74,0.4);
  color: var(--gold, #d4a74a);
  text-decoration: none;
  transition: background 0.15s, color 0.15s;
}
.profile-match-replay:hover {
  background: rgba(212,167,74,0.25);
  color: #f0d086;
}
.profile-matches-empty {
  text-align: center;
  color: var(--text-dim, #8a9bb0);
  padding: 20px !important;
}

.profile-actions {
  margin-top: 8px;
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}
/* "Change username" et al. live under the meta line as small pill-shaped
 * action buttons. Subtle by default, gold on hover so they pick up the
 * page's accent colour without competing with the username heading. */
.profile-action {
  appearance: none;
  background: rgba(255,255,255,0.04);
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  color: var(--text-dim, #8a9bb0);
  font: inherit;
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.04em;
  padding: 6px 12px;
  border-radius: 999px;
  cursor: pointer;
  transition: background 0.15s, color 0.15s, border-color 0.15s;
}
.profile-action:hover {
  background: rgba(212,167,74,0.12);
  color: var(--gold, #d4a74a);
  border-color: rgba(212,167,74,0.4);
}

.profile-rating-prov {
  font-size: 0.6em;
  margin-left: 2px;
  vertical-align: super;
  color: var(--text-dim, #8a9bb0);
  cursor: help;
}
`;
