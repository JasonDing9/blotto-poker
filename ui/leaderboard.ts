/**
 * Leaderboard page (`/leaderboard`). Per-variant rankings of settled,
 * non-guest players, served by `GET /api/leaderboard`. A Classic / Category
 * Registry toggle switches ladders; the viewer's own standing (if signed in)
 * is surfaced above the table, and results paginate.
 */

import type { GameVariant } from '../game/types.ts';
import type { LeaderboardResponse } from '../protocol/types.ts';
import { resolveAvatar, avatarInlineStyle } from './avatar.ts';

export function renderLeaderboardPage(app: HTMLElement): void {
  injectStyles();
  app.innerHTML = '';

  const wrap = document.createElement('div');
  wrap.className = 'lb-wrap';
  wrap.innerHTML = `
    <a class="lb-back" href="/">← Back to lobby</a>
    <div class="lb-card">
      <div class="lb-tagline">Leaderboard</div>
      <h1 class="lb-heading">Rankings</h1>
      <div class="lb-toggle" role="radiogroup" aria-label="Variant">
        <button type="button" class="lb-pill lb-pill--selected" data-variant="classic">Classic</button>
        <button type="button" class="lb-pill" data-variant="category-registry">Category Registry</button>
      </div>
      <div class="lb-you" data-role="you" hidden></div>
      <div class="lb-body" data-role="body"><div class="lb-loading">Loading…</div></div>
      <div class="lb-pager" data-role="pager" hidden>
        <button type="button" class="lb-pager-btn" data-role="prev">← Prev</button>
        <span class="lb-pager-info" data-role="pageinfo"></span>
        <button type="button" class="lb-pager-btn" data-role="next">Next →</button>
      </div>
    </div>
  `;
  app.appendChild(wrap);

  const body = wrap.querySelector<HTMLElement>('[data-role="body"]')!;
  const youEl = wrap.querySelector<HTMLElement>('[data-role="you"]')!;
  const pager = wrap.querySelector<HTMLElement>('[data-role="pager"]')!;
  const pageInfo = wrap.querySelector<HTMLElement>('[data-role="pageinfo"]')!;
  const prevBtn = wrap.querySelector<HTMLButtonElement>('[data-role="prev"]')!;
  const nextBtn = wrap.querySelector<HTMLButtonElement>('[data-role="next"]')!;

  let variant: GameVariant = 'classic';
  let page = 0;

  const load = async () => {
    body.innerHTML = '<div class="lb-loading">Loading…</div>';
    pager.hidden = true;
    let data: LeaderboardResponse | null = null;
    try {
      const res = await fetch(
        `/api/leaderboard?variant=${variant}&page=${page}`,
        { credentials: 'same-origin' },
      );
      data = (await res.json()) as LeaderboardResponse;
    } catch {
      body.innerHTML = '<div class="lb-empty">Could not load the leaderboard.</div>';
      return;
    }
    render(data);
  };

  const render = (data: LeaderboardResponse) => {
    // Viewer's own standing.
    if (!data.you) {
      youEl.hidden = true;
    } else if (data.you.ranked) {
      youEl.hidden = false;
      youEl.className = 'lb-you lb-you--ranked';
      youEl.innerHTML = `You're <strong>#${data.you.rank}</strong> · ${data.you.rating} · ${winPct(data.you.wins, data.you.gamesPlayed)}% over ${data.you.gamesPlayed} games`;
    } else {
      youEl.hidden = false;
      youEl.className = 'lb-you';
      youEl.innerHTML = `You're not ranked in ${variantLabel(variant)} yet. Play rated games until your rating settles (the <span class="lb-prov">?</span> disappears) to join the board.`;
    }

    if (data.entries.length === 0) {
      body.innerHTML = `<div class="lb-empty">No ranked players in ${variantLabel(variant)} yet. Be the first: play some rated games!</div>`;
      pager.hidden = true;
      return;
    }

    const rows = data.entries
      .map((e) => {
        const av = resolveAvatar(e.userId, e.avatarUrl);
        const mine = data.you?.ranked && data.you.rank === e.rank && data.you.rating === e.rating;
        return `
          <tr class="${mine ? 'lb-row--you' : ''}">
            <td class="lb-rank">${e.rank}</td>
            <td class="lb-player">
              <span class="lb-avatar" aria-hidden="true" style="${avatarInlineStyle(av)}">${av.suit}</span>
              <a class="lb-name" href="/u/${encodeURIComponent(e.username)}">${escapeHtml(e.username)}</a>
            </td>
            <td class="lb-rating">${e.rating}</td>
            <td class="lb-num">${e.gamesPlayed}</td>
            <td class="lb-num">${winPct(e.wins, e.gamesPlayed)}%</td>
          </tr>`;
      })
      .join('');

    body.innerHTML = `
      <table class="lb-table">
        <thead>
          <tr><th>#</th><th>Player</th><th>Rating</th><th>Games</th><th>Win %</th></tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    `;

    // Pagination.
    const pages = Math.max(1, Math.ceil(data.total / data.pageSize));
    if (pages > 1) {
      pager.hidden = false;
      pageInfo.textContent = `Page ${data.page + 1} of ${pages} · ${data.total} players`;
      prevBtn.disabled = data.page <= 0;
      nextBtn.disabled = data.page >= pages - 1;
    } else {
      pager.hidden = true;
    }
  };

  wrap.querySelectorAll<HTMLButtonElement>('.lb-pill').forEach((pill) => {
    pill.addEventListener('click', () => {
      const v = pill.dataset.variant === 'category-registry' ? 'category-registry' : 'classic';
      if (v === variant) return;
      variant = v;
      page = 0;
      wrap.querySelectorAll('.lb-pill').forEach((p) =>
        p.classList.toggle('lb-pill--selected', p === pill),
      );
      void load();
    });
  });
  prevBtn.addEventListener('click', () => {
    if (page > 0) {
      page -= 1;
      void load();
    }
  });
  nextBtn.addEventListener('click', () => {
    page += 1;
    void load();
  });

  void load();
}

function winPct(wins: number, games: number): number {
  return games > 0 ? Math.round((wins / games) * 100) : 0;
}

function variantLabel(v: GameVariant): string {
  return v === 'category-registry' ? 'Category Registry' : 'Classic';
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

let stylesInjected = false;
function injectStyles(): void {
  if (stylesInjected) return;
  stylesInjected = true;
  const style = document.createElement('style');
  style.id = 'blotto-leaderboard-styles';
  style.textContent = LB_CSS;
  document.head.appendChild(style);
}

const LB_CSS = `
.lb-wrap {
  max-width: 640px;
  margin: 0 auto;
  padding: 24px 20px 64px;
  color: var(--text, #e8e6e3);
  font-family: 'DM Sans', system-ui, sans-serif;
}
.lb-back {
  display: inline-block;
  margin-bottom: 16px;
  color: var(--text-dim, #8a9bb0);
  font-size: 13px;
  text-decoration: none;
}
.lb-back:hover { color: var(--gold, #d4a74a); }
.lb-card {
  background: linear-gradient(165deg, #131c34 0%, #0d1426 100%);
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  border-radius: 18px;
  padding: 32px 28px 24px;
  box-shadow: 0 24px 56px rgba(0,0,0,0.45), inset 0 1px 0 rgba(255,255,255,0.04);
}
.lb-tagline {
  font-family: 'Playfair Display', serif;
  font-size: 13px;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: var(--gold, #d4a74a);
  margin-bottom: 2px;
}
.lb-heading {
  font-family: 'Playfair Display', serif;
  font-size: 28px;
  font-weight: 700;
  margin: 0 0 18px;
}
.lb-toggle { display: flex; gap: 8px; margin-bottom: 16px; flex-wrap: wrap; }
.lb-pill {
  font: inherit;
  font-size: 13px;
  font-weight: 600;
  padding: 6px 14px;
  border-radius: 999px;
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  background: rgba(255,255,255,0.04);
  color: var(--text-dim, #8a9bb0);
  cursor: pointer;
}
.lb-pill:hover { color: var(--text, #e8e6e3); }
.lb-pill--selected {
  background: linear-gradient(140deg, #d4a74a 0%, #b88a2c 100%);
  color: #1a1208;
  border-color: rgba(212,167,74,0.6);
}
.lb-you {
  font-size: 13px;
  color: var(--text-dim, #8a9bb0);
  padding: 10px 12px;
  border: 1px solid var(--border-subtle, rgba(255,255,255,0.08));
  border-radius: 10px;
  margin-bottom: 14px;
  line-height: 1.5;
}
.lb-you--ranked { color: var(--text, #e8e6e3); border-color: rgba(212,167,74,0.4); background: rgba(212,167,74,0.08); }
.lb-you strong { color: var(--gold, #d4a74a); }
.lb-prov { color: var(--gold, #d4a74a); font-weight: 700; }
.lb-loading, .lb-empty {
  padding: 28px 12px;
  text-align: center;
  color: var(--text-dim, #8a9bb0);
  font-size: 14px;
}
.lb-table { width: 100%; border-collapse: collapse; font-size: 14px; }
.lb-table thead th {
  text-align: left;
  font-size: 10.5px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--text-dim, #8a9bb0);
  font-weight: 700;
  padding: 6px 8px;
  border-bottom: 1px solid var(--border-subtle, rgba(255,255,255,0.08));
}
.lb-table td { padding: 8px; border-bottom: 1px solid var(--border-subtle, rgba(255,255,255,0.06)); }
.lb-table th:nth-child(3), .lb-table th:nth-child(4), .lb-table th:nth-child(5),
.lb-rating, .lb-num { text-align: right; }
.lb-rank { color: var(--text-dim, #8a9bb0); font-variant-numeric: tabular-nums; width: 36px; }
.lb-player { display: flex; align-items: center; gap: 8px; }
.lb-avatar {
  width: 24px; height: 24px; border-radius: 50%;
  display: inline-flex; align-items: center; justify-content: center;
  font-size: 12px; flex: 0 0 auto;
}
.lb-name { color: var(--text, #e8e6e3); text-decoration: none; font-weight: 600; }
.lb-name:hover { color: var(--gold, #d4a74a); text-decoration: underline; }
.lb-rating { font-weight: 700; font-variant-numeric: tabular-nums; }
.lb-num { color: var(--text-dim, #8a9bb0); font-variant-numeric: tabular-nums; }
.lb-row--you { background: rgba(212,167,74,0.1); }
.lb-row--you .lb-name { color: var(--gold, #d4a74a); }
.lb-pager {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 14px;
  margin-top: 16px;
}
.lb-pager-info { font-size: 12px; color: var(--text-dim, #8a9bb0); }
.lb-pager-btn {
  font: inherit;
  font-size: 13px;
  padding: 6px 14px;
  border-radius: 8px;
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  background: rgba(255,255,255,0.04);
  color: var(--text, #e8e6e3);
  cursor: pointer;
}
.lb-pager-btn:hover:not(:disabled) { background: rgba(255,255,255,0.08); }
.lb-pager-btn:disabled { opacity: 0.4; cursor: not-allowed; }
`;
