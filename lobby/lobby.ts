import type {
  ActiveMatchResponse,
  CreateMatchResponse,
  JoinMatchResponse,
  ApiErrorResponse,
  LobbyServerMsg,
  LobbySummary,
  TimeControlConfig,
} from '../protocol/types.ts';
import type { ConnectionStatus } from '../modes/online-mode.ts';
import { TIME_PRESETS } from '../ui/settings.ts';
import {
  getCachedUser,
  onAuthChange,
  refreshCurrentUser,
} from '../ui/auth-client.ts';

const TOKEN_PREFIX = 'blotto:token:';

/** Default time-control preset index for newly created matches. We pick
 *  3+2 (a snappy blitz with a 2-second increment) so the suggested game is
 *  a real time control that keeps the lobby moving, rather than an
 *  Untimed-style "no clock" default. The increment means a single slow turn
 *  never flags you. Players who want untimed or long-form games can still
 *  pick any preset from the dropdown. */
const DEFAULT_TC_INDEX = (() => {
  const idx = TIME_PRESETS.findIndex(
    (p) => p.totalMs === 180_000 && p.incMs === 2000,
  );
  return idx >= 0 ? idx : 0;
})();

/**
 * Render the lobby page into the given container.
 *
 * The lobby is intentionally narrow: it doesn't know anything about engine
 * state, time controls, or animations. Its job is to (a) start a local
 * pass-and-play match and (b) hand the server-side match server a code so
 * two browsers can rendezvous on the same match.
 */
export function renderLobby(app: HTMLElement): void {
  injectLobbyStyles();
  // Fire-and-forget warm-up ping so a suspended Fly machine has a head
  // start before the user actually clicks "Create match" or "Join". The
  // request itself is cheap (just `{ok: true, matches: N}`), but the
  // side effect — Fly resuming the machine from suspend — usually
  // overlaps with the few seconds the user spends reading the lobby
  // page. By the time they click, the machine is already up, so the
  // create-match round trip lands in tens of ms instead of seconds.
  // We deliberately swallow errors: this is purely an optimisation
  // and a failed health check isn't actionable from the lobby.
  void fetch('/api/health', { method: 'GET', credentials: 'omit' }).catch(
    () => {},
  );

  app.innerHTML = '';

  const wrap = document.createElement('div');
  wrap.className = 'lobby';
  wrap.innerHTML = `
    <div class="lobby-card">
      <div class="lobby-active-match" data-role="active-match" hidden></div>

      <header class="lobby-header">
        <div class="lobby-tagline">Five lanes. One deck. One winner.</div>
        <h2 class="lobby-heading">Play</h2>
      </header>

      <div class="lobby-variant-bar">
        <span class="lobby-variant-bar-label">Variant</span>
        <div class="lobby-variant-segmented" role="radiogroup" aria-label="Rule variant">
          <label class="lobby-variant-pill">
            <input type="radio" name="variant" value="classic" checked />
            <span>Classic</span>
          </label>
          <label class="lobby-variant-pill">
            <input type="radio" name="variant" value="category-registry" />
            <span>Category Registry</span>
          </label>
        </div>
        <span class="lobby-variant-bar-hint">Applies to all matches you start from this page.</span>
      </div>

      <div class="lobby-grid">
        <section class="lobby-grid-main">
          <div class="lobby-section-head">
            <div class="lobby-section-head-left">
              <h3 class="lobby-section-title">Quick pair</h3>
              <span class="lobby-quick-variant lobby-quick-variant--classic" data-role="quick-variant">Classic</span>
            </div>
            <span class="lobby-section-sub">Create a public match in one click</span>
          </div>
          <div class="lobby-tc-grid" data-role="quick-pair"></div>
          <div class="lobby-quick-options">
            <label class="lobby-rated-label" data-role="rated-group">
              <input type="checkbox" data-role="rated-toggle" checked />
              <span>Rated</span>
            </label>
            <span class="lobby-rated-note" data-role="rated-note"></span>
          </div>
        </section>

        <aside class="lobby-grid-side">
          <button type="button" class="lobby-side-btn" data-action="bot">
            <span class="lobby-side-text">
              <span class="lobby-side-title">Play vs Bot</span>
              <span class="lobby-side-sub">Solo · in-browser</span>
            </span>
            <span class="lobby-side-arrow" aria-hidden="true">›</span>
          </button>

          <button type="button" class="lobby-side-btn" data-action="local">
            <span class="lobby-side-text">
              <span class="lobby-side-title">Play locally</span>
              <span class="lobby-side-sub">Pass and play</span>
            </span>
            <span class="lobby-side-arrow" aria-hidden="true">›</span>
          </button>

          <button type="button" class="lobby-side-btn" data-action="custom">
            <span class="lobby-side-text">
              <span class="lobby-side-title">Custom match</span>
              <span class="lobby-side-sub">Any time control · invite-only</span>
            </span>
            <span class="lobby-side-arrow" aria-hidden="true">›</span>
          </button>

          <form class="lobby-side-join" data-form="join" autocomplete="off">
            <label class="lobby-side-join-label" for="lobby-code">Join with code</label>
            <div class="lobby-side-join-row">
              <input
                id="lobby-code"
                name="code"
                type="text"
                placeholder="ABCDE"
                maxlength="5"
                autocapitalize="characters"
                autocomplete="off"
                spellcheck="false"
              />
              <button type="submit">Join</button>
            </div>
          </form>
        </aside>
      </div>

      <div class="lobby-status" data-role="status" aria-live="polite"></div>

      <div class="lobby-browser" data-role="lobby-browser">
        <div class="lobby-browser-header">
          <h3>Open matches</h3>
          <span class="lobby-browser-hint" data-role="lobby-count"></span>
        </div>
        <div class="lobby-browser-filters" data-role="lobby-filters">
          <label class="lobby-filter">
            <span>Variant</span>
            <select data-role="f-variant">
              <option value="all">All</option>
              <option value="classic">Classic</option>
              <option value="category-registry">Registry</option>
            </select>
          </label>
          <label class="lobby-filter">
            <span>Show</span>
            <select data-role="f-rated">
              <option value="all">All</option>
              <option value="rated">Rated</option>
              <option value="casual">Casual</option>
            </select>
          </label>
          <label class="lobby-filter lobby-filter--check">
            <input type="checkbox" data-role="f-hideguests" />
            <span>Hide guests</span>
          </label>
        </div>
        <ul class="lobby-browser-list" data-role="lobby-list">
          <li class="lobby-browser-empty" data-role="lobby-empty">
            No public matches waiting. Try Quick pair to start one.
          </li>
        </ul>
      </div>

      <div class="lobby-footer">
        <a class="lobby-footer-link" href="/rules">How to play</a>
        <span class="lobby-footer-sep" aria-hidden="true">·</span>
        <a class="lobby-footer-link" href="/leaderboard">Leaderboard</a>
        <span class="lobby-footer-sep" aria-hidden="true">·</span>
        <a class="lobby-footer-link" href="/about">About</a>
      </div>
    </div>
  `;
  app.appendChild(wrap);

  renderQuickPair(wrap);

  void refreshCurrentUser();

  // Active-match banner: poll /api/me/active-match on mount + on auth-state
  // changes (sign in / out can flip the banner on or off without a reload).
  // The banner is mounted into a fixed slot at the top of the lobby card so
  // its absence collapses cleanly when there's nothing in flight.
  mountActiveMatchBanner(wrap);

  const status = wrap.querySelector<HTMLElement>('[data-role="status"]')!;

  // Single variant picker drives both local and online creation. Local
  // play just navigates with a query string; create-match POSTs the
  // value as part of the request body.
  const variantInput = () =>
    wrap.querySelector<HTMLInputElement>('input[name="variant"]:checked');

  // Echo the active variant next to the Quick-pair title so it's obvious
  // which ladder a one-click seek lands on (ratings are per-variant).
  const variantEcho = wrap.querySelector<HTMLElement>('[data-role="quick-variant"]');
  const updateVariantEcho = () => {
    if (!variantEcho) return;
    const isRegistry = variantInput()?.value === 'category-registry';
    // Short label so it can't wrap the header, and color-coded to match the
    // seek chips (blue = Classic, purple = Registry) for instant recognition.
    variantEcho.textContent = isRegistry ? 'Registry' : 'Classic';
    variantEcho.classList.toggle('lobby-quick-variant--registry', isRegistry);
    variantEcho.classList.toggle('lobby-quick-variant--classic', !isRegistry);
  };
  wrap
    .querySelector<HTMLElement>('.lobby-variant-segmented')
    ?.addEventListener('change', updateVariantEcho);
  updateVariantEcho();

  wrap.querySelector<HTMLButtonElement>('[data-action="local"]')!.onclick = () => {
    const variant = variantInput()?.value ?? 'classic';
    navigateTo(
      variant === 'category-registry' ? '/play/local?variant=category-registry' : '/play/local',
    );
  };

  wrap.querySelector<HTMLButtonElement>('[data-action="bot"]')!.onclick = () => {
    // Bot play is classic-only for now (the registry bots aren't good enough
    // to ship), so we ignore the lobby variant selector here.
    navigateTo('/play/bot');
  };

  // Quick-pair tile clicks fire create-match POSTs at the chosen TC, using
  // the current variant + Public + the rated toggle. Wired here (not in
  // `renderQuickPair`) so we can reuse the same status / 409-handling
  // helpers as the Custom flow without duplicating the request shape.
  for (const tile of wrap.querySelectorAll<HTMLButtonElement>('.lobby-tc-tile')) {
    tile.onclick = async () => {
      const idx = Number(tile.dataset.tcIndex);
      if (Number.isNaN(idx)) return;
      tile.disabled = true;
      try {
        await createOnlineMatch({
          tcIndex: idx,
          isPublic: true,
          rated: !!ratedToggle?.checked && !ratedToggle?.disabled,
          variant: variantInput()?.value === 'category-registry' ? 'category-registry' : 'classic',
          status,
          wrap,
        });
      } finally {
        tile.disabled = false;
      }
    };
  }

  // Rated/Casual toggle for Quick pair. Every quick-pair tile carries a real
  // time control (Untimed was removed), so eligibility depends only on being
  // signed in. Rated defaults ON once signed in, unless the user explicitly
  // unchecks it — that choice survives a late-arriving auth refresh. The
  // server enforces the same rules independently; this is a UX nicety.
  const ratedToggle = wrap.querySelector<HTMLInputElement>('[data-role="rated-toggle"]');
  const ratedNote = wrap.querySelector<HTMLElement>('[data-role="rated-note"]');
  let ratedUserOverride = false;
  const refreshRatedState = () => {
    if (!ratedToggle || !ratedNote) return;
    if (!getCachedUser()) {
      ratedToggle.checked = false;
      ratedToggle.disabled = true;
      ratedNote.textContent = 'Sign in to play rated matches.';
    } else {
      ratedToggle.disabled = false;
      if (!ratedUserOverride) ratedToggle.checked = true;
      ratedNote.textContent = 'Both seats must be signed in for the rating to apply.';
    }
  };
  ratedToggle?.addEventListener('change', () => {
    ratedUserOverride = true;
  });
  const unsubscribeAuth = onAuthChange(refreshRatedState);
  // Clean up the auth subscription if the lobby DOM is torn down (navigating
  // to /play etc.). Belt-and-suspenders — we don't re-render the lobby
  // within the same view so a missed unsubscribe won't leak in practice.
  const teardown = new MutationObserver(() => {
    if (!document.body.contains(wrap)) {
      unsubscribeAuth();
      teardown.disconnect();
    }
  });
  teardown.observe(document.body, { childList: true, subtree: true });
  refreshRatedState();

  // Custom match lives in a modal (opened from the sidebar) rather than an
  // inline disclosure, so opening it doesn't shove the lobby browser down.
  // It inherits the page's variant selection and lets the host pick any time
  // control (including Untimed) + visibility.
  function openCustomMatchModal(): void {
    if (document.querySelector('.lobby-modal-backdrop')) return;
    const variant =
      variantInput()?.value === 'category-registry' ? 'category-registry' : 'classic';
    const variantLabel = variant === 'category-registry' ? 'Category Registry' : 'Classic';
    const backdrop = document.createElement('div');
    backdrop.className = 'lobby-modal-backdrop';
    backdrop.innerHTML = `
      <div class="lobby-modal" role="dialog" aria-modal="true" aria-labelledby="lobby-modal-title">
        <div class="lobby-modal-head">
          <h2 id="lobby-modal-title">Custom match</h2>
          <button type="button" class="lobby-modal-close" aria-label="Close">×</button>
        </div>
        <p class="lobby-modal-sub">Variant: <strong>${variantLabel}</strong> · change it from the lobby.</p>
        <div class="lobby-modal-row">
          <label class="lobby-tc-label" for="lobby-modal-tc">Time control</label>
          <select id="lobby-modal-tc" class="lobby-tc-select" data-role="modal-tc">
            ${TIME_PRESETS.map(
              (p, i) =>
                `<option value="${i}"${i === DEFAULT_TC_INDEX ? ' selected' : ''}>${p.label}</option>`,
            ).join('')}
          </select>
        </div>
        <div class="lobby-modal-row lobby-custom-row--vis">
          <label class="lobby-visibility-label">
            <input type="radio" name="modal-visibility" value="public" checked />
            <span>Public, listed in the lobby</span>
          </label>
          <label class="lobby-visibility-label">
            <input type="radio" name="modal-visibility" value="private" />
            <span>Invite-only</span>
          </label>
        </div>
        <div class="lobby-modal-row">
          <label class="lobby-rated-label" data-role="modal-rated-group">
            <input type="checkbox" data-role="modal-rated" checked />
            <span>Rated</span>
          </label>
          <span class="lobby-rated-note" data-role="modal-rated-note"></span>
        </div>
        <button type="button" class="lobby-custom-create" data-action="modal-create">Create match</button>
      </div>
    `;
    document.body.appendChild(backdrop);

    const modalTc = backdrop.querySelector<HTMLSelectElement>('[data-role="modal-tc"]')!;
    const modalRated = backdrop.querySelector<HTMLInputElement>('[data-role="modal-rated"]')!;
    const modalRatedNote = backdrop.querySelector<HTMLElement>('[data-role="modal-rated-note"]')!;
    let modalRatedOverride = false;
    const refreshModalRated = () => {
      const preset = TIME_PRESETS[Number(modalTc.value) || 0];
      const hasTc = preset && preset.totalMs > 0;
      if (!getCachedUser()) {
        modalRated.checked = false;
        modalRated.disabled = true;
        modalRatedNote.textContent = 'Sign in to play rated matches.';
      } else if (!hasTc) {
        modalRated.checked = false;
        modalRated.disabled = true;
        modalRatedNote.textContent = 'Rated matches require a time control.';
      } else {
        modalRated.disabled = false;
        if (!modalRatedOverride) modalRated.checked = true;
        modalRatedNote.textContent = 'Both seats must be signed in for the rating to apply.';
      }
    };
    modalRated.addEventListener('change', () => {
      modalRatedOverride = true;
    });
    modalTc.addEventListener('change', refreshModalRated);
    const unsubModalAuth = onAuthChange(refreshModalRated);
    refreshModalRated();

    const close = () => {
      unsubModalAuth();
      backdrop.remove();
      document.removeEventListener('keydown', onEsc);
    };
    const onEsc = (e: KeyboardEvent) => {
      if (e.key === 'Escape') close();
    };
    document.addEventListener('keydown', onEsc);
    backdrop.addEventListener('click', (e) => {
      if (e.target === backdrop) close();
    });
    backdrop.querySelector<HTMLButtonElement>('.lobby-modal-close')!.onclick = close;

    backdrop.querySelector<HTMLButtonElement>('[data-action="modal-create"]')!.onclick =
      async (e) => {
        const btn = e.currentTarget as HTMLButtonElement;
        btn.disabled = true;
        const visibility = backdrop.querySelector<HTMLInputElement>(
          'input[name="modal-visibility"]:checked',
        );
        const tcIndex = Number(modalTc.value) || 0;
        const isPublic = (visibility?.value ?? 'public') === 'public';
        const rated = !!modalRated.checked && !modalRated.disabled;
        // Close the modal first so any error surfaces on the (now visible)
        // lobby status line; success navigates away regardless.
        close();
        await createOnlineMatch({ tcIndex, isPublic, rated, variant, status, wrap });
      };
  }

  wrap.querySelector<HTMLButtonElement>('[data-action="custom"]')!.onclick = () => {
    openCustomMatchModal();
  };

  mountLobbyBrowser(wrap);

  const joinForm = wrap.querySelector<HTMLFormElement>('[data-form="join"]')!;
  const codeInput = joinForm.querySelector<HTMLInputElement>('input[name="code"]')!;
  codeInput.addEventListener('input', () => {
    codeInput.value = codeInput.value.toUpperCase().replace(/[^A-Z0-9]/g, '').slice(0, 5);
  });

  joinForm.onsubmit = async (e) => {
    e.preventDefault();
    const code = codeInput.value.trim().toUpperCase();
    if (code.length !== 5) {
      setStatus(status, 'Code must be 5 characters.', true);
      return;
    }
    const submitBtn = joinForm.querySelector<HTMLButtonElement>('button[type="submit"]')!;
    submitBtn.disabled = true;
    setStatus(status, 'Joining…');
    try {
      await joinMatchByCode(code);
    } catch (err) {
      const active = (err as Error & {
        activeMatch?: { code: string; seat: 'P1' | 'P2' };
      }).activeMatch;
      if (active) {
        setActiveMatchStatus(status, active);
        await refreshActiveMatchBanner(wrap);
        submitBtn.disabled = false;
        return;
      }
      setStatus(
        status,
        `Failed to join. ${err instanceof Error ? err.message : String(err)}`,
        true,
      );
      submitBtn.disabled = false;
    }
  };
}

/**
 * Quick-pair tile categorisation. Bullet/Blitz/Rapid/Classical thresholds
 * mirror the chess.com / lichess buckets so a player with chess intuition
 * can scan the grid and pick a tempo without reading minute-counts. The
 * label is rendered as the tile's secondary line.
 */
function tcCategory(totalMs: number): string {
  if (totalMs === 0) return 'Untimed';
  const mins = totalMs / 60_000;
  if (mins < 3) return 'Bullet';
  if (mins < 8) return 'Blitz';
  if (mins < 20) return 'Rapid';
  return 'Classical';
}

/** Indices into TIME_PRESETS in display order for the quick-pair grid.
 *  Deliberately kept short — a small player base pairs faster when everyone
 *  converges on a handful of tempos. Four canonical controls (one bullet,
 *  two blitz, one rapid) laid out 2×2. Untimed is intentionally excluded:
 *  it can't be rated (rating requires a clock) and invites indefinite
 *  hangs — it's still reachable via the Custom-match dropdown. */
const QUICK_PAIR_TC_INDICES = [1, 3, 5, 7]; // 1+0, 3+2, 5+3, 10+5

function renderQuickPair(wrap: HTMLElement): void {
  const grid = wrap.querySelector<HTMLElement>('[data-role="quick-pair"]');
  if (!grid) return;
  for (const idx of QUICK_PAIR_TC_INDICES) {
    const preset = TIME_PRESETS[idx];
    if (!preset) continue;
    const tile = document.createElement('button');
    tile.type = 'button';
    tile.className = 'lobby-tc-tile';
    tile.dataset.tcIndex = String(idx);
    const label = document.createElement('span');
    label.className = 'lobby-tc-tile-label';
    label.textContent = preset.label;
    const sub = document.createElement('span');
    sub.className = 'lobby-tc-tile-sub';
    sub.textContent = tcCategory(preset.totalMs);
    tile.appendChild(label);
    tile.appendChild(sub);
    grid.appendChild(tile);
  }
}

/**
 * Single entry point for "create an online match." Drives both the Quick
 * pair tiles and the Custom-match Create button so the request shape, the
 * 409-active-match handling, and the post-success navigation all stay in
 * one place. Caller is responsible for re-enabling its trigger button if
 * we return without navigating (e.g. on 409 / network failure).
 */
async function createOnlineMatch(opts: {
  tcIndex: number;
  isPublic: boolean;
  rated: boolean;
  variant: 'classic' | 'category-registry';
  status: HTMLElement;
  wrap: HTMLElement;
}): Promise<void> {
  setStatus(opts.status, 'Creating match…');
  const preset = TIME_PRESETS[opts.tcIndex] ?? TIME_PRESETS[0];
  const timeControl: TimeControlConfig =
    preset.totalMs > 0
      ? { totalMs: preset.totalMs, incrementMs: preset.incMs }
      : null;
  try {
    const res = await fetch('/api/match/create', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        timeControl,
        isPublic: opts.isPublic,
        rated: opts.rated,
        variant: opts.variant,
        // Only meaningful for a logged-out host; the server ignores it for
        // signed-in users (their username is shown instead).
        guestName: guestTag(),
      }),
    });
    if (!res.ok) {
      const err = (await res.json().catch(() => ({}))) as ApiErrorResponse;
      if (res.status === 409 && err.activeMatch) {
        setActiveMatchStatus(opts.status, err.activeMatch);
        await refreshActiveMatchBanner(opts.wrap);
        return;
      }
      throw new Error(err.error || `HTTP ${res.status}`);
    }
    const data = (await res.json()) as CreateMatchResponse;
    sessionStorage.setItem(TOKEN_PREFIX + data.code, data.token);
    navigateTo(`/play?match=${data.code}`);
  } catch (err) {
    setStatus(
      opts.status,
      `Failed to create match. Is the server running? ${err instanceof Error ? err.message : String(err)}`,
      true,
    );
  }
}

/**
 * Hit `/api/match/:code/join`, stash the returned P2 token for the
 * subsequent WS handshake, then navigate into the match. Throws on any
 * HTTP or parse failure so the caller can surface a useful status line.
 * Used by both the "Join with code" form and the lobby browser Join
 * buttons; extracting keeps their behaviour identical.
 */
async function joinMatchByCode(codeRaw: string): Promise<void> {
  const code = codeRaw.trim().toUpperCase();
  const res = await fetch(`/api/match/${encodeURIComponent(code)}/join`, {
    method: 'POST',
  });
  if (!res.ok) {
    const err = (await res.json().catch(() => ({}))) as ApiErrorResponse;
    // Mirror the create-match path: a 409 with `activeMatch` means the
    // server is refusing because the user is already seated elsewhere.
    // We embed the existing match in the thrown error so the calling
    // form/button can surface a "Resume match" affordance instead of a
    // dead-end "request failed".
    if (res.status === 409 && err.activeMatch) {
      const e = new Error(err.error || 'You already have an active match.');
      (e as Error & { activeMatch?: typeof err.activeMatch }).activeMatch =
        err.activeMatch;
      throw e;
    }
    throw new Error(err.error || `HTTP ${res.status}`);
  }
  const data = (await res.json()) as JoinMatchResponse;
  sessionStorage.setItem(TOKEN_PREFIX + data.code, data.token);
  navigateTo(`/play?match=${data.code}`);
}

// ---------- Active-match banner ----------

/**
 * Surface the user's currently-active match (if any) above the
 * "Start a match" controls so it's visually impossible to start a second
 * match while one is in flight. The banner is a thin chrome-colored bar
 * with the live match code, the seat the user occupies, and a Resume CTA
 * that deep-links back to /play.
 *
 * We deliberately don't offer a one-click Resign here. The match the user
 * is leaving has stakes (clock running, opponent waiting), and resigning
 * out of band would skip the confirm dialog the in-game button already
 * shows. Forcing the user through Resume + the in-game Resign button
 * keeps a single resign code path with consistent confirmation UX.
 *
 * The banner refreshes on auth-state changes (sign-in shows it, sign-out
 * hides it) and after a 409 from create/join (so the lobby converges back
 * to a single source of truth even if the server saw the active match
 * before the lobby's initial fetch did).
 */
function mountActiveMatchBanner(wrap: HTMLElement): void {
  void refreshActiveMatchBanner(wrap);
  const unsubscribe = onAuthChange(() => {
    void refreshActiveMatchBanner(wrap);
  });
  // Tear down the auth subscription if the lobby element is removed
  // (navigating into /play). Same pattern as `refreshRatedState` below.
  const observer = new MutationObserver(() => {
    if (!document.body.contains(wrap)) {
      unsubscribe();
      observer.disconnect();
    }
  });
  observer.observe(document.body, { childList: true, subtree: true });
}

async function refreshActiveMatchBanner(wrap: HTMLElement): Promise<void> {
  const slot = wrap.querySelector<HTMLElement>('[data-role="active-match"]');
  if (!slot) return;
  // Guests can't have a server-known active match (the match->user binding
  // requires a session), so skip the round trip entirely and clear any
  // stale banner left over from a previous logged-in render.
  if (!getCachedUser()) {
    slot.hidden = true;
    slot.innerHTML = '';
    return;
  }
  let active: ActiveMatchResponse['active'] = null;
  try {
    const res = await fetch('/api/me/active-match', { credentials: 'same-origin' });
    if (res.ok) {
      const data = (await res.json()) as ActiveMatchResponse;
      active = data.active;
    }
  } catch {
    /* network blip is harmless: we just leave the banner state alone. */
  }
  renderActiveMatchBanner(slot, active);
}

function renderActiveMatchBanner(
  slot: HTMLElement,
  active: ActiveMatchResponse['active'],
): void {
  if (!active) {
    slot.hidden = true;
    slot.innerHTML = '';
    return;
  }
  slot.hidden = false;
  slot.innerHTML = '';

  const meta = document.createElement('div');
  meta.className = 'lobby-active-match__meta';

  const label = document.createElement('div');
  label.className = 'lobby-active-match__label';
  label.textContent = 'You have an active match';
  meta.appendChild(label);

  const codeRow = document.createElement('div');
  codeRow.className = 'lobby-active-match__coderow';
  const code = document.createElement('span');
  code.className = 'lobby-active-match__code';
  code.textContent = active.code;
  const seat = document.createElement('span');
  seat.className = `lobby-active-match__seat seat-${active.seat.toLowerCase()}`;
  seat.textContent = `as ${active.seat}`;
  codeRow.append(code, seat);
  meta.appendChild(codeRow);

  slot.appendChild(meta);

  const resume = document.createElement('button');
  resume.type = 'button';
  resume.className = 'lobby-active-match__resume';
  resume.textContent = 'Resume';
  resume.onclick = () => {
    navigateTo(`/play?match=${active.code}`);
  };
  slot.appendChild(resume);
}

/** Status-line variant of the active-match prompt: used when a create or
 *  join attempt is rejected with a 409 so the user gets immediate, in-line
 *  feedback right next to the button they clicked. The persistent banner
 *  above carries the same info; this is just the inline echo, styled
 *  loud (red border + warning icon) so it doesn't read like a passive
 *  status line. */
function setActiveMatchStatus(
  el: HTMLElement,
  active: { code: string; seat: 'P1' | 'P2' },
): void {
  // Drop the default `--error` colour and replace with a dedicated
  // active-match treatment: a framed red box with a warning glyph.
  // Both classes coexist on .lobby-status so the box layout is opt-in
  // rather than affecting every status message.
  el.classList.remove('lobby-status--error');
  el.classList.add('lobby-status--active-match');
  el.innerHTML = '';
  const icon = document.createElement('span');
  icon.className = 'lobby-status__icon';
  icon.setAttribute('aria-hidden', 'true');
  icon.textContent = '!';
  el.appendChild(icon);
  const body = document.createElement('span');
  body.className = 'lobby-status__body';
  body.append(document.createTextNode('You already have an active match. '));
  const link = document.createElement('a');
  link.href = `/play?match=${active.code}`;
  link.textContent = `Resume ${active.code}`;
  link.className = 'lobby-status__link';
  link.onclick = (e) => {
    e.preventDefault();
    navigateTo(`/play?match=${active.code}`);
  };
  body.appendChild(link);
  body.append(document.createTextNode(' to continue, or resign first.'));
  el.appendChild(body);
}

// ---------- Lobby browser ----------

/**
 * Seed the "Open matches" list from `GET /api/lobby`, then subscribe to
 * `/ws/lobby` so the list stays live. Keeps the DOM updates small (one
 * `<li>` per add/remove) rather than re-rendering the whole list on
 * every delta — helpful once the lobby has real traffic.
 */
function mountLobbyBrowser(wrap: HTMLElement) {
  const listEl = wrap.querySelector<HTMLUListElement>('[data-role="lobby-list"]');
  const countEl = wrap.querySelector<HTMLElement>('[data-role="lobby-count"]');
  const emptyEl = wrap.querySelector<HTMLElement>('[data-role="lobby-empty"]');
  if (!listEl || !countEl || !emptyEl) return;

  const rows = new Map<string, HTMLLIElement>();

  const fVariant = wrap.querySelector<HTMLSelectElement>('[data-role="f-variant"]');
  const fRated = wrap.querySelector<HTMLSelectElement>('[data-role="f-rated"]');
  const fHideGuests = wrap.querySelector<HTMLInputElement>('[data-role="f-hideguests"]');
  const filtersEl = wrap.querySelector<HTMLElement>('[data-role="lobby-filters"]');

  // Apply the filter bar to the rows and keep the count / empty-state in sync.
  // Rows carry `data-variant / data-rated / data-guest` (see renderLobbyRow).
  const updateCount = () => {
    const total = rows.size;
    const v = fVariant?.value ?? 'all';
    const rated = fRated?.value ?? 'all';
    const hideGuests = !!fHideGuests?.checked;
    let visible = 0;
    for (const li of rows.values()) {
      const okV = v === 'all' || li.dataset.variant === v;
      const okR =
        rated === 'all' ||
        (rated === 'rated' ? li.dataset.rated === '1' : li.dataset.rated === '0');
      const okG = !hideGuests || li.dataset.guest === '0';
      const show = okV && okR && okG;
      li.style.display = show ? '' : 'none';
      if (show) visible += 1;
    }
    // Only surface the filter bar once there's something to filter.
    if (filtersEl) filtersEl.style.display = total > 0 ? '' : 'none';
    countEl.textContent = total === 0 ? 'Nobody online' : `${visible} shown`;
    if (total === 0) {
      emptyEl.style.display = '';
      emptyEl.textContent = 'No public matches waiting. Try Quick pair to start one.';
    } else if (visible === 0) {
      emptyEl.style.display = '';
      emptyEl.textContent = 'No open matches match your filters.';
    } else {
      emptyEl.style.display = 'none';
    }
  };
  for (const ctrl of [fVariant, fRated, fHideGuests]) {
    ctrl?.addEventListener('change', updateCount);
  }

  const addRow = (m: LobbySummary) => {
    if (rows.has(m.code)) return;
    const li = renderLobbyRow(m);
    rows.set(m.code, li);
    listEl.appendChild(li);
    updateCount();
  };

  const removeRow = (code: string) => {
    const li = rows.get(code);
    if (!li) return;
    rows.delete(code);
    li.remove();
    updateCount();
  };

  const replaceAll = (list: LobbySummary[]) => {
    // Drop everyone we've forgotten about, then add/refresh the newcomers.
    const incoming = new Set(list.map((m) => m.code));
    for (const code of [...rows.keys()]) {
      if (!incoming.has(code)) removeRow(code);
    }
    // Render oldest-first so the lobby order is stable across reconnects.
    const sorted = list.slice().sort((a, b) => a.createdAt - b.createdAt);
    for (const m of sorted) addRow(m);
  };

  // Seed with a HTTP fetch so the list appears even before the WS opens;
  // the WS's `lobby:init` that follows is authoritative and replaces this.
  fetch('/api/lobby')
    .then((r) => r.json())
    .then((data: { matches: LobbySummary[] }) => replaceAll(data.matches ?? []))
    .catch(() => {
      /* WS will catch us up; don't bother surfacing transient seed errors */
    });

  openLobbyWebSocket(
    (msg) => {
      if (msg.type === 'lobby:init') replaceAll(msg.matches);
      else if (msg.type === 'lobby:added') addRow(msg.match);
      else if (msg.type === 'lobby:removed') removeRow(msg.code);
    },
    // Re-seed over HTTP on reconnect so we don't miss any matches that
    // were added while the socket was dead.
    () => {
      fetch('/api/lobby')
        .then((r) => r.json())
        .then((data: { matches: LobbySummary[] }) =>
          replaceAll(data.matches ?? []),
        )
        .catch(() => undefined);
    },
  );

  // Refresh the "Ns waiting" labels every 10s so the list doesn't read as
  // stale when the lobby is quiet. The render side stores `createdAt` on
  // each row so we can recompute without touching state.
  const tick = setInterval(() => {
    for (const li of rows.values()) {
      const waited = li.querySelector<HTMLElement>('.lobby-browser-waited');
      if (!waited) continue;
      const createdAt = Number(waited.dataset.createdAt || 0);
      if (createdAt > 0) {
        waited.textContent = relativeTime(Date.now() - createdAt);
      }
    }
  }, 10_000);
  // Stop the ticker when the lobby element is removed from the page (e.g.
  // the user navigates into a match). The MutationObserver trick is a tiny
  // cost compared with another leak vector.
  const observer = new MutationObserver(() => {
    if (!document.body.contains(wrap)) {
      clearInterval(tick);
      observer.disconnect();
    }
  });
  observer.observe(document.body, { childList: true, subtree: true });

  updateCount();
}

function renderLobbyRow(m: LobbySummary): HTMLLIElement {
  const li = document.createElement('li');
  li.className = 'lobby-browser-row';
  li.dataset.code = m.code;
  // Filter keys read by the lobby filter bar.
  li.dataset.variant = m.variant;
  li.dataset.rated = m.rated ? '1' : '0';
  li.dataset.guest = m.host ? '0' : '1';

  // Host cell — username + rating for logged-in hosts, italic "Guest" pill
  // otherwise. Host info is the column players actually scan first ("is
  // the seek from someone above my rating?"), so it gets the leftmost
  // slot in the new compact one-line row layout.
  const host = document.createElement('div');
  host.className = 'lobby-browser-host';
  if (m.host) {
    const hostLink = document.createElement('a');
    hostLink.className = 'lobby-browser-host-name';
    hostLink.href = `/u/${encodeURIComponent(m.host.username)}`;
    hostLink.textContent = m.host.username;
    hostLink.onclick = (e) => {
      e.preventDefault();
      e.stopPropagation();
      navigateTo(`/u/${encodeURIComponent(m.host!.username)}`);
    };
    const rating = document.createElement('span');
    rating.className = 'lobby-browser-host-rating';
    rating.textContent = `${m.host.rating}${m.host.provisional ? '?' : ''}`;
    host.appendChild(hostLink);
    host.appendChild(rating);
  } else {
    const guest = document.createElement('span');
    guest.className = 'lobby-browser-host-guest';
    guest.textContent = m.hostGuestName || 'Guest';
    host.appendChild(guest);
  }

  const tc = document.createElement('span');
  tc.className = 'lobby-browser-tc';
  tc.textContent = formatTimeControl(m.timeControl);

  const variantChip = document.createElement('span');
  variantChip.className =
    'lobby-browser-variant ' +
    (m.variant === 'category-registry'
      ? 'lobby-browser-variant--registry'
      : 'lobby-browser-variant--classic');
  variantChip.textContent = m.variant === 'category-registry' ? 'Registry' : 'Classic';

  const ratedBadge = document.createElement('span');
  ratedBadge.className =
    'lobby-browser-badge ' + (m.rated ? 'lobby-browser-badge--rated' : 'lobby-browser-badge--casual');
  ratedBadge.textContent = m.rated ? 'Rated' : 'Casual';

  const waited = document.createElement('span');
  waited.className = 'lobby-browser-waited';
  waited.dataset.createdAt = String(m.createdAt);
  waited.textContent = relativeTime(Date.now() - m.createdAt);

  const join = document.createElement('button');
  join.type = 'button';
  join.className = 'lobby-browser-join';
  join.textContent = 'Join';
  join.onclick = async () => {
    join.disabled = true;
    try {
      await joinMatchByCode(m.code);
    } catch (err) {
      // Special-case the active-match 409 — the user has another live game
      // and the row's "Unavailable" copy would be misleading. Bounce them
      // into the resume flow instead, but only if we can find the lobby
      // wrap in the DOM (defensive: the row should always live inside it).
      const active = (err as Error & {
        activeMatch?: { code: string; seat: 'P1' | 'P2' };
      }).activeMatch;
      if (active) {
        const wrap = join.closest('.lobby') as HTMLElement | null;
        const status = wrap?.querySelector<HTMLElement>('[data-role="status"]');
        if (status) setActiveMatchStatus(status, active);
        if (wrap) void refreshActiveMatchBanner(wrap);
        join.disabled = false;
        return;
      }
      // Most likely the match filled while we were looking at it. Surface
      // it in place rather than navigating away; the row will be removed
      // by the WS broadcast anyway within the same tick.
      join.textContent = 'Unavailable';
      setTimeout(() => {
        join.textContent = 'Join';
        join.disabled = false;
      }, 1500);
      void err;
    }
  };

  li.appendChild(host);
  li.appendChild(tc);
  li.appendChild(variantChip);
  li.appendChild(ratedBadge);
  li.appendChild(waited);
  li.appendChild(join);
  return li;
}

function formatTimeControl(tc: TimeControlConfig): string {
  if (!tc) return 'Untimed';
  const mins = Math.round(tc.totalMs / 60_000);
  const inc = Math.round(tc.incrementMs / 1_000);
  return inc > 0 ? `${mins}+${inc}` : `${mins} min`;
}

function relativeTime(elapsedMs: number): string {
  const s = Math.max(0, Math.floor(elapsedMs / 1000));
  if (s < 60) return `${s}s waiting`;
  const m = Math.floor(s / 60);
  return `${m}m waiting`;
}

/**
 * Thin auto-reconnecting wrapper over `/ws/lobby`. Exponential backoff up
 * to ~10s; hot-path uses the message handler, cold path (reconnect) calls
 * `onReconnect` so the caller can re-seed over HTTP.
 */
function openLobbyWebSocket(
  onMessage: (msg: LobbyServerMsg) => void,
  onReconnect: () => void,
): () => void {
  let ws: WebSocket | null = null;
  let backoffMs = 500;
  let retryTimer: ReturnType<typeof setTimeout> | null = null;
  let disposed = false;

  const connect = () => {
    if (disposed) return;
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    ws = new WebSocket(`${proto}//${window.location.host}/ws/lobby`);
    ws.onopen = () => {
      backoffMs = 500;
    };
    ws.onmessage = (e) => {
      try {
        const msg = JSON.parse(String(e.data)) as LobbyServerMsg;
        onMessage(msg);
      } catch {
        /* ignore malformed frame */
      }
    };
    const scheduleRetry = () => {
      if (disposed) return;
      if (retryTimer) return;
      retryTimer = setTimeout(() => {
        retryTimer = null;
        onReconnect();
        connect();
      }, backoffMs);
      backoffMs = Math.min(backoffMs * 2, 10_000);
    };
    ws.onclose = scheduleRetry;
    ws.onerror = scheduleRetry;
  };

  connect();
  return () => {
    disposed = true;
    if (retryTimer) clearTimeout(retryTimer);
    if (ws) ws.close(1000, 'disposed');
  };
}

/**
 * Banner shown above an online game. Reports only the *local* client's
 * connection to the server — opponent presence is communicated separately
 * via a dot on the opponent's player bar (see `renderPlayerBar`).
 */
export function renderOnlineHeader(opts: {
  code: string;
  seat: 'P1' | 'P2';
  status: ConnectionStatus;
}): HTMLElement {
  injectLobbyStyles();
  const bar = document.createElement('div');
  bar.className = 'online-bar';

  const codeEl = document.createElement('div');
  codeEl.className = 'online-bar-code';
  const shareUrl = `${location.origin}/play?match=${opts.code}`;
  codeEl.innerHTML = `
    <span class="online-bar-label">Match code</span>
    <span class="online-bar-value">${opts.code}</span>
    <button type="button" class="online-bar-copy" data-action="copy-code" title="Copy code">⧉</button>
    <button type="button" class="online-bar-copy" data-action="copy-link" title="Copy invite link">link</button>
  `;

  const seatLabel = document.createElement('div');
  seatLabel.className = `online-bar-seat seat-${opts.seat.toLowerCase()}`;
  seatLabel.textContent = `You are ${opts.seat}`;

  const statusEl = document.createElement('div');
  statusEl.className = 'online-bar-status';
  statusEl.dataset.status = opts.status;
  statusEl.textContent = connectionStatusLabel(opts.status);

  const leaveBtn = document.createElement('button');
  leaveBtn.type = 'button';
  leaveBtn.className = 'online-bar-leave';
  leaveBtn.textContent = 'Leave';
  leaveBtn.onclick = () => navigateTo('/');

  bar.append(codeEl, seatLabel, statusEl, leaveBtn);

  bar.querySelector<HTMLButtonElement>('[data-action="copy-code"]')!.onclick = () => {
    void navigator.clipboard.writeText(opts.code);
  };
  bar.querySelector<HTMLButtonElement>('[data-action="copy-link"]')!.onclick = () => {
    void navigator.clipboard.writeText(shareUrl);
  };

  return bar;
}

/**
 * Full-board placeholder shown while the WebSocket is mid-handshake or has
 * been rejected by the server. Rendered in place of the actual game board
 * so we never paint a fake (locally-shuffled) game underneath the
 * disconnect banner.
 */
export function renderConnectionPlaceholder(opts: {
  status: ConnectionStatus;
  seat: 'P1' | 'P2';
}): HTMLElement {
  injectLobbyStyles();
  const card = document.createElement('div');
  card.className = 'connection-placeholder';

  if (opts.status === 'seat-occupied') {
    card.innerHTML = `
      <div class="connection-placeholder__icon">⛔</div>
      <h2 class="connection-placeholder__title">${opts.seat} is already connected elsewhere</h2>
      <p class="connection-placeholder__sub">
        Another tab or device is currently holding this seat. Close it (or wait
        about 30 seconds for it to time out) and then come back here.
      </p>
      <button type="button" class="connection-placeholder__back">Back to lobby</button>
    `;
    card.querySelector<HTMLButtonElement>('.connection-placeholder__back')!.onclick = () => {
      navigateTo('/');
    };
  } else if (opts.status === 'closed' || opts.status === 'error') {
    card.innerHTML = `
      <div class="connection-placeholder__icon">⚠</div>
      <h2 class="connection-placeholder__title">Couldn't connect to this match</h2>
      <p class="connection-placeholder__sub">The server may be unavailable, or this match no longer exists.</p>
      <button type="button" class="connection-placeholder__back">Back to lobby</button>
    `;
    card.querySelector<HTMLButtonElement>('.connection-placeholder__back')!.onclick = () => {
      navigateTo('/');
    };
  } else {
    const subText =
      opts.status === 'reconnecting'
        ? 'Connection lost. Trying to reconnect…'
        : `Waiting for the server to seat you as ${opts.seat}.`;
    const headline =
      opts.status === 'reconnecting' ? 'Reconnecting…' : 'Connecting to match…';
    card.innerHTML = `
      <div class="connection-placeholder__spinner" aria-hidden="true"></div>
      <h2 class="connection-placeholder__title">${headline}</h2>
      <p class="connection-placeholder__sub">${subText}</p>
    `;
  }

  return card;
}

/** Human-readable label for the online-bar status pill. */
function connectionStatusLabel(status: ConnectionStatus): string {
  switch (status) {
    case 'connected':
      return 'Connected';
    case 'connecting':
      return 'Connecting…';
    case 'reconnecting':
      return 'Reconnecting…';
    case 'closed':
      return 'Disconnected';
    case 'error':
      return 'Connection error';
    case 'seat-occupied':
      return 'Seat in use';
    case 'aborted':
      // Shown for a single frame in practice — the status listener in
      // main.ts replaces() to `/` the moment we flip to 'aborted'. The
      // label is here so exhaustiveness checking keeps us honest if the
      // navigation is ever deferred or skipped.
      return 'Match aborted';
  }
}

const GUEST_TAG_KEY = 'blotto:guestTag';

/** A stable-per-session display tag for a logged-out player (e.g.
 *  "Guest-7Q2K"), so multiple guests are distinguishable in the lobby.
 *  Generated once per browser session and reused. */
function guestTag(): string {
  try {
    const existing = sessionStorage.getItem(GUEST_TAG_KEY);
    if (existing) return existing;
  } catch {
    /* sessionStorage unavailable (private mode) — fall through */
  }
  // No-ambiguous alphabet (no 0/O/1/I) so the tag is easy to read aloud.
  const alpha = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
  let s = '';
  for (let i = 0; i < 4; i++) s += alpha[Math.floor(Math.random() * alpha.length)];
  const tag = `Guest-${s}`;
  try {
    sessionStorage.setItem(GUEST_TAG_KEY, tag);
  } catch {
    /* ignore: a non-persistent tag still works for this page load */
  }
  return tag;
}

export function getStoredToken(code: string): string | null {
  try {
    return sessionStorage.getItem(TOKEN_PREFIX + code);
  } catch {
    return null;
  }
}

/** Persist a seat token under the same `TOKEN_PREFIX + code` key the
 *  lobby uses, so the legacy `getStoredToken` fast-path keeps working
 *  for subsequent reloads. Failures (Safari private mode, full quota)
 *  are non-fatal — we just won't have a fast-reload optimisation. */
export function storeToken(code: string, token: string): void {
  try {
    sessionStorage.setItem(TOKEN_PREFIX + code, token);
  } catch {
    // ignore: stale token cache is a soft failure.
  }
}

function setStatus(el: HTMLElement, text: string, isError = false) {
  // Reset any decorative variants from the active-match prompt so a
  // subsequent plain-text status (e.g. "Creating match…") doesn't
  // inherit the framed box.
  el.classList.remove('lobby-status--active-match');
  el.textContent = text;
  el.classList.toggle('lobby-status--error', isError);
}

function navigateTo(href: string) {
  window.location.href = href;
}

let stylesInjected = false;
function injectLobbyStyles() {
  if (stylesInjected) return;
  stylesInjected = true;
  const style = document.createElement('style');
  style.id = 'blotto-lobby-styles';
  style.textContent = LOBBY_CSS;
  document.head.appendChild(style);
}

const LOBBY_CSS = `
.lobby {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: flex-start;
  min-height: calc(100vh - 80px);
  padding: 0 16px 32px;
}
.lobby {
  padding-top: 0;
}
.lobby-card { margin-top: 14px; }
.lobby-card {
  width: 100%;
  max-width: 720px;
  background: linear-gradient(165deg, #131c34 0%, #0d1426 100%);
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  border-radius: 16px;
  padding: 28px 32px 24px;
  box-shadow: 0 24px 48px rgba(0,0,0,0.4), inset 0 1px 0 rgba(255,255,255,0.05);
}
.lobby-header { margin-bottom: 14px; }
.lobby-tagline {
  font-family: 'Playfair Display', serif;
  font-size: 13px;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: var(--gold, #d4a74a);
  margin-bottom: 2px;
}
.lobby-heading {
  font-family: 'Playfair Display', serif;
  font-size: 26px;
  font-weight: 700;
  letter-spacing: 0.02em;
  margin: 0;
  color: var(--text, #e8e6e3);
}
/* ── Variant pill bar ────────────────────────────────────────────── */
.lobby-variant-bar {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 10px 14px;
  margin-bottom: 16px;
  background: rgba(255,255,255,0.03);
  border: 1px solid var(--border-subtle, rgba(255,255,255,0.08));
  border-radius: 999px;
  flex-wrap: wrap;
}
.lobby-variant-bar-label {
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--text-dim, #8a9bb0);
  flex-shrink: 0;
}
.lobby-variant-segmented {
  display: inline-flex;
  background: rgba(0,0,0,0.3);
  border-radius: 999px;
  padding: 3px;
}
.lobby-variant-pill {
  position: relative;
  cursor: pointer;
  user-select: none;
}
.lobby-variant-pill input {
  position: absolute;
  inset: 0;
  opacity: 0;
  cursor: pointer;
}
.lobby-variant-pill > span {
  display: inline-block;
  padding: 5px 14px;
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.04em;
  color: var(--text-dim, #8a9bb0);
  border-radius: 999px;
  transition: color 0.15s, background 0.15s;
}
.lobby-variant-pill:hover > span { color: var(--text, #e8e6e3); }
.lobby-variant-pill input:checked ~ span {
  background: linear-gradient(140deg, #d4a74a 0%, #b88a2c 100%);
  color: #1a1208;
}
.lobby-variant-bar-hint {
  font-size: 11px;
  font-style: italic;
  color: var(--text-dim, #8a9bb0);
  flex: 1;
  min-width: 200px;
}
/* ── Two-column grid: quick-pair on the left, secondary on right ── */
.lobby-grid {
  display: grid;
  grid-template-columns: 1fr minmax(220px, 240px);
  gap: 16px;
  margin-bottom: 12px;
}
@media (max-width: 720px) {
  .lobby-grid { grid-template-columns: 1fr; }
}
.lobby-grid-main, .lobby-grid-side { min-width: 0; }
.lobby-section-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  margin-bottom: 10px;
  gap: 12px;
}
.lobby-section-head-left {
  display: flex;
  align-items: baseline;
  gap: 8px;
  min-width: 0;
}
.lobby-quick-variant {
  font-size: 10px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  padding: 2px 8px;
  border-radius: 999px;
  border: 1px solid transparent;
  white-space: nowrap;
}
.lobby-quick-variant--classic {
  background: rgba(110, 168, 255, 0.16);
  border-color: rgba(110, 168, 255, 0.4);
  color: #8fc0ff;
}
.lobby-quick-variant--registry {
  background: rgba(180, 140, 255, 0.16);
  border-color: rgba(180, 140, 255, 0.4);
  color: #c3a6ff;
}
.lobby-section-title {
  font-family: 'Playfair Display', serif;
  font-size: 16px;
  font-weight: 700;
  margin: 0;
  color: var(--text, #e8e6e3);
}
.lobby-section-sub {
  font-size: 11.5px;
  color: var(--text-dim, #8a9bb0);
}
/* ── Quick-pair tiles ────────────────────────────────────────────── */
.lobby-tc-grid {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 8px;
}
.lobby-tc-tile {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 4px;
  padding: 22px 6px;
  min-height: 84px;
  background: rgba(255,255,255,0.04);
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  border-radius: 10px;
  cursor: pointer;
  transition: background 0.15s, border-color 0.15s, transform 0.05s;
  font: inherit;
  color: var(--text, #e8e6e3);
}
.lobby-tc-tile:hover {
  background: linear-gradient(140deg, rgba(212,167,74,0.18) 0%, rgba(184,138,44,0.06) 100%);
  border-color: rgba(212,167,74,0.55);
}
.lobby-tc-tile:active { transform: translateY(1px); }
.lobby-tc-tile:disabled { opacity: 0.5; cursor: progress; }
.lobby-tc-tile-label {
  font-size: 17px;
  font-weight: 700;
  letter-spacing: 0.02em;
  font-variant-numeric: tabular-nums;
}
.lobby-tc-tile-sub {
  font-size: 10px;
  text-transform: uppercase;
  letter-spacing: 0.12em;
  color: var(--text-dim, #8a9bb0);
}
.lobby-tc-tile:hover .lobby-tc-tile-sub { color: rgba(212,167,74,0.85); }
.lobby-quick-options {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-top: 10px;
  flex-wrap: wrap;
}
/* ── Sidebar: Bot, Local, Join ───────────────────────────────────── */
.lobby-grid-side {
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.lobby-side-btn {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 12px 14px;
  background: rgba(255,255,255,0.04);
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  border-radius: 10px;
  font: inherit;
  text-align: left;
  color: var(--text, #e8e6e3);
  cursor: pointer;
  transition: background 0.15s, border-color 0.15s, transform 0.05s;
}
.lobby-side-btn:hover {
  background: rgba(255,255,255,0.08);
  border-color: rgba(255,255,255,0.22);
}
.lobby-side-btn:active { transform: translateY(1px); }
.lobby-side-text {
  display: flex;
  flex-direction: column;
  flex: 1;
  min-width: 0;
}
.lobby-side-title { font-size: 14px; font-weight: 600; }
.lobby-side-sub {
  font-size: 11px;
  color: var(--text-dim, #8a9bb0);
  margin-top: 1px;
}
.lobby-side-arrow {
  font-size: 18px;
  color: var(--text-dim, #8a9bb0);
  flex-shrink: 0;
}
.lobby-side-btn:hover .lobby-side-arrow { color: var(--gold, #d4a74a); }
.lobby-side-join {
  margin-top: 4px;
  padding: 10px 12px;
  background: rgba(255,255,255,0.025);
  border: 1px dashed rgba(255,255,255,0.12);
  border-radius: 10px;
}
.lobby-side-join-label {
  display: block;
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--text-dim, #8a9bb0);
  margin-bottom: 6px;
}
.lobby-side-join-row {
  display: flex;
  gap: 6px;
}
.lobby-side-join-row input {
  flex: 1;
  min-width: 0;
  padding: 7px 8px;
  font: inherit;
  font-size: 14px;
  letter-spacing: 0.18em;
  text-align: center;
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  border-radius: 6px;
  background: rgba(0,0,0,0.25);
  color: var(--text, #e8e6e3);
  text-transform: uppercase;
}
.lobby-side-join-row input:focus {
  outline: none;
  border-color: var(--gold, #d4a74a);
  box-shadow: 0 0 0 2px var(--gold-glow, rgba(212,167,74,0.15));
}
.lobby-side-join-row button {
  padding: 7px 12px;
  font: inherit;
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  background: var(--gold, #d4a74a);
  color: #1a1208;
  border: 1px solid var(--gold, #d4a74a);
  border-radius: 6px;
  cursor: pointer;
}
.lobby-side-join-row button:hover { background: #e8bc61; border-color: #e8bc61; }
/* ── Custom-match disclosure ─────────────────────────────────────── */
.lobby-custom {
  margin: 6px 0 14px;
  border: 1px dashed var(--border-subtle, rgba(255,255,255,0.08));
  border-radius: 10px;
  background: rgba(255,255,255,0.02);
}
.lobby-custom > summary {
  list-style: none;
  cursor: pointer;
  padding: 10px 14px;
  display: flex;
  align-items: center;
  gap: 10px;
  user-select: none;
}
.lobby-custom > summary::-webkit-details-marker { display: none; }
.lobby-custom > summary::before {
  content: '▸';
  color: var(--text-dim, #8a9bb0);
  font-size: 11px;
  transition: transform 0.15s;
}
.lobby-custom[open] > summary::before { transform: rotate(90deg); }
.lobby-custom-title {
  font-size: 13px;
  font-weight: 600;
  color: var(--text, #e8e6e3);
}
.lobby-custom-sub {
  font-size: 11.5px;
  color: var(--text-dim, #8a9bb0);
}
.lobby-custom-body {
  padding: 4px 14px 14px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.lobby-custom-row {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.lobby-custom-row--vis { gap: 14px; }
.lobby-custom-create {
  align-self: flex-start;
  font: inherit;
  font-size: 13px;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  padding: 9px 18px;
  border-radius: 999px;
  border: 1px solid rgba(212, 167, 74, 0.6);
  background: linear-gradient(140deg, #d4a74a 0%, #b88a2c 100%);
  color: #1a1208;
  cursor: pointer;
  transition: filter 0.15s, transform 0.05s;
}
.lobby-custom-create:hover { filter: brightness(1.08); }
.lobby-custom-create:active { transform: translateY(1px); }
.lobby-custom-create:disabled { opacity: 0.6; cursor: progress; }
.lobby-active-match {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 12px 16px;
  margin-bottom: 18px;
  border: 1px solid rgba(212, 167, 74, 0.45);
  background: linear-gradient(140deg, rgba(212, 167, 74, 0.12) 0%, rgba(184, 138, 44, 0.05) 100%);
  border-radius: 10px;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
}
.lobby-active-match[hidden] { display: none; }
.lobby-active-match__meta {
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
}
.lobby-active-match__label {
  font-size: 11px;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--gold, #d4a74a);
  font-weight: 600;
}
.lobby-active-match__coderow {
  display: flex;
  align-items: baseline;
  gap: 8px;
  flex-wrap: wrap;
}
.lobby-active-match__code {
  font-family: 'JetBrains Mono', 'IBM Plex Mono', monospace;
  font-weight: 700;
  font-size: 16px;
  letter-spacing: 0.06em;
  color: var(--text, #e8e6e3);
}
.lobby-active-match__seat {
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.04em;
  padding: 2px 8px;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.06);
  color: var(--text-muted, rgba(232, 234, 241, 0.7));
}
.lobby-active-match__seat.seat-p1 { color: #6ea8ff; background: rgba(110, 168, 255, 0.12); }
.lobby-active-match__seat.seat-p2 { color: #f485c0; background: rgba(244, 133, 192, 0.12); }
.lobby-active-match__resume {
  font: inherit;
  font-size: 13px;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  padding: 9px 18px;
  border-radius: 999px;
  border: 1px solid rgba(212, 167, 74, 0.6);
  background: linear-gradient(140deg, #d4a74a 0%, #b88a2c 100%);
  color: #1a1208;
  cursor: pointer;
  transition: background 0.15s, transform 0.05s, box-shadow 0.15s;
  flex-shrink: 0;
}
.lobby-active-match__resume:hover {
  background: linear-gradient(140deg, #e1b552 0%, #c2942f 100%);
  box-shadow: 0 8px 18px rgba(212, 167, 74, 0.25);
}
.lobby-active-match__resume:active { transform: translateY(1px); }
.lobby-status__link {
  color: var(--gold, #d4a74a);
  text-decoration: underline;
  cursor: pointer;
}
.lobby-status__link:hover { color: #f5d68a; }
.lobby-tc-label {
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--text-dim, #8a9bb0);
  flex-shrink: 0;
}
.lobby-tc-select {
  font: inherit;
  font-size: 13px;
  padding: 7px 28px 7px 12px;
  background-color: rgba(0, 0, 0, 0.25);
  background-image: linear-gradient(45deg, transparent 50%, var(--text-dim, #8a9bb0) 50%),
                    linear-gradient(135deg, var(--text-dim, #8a9bb0) 50%, transparent 50%);
  background-position: right 12px top 50%, right 7px top 50%;
  background-size: 5px 5px, 5px 5px;
  background-repeat: no-repeat;
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  border-radius: 8px;
  color: var(--text, #e8e6e3);
  cursor: pointer;
  appearance: none;
  -webkit-appearance: none;
  -moz-appearance: none;
}
.lobby-tc-select:hover { border-color: rgba(255,255,255,0.22); }
.lobby-tc-select:focus {
  outline: none;
  border-color: var(--gold, #d4a74a);
  box-shadow: 0 0 0 3px var(--gold-glow, rgba(212,167,74,0.15));
}
.lobby-status {
  margin-top: 18px;
  min-height: 20px;
  font-size: 13px;
  color: var(--text-dim, #8a9bb0);
}
.lobby-status--error { color: #ff8a7a; }
.lobby-status--active-match {
  display: flex;
  gap: 10px;
  align-items: flex-start;
  padding: 10px 12px;
  border-radius: 10px;
  border: 1px solid rgba(255, 138, 122, 0.55);
  background: rgba(60, 18, 16, 0.55);
  color: #ffdcd3;
  box-shadow: 0 0 0 3px rgba(255, 138, 122, 0.08);
  min-height: unset;
  font-weight: 500;
  line-height: 1.45;
  letter-spacing: 0.01em;
}
.lobby-status--active-match .lobby-status__icon {
  flex: 0 0 auto;
  width: 18px;
  height: 18px;
  border-radius: 50%;
  background: #ff8a7a;
  color: #2a0a04;
  font-weight: 800;
  font-size: 12px;
  display: flex;
  align-items: center;
  justify-content: center;
  line-height: 1;
  margin-top: 1px;
}
.lobby-status--active-match .lobby-status__body { flex: 1 1 auto; min-width: 0; }
.lobby-status--active-match .lobby-status__link {
  color: #ffe2c2;
  font-weight: 700;
  text-decoration: underline;
}
.lobby-status--active-match .lobby-status__link:hover { color: #fff1d6; }

.lobby-footer {
  margin-top: 24px;
  padding-top: 18px;
  border-top: 1px solid var(--border-subtle, rgba(255,255,255,0.08));
  display: flex;
  justify-content: center;
  align-items: center;
  gap: 10px;
}
.lobby-footer-sep { color: var(--text-dim, #8a9bb0); opacity: 0.6; }
.lobby-footer-link {
  font-size: 13px;
  color: var(--text-dim, #8a9bb0);
  text-decoration: none;
  letter-spacing: 0.02em;
  transition: color 0.15s;
}
.lobby-footer-link:hover {
  color: var(--gold, #d4a74a);
}

/* Rated toggle (in Quick pair options row + inside Custom body) */
.lobby-rated-label {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12.5px;
  color: var(--text-dim, #8a9bb0);
  cursor: pointer;
  user-select: none;
}
.lobby-rated-label input[type="checkbox"] {
  accent-color: var(--gold, #d4a74a);
  margin: 0;
}
.lobby-rated-label input[type="checkbox"]:disabled {
  cursor: not-allowed;
  opacity: 0.5;
}
.lobby-rated-label:hover { color: var(--text, #e8e6e3); }
.lobby-rated-note {
  font-size: 11px;
  color: var(--text-dim, #8a9bb0);
  line-height: 1.4;
  font-style: italic;
}
.lobby-rated-note:empty { display: none; }

/* Public/Invite radios — used inside Custom body */
.lobby-visibility-label {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12.5px;
  color: var(--text-dim, #8a9bb0);
  cursor: pointer;
  user-select: none;
}
.lobby-visibility-label input[type="radio"] {
  accent-color: var(--gold, #d4a74a);
  margin: 0;
}
.lobby-visibility-label:hover { color: var(--text, #e8e6e3); }

/* Custom-match modal (opened from the sidebar) */
.lobby-modal-backdrop {
  position: fixed;
  inset: 0;
  background: rgba(5, 10, 22, 0.6);
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 1000;
  padding: 20px;
  backdrop-filter: blur(3px);
}
.lobby-modal {
  width: 100%;
  max-width: 440px;
  background: linear-gradient(165deg, #131c34 0%, #0d1426 100%);
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  border-radius: 14px;
  padding: 24px;
  color: var(--text, #e8e6e3);
  box-shadow: 0 24px 48px rgba(0,0,0,0.5);
}
.lobby-modal-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 6px;
}
.lobby-modal-head h2 {
  font-family: 'Playfair Display', serif;
  font-size: 20px;
  margin: 0;
  font-weight: 700;
}
.lobby-modal-close {
  background: transparent;
  border: none;
  color: var(--text-dim, #8a9bb0);
  font-size: 22px;
  line-height: 1;
  cursor: pointer;
  padding: 2px 8px;
  border-radius: 6px;
}
.lobby-modal-close:hover { background: rgba(255,255,255,0.06); color: var(--text, #e8e6e3); }
.lobby-modal-sub {
  font-size: 12.5px;
  color: var(--text-dim, #8a9bb0);
  margin: 0 0 16px;
}
.lobby-modal-sub strong { color: var(--gold, #d4a74a); }
.lobby-modal-row {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  margin-bottom: 14px;
}
.lobby-modal .lobby-custom-create { margin-top: 4px; }

/* Lobby browser — live list of open public matches */
.lobby-browser {
  margin-top: 20px;
  padding-top: 18px;
  border-top: 1px solid var(--border-subtle, rgba(255,255,255,0.08));
}
.lobby-browser-header {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  margin-bottom: 10px;
}
.lobby-browser-filters {
  display: flex;
  align-items: center;
  gap: 14px;
  flex-wrap: wrap;
  margin-bottom: 10px;
}
.lobby-filter {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 11.5px;
  color: var(--text-dim, #8a9bb0);
}
.lobby-filter select {
  font: inherit;
  font-size: 12px;
  padding: 3px 6px;
  border-radius: 6px;
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  background: rgba(0,0,0,0.25);
  color: var(--text, #e8e6e3);
}
.lobby-filter--check { cursor: pointer; user-select: none; }
.lobby-filter--check input { accent-color: var(--gold, #d4a74a); margin: 0; }
.lobby-browser-header h3 {
  margin: 0;
  font-family: 'Playfair Display', serif;
  font-size: 15px;
  font-weight: 700;
  color: var(--text, #e8e6e3);
  letter-spacing: 0.02em;
}
.lobby-browser-hint {
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  color: var(--text-dim, #8a9bb0);
}
.lobby-browser-list {
  list-style: none;
  padding: 0;
  margin: 0;
  max-height: 240px;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.lobby-browser-empty {
  padding: 20px 12px;
  font-size: 13px;
  color: var(--text-dim, #8a9bb0);
  text-align: center;
  border: 1px dashed var(--border-subtle, rgba(255,255,255,0.08));
  border-radius: 10px;
}
.lobby-browser-row {
  display: grid;
  grid-template-columns: minmax(0, 1.4fr) auto auto auto auto auto;
  align-items: center;
  gap: 10px 14px;
  padding: 8px 12px;
  background: rgba(255,255,255,0.03);
  border: 1px solid var(--border-subtle, rgba(255,255,255,0.08));
  border-radius: 10px;
  transition: background 0.15s, border-color 0.15s;
  font-size: 13px;
}
.lobby-browser-row:hover {
  background: rgba(255,255,255,0.055);
  border-color: var(--border-mid, rgba(255,255,255,0.14));
}
@media (max-width: 540px) {
  .lobby-browser-row {
    grid-template-columns: 1fr auto;
    grid-auto-flow: row;
  }
  .lobby-browser-row > .lobby-browser-tc,
  .lobby-browser-row > .lobby-browser-variant,
  .lobby-browser-row > .lobby-browser-badge,
  .lobby-browser-row > .lobby-browser-waited { grid-column: 1; }
  .lobby-browser-row > .lobby-browser-join { grid-row: 1 / span 5; }
}
.lobby-browser-badge {
  display: inline-flex;
  align-items: center;
  font-size: 10px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  padding: 2px 7px;
  border-radius: 999px;
  border: 1px solid transparent;
  line-height: 1.2;
}
.lobby-browser-badge--rated {
  background: rgba(212, 167, 74, 0.16);
  border-color: rgba(212, 167, 74, 0.45);
  color: #f0d086;
}
.lobby-browser-badge--casual {
  background: rgba(138, 155, 176, 0.14);
  border-color: rgba(138, 155, 176, 0.28);
  color: var(--text-dim, #8a9bb0);
}
.lobby-browser-tc {
  font-size: 12px;
  font-variant-numeric: tabular-nums;
  letter-spacing: 0.04em;
  color: var(--text, #e8e6e3);
  font-weight: 600;
}
.lobby-browser-variant {
  display: inline-flex;
  align-items: center;
  font-size: 10px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  padding: 2px 7px;
  border-radius: 999px;
  border: 1px solid transparent;
  line-height: 1.2;
}
.lobby-browser-variant--classic {
  background: rgba(110, 168, 255, 0.12);
  border-color: rgba(110, 168, 255, 0.35);
  color: #8fc0ff;
}
.lobby-browser-variant--registry {
  background: rgba(180, 140, 255, 0.12);
  border-color: rgba(180, 140, 255, 0.35);
  color: #c3a6ff;
}
.lobby-browser-host {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 13px;
  min-width: 0;
}
.lobby-browser-host-name {
  color: var(--text, #e8e6e3);
  text-decoration: none;
  font-weight: 600;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.lobby-browser-host-name:hover {
  color: var(--gold, #d4a74a);
  text-decoration: underline;
}
.lobby-browser-host-rating {
  color: var(--text-dim, #8a9bb0);
  font-variant-numeric: tabular-nums;
}
.lobby-browser-host-guest {
  color: var(--text-dim, #8a9bb0);
  font-style: italic;
  font-size: 12px;
}
.lobby-browser-waited {
  font-size: 11px;
  color: var(--text-dim, #8a9bb0);
  font-variant-numeric: tabular-nums;
  letter-spacing: 0.02em;
}
.lobby-browser-join {
  font: inherit;
  font-size: 12.5px;
  font-weight: 700;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  padding: 6px 14px;
  background: var(--gold, #d4a74a);
  color: #131c34;
  border: 1px solid var(--gold, #d4a74a);
  border-radius: 8px;
  cursor: pointer;
  transition: background 0.15s, border-color 0.15s, opacity 0.15s;
}
.lobby-browser-join:hover:not(:disabled) {
  background: #e8bc61;
  border-color: #e8bc61;
}
.lobby-browser-join:disabled {
  opacity: 0.6;
  cursor: not-allowed;
}

/* Online-bar (rendered above the game when in online mode) */
.online-bar {
  display: flex;
  align-items: center;
  gap: 14px;
  padding: 8px 14px;
  margin: 0 auto 12px;
  max-width: 1200px;
  background: rgba(15, 22, 40, 0.85);
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  border-radius: 999px;
  font-size: 13px;
  flex-wrap: wrap;
}
.online-bar-code { display: flex; align-items: center; gap: 8px; }
.online-bar-label { color: var(--text-dim, #8a9bb0); font-size: 11px; letter-spacing: 0.1em; text-transform: uppercase; }
.online-bar-value {
  font-family: 'Playfair Display', serif;
  font-weight: 700;
  font-size: 18px;
  letter-spacing: 0.18em;
  color: var(--gold, #d4a74a);
}
.online-bar-copy {
  font: inherit;
  font-size: 12px;
  background: rgba(255,255,255,0.06);
  border: 1px solid var(--border-subtle, rgba(255,255,255,0.08));
  color: var(--text-dim, #8a9bb0);
  border-radius: 999px;
  padding: 3px 10px;
  cursor: pointer;
}
.online-bar-copy:hover { color: var(--text, #e8e6e3); border-color: rgba(255,255,255,0.2); }
.online-bar-seat { font-weight: 600; }
.online-bar-seat.seat-p1 { color: var(--p1, #7db4f0); }
.online-bar-seat.seat-p2 { color: var(--p2, #f0a0c0); }
.online-bar-status {
  margin-left: auto;
  display: inline-flex;
  align-items: center;
  gap: 8px;
  color: var(--text-dim, #8a9bb0);
}
.online-bar-status::before {
  content: '';
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--text-dim, #8a9bb0);
  box-shadow: 0 0 6px rgba(255,255,255,0.2);
}
.online-bar-status[data-status="connected"]::before { background: #6fdc8c; box-shadow: 0 0 6px rgba(111,220,140,0.6); }
.online-bar-status[data-status="connecting"]::before,
.online-bar-status[data-status="reconnecting"]::before { background: var(--gold, #d4a74a); animation: online-bar-pulse 1.2s ease-in-out infinite; }
.online-bar-status[data-status="closed"]::before,
.online-bar-status[data-status="error"]::before,
.online-bar-status[data-status="seat-occupied"]::before { background: #ff8a7a; }
@keyframes online-bar-pulse {
  0%, 100% { opacity: 0.6; }
  50%      { opacity: 1; }
}
.online-bar-leave {
  font: inherit;
  font-size: 12px;
  background: transparent;
  color: var(--text-dim, #8a9bb0);
  border: 1px solid var(--border-subtle, rgba(255,255,255,0.08));
  padding: 4px 12px;
  border-radius: 999px;
  cursor: pointer;
}
.online-bar-leave:hover { color: var(--text, #e8e6e3); border-color: rgba(255,255,255,0.2); }

/* Full-board placeholder while the WS handshake is in flight or after it
 * was rejected. Sits inside the same #app container as the game board. */
.connection-placeholder {
  margin: 60px auto;
  max-width: 420px;
  padding: 36px 28px 32px;
  text-align: center;
  background: linear-gradient(165deg, #131c34 0%, #0d1426 100%);
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  border-radius: 16px;
  box-shadow: 0 24px 48px rgba(0,0,0,0.4), inset 0 1px 0 rgba(255,255,255,0.05);
  color: var(--text, #e8e6e3);
}
.connection-placeholder__title {
  font-family: 'Playfair Display', serif;
  font-size: 22px;
  font-weight: 700;
  margin: 0 0 8px;
}
.connection-placeholder__sub {
  font-size: 13px;
  color: var(--text-dim, #8a9bb0);
  margin: 0 0 20px;
  line-height: 1.5;
}
.connection-placeholder__icon {
  font-size: 36px;
  line-height: 1;
  margin-bottom: 14px;
  color: #ff8a7a;
}
.connection-placeholder__spinner {
  width: 28px;
  height: 28px;
  margin: 0 auto 16px;
  border-radius: 50%;
  border: 3px solid rgba(212, 167, 74, 0.18);
  border-top-color: var(--gold, #d4a74a);
  animation: connection-placeholder-spin 0.85s linear infinite;
}
@keyframes connection-placeholder-spin {
  to { transform: rotate(360deg); }
}
.connection-placeholder__back {
  font: inherit;
  font-size: 13px;
  font-weight: 600;
  padding: 10px 24px;
  border-radius: 999px;
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  background: rgba(255,255,255,0.04);
  color: var(--text, #e8e6e3);
  cursor: pointer;
  transition: background 0.15s, border-color 0.15s;
}
.connection-placeholder__back:hover {
  background: rgba(255,255,255,0.08);
  border-color: rgba(255,255,255,0.22);
}
`;
