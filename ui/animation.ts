import type { Card } from '../game/types.ts';
import { createCardEl, createCardBackEl } from './cards.ts';

const FLIGHT_MS = 520;
const EASE = 'cubic-bezier(0.22, 0.85, 0.25, 1)';

let animationsEnabled = true;
const activeAnimations = new Set<Animation>();
const activeFlips = new Set<() => void>();

export function setAnimationsEnabled(enabled: boolean): void {
  animationsEnabled = enabled;
  if (!enabled) finishAllAnimations();
}

export function getAnimationsEnabled(): boolean {
  return animationsEnabled;
}

function track(anim: Animation): Animation {
  activeAnimations.add(anim);
  const cleanup = () => activeAnimations.delete(anim);
  anim.addEventListener('finish', cleanup);
  anim.addEventListener('cancel', cleanup);
  return anim;
}

export function finishAllAnimations(): void {
  for (const anim of Array.from(activeAnimations)) {
    try { anim.finish(); } catch { /* ignore */ }
  }
  activeAnimations.clear();
  for (const finish of Array.from(activeFlips)) {
    try { finish(); } catch { /* ignore */ }
  }
  activeFlips.clear();
}

/** Cubic-Bézier sampler matching the CSS easing curve we use elsewhere
 *  (`cubic-bezier(0.22, 0.85, 0.25, 1)`). The rAF-driven flip animation
 *  needs an in-JS evaluator because it interpolates `transform` by hand
 *  rather than handing keyframes off to the browser. The Newton iteration
 *  inverts `x(t) = t` for a small number of steps — plenty for 60 fps. */
function makeCubicBezier(p1x: number, p1y: number, p2x: number, p2y: number) {
  const cx = 3 * p1x;
  const bx = 3 * (p2x - p1x) - cx;
  const ax = 1 - cx - bx;
  const cy = 3 * p1y;
  const by = 3 * (p2y - p1y) - cy;
  const ay = 1 - cy - by;
  const sampleX = (t: number) => ((ax * t + bx) * t + cx) * t;
  const sampleY = (t: number) => ((ay * t + by) * t + cy) * t;
  const slopeX = (t: number) => (3 * ax * t + 2 * bx) * t + cx;
  return (x: number) => {
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    let t = x;
    for (let i = 0; i < 8; i++) {
      const slope = slopeX(t);
      if (slope === 0) break;
      const dx = sampleX(t) - x;
      t -= dx / slope;
    }
    return sampleY(t);
  };
}
const easeFn = makeCubicBezier(0.22, 0.85, 0.25, 1);

interface FlightOpts {
  faceDown?: boolean;
  duration?: number;
  hideDest?: HTMLElement | null;
  onArrive?: () => void;
}

export function flyCard(
  card: Card | null,
  sourceRect: DOMRect,
  destRect: DOMRect,
  opts: FlightOpts = {},
): Promise<void> {
  if (!animationsEnabled) {
    opts.onArrive?.();
    return Promise.resolve();
  }
  const duration = opts.duration ?? FLIGHT_MS;
  const ghost = card && !opts.faceDown ? createCardEl(card) : createCardBackEl();
  ghost.classList.add('card-flying');
  Object.assign(ghost.style, {
    position: 'fixed',
    left: '0px',
    top: '0px',
    width: `${sourceRect.width}px`,
    height: `${sourceRect.height}px`,
    transformOrigin: 'top left',
    zIndex: '1000',
    pointerEvents: 'none',
    margin: '0',
    boxShadow: '0 14px 32px rgba(0, 0, 0, 0.55), 0 0 0 1px rgba(212, 167, 74, 0.35)',
  });
  document.body.appendChild(ghost);

  if (opts.hideDest) opts.hideDest.style.visibility = 'hidden';

  const sx = destRect.width / sourceRect.width;
  const sy = destRect.height / sourceRect.height;
  const midX = (sourceRect.left + destRect.left) / 2;
  const midY = Math.min(sourceRect.top, destRect.top) - 30;
  const midSx = (1 + sx) / 2 * 1.06;
  const midSy = (1 + sy) / 2 * 1.06;

  const animation = track(ghost.animate(
    [
      {
        transform: `translate(${sourceRect.left}px, ${sourceRect.top}px) scale(1, 1)`,
        boxShadow: '0 14px 32px rgba(0, 0, 0, 0.55), 0 0 0 1px rgba(212, 167, 74, 0.45)',
      },
      {
        transform: `translate(${midX}px, ${midY}px) scale(${midSx}, ${midSy})`,
        boxShadow: '0 24px 44px rgba(0, 0, 0, 0.6), 0 0 0 1px rgba(212, 167, 74, 0.5)',
        offset: 0.5,
      },
      {
        transform: `translate(${destRect.left}px, ${destRect.top}px) scale(${sx}, ${sy})`,
        boxShadow: '0 4px 12px rgba(0, 0, 0, 0.35)',
      },
    ],
    { duration, easing: EASE, fill: 'forwards' },
  ));

  return new Promise<void>((resolve) => {
    let done = false;
    const finish = () => {
      if (done) return;
      done = true;
      ghost.remove();
      if (opts.hideDest) opts.hideDest.style.visibility = '';
      opts.onArrive?.();
      resolve();
    };
    animation.onfinish = finish;
    animation.oncancel = finish;
    setTimeout(finish, duration + 120);
  });
}

export function rectOf(el: Element | null | undefined): DOMRect | null {
  if (!el) return null;
  return el.getBoundingClientRect();
}

export function ensureRectsVisible(elements: (Element | null | undefined)[]): void {
  const valid = elements.filter((el): el is Element => Boolean(el));
  if (valid.length === 0) return;
  const rects = valid.map(el => el.getBoundingClientRect());
  const minTop = Math.min(...rects.map(r => r.top));
  const maxBottom = Math.max(...rects.map(r => r.bottom));
  const vh = window.innerHeight;
  const padding = 40;

  let scrollDelta = 0;
  if (minTop < padding) {
    scrollDelta = minTop - padding;
  } else if (maxBottom > vh - padding) {
    scrollDelta = maxBottom - (vh - padding);
  }
  if (scrollDelta !== 0) {
    window.scrollBy(0, scrollDelta);
  }
}

export function cardKey(card: Card): string {
  return `${card.suit}-${card.rank}`;
}

export function snapshotRectsByKey(
  selector: string,
  attr = 'data-card-key',
): Map<string, DOMRect> {
  const m = new Map<string, DOMRect>();
  document.querySelectorAll(selector).forEach((el) => {
    const key = (el as HTMLElement).getAttribute(attr);
    if (key) m.set(key, el.getBoundingClientRect());
  });
  return m;
}

const FLIP_MS = 360;

/** Duration, per-card stagger and initial delay used by the tower re-sort
 *  cascade that runs after a card is played. Exported so all callers
 *  share one timing. A small initial delay lets the incoming card start
 *  flying before the existing cards begin shifting — this makes the
 *  reshuffle visibly feel like a reaction to the placement, without
 *  hiding the cascade entirely behind the ghost. */
export const TOWER_SORT_DURATION = 520;
export const TOWER_SORT_STAGGER = 70;
export const TOWER_SORT_INITIAL_DELAY = 180;

export interface FlipMoveOpts {
  attr?: string;
  duration?: number;
  /** Per-element delay step. With `stagger > 0`, the first moving element
   *  starts immediately, the next at `stagger` ms, then `2 * stagger`, …
   *  The effect is a cascade rather than a synchronized snap. Order is the
   *  document order returned by `querySelectorAll`. */
  stagger?: number;
  /** Extra delay (ms) applied to every element on top of the per-element
   *  stagger. Used when the sort should visibly follow another animation
   *  — e.g. letting the incoming card land on the tower before the sort
   *  cascade kicks in so the user actually perceives the reshuffle. */
  initialDelay?: number;
}

export function flipMove(
  selector: string,
  beforeRects: Map<string, DOMRect>,
  optsOrAttr: FlipMoveOpts | string = {},
  durationArg = FLIP_MS,
): Promise<void> {
  if (!animationsEnabled) return Promise.resolve();
  const opts: FlipMoveOpts =
    typeof optsOrAttr === 'string' ? { attr: optsOrAttr, duration: durationArg } : optsOrAttr;
  const attr = opts.attr ?? 'data-card-key';
  const duration = opts.duration ?? FLIP_MS;
  const stagger = opts.stagger ?? 0;
  const initialDelay = opts.initialDelay ?? 0;

  // Classical FLIP (First-Last-Invert-Play), driven by hand on rAF:
  //   1. First: `beforeRects` captured the pre-sort layout.
  //   2. Last: the DOM has already been re-rendered into the sorted
  //      layout by `doRender()` before we're invoked.
  //   3. Invert: synchronously apply an inline `transform` that cancels
  //      the difference so each slot visually stays at its old spot on
  //      the very next paint.
  //   4. Play: a single rAF loop reads `performance.now()` each frame
  //      and writes `el.style.transform` directly — no WAAPI, no CSS
  //      transitions, nothing else can fight us for the property. This
  //      sidestepped a class of "snaps" we kept hitting where WAAPI's
  //      `delay`+`fill` failed to override the inline pin we set on the
  //      same frame, leaving the element painted at the new position
  //      for the first frame even though we asked for the old one.
  type Moving = {
    el: HTMLElement;
    dx: number;
    dy: number;
    delay: number;
    done: boolean;
  };
  const moving: Moving[] = [];
  let movingIdx = 0;
  document.querySelectorAll(selector).forEach((el) => {
    const key = (el as HTMLElement).getAttribute(attr);
    if (!key) return;
    const before = beforeRects.get(key);
    if (!before) return;
    const last = el.getBoundingClientRect();
    const dx = before.left - last.left;
    const dy = before.top - last.top;
    if (Math.abs(dx) < 0.5 && Math.abs(dy) < 0.5) return;
    const slot = el as HTMLElement;
    slot.classList.add('slot--animating');
    // A stylesheet rule like `.hand-card { transition: transform 0.18s }`
    // would otherwise interpolate every `style.transform` write we make
    // each frame, leaving the pin and rAF interpolation lagging behind by
    // ~180ms. Forcing `transition: none !important` keeps every transform
    // we set instantaneous; we drop the inline rule again on finish.
    slot.style.setProperty('transition', 'none', 'important');
    // Absolutely-positioned siblings paint in DOM order, so two slots
    // swapping positions would otherwise show the "later" sibling on top
    // mid-motion. Push up-movers (`dy > 0` = `before.top > last.top`)
    // above down-movers so a lower rank sliding up to join its pair never
    // ducks behind the card drifting into its vacated spot.
    slot.style.zIndex = dy > 0 ? '15' : '5';
    // Pin synchronously so the very next paint shows the "old" layout.
    slot.style.transform = `translate(${dx}px, ${dy}px)`;
    moving.push({
      el: slot,
      dx,
      dy,
      delay: initialDelay + stagger * movingIdx,
      done: false,
    });
    movingIdx += 1;
  });

  if (moving.length === 0) return Promise.resolve();

  // Force a reflow so the synchronous pin transforms above are committed
  // as the layout the browser will paint this frame.
  void (moving[0].el as HTMLElement).offsetHeight;

  return new Promise<void>((resolve) => {
    let resolved = false;
    const finishOne = (m: Moving) => {
      if (m.done) return;
      m.done = true;
      m.el.classList.remove('slot--animating');
      m.el.style.zIndex = '';
      m.el.style.transform = '';
      m.el.style.removeProperty('transition');
    };
    const finishAll = () => {
      if (resolved) return;
      resolved = true;
      activeFlips.delete(finishAll);
      for (const m of moving) finishOne(m);
      resolve();
    };
    activeFlips.add(finishAll);

    const start = performance.now();
    const tick = (now: number) => {
      if (resolved) return;
      const t = now - start;
      let allDone = true;
      for (const m of moving) {
        if (m.done) continue;
        const localT = t - m.delay;
        if (localT <= 0) {
          // Still in the delay window — keep the slot pinned at its
          // old spot. Re-write the inline transform every frame in case
          // some other code path (e.g. the `dragend` handler's
          // `clearHandShifts`) wiped it between frames.
          m.el.style.transform = `translate(${m.dx}px, ${m.dy}px)`;
          allDone = false;
        } else if (localT < duration) {
          const p = easeFn(localT / duration);
          const cx = m.dx * (1 - p);
          const cy = m.dy * (1 - p);
          m.el.style.transform = `translate(${cx}px, ${cy}px)`;
          allDone = false;
        } else {
          finishOne(m);
        }
      }
      if (allDone) {
        finishAll();
      } else {
        requestAnimationFrame(tick);
      }
    };
    requestAnimationFrame(tick);
  });
}

export interface HandSpreadResult {
  placeholder: HTMLElement;
  destRect: DOMRect;
  flipDone: Promise<void>;
}

export function spreadHandForDraw(
  handEl: HTMLElement,
  childSelector: string = '.hand-card',
): HandSpreadResult | null {
  if (!animationsEnabled) return null;
  const wrappers = Array.from(handEl.querySelectorAll(childSelector)) as HTMLElement[];
  const beforeRects = wrappers.map((el) => el.getBoundingClientRect());

  const sample = wrappers[0];
  const placeholder = document.createElement('div');
  placeholder.className = 'hand-card hand-card-placeholder';
  placeholder.style.width = sample ? `${sample.offsetWidth}px` : '66px';
  placeholder.style.height = sample ? `${sample.offsetHeight}px` : '92px';
  placeholder.style.visibility = 'hidden';
  placeholder.style.flexShrink = '0';
  placeholder.style.pointerEvents = 'none';
  handEl.appendChild(placeholder);

  const flipPromises: Promise<unknown>[] = [];
  wrappers.forEach((el, i) => {
    const before = beforeRects[i];
    const last = el.getBoundingClientRect();
    const dx = before.left - last.left;
    const dy = before.top - last.top;
    if (Math.abs(dx) < 0.5 && Math.abs(dy) < 0.5) return;
    const anim = track(el.animate(
      [
        { transform: `translate(${dx}px, ${dy}px)` },
        { transform: 'translate(0, 0)' },
      ],
      { duration: FLIP_MS, easing: EASE, fill: 'both' },
    ));
    flipPromises.push(
      new Promise<void>((resolve) => {
        anim.onfinish = () => resolve();
        anim.oncancel = () => resolve();
      }),
    );
  });

  return {
    placeholder,
    destRect: placeholder.getBoundingClientRect(),
    flipDone: Promise.all(flipPromises).then(() => undefined),
  };
}

export function flipFromBeforeRects(
  elements: Element[],
  beforeRects: DOMRect[],
  duration = FLIP_MS,
): Promise<void> {
  if (!animationsEnabled) return Promise.resolve();
  const promises: Promise<unknown>[] = [];
  const count = Math.min(elements.length, beforeRects.length);
  for (let i = 0; i < count; i++) {
    const before = beforeRects[i];
    const last = elements[i].getBoundingClientRect();
    const dx = before.left - last.left;
    const dy = before.top - last.top;
    if (Math.abs(dx) < 0.5 && Math.abs(dy) < 0.5) continue;
    const anim = track((elements[i] as HTMLElement).animate(
      [
        { transform: `translate(${dx}px, ${dy}px)` },
        { transform: 'translate(0, 0)' },
      ],
      { duration, easing: EASE, fill: 'both' },
    ));
    promises.push(
      new Promise<void>((resolve) => {
        anim.onfinish = () => resolve();
        anim.oncancel = () => resolve();
      }),
    );
  }
  return Promise.all(promises).then(() => undefined);
}

export function flipDeckTopToFaceUp(
  card: Card,
  deckRect: DOMRect,
  faceUpRect: DOMRect,
  duration = FLIGHT_MS,
): Promise<void> {
  if (!animationsEnabled) return Promise.resolve();
  const wrapper = document.createElement('div');
  Object.assign(wrapper.style, {
    position: 'fixed',
    left: '0px',
    top: '0px',
    width: `${deckRect.width}px`,
    height: `${deckRect.height}px`,
    perspective: '1000px',
    zIndex: '999',
    pointerEvents: 'none',
    margin: '0',
  });

  const flipper = document.createElement('div');
  Object.assign(flipper.style, {
    position: 'relative',
    width: '100%',
    height: '100%',
    transformStyle: 'preserve-3d',
  });

  const front = createCardBackEl();
  Object.assign(front.style, {
    position: 'absolute',
    inset: '0',
    width: '100%',
    height: '100%',
    backfaceVisibility: 'hidden',
    margin: '0',
  });

  const back = createCardEl(card);
  Object.assign(back.style, {
    position: 'absolute',
    inset: '0',
    width: '100%',
    height: '100%',
    backfaceVisibility: 'hidden',
    transform: 'rotateY(180deg)',
    margin: '0',
    boxShadow: '0 14px 32px rgba(0, 0, 0, 0.55), 0 0 0 1px rgba(212, 167, 74, 0.45)',
  });

  flipper.appendChild(front);
  flipper.appendChild(back);
  wrapper.appendChild(flipper);
  document.body.appendChild(wrapper);

  const wrapperAnim = track(wrapper.animate(
    [
      { transform: `translate(${deckRect.left}px, ${deckRect.top}px)` },
      {
        transform: `translate(${(deckRect.left + faceUpRect.left) / 2}px, ${Math.min(deckRect.top, faceUpRect.top) - 24}px)`,
        offset: 0.5,
      },
      { transform: `translate(${faceUpRect.left}px, ${faceUpRect.top}px)` },
    ],
    { duration, easing: EASE, fill: 'forwards' },
  ));

  const flipAnim = track(flipper.animate(
    [
      { transform: 'rotateY(0deg)' },
      { transform: 'rotateY(180deg)' },
    ],
    { duration, easing: EASE, fill: 'forwards' },
  ));

  return new Promise<void>((resolve) => {
    let done = false;
    let finishedCount = 0;
    const finish = () => {
      finishedCount += 1;
      if (finishedCount < 2 || done) return;
      done = true;
      wrapper.remove();
      resolve();
    };
    wrapperAnim.onfinish = finish;
    wrapperAnim.oncancel = finish;
    flipAnim.onfinish = finish;
    flipAnim.oncancel = finish;
    setTimeout(() => {
      if (done) return;
      done = true;
      wrapper.remove();
      resolve();
    }, duration + 200);
  });
}

/** Per-card target descriptor for the staggered deal-out animation.
 *  - `rect`:    where the ghost should land (the card's final on-board home).
 *  - `element`: the real DOM card we hide for the duration of the flight so
 *               we don't double-render the same card mid-animation.
 *  - `card`:    the actual card identity (null = render a face-down ghost,
 *               which is what the opponent hand and the redacted-deal state
 *               want).
 */
export interface DealTarget {
  rect: DOMRect;
  element: HTMLElement;
  card: Card | null;
}

const DEAL_FLIGHT_MS = 460;
const DEAL_STAGGER_MS = 80;

/** Stagger-fly a batch of cards out of a single source rect (typically the
 *  deck pile) into a list of destination targets. Used by:
 *    1. The initial-deal reveal that runs the moment both seats ready up
 *       (awaiting_ready -> mulligan_window). Both hands deal in parallel.
 *    2. The mulligan re-deal for any seat that accepted the mulligan.
 *
 *  The targets are hidden via `visibility: hidden` while their ghost is in
 *  flight and revealed in the same paint frame as the ghost is removed,
 *  so there's no "two cards visible at once" double-render flicker. We
 *  set `visibility` rather than `display: none` so layout doesn't reflow
 *  during the flight, which would invalidate the `rect` we captured. */
export function animateDealCascade(
  sourceRect: DOMRect,
  targets: DealTarget[],
  opts: { stagger?: number; duration?: number } = {},
): Promise<void> {
  if (!animationsEnabled || targets.length === 0) return Promise.resolve();
  const stagger = opts.stagger ?? DEAL_STAGGER_MS;
  const duration = opts.duration ?? DEAL_FLIGHT_MS;
  const flights: Promise<void>[] = [];
  for (let i = 0; i < targets.length; i++) {
    const t = targets[i];
    t.element.style.visibility = 'hidden';
    flights.push(
      new Promise<void>((resolve) => {
        setTimeout(() => {
          void flyCard(t.card, sourceRect, t.rect, {
            faceDown: t.card === null,
            duration,
            hideDest: t.element,
            onArrive: () => {
              t.element.style.visibility = '';
              resolve();
            },
          });
        }, stagger * i);
      }),
    );
  }
  return Promise.all(flights).then(() => undefined);
}

/** Reverse of {@link animateDealCascade}: fly a batch of cards INTO the
 *  source rect (the deck pile). Used by the mulligan re-deal to animate
 *  the discarded hand returning to the deck before the new hand fans
 *  out. We don't hide the originating elements; the caller is expected
 *  to have already swapped the DOM to the post-mulligan hand by the time
 *  we run, so the "old" cards we're flying back exist only as ghosts.
 *
 *  Each ghost is rendered face-down (the deck shuffle is opaque from
 *  the player's perspective — we don't want to suggest the cards
 *  preserved their identities through the shuffle).
 */
export function animateReturnToDeck(
  sourceRects: DOMRect[],
  deckRect: DOMRect,
  opts: { stagger?: number; duration?: number } = {},
): Promise<void> {
  if (!animationsEnabled || sourceRects.length === 0) return Promise.resolve();
  const stagger = opts.stagger ?? 60;
  const duration = opts.duration ?? 380;
  const flights: Promise<void>[] = [];
  for (let i = 0; i < sourceRects.length; i++) {
    const from = sourceRects[i];
    flights.push(
      new Promise<void>((resolve) => {
        setTimeout(() => {
          void flyCard(null, from, deckRect, {
            faceDown: true,
            duration,
            onArrive: () => resolve(),
          });
        }, stagger * i);
      }),
    );
  }
  return Promise.all(flights).then(() => undefined);
}

export function predictNextHandSlotRect(handEl: Element | null): DOMRect | null {
  if (!handEl) return null;
  const cards = handEl.querySelectorAll('.hand-card');
  if (cards.length === 0) {
    const r = handEl.getBoundingClientRect();
    return new DOMRect(r.left + r.width / 2 - 33, r.top + 8, 66, 92);
  }
  const last = cards[cards.length - 1].getBoundingClientRect();
  const first = cards[0].getBoundingClientRect();
  const gap = cards.length > 1 ? (last.left - first.left) / (cards.length - 1) - last.width : 10;
  return new DOMRect(last.left + last.width + gap, last.top, last.width, last.height);
}
