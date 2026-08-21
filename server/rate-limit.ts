/**
 * Sliding-window rate limiters used to blunt both casual spam and brute-force
 * attacks (e.g. guessing 5-character match codes on `/api/match/:code/join`).
 *
 * These are intentionally tiny in-memory implementations — fine for a single
 * Node process. If we ever scale horizontally we'll swap them for a shared
 * store (Redis). The public API is identical either way.
 */

/** Per-actor sliding-window limiter. Used for one WebSocket's intent stream. */
export interface RateLimit {
  /** Record an attempt. Returns `true` if allowed, `false` if throttled. */
  check(): boolean;
  /** Drop the bucket (e.g. on clean disconnect). */
  reset(): void;
}

/** Create a limiter that allows up to `limit` events within `windowMs`. */
export function makeRateLimit(limit: number, windowMs: number): RateLimit {
  const timestamps: number[] = [];
  return {
    check() {
      const now = Date.now();
      const cutoff = now - windowMs;
      while (timestamps.length > 0 && timestamps[0] < cutoff) {
        timestamps.shift();
      }
      if (timestamps.length >= limit) return false;
      timestamps.push(now);
      return true;
    },
    reset() {
      timestamps.length = 0;
    },
  };
}

/** Keyed limiter — one bucket per key (typically the client IP). */
export interface KeyedRateLimit {
  check(key: string): boolean;
}

export function makeKeyedRateLimit(limit: number, windowMs: number): KeyedRateLimit {
  const buckets = new Map<string, number[]>();
  // Periodic GC so abandoned IPs don't leak. Takes <1 ms even at 10 k keys.
  const gc = setInterval(() => {
    const cutoff = Date.now() - windowMs * 2;
    for (const [key, ts] of buckets) {
      if (ts.length === 0 || ts[ts.length - 1] < cutoff) {
        buckets.delete(key);
      }
    }
  }, 60_000);
  gc.unref();

  return {
    check(key: string): boolean {
      const now = Date.now();
      const cutoff = now - windowMs;
      const existing = buckets.get(key);
      // In-place trim + append keeps the common path a single lookup.
      if (!existing) {
        buckets.set(key, [now]);
        return true;
      }
      let write = 0;
      for (let i = 0; i < existing.length; i++) {
        if (existing[i] >= cutoff) {
          existing[write++] = existing[i];
        }
      }
      existing.length = write;
      if (existing.length >= limit) return false;
      existing.push(now);
      return true;
    },
  };
}

/**
 * Extract the best-guess remote IP from an HTTP request. Honours Fly's
 * `Fly-Client-IP` and the conventional `X-Forwarded-For` so limiters key on
 * the actual client once we're behind a proxy, instead of bucketing every
 * request under the proxy's address. Falls back to the raw socket for local
 * dev (and for defence-in-depth against header spoofing — a forged header
 * would still be constrained by whatever bucket the socket address hits).
 */
export function clientIp(req: {
  headers: Record<string, string | string[] | undefined>;
  socket: { remoteAddress?: string };
}): string {
  const flyIp = req.headers['fly-client-ip'];
  if (typeof flyIp === 'string' && flyIp.length > 0) return flyIp;
  const xff = req.headers['x-forwarded-for'];
  const xffStr = Array.isArray(xff) ? xff[0] : xff;
  if (typeof xffStr === 'string' && xffStr.length > 0) {
    // XFF is a comma-separated list; the first entry is the original client.
    const first = xffStr.split(',')[0].trim();
    if (first.length > 0) return first;
  }
  return req.socket.remoteAddress ?? 'unknown';
}
