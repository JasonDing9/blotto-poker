import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  clientIp,
  makeKeyedRateLimit,
  makeRateLimit,
} from '../../server/rate-limit.ts';

describe('makeRateLimit (sliding window, single bucket)', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date('2026-01-01T00:00:00Z'));
  });
  afterEach(() => vi.useRealTimers());

  it('allows up to the limit, then throttles', () => {
    const rl = makeRateLimit(3, 1_000);
    expect(rl.check()).toBe(true);
    expect(rl.check()).toBe(true);
    expect(rl.check()).toBe(true);
    expect(rl.check()).toBe(false);
  });

  it('re-admits events after the window slides past the oldest timestamp', () => {
    const rl = makeRateLimit(2, 1_000);
    expect(rl.check()).toBe(true); // t = 0
    vi.advanceTimersByTime(500);
    expect(rl.check()).toBe(true); // t = 500; two in window
    expect(rl.check()).toBe(false); // t = 500; at limit
    vi.advanceTimersByTime(600); // first at t=0 now 1100ms old -> expired
    expect(rl.check()).toBe(true); // t = 1100; only the t=500 one remains in window
  });

  it('reset() clears the bucket', () => {
    const rl = makeRateLimit(1, 1_000);
    expect(rl.check()).toBe(true);
    expect(rl.check()).toBe(false);
    rl.reset();
    expect(rl.check()).toBe(true);
  });
});

describe('makeKeyedRateLimit (per-key bucket)', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date('2026-01-01T00:00:00Z'));
  });
  afterEach(() => vi.useRealTimers());

  it('keeps buckets independent per key', () => {
    const rl = makeKeyedRateLimit(2, 1_000);
    expect(rl.check('a')).toBe(true);
    expect(rl.check('a')).toBe(true);
    expect(rl.check('a')).toBe(false);
    // 'b' is untouched by the saturation on 'a'.
    expect(rl.check('b')).toBe(true);
    expect(rl.check('b')).toBe(true);
    expect(rl.check('b')).toBe(false);
  });

  it('garbage-collects stale keys without denying live traffic', () => {
    const rl = makeKeyedRateLimit(5, 100);
    expect(rl.check('who-dis')).toBe(true);
    vi.advanceTimersByTime(500); // > 2 * window — key is eligible for GC
    // Advance the GC timer (fires every 60s) then keep going to verify
    // the key returns to a fresh bucket.
    vi.advanceTimersByTime(61_000);
    for (let i = 0; i < 5; i++) expect(rl.check('who-dis')).toBe(true);
    expect(rl.check('who-dis')).toBe(false);
  });
});

describe('clientIp', () => {
  it('prefers Fly-Client-IP over everything else', () => {
    const ip = clientIp({
      headers: {
        'fly-client-ip': '1.2.3.4',
        'x-forwarded-for': '5.6.7.8, 9.10.11.12',
      },
      socket: { remoteAddress: '::ffff:127.0.0.1' },
    });
    expect(ip).toBe('1.2.3.4');
  });

  it('falls back to the first entry of X-Forwarded-For', () => {
    const ip = clientIp({
      headers: { 'x-forwarded-for': ' 5.6.7.8 , 9.10.11.12 ' },
      socket: { remoteAddress: '::ffff:127.0.0.1' },
    });
    expect(ip).toBe('5.6.7.8');
  });

  it('falls back to the socket address when no proxy headers are set', () => {
    const ip = clientIp({
      headers: {},
      socket: { remoteAddress: '192.168.1.1' },
    });
    expect(ip).toBe('192.168.1.1');
  });

  it('returns a sentinel when there is literally nothing to key on', () => {
    expect(clientIp({ headers: {}, socket: {} })).toBe('unknown');
  });
});
