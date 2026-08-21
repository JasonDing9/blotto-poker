import { describe, expect, it } from 'vitest';
import {
  USERNAME_MAX_LENGTH,
  USERNAME_MIN_LENGTH,
  validateUsername,
} from '../../server/username.ts';

describe('validateUsername', () => {
  it('accepts a normal alphanumeric handle', () => {
    expect(validateUsername('alice42')).toEqual({ ok: true, username: 'alice42' });
  });

  it('accepts internal underscores and dashes', () => {
    expect(validateUsername('big_red-3')).toEqual({ ok: true, username: 'big_red-3' });
  });

  it('trims surrounding whitespace before validating', () => {
    expect(validateUsername('   alice   ')).toEqual({ ok: true, username: 'alice' });
  });

  it('rejects non-string inputs', () => {
    expect(validateUsername(123 as unknown).ok).toBe(false);
    expect(validateUsername(null as unknown).ok).toBe(false);
    expect(validateUsername(undefined as unknown).ok).toBe(false);
  });

  it('rejects too-short names', () => {
    expect(validateUsername('ab').ok).toBe(false);
    expect(validateUsername('a').ok).toBe(false);
    expect(validateUsername('').ok).toBe(false);
  });

  it('rejects too-long names', () => {
    const tooLong = 'a'.repeat(USERNAME_MAX_LENGTH + 1);
    expect(validateUsername(tooLong).ok).toBe(false);
  });

  it('accepts the boundary lengths', () => {
    const min = 'a'.repeat(USERNAME_MIN_LENGTH);
    const max = 'a'.repeat(USERNAME_MAX_LENGTH);
    expect(validateUsername(min).ok).toBe(true);
    expect(validateUsername(max).ok).toBe(true);
  });

  it('rejects names with disallowed characters', () => {
    expect(validateUsername('alice!').ok).toBe(false);
    expect(validateUsername('with space').ok).toBe(false);
    expect(validateUsername('emoji😊name').ok).toBe(false);
    expect(validateUsername('email@x.com').ok).toBe(false);
    expect(validateUsername('with.dot').ok).toBe(false);
  });

  it('rejects leading/trailing punctuation', () => {
    expect(validateUsername('_alice').ok).toBe(false);
    expect(validateUsername('-alice').ok).toBe(false);
    expect(validateUsername('alice_').ok).toBe(false);
    expect(validateUsername('alice-').ok).toBe(false);
  });

  it('rejects reserved names case-insensitively', () => {
    expect(validateUsername('admin').ok).toBe(false);
    expect(validateUsername('Admin').ok).toBe(false);
    expect(validateUsername('ADMIN').ok).toBe(false);
    expect(validateUsername('system').ok).toBe(false);
    expect(validateUsername('signup').ok).toBe(false);
    expect(validateUsername('login').ok).toBe(false);
  });

  it('preserves the user-typed casing on success (DB is the case-folder)', () => {
    const a = validateUsername('Alice');
    if (a.ok) expect(a.username).toBe('Alice');
    else throw new Error('expected ok');
    const c = validateUsername('CAMEL_case');
    if (c.ok) expect(c.username).toBe('CAMEL_case');
    else throw new Error('expected ok');
  });
});
