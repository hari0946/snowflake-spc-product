import { describe, expect, it, vi } from 'vitest';
import { ApiError, buildUrl, request } from './api.js';
import { num, pText } from './format.js';
import { apiWindow, toInput, validateWindow } from './time.js';

describe('format', () => {
  it('rounds readably and never invents a number', () => {
    expect([num(49.8612), num(0.070412), num(1234.5), num(-2.66), num(0), num(5)]).toEqual(['49.86', '0.0704', '1235', '\u22122.66', '0', '5']);
    expect([num(null), num(undefined), num(NaN), num(Infinity), num('3')]).toEqual([null, null, null, null, null]);
    expect([pText(0.0000004), pText(0.3), pText(null)]).toEqual(['p < 0.001', 'p = 0.300', null]);
  });
});

describe('time window', () => {
  it('shows UTC, keeps fractions inside the range and sends an inclusive end', () => {
    expect(toInput('2026-01-01T08:00:00.000000Z')).toBe('2026-01-01T08:00:00');
    expect(toInput('2026-01-01T08:09:00.500000Z', { roundUp: true })).toBe('2026-01-01T08:09:01');
    expect(apiWindow('2026-01-01T08:00', '2026-01-01T08:09:00')).toEqual({ from: '2026-01-01T08:00:00.000Z', to: '2026-01-01T08:09:01.000Z' });
  });
  it('validates order, completeness and the available range', () => {
    const b = { min: '2026-01-01T08:00:00', max: '2026-01-01T09:00:00' };
    expect(validateWindow('', b.max, b)).toMatch(/Enter/);
    expect(validateWindow(b.max, b.min, b)).toMatch(/after/);
    expect(validateWindow('2026-01-01T07:59:59', b.max, b)).toMatch(/inside/);
    expect(validateWindow(b.min, '2026-01-01T09:00:01', b)).toMatch(/inside/);
    expect(validateWindow(b.min, b.min, b)).toBeNull();          // one instant is a valid window
  });
});

describe('api', () => {
  it('builds queries and skips empty values', () => {
    expect(buildUrl('/x', { a: 1, b: null, c: '', p: [25, 75] })).toBe('/x?a=1&p=25&p=75');
  });
  it('turns backend errors, network failures and unreadable answers into ApiError', async () => {
    vi.stubGlobal('fetch', async () => new Response(JSON.stringify({ code: 'INSUFFICIENT_DATA', detail: 'Found 0', n_found: 0 }), { status: 422 }));
    await expect(request('/x')).rejects.toMatchObject({ status: 422, code: 'INSUFFICIENT_DATA', detail: 'Found 0', extra: { n_found: 0 } });
    vi.stubGlobal('fetch', async () => { throw new TypeError('offline'); });
    await expect(request('/x')).rejects.toMatchObject({ status: 0, code: 'NETWORK' });
    vi.stubGlobal('fetch', async () => new Response('<html>', { status: 502 }));          // proxy with no backend
    await expect(request('/x')).rejects.toBeInstanceOf(ApiError);
    vi.stubGlobal('fetch', async () => new Response('<html>', { status: 200 }));
    await expect(request('/x')).rejects.toMatchObject({ code: 'BAD_RESPONSE' });
  });
});
