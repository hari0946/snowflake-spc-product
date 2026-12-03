// The whole page with a mocked fetch. These tests check the page's behaviour only: they use made-up answers and do NOT verify the backend or Snowflake.
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import App from './App.jsx';
import PAGE_REQUESTS from './test/page-requests.json';
import AUTOMATIC_REQUESTS from './test/page-requests-automatic.json';
import { RESULT_KEYS } from './stats/requests.js';

const CATALOG = [
  { param_id: 1, machine_id: 'M1', tag: 'FILL', uom: 'g', products: [{ product_id: 'P1', first_at: '2026-01-01T08:00:00.000000Z', last_at: '2026-01-01T08:09:00.000000Z', n_readings: 10 }] },
  { param_id: 2, machine_id: 'M1', tag: 'STREAMS', uom: null, products: [
    { product_id: 'A', first_at: '2026-01-02T08:00:00.000000Z', last_at: '2026-01-02T08:11:00.000000Z', n_readings: 12 },
    { product_id: 'B', first_at: '2026-01-03T08:00:00.000000Z', last_at: '2026-01-03T08:10:00.000000Z', n_readings: 11 }] },
  { param_id: 3, machine_id: 'M2', tag: 'EMPTY', uom: null, products: [] },
];

const reply = (body, status = 200) => new Response(JSON.stringify(body), { status });
const meta = { n_used: 10, n_excluded: 0, n_null: 0 };

/** A combined answer made up of one answer per result. `other(url)` may replace a result; it is given the address that result would have on its own. */
async function combined(url, other) {
  const u = new URL(url, 'http://page');
  const group = u.searchParams.get('group');
  const results = {};
  for (const key of RESULT_KEYS[group]) {
    const own = `${u.pathname.replace('/page-statistics', '')}/${key === 'mean' ? 'stats/mean' : key}?${u.searchParams}`;
    let res = key === 'mean' ? await other?.(own) : null;
    if (!res) {
      res = key === 'mean' ? reply({ data: { mean: own.includes('product_id=B') ? 12.5 : 31.2 }, meta })
        : reply({ code: 'INSUFFICIENT_DATA', detail: 'Found 10 usable rows, at least 30 required', n_found: 10 }, 422);
    }
    results[key] = { status: res.status, body: await res.json() };
  }
  return reply({ data: { group, results }, meta });
}

function backend({ catalog = () => reply({ data: CATALOG, meta }), other } = {}) {
  const calls = [];
  const fn = vi.fn(async (url, options) => {
    calls.push({ url: String(url), method: options?.method, headers: options?.headers, body: options?.body });
    if (String(url) === '/api/v1/parameters') return catalog();
    if (String(url).includes('/page-statistics?')) return combined(String(url), other);
    return reply({ code: 'NOT_FOUND', detail: `the page asked for something unexpected: ${url}` }, 404);
  });
  vi.stubGlobal('fetch', fn);
  return calls;
}

const card = (name) => document.querySelector(`[data-card="${name}"]`);
const loaded = () => waitFor(() => expect(card('Mean')).toHaveTextContent('31.2'));

describe('Statistics page', () => {
  it('shows loading, then real values and the reasons for dashes', async () => {
    backend();
    render(<App />);
    expect(screen.getByText('Loading parameters')).toBeInTheDocument();
    await loaded();
    expect(screen.getByRole('heading', { level: 1, name: 'Statistics' })).toBeInTheDocument();
    expect(card('Cp')).toHaveTextContent('Found 10 usable rows');
    expect(card('Welch t-test')).toHaveTextContent('Needs groups');
    await waitFor(() => expect(screen.getByText('Used 10 · excluded 0 · missing 0')).toBeInTheDocument());
  });

  it('never shows a computable card as empty before its request has run', async () => {
    const seen = new Set();
    const watch = new MutationObserver(() => { const m = card('Mean'); if (m) seen.add(m.dataset.state); });
    watch.observe(document.body, { subtree: true, childList: true, attributes: true });
    backend();
    render(<App />);
    await loaded();
    watch.disconnect();
    expect([...seen]).toEqual(['loading', 'value']);
  });

  it('lists readable names with ids and sends the full range with an inclusive end', async () => {
    const calls = backend();
    render(<App />);
    await loaded();
    expect(screen.getByRole('option', { name: 'FILL (ID 1) · machine M1 · g' })).toBeInTheDocument();
    expect(screen.getByRole('option', { name: /EMPTY \(ID 3\).*no readings/ })).toBeInTheDocument();
    const mean = calls.find((c) => c.url.includes('/parameters/1/page-statistics?') && c.url.includes('group=quick'));
    const q = new URLSearchParams(mean.url.split('?')[1]);
    expect([q.get('from'), q.get('to'), q.get('machine_id'), q.get('product_id')]).toEqual(['2026-01-01T08:00:00.000Z', '2026-01-01T08:09:01.000Z', 'M1', 'P1']);
  });

  it('validates the window before asking the backend', async () => {
    const calls = backend();
    render(<App />);
    await loaded();
    const before = calls.length;
    const submit = () => fireEvent.click(screen.getByRole('button', { name: 'Show results' }));
    fireEvent.change(screen.getByLabelText('Start (UTC)'), { target: { value: '2026-01-01T08:09:00' } });
    fireEvent.change(screen.getByLabelText('End (UTC)'), { target: { value: '2026-01-01T08:00:00' } });
    submit();
    expect(screen.getByRole('alert')).toHaveTextContent('must not be after');
    fireEvent.change(screen.getByLabelText('Start (UTC)'), { target: { value: '2025-12-31T00:00:00' } });
    submit();
    expect(screen.getByRole('alert')).toHaveTextContent('inside the available readings');
    fireEvent.change(screen.getByLabelText('Start (UTC)'), { target: { value: '2026-01-01T08:00:00' } });
    fireEvent.change(screen.getByLabelText('End (UTC)'), { target: { value: '2026-01-01T08:05:00' } });
    fireEvent.change(screen.getByLabelText('Group size'), { target: { value: '1' } });
    submit();
    expect(screen.getByRole('alert')).toHaveTextContent('Group size');
    expect(calls.length).toBe(before);
    fireEvent.change(screen.getByLabelText('Group size'), { target: { value: '4' } });
    submit();
    await waitFor(() => expect(calls.slice(before).some((c) => c.url.includes('to=2026-01-01T08%3A05%3A01'))).toBe(true));
    expect(calls.slice(before).some((c) => c.url.includes('subgroup_size=4'))).toBe(true);
  });

  it('switching product resets the range, and old answers never replace new ones', async () => {
    let release;
    const slow = new Promise((r) => { release = r; });
    backend({ other: (url) => (url.includes('/parameters/1/stats/mean?') ? slow.then(() => reply({ data: { mean: 999 }, meta })) : null) });
    render(<App />);
    await screen.findByLabelText('Parameter');
    fireEvent.change(screen.getByLabelText('Parameter'), { target: { value: '2' } });
    fireEvent.change(screen.getByLabelText('Product'), { target: { value: 'B' } });
    expect(screen.getByLabelText('Start (UTC)').value).toMatch(/^2026-01-03T08:00/);
    await waitFor(() => expect(card('Mean')).toHaveTextContent('12.5'));
    await act(async () => { release(); });
    expect(card('Mean')).toHaveTextContent('12.5');
    expect(card('Capability for count data')).toHaveTextContent('cannot be limited to this selection');
  });

  it('says so when a parameter has no readings', async () => {
    backend();
    render(<App />);
    await loaded();
    fireEvent.change(screen.getByLabelText('Parameter'), { target: { value: '3' } });
    expect(screen.getByText('No readings')).toBeInTheDocument();
    expect(card('Mean')).toBeNull();
    expect(screen.getByRole('button', { name: 'Show results' })).toBeDisabled();
  });

  it('says so when the window holds no readings', async () => {
    backend({ other: (url) => (url.includes('/stats/mean?') ? reply({ code: 'INSUFFICIENT_DATA', detail: 'Found 0 usable rows', n_found: 0 }, 422) : null) });
    render(<App />);
    expect(await screen.findByText('No readings in this time window')).toBeInTheDocument();
    expect(card('Mean')).toBeNull();
  });

  it('shows a server failure with a working retry', async () => {
    let broken = true;
    backend({ other: (url) => (broken && url.includes('/stats/mean?') ? reply({ code: 'INTERNAL_ERROR', detail: 'Internal server error' }, 500) : null) });
    render(<App />);
    expect(await screen.findByText('The results could not be loaded')).toBeInTheDocument();
    expect(screen.queryByText(/Calculating \d+ of/)).toBeNull();              // no progress line or search box beside the failure
    expect(screen.queryByRole('searchbox')).toBeNull();
    broken = false;
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
    await loaded();
  });

  it('handles a failed or empty parameter list', async () => {
    let n = 0;
    backend({ catalog: () => { n += 1; return n === 1 ? reply({ code: 'INTERNAL_ERROR', detail: 'Internal server error' }, 500) : reply({ data: [], meta }); } });
    render(<App />);
    expect(await screen.findByText('The list of parameters could not be loaded')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
    expect(await screen.findByText('No parameters yet')).toBeInTheDocument();
  });

  it('filters by menu group and search, and says when nothing matches', async () => {
    backend();
    render(<App />);
    await loaded();
    const menu = screen.getByRole('navigation', { name: 'Main' });
    fireEvent.click(within(menu).getByRole('button', { name: /Capability and performance/ }));
    expect(card('Mean')).toBeNull();
    expect(document.querySelectorAll('[data-card]')).toHaveLength(24);
    expect(within(menu).getByRole('button', { name: /Capability and performance/ })).toHaveAttribute('aria-current', 'page');
    fireEvent.change(screen.getByRole('searchbox'), { target: { value: 'cpk' } });
    expect([...document.querySelectorAll('[data-card]')].map((e) => e.dataset.card)).toEqual(['Cpk']);
    fireEvent.change(screen.getByRole('searchbox'), { target: { value: 'zzzz' } });
    expect(screen.getByText('Nothing matches. Clear the search.')).toBeInTheDocument();
    fireEvent.click(within(menu).getByRole('button', { name: /All statistics/ }));
    expect(document.querySelectorAll('[data-card]')).toHaveLength(117);
  });

  it('switches and remembers the theme, and says unbuilt pages are later', async () => {
    backend();
    const { unmount } = render(<App />);
    await loaded();
    fireEvent.click(screen.getByRole('button', { name: 'Control room' }));
    expect(document.documentElement).toHaveAttribute('data-ui', 'room');
    unmount();
    render(<App />);
    expect(screen.getByRole('button', { name: 'Control room' })).toHaveAttribute('aria-pressed', 'true');
    fireEvent.click(screen.getByRole('button', { name: 'Light' }));
    expect(document.documentElement).not.toHaveAttribute('data-ui');
    fireEvent.click(screen.getByRole('button', { name: /Quality fit/ }));
    expect(screen.getByText('Quality fit is a later page.')).toBeInTheDocument();
  });

  it('sends only the listed requests, never min_n, while it is opened and the selection is changed', async () => {
    const calls = backend();
    render(<App />);
    await loaded();
    const change = (label, value) => fireEvent.change(screen.getByLabelText(label), { target: { value } });
    const show = () => fireEvent.click(screen.getByRole('button', { name: 'Show results' }));
    const settled = async (before) => {
      await waitFor(() => expect(calls.length).toBeGreaterThanOrEqual(before + PAGE_REQUESTS.length - 1));
      await waitFor(() => expect(document.querySelector('[data-state="loading"]')).toBeNull());
    };
    let before = calls.length;
    change('End (UTC)', '2026-01-01T08:05:00'); change('Group size', '4'); show();
    await settled(before);
    before = calls.length;
    change('Parameter', '2');
    await settled(before);
    before = calls.length;
    change('Product', 'B');
    await settled(before);
    const patterns = PAGE_REQUESTS.map((r) => [r.method, new RegExp(`^${r.path.replace(/\{(param|size)\}/g, '\\d+')}$`)]);
    expect(calls.length).toBeGreaterThan(4 * 2);
    // the cards that need nothing but the selection (their own shared list: the backend test sends them and checks that nothing is saved)
    const automatic = AUTOMATIC_REQUESTS.map((r) => [r.method, new RegExp(`^${r.path.replace('{machine}', '[^/]+')}$`), r]);
    let automaticSent = 0;
    for (const c of calls) {
      const url = new URL(c.url, 'http://page');
      const method = c.method || 'GET';
      const extra = automatic.find(([m, p]) => m === method && p.test(url.pathname));
      if (extra) {
        automaticSent += 1;
        const sent = c.body ? JSON.parse(c.body) : null;
        expect([c.url, sent && Object.keys(sent), c.headers]).toEqual([c.url, extra[2].body && Object.keys(extra[2].body), extra[2].body ? { 'Content-Type': 'application/json' } : undefined]);
        expect(/min_n|override/i.test(c.url + (c.body ?? ''))).toBe(false);
        continue;
      }
      expect([c.url, patterns.some(([m, p]) => m === method && p.test(url.pathname))]).toEqual([c.url, true]);
      expect([c.url, /min_n|override/i.test(c.url), c.headers, c.body]).toEqual([c.url, false, undefined, undefined]);
    }
    expect(automaticSent).toBeGreaterThan(0);
  });
});
