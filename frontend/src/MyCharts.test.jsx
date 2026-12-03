// "Your charts": how a backend answer is turned into a drawing and worded, and what the page asks for. Made-up answers: this does not verify the backend.
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import App from './App.jsx';
import { limitState, mainPanels, secondPanel, toItem } from './charts/fromSeries.js';
import Viewer from './charts/Viewer.jsx';

const frozenRow = { limit_id: 7, cl: 10, ucl: 13, lcl: 7, is_trial: false };
const trialRow = { limit_id: null, cl: 10, ucl: 13, lcl: 7, is_trial: true };
const point = (i, value, more = {}) => ({ point_id: String(i), t: `2026-01-01T08:0${i}:00Z`, value, cl: 10, ucl: 13, lcl: 7, limit_id: 7, signals: [], is_excluded: false, ...more });
const signal = { rule_code: 'beyond_limit', side: 'high' };
const series = (points, more = {}) => ({ points, limits: [frozenRow], warnings: [], interpretation_blocked: false, ...more });
const states = (p) => p.state.map(([text]) => text);

describe('backend answer to drawing', () => {
  it('takes signals only from the backend: a value outside the limits without a signal is not marked', () => {
    const [p] = mainPanels('I_MR', series([point(0, 99), point(1, 10, { signals: [signal] })]));
    expect(states(p)).toEqual(['No signal', 'Signal: Beyond limit']);
    expect(p.red).toEqual([1]);
  });
  it('never says "No signal" for a point the backend did not judge', () => {
    const bare = { cl: null, ucl: null, lcl: null, limit_id: null };
    expect(states(mainPanels('I_MR', series([point(0, 1, bare), point(1, 2, { is_excluded: true }), point(2, 3, { evaluated: false })]))[0]))
      .toEqual(['Not judged: no limits for this point', 'Excluded: not judged', 'Not judged']);
    expect(states(mainPanels('XBAR_R', series([point(0, 99)], { interpretation_blocked: true }))[0])).toEqual(['Not judged: the range chart is out of control']);
    const trial = series([point(0, 10, { limit_id: null }), point(1, 20, { limit_id: null, signals: [signal] })], { limits: [trialRow] });
    expect(states(mainPanels('I_MR', trial)[0])).toEqual(['Trial limits: no signal listed', 'Signal: Beyond limit (trial limits)']);
    expect(limitState(trial)).toMatchObject({ kind: 'trial' });
    expect(limitState(series([point(0, 1)])).kind).toBe('frozen');
    expect(limitState(series([point(0, 1)], { limits: [{ ...frozenRow, is_trial: true }] }))).toMatchObject({ kind: 'saved-trial', text: expect.stringContaining('Saved limits') });
    expect(toItem({ chart_id: 8, chart_type: 'I_MR', has_frozen_limits: true }, trial).note).toContain('did not apply them to this time range');
    expect(toItem({ chart_id: 8, chart_type: 'I_MR', has_frozen_limits: false }, trial).note).not.toContain('did not apply them');
    expect(limitState(series([point(0, 1)], { limits: [] })).kind).toBe('none');
  });
  it('shows a Levey-Jennings warning as a warning, not a signal', () => {
    const [p] = mainPanels('LEVEY_JENNINGS', series([point(0, 12, { signals: [{ rule_code: '1_2s_warning', decision: 'warning' }] })]));
    expect([states(p)[0], p.red, p.warn]).toEqual(['Warning: 1 2s warning', [], [0]]);
  });
  it.each([['EWMA', 'z'], ['ZMR', 'z'], ['EWMA_PRED', 'error'], ['RESIDUAL_AR1', 'residual'], ['I_MR', 'value'], ['TREND', 'value'], ['ZONE', 'value'], ['MAMR', 'value']])(
    'plots for %s the backend field its limits belong to (%s)', (type, field) => {
      const [p] = mainPanels(type, series([point(0, 111, { z: 222, error: 333, residual: 444 })]));
      expect(p.y).toEqual([{ value: 111, z: 222, error: 333, residual: 444 }[field]]);
    });
  it('draws CUSUM as two sums against H, each with its own signals', () => {
    const [up, down] = mainPanels('CUSUM', series([point(0, 50, { c_plus: null, c_minus: null }), point(1, 50, { c_plus: 12, c_minus: 0, signals: [signal] })], { design: { H: 11 } }));
    expect([up.y, down.y]).toEqual([[null, 12], [null, 0]]);
    expect(up.lines.find((l) => l.n === 'UCL').v).toEqual([null, 11]);
    expect([up.red, down.red]).toEqual([[1], []]);
    expect(states(up)[0]).toBe('Not judged');
  });
  it('draws a single limit row across when the points carry none, and never invents lines', () => {
    const bare = { cl: undefined, ucl: undefined, lcl: undefined, limit_id: null };
    const [p] = mainPanels('T_CHART', series([point(0, 1, bare), point(1, 2, bare)], { limits: [trialRow] }));
    expect(p.lines.map((l) => [l.n, l.v])).toEqual([['UCL', [13, 13]], ['CL', [10, 10]], ['LCL', [7, 7]]]);
    expect(mainPanels('T_CHART', series([point(0, 1, bare)], { limits: [trialRow, trialRow] }))[0].lines).toEqual([]);
  });
  it('draws a chart whose limit lines end without a value (the last points are not judged), as Z-MR does on DEV', async () => {
    const bare = { cl: null, ucl: null, lcl: null };
    const item = toItem({ chart_id: 6, chart_type: 'ZMR' }, series([point(0, 5, { z: 1 }), point(1, 6, { z: 2 }), point(2, 7, { z: null, evaluated: false, ...bare })]));
    const { container } = render(<Viewer items={[item]} groups={[['mine', 'x']]} group="all" search="" onSearch={() => {}} onTitle={() => {}} noun="chart" backLabel="Back" attribute="data-mine" />);
    expect(container.querySelector('svg')).not.toBeNull();
    expect(container).toHaveTextContent('UCL 13');
    expect(screen.queryByRole('alert')).toBeNull();
    fireEvent.click(container.querySelector('[data-mine]'));
    expect(screen.getByRole('table')).toHaveTextContent('Not judged');
  });
  it('does not count trial-limit points without a signal as judged, so they never read as a pass (an X-bar point above a trial limit on DEV)', () => {
    const trial = series([point(0, 13, { limit_id: null }), point(1, 99, { limit_id: null })], { limits: [trialRow] });
    const tiles = toItem({ chart_id: 3, chart_type: 'XBAR_R' }, trial).panels[0].tileList;
    expect(tiles).toContainEqual(['Points judged', '0 of 2', false]);
    expect(tiles).toContainEqual(['Signals', 'not judged', false]);
    const listed = series([point(0, 13, { limit_id: null }), point(1, 99, { limit_id: null, signals: [signal] })], { limits: [trialRow] });
    expect(toItem({ chart_id: 3, chart_type: 'XBAR_R' }, listed).panels[0].tileList).toEqual(expect.arrayContaining([['Points judged', '1 of 2', false], ['Signals', '1', true]]));
  });
  it('shows a limit value that is the same wherever the line exists, and says when it really changes', () => {
    const bare = { cl: null, ucl: null, lcl: null, limit_id: null };
    const tiles = toItem({ chart_id: 4, chart_type: 'I_MR' }, series([point(0, 10, bare), point(1, 11, { ucl: 13 }), point(2, 12, { ucl: 14 })])).panels[0].tileList;
    expect(tiles).toEqual(expect.arrayContaining([['CL', '10', false], ['LCL', '7', false], ['UCL', 'changes by point', false], ['Points judged', '2 of 3', false]]));
  });
  it('replaces only a drawing that fails, never the page', () => {
    const quiet = vi.spyOn(console, 'error').mockImplementation(() => {});
    const broken = { num: 7, g: 'mine', name: 'Broken', panels: [{ y: [1], lines: [], red: [], at: null }], note: '' };
    render(<><p>still here</p><Viewer items={[broken]} groups={[['mine', 'x']]} group="all" search="" onSearch={() => {}} onTitle={() => {}} noun="chart" backLabel="Back" /></>);
    expect(screen.getByRole('alert')).toHaveTextContent('This chart could not be drawn');
    expect(screen.getByText('still here')).toBeInTheDocument();
    quiet.mockRestore();
  });
  it('keeps a second panel on its own points, and says how many points were judged', () => {
    const spread = { points: [{ t: '2026-01-01T08:01:00Z', value: 2, cl: 1, ucl: 3, lcl: 0, signals: [] }], limits: [] };
    expect(secondPanel('I_MR', 'spread', spread)).toMatchObject({ t: 'Moving range', y: [2], at: [['01 Jan', '08:01']], stamps: ['01 Jan 2026, 08:01 UTC'] });
    const item = toItem({ chart_id: 3, chart_type: 'XBAR_R', is_active: true }, series([point(0, 10)], { interpretation_blocked: true }), [], []);
    expect(item.panels[0].tileList).toContainEqual(['Points judged', '0 of 1', false]);
    expect(item.panels[0].tileList).toContainEqual(['Signals', 'not judged', false]);
    expect(item.note).toContain('does not judge the points');
    expect(toItem({ chart_id: 4, chart_type: 'I_MR' }, series([]))).toBeNull();
  });
});

const CHARTS = [
  { chart_id: 1, param_id: 5, tag: 'FILL', machine_id: 'M1', chart_type: 'I_MR', source: 'measurements', first_at: '2026-01-01T08:00:00Z', last_at: '2026-01-01T08:09:00Z', is_active: true },
  { chart_id: 2, param_id: 5, tag: 'FILL', machine_id: 'M1', chart_type: 'NP_CHART', source: 'inspections', first_at: '2026-01-01T08:00:00Z', last_at: '2026-01-01T08:09:00Z', is_active: true },
  { chart_id: 9, param_id: 5, tag: 'FILL', machine_id: 'M1', chart_type: 'G_CHART', source: 'events', first_at: null, last_at: null, is_active: true },
];
const reply = (body, status = 200) => new Response(JSON.stringify(body), { status });

describe('Your charts on the page', () => {
  async function open() {
    const calls = [];
    vi.stubGlobal('fetch', vi.fn(async (url, options = {}) => {
      calls.push({ url: String(url), method: options.method || 'GET', body: options.body });
      if (String(url) === '/api/v1/charts') return reply({ data: CHARTS, meta: {} });
      if (String(url) === '/api/v1/parameters') return reply({ data: [{ param_id: 5, machine_id: 'M1', tag: 'FILL', uom: null, products: [{ product_id: 'P1', first_at: '2026-01-01T08:00:00Z', last_at: '2026-01-01T08:09:00Z' }] }], meta: {} });
      if (String(url).startsWith('/api/v1/charts/2/series')) return reply({ code: 'UNEQUAL_SAMPLE_SIZE', detail: 'The samples do not all have the same size' }, 409);
      if (String(url).includes('panel=spread')) return reply({ data: { points: [{ t: '2026-01-01T08:01:00Z', value: 2, cl: 1, ucl: 3, lcl: 0, signals: [] }], limits: [] }, meta: {} });
      if (String(url).startsWith('/api/v1/charts/1/series')) return reply({ data: series([point(0, 10), point(1, 20, { signals: [signal] })]), meta: {} });
      return reply({ data: [], meta: {} });
    }));
    render(<App />);
    fireEvent.click(within(screen.getByRole('navigation', { name: 'Main' })).getByRole('button', { name: /^All charts/ }));
    await waitFor(() => expect(document.querySelector('[data-mine="1"]')).not.toBeNull());
    return calls;
  }

  it('draws what it can, gives the backend reason for the rest, and only reads drawing routes', async () => {
    const calls = await open();
    await waitFor(() => expect(document.querySelector('[data-not-drawn="2"]')).toHaveTextContent('The samples do not all have the same size'));
    expect(document.querySelector('[data-not-drawn="9"]')).toHaveTextContent('There are no events to draw this chart from.');
    const asked = calls.filter((c) => c.url.startsWith('/api/v1/charts') && !c.url.startsWith('/api/v1/charts/preview'));
    expect(asked.every((c) => c.method === 'GET' && !c.body)).toBe(true);
    for (const c of asked) expect(c.url).toMatch(/^\/api\/v1\/charts(\/\d+\/series\?.*)?$/);
    const first = asked.find((c) => c.url.startsWith('/api/v1/charts/1/series?'));
    const q = new URLSearchParams(first.url.split('?')[1]);
    expect([q.get('from'), q.get('to')]).toEqual(['2026-01-01T08:00:00.000Z', '2026-01-01T08:09:01.000Z']);
    expect(asked.some((c) => c.url.includes('/charts/9/'))).toBe(false);
  });

  it('opens a chart with one table per panel, with no sample data anywhere', async () => {
    await open();
    fireEvent.click(document.querySelector('[data-mine="1"]'));
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('I mr · chart 1');
    const tables = screen.getAllByRole('table');
    expect(tables).toHaveLength(2);
    expect(tables[0]).toHaveTextContent('01 Jan 2026, 08:01 UTC');
    expect(tables[0]).toHaveTextContent('Signal: Beyond limit');
    expect(tables[1]).toHaveTextContent('Moving range');
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('Charts');
    expect(screen.queryByText(/SAMPLE DATA/)).toBeNull();
  });

  it('refuses a window that ends before it starts', async () => {
    const calls = await open();
    const before = calls.length;
    const form = within(screen.getByRole('form', { name: 'Readings to chart' }));
    fireEvent.change(form.getByLabelText('End (UTC)'), { target: { value: '2025-01-01T00:00:00' } });
    fireEvent.click(form.getByRole('button', { name: 'Draw from readings' }));
    expect(form.getByRole('alert')).toHaveTextContent('must not be after');
    expect(calls.length).toBe(before);
  });
});
