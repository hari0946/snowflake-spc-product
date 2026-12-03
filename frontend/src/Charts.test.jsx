// Charts draws the design's 57 entries from stored readings (read only); Warnings still shows the design's sample rule pictures, labelled. Made-up backend
// answers here: this does not verify the backend.
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import App from './App.jsx';
import CHARTS from './charts/catalogue.json';
import { SOURCES, STARTING_DESIGN, requestFor } from './charts/catalogue.js';
import Draw from './charts/Draw.jsx';
import { shapePanel } from './charts/shapes.js';
import { multivariatePanels } from './charts/multivariate.js';
import { mainPanels } from './charts/fromSeries.js';
import RULES from './charts/sample-rules.json';
import { describe as sentence, num, status, tiles } from './charts/words.js';
import { CHART_GROUPS, LATER, RULE_GROUPS } from './components/menu.js';

// MyCharts.jsx reads from the backend and has its own tests (MyCharts.test.jsx)
const sources = import.meta.glob(['./charts/*.{js,jsx}', '!./charts/MyCharts.jsx', '!./charts/Catalogue.jsx', './pages/Charts.jsx', './pages/Warnings.jsx'], { query: '?raw', import: 'default', eager: true });

describe('the lists', () => {
  it('holds as many charts and rules per group as the menu says', () => {
    for (const [items, groups, section] of [[CHARTS, CHART_GROUPS, 'Charts'], [RULES, RULE_GROUPS, 'Warnings']]) {
      const [[, total], ...counts] = LATER.find((s) => s.title === section).items;
      expect(items).toHaveLength(total);
      expect(groups.map(([key]) => items.filter((c) => c.g === key).length)).toEqual(counts.map(([, n]) => n));
      expect(groups.map(([, name]) => name)).toEqual(counts.map(([name]) => name));
      expect(new Set(items.map((c) => c.num)).size).toBe(total);
    }
  });
});

describe('words', () => {
  const panel = { y: [1, 5, null], red: [1], warn: [0], at: [['26 Nov', '13:00'], ['26 Nov', '14:00'], ['26 Nov', '15:00']], lines: [{ n: 'UCL', k: 'lim', v: [4, 4, 4] }, { n: 'CL', k: 'cl', v: [2, 2, 2] }] };
  it('write numbers like the reference', () => {
    expect([num(25.5686), num(3), num(101.26), num(-0.5), num(1.5, 3)]).toEqual(['25.57', '3', '101.3', '−0.50', '1.500']);
  });
  it('only describe the flags that are in the data: they never decide what a signal is', () => {
    const item = { num: 1 };
    expect([0, 1, 2].map((i) => status(item, panel, i))).toEqual([['Warning', false], ['Signal', true], ['—', false]]);
    expect(status(item, { ...panel, red: [], warn: [], y: [1, 999, null] }, 1)).toEqual(['No signal', false]);          // far beyond the limit, but not flagged
    expect(sentence(item, panel, 1)).toBe('Point 2 · 26 Nov 2026, 14:00 · Value 5 · UCL 4 · CL 2 · Signal');
    expect(tiles(item, panel)).toEqual([['UCL', '4', false], ['CL', '2', false], ['Signals at', '26 Nov 14:00', true]]);
  });
});

async function open(entry) {
  const calls = [];
  vi.stubGlobal('fetch', vi.fn(async (url) => { calls.push(String(url)); return new Response(JSON.stringify({ data: [], meta: {} })); }));
  render(<App />);
  await screen.findByText('No parameters yet');
  const menu = screen.getByRole('navigation', { name: 'Main' });
  const before = calls.length;
  fireEvent.click(within(menu).getByRole('button', { name: entry }));
  await screen.findByText(/SAMPLE DATA, not connected/);
  return { menu, calls, before };
}
const cards = () => [...document.querySelectorAll('[data-chart]')];
const banner = () => screen.getByRole('heading', { level: 1 }).textContent;

describe.each([
  ['Warnings', /^All rules/, RULES, 'rule', /^Westgard/, 5, /These are not warnings about your plant/],
])('%s page (not connected)', (title, entry, items, noun, groupEntry, inGroup, label) => {
  it('lists everything, labels the sample data and reads only with GETs', async () => {
    const { menu, calls, before } = await open(entry);
    expect(banner()).toBe(title);
    expect(screen.getByRole('note')).toHaveTextContent(label);
    expect(cards()).toHaveLength(items.length);
    expect(within(menu).getByRole('button', { name: entry })).toHaveAttribute('aria-current', 'page');
    const asked = calls.slice(before);
    for (const url of asked) expect(url).toMatch(/^\/api\/v1\/(parameters$|signals\?)/);
  });

  it('filters by menu group and by search', async () => {
    const { menu } = await open(entry);
    fireEvent.click(within(menu).getByRole('button', { name: groupEntry }));
    await screen.findByText(/SAMPLE DATA/);
    expect(cards()).toHaveLength(inGroup);
    fireEvent.change(screen.getByRole('searchbox', { name: 'Search' }), { target: { value: 'zzzz' } });
    expect(cards()).toHaveLength(0);
    expect(screen.getByText('Nothing matches. Clear the search.')).toBeInTheDocument();
    expect(screen.getByRole('searchbox', { name: 'Search' })).toHaveAttribute('placeholder', `Find a ${noun}`);
  });

  it('opens one, walks with Previous and Next, and comes back to the same card', async () => {
    const { menu } = await open(entry);
    const second = cards()[1];
    const name = second.getAttribute('aria-label').replace(/^Open /, '');
    fireEvent.keyDown(second, { key: 'Enter' });
    expect(banner()).toBe(name);
    expect(screen.getByRole('table')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Previous' }));
    expect(screen.getByRole('button', { name: 'Previous' })).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Next' }));
    expect(banner()).toBe(name);
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(banner()).toBe(title);
    expect(document.activeElement.getAttribute('aria-label')).toBe(`Open ${name}`);
    fireEvent.click(cards()[0]);
    fireEvent.click(within(menu).getByRole('button', { name: entry }));                 // the menu closes an open one
    await screen.findByText(/SAMPLE DATA/);
    expect(banner()).toBe(title);
    expect(cards()).toHaveLength(items.length);
  });
});

const SELECTION = { paramId: 7, machineId: 'M1', productId: 'P1', from: 'a', to: 'b', size: 5, ruleSet: 'WE', design: { lambda: '', ewma_l: '', cusum_k: '', cusum_h: '' } };

describe('the chart catalogue', () => {
  it('holds no sample data, and gives every entry a real source or a reason', () => {
    for (const c of CHARTS) expect(Object.keys(c).sort()).toEqual(['g', 'name', 'num', 'read', 'use']);
    expect(Object.keys(SOURCES).map(Number).sort((a, b) => a - b)).toEqual(CHARTS.map((c) => c.num).sort((a, b) => a - b));
    for (const s of Object.values(SOURCES)) expect(Boolean(s.preview) + Boolean(s.shape) + Boolean(s.why) + Boolean(s.multi) + Boolean(s.oc)).toBe(1);
  });
  it('limits every request about readings to the selected machine, product and time', () => {
    for (const source of Object.values(SOURCES)) {
      const r = requestFor(source, { ...SELECTION, design: { lambda: '0.2', ewma_l: '3', cusum_k: '0.5', cusum_h: '5' } });
      if (r.why || r.body || source.shape === 'pareto') continue;                      // (Pareto counts the defects of the parameter in the time range: no machine or product)
      expect(r.query).toMatchObject({ from: 'a', to: 'b', machine_id: 'M1', product_id: 'P1' });
    }
  });
  it('never makes up EWMA or CUSUM values: without them nothing is asked', () => {
    for (const num of [58, 59, 60, 64]) expect(requestFor(SOURCES[num], SELECTION).why).toMatch(/none is made up/);
    expect(requestFor(SOURCES[58], { ...SELECTION, design: { lambda: '0.2', ewma_l: '3' } }).query).toMatchObject({ lambda: '0.2', ewma_l: '3' });
  });
  it('starts the EWMA and CUSUM boxes with visible textbook values that are the developer’s, and asks nothing without all of them', () => {
    expect(STARTING_DESIGN).toEqual({ lambda: '0.2', ewma_l: '3', cusum_k: '0.5', cusum_h: '5' });
    for (const num of [58, 59, 60, 64]) expect(requestFor(SOURCES[num], { ...SELECTION, design: STARTING_DESIGN }).why).toBeUndefined();
    expect(requestFor(SOURCES[60], { ...SELECTION, design: { ...STARTING_DESIGN, cusum_h: '' } }).why).toMatch(/CUSUM h/);
  });
  it('asks for the modified limits chart with the saved limits, and sends typed ones from the card values sheet for this request only', () => {
    expect(requestFor(SOURCES[56], SELECTION).why).toBeUndefined();
    expect(requestFor(SOURCES[56], SELECTION).query).not.toHaveProperty('lsl');                          // no typed limits: the backend uses the limits saved with the measurement
    expect(requestFor(SOURCES[56], { ...SELECTION, limits: { lsl: '45', usl: '55' } }).query).toMatchObject({ chart_type: 'MODIFIED', lsl: '45', usl: '55' });
    expect(requestFor(SOURCES[56], { ...SELECTION, limits: { lsl: '45', usl: '55' } }).path).toBe('/api/v1/charts/preview/series');
  });
  it('asks the several-measurement charts only for the chosen parameters, over the chosen time', () => {
    expect(requestFor(SOURCES[77], SELECTION).why).toMatch(/two or more parameters/);
    const chosen = { ...SELECTION, others: [8, 9] };
    expect(requestFor(SOURCES[77], chosen)).toEqual({ path: '/api/v1/analysis/multivariate/t2', body: { param_ids: [7, 8, 9], baseline: { from: 'a', to: 'b' } } });
    expect(requestFor(SOURCES[78], chosen).body).toMatchObject({ subgroup_size: 5 });
    expect(requestFor(SOURCES[82], chosen).path).toBe('/api/v1/analysis/multivariate/generalized-variance');
    expect(requestFor(SOURCES[79], chosen).body).not.toHaveProperty('lambda');            // the backend's own settings are used and shown
  });
  it('draws the several-measurement charts only from numbers in the answers', () => {
    const point = (i, extra = {}) => ({ t: `2026-01-01T00:0${i}:00Z`, t2: 1 + i, ucl: 3, signal: i === 2, phase: 'I', ...extra });
    const t2 = multivariatePanels('t2', { baseline: { m: 3, p: 2, dropped_units: 0 }, points: [0, 1, 2].map((i) => point(i)) });
    expect(t2.panels[0].y).toEqual([1, 2, 3]);
    expect(t2.panels[0].lines[0].v).toEqual([3, 3, 3]);
    expect(t2.panels[0].red).toEqual([2]);
    expect(t2.panels[0].state[2][0]).toContain('trial limits');
    expect(t2.panels[0].state[0][0]).not.toMatch(/stable|in control/i);
    const pca = multivariatePanels('pca', { a: 2, explained_variance: [0.7, 0.3], t2_ucl: 9, spe_ucl: null, scaling: 'correlation', warnings: [], points: [0, 1].map((i) => ({ ...point(i), spe: null, t2_signal: false, spe_signal: false })) });
    expect(pca.panels).toHaveLength(1);                                                       // no SPE panel when the backend gives no SPE limit
    expect(multivariatePanels('t2', { baseline: { m: 0, p: 2, dropped_units: 0 }, points: [] })).toBeNull();
  });
  it('asks for the V-mask, the moving centre line and the combined scheme as read-only previews', () => {
    const q = (n) => requestFor(SOURCES[n], { ...SELECTION, design: STARTING_DESIGN }).query;
    expect(q(62)).toMatchObject({ chart_type: 'CUSUM', view: 'vmask', cusum_k: '0.5', cusum_h: '5' });
    expect(q(63)).toMatchObject({ chart_type: 'CUSUM', shewhart_l: '3.5' });
    expect(q(65)).toMatchObject({ chart_type: 'EWMA_PRED', view: 'moving_cl', lambda: '0.2' });
  });
  it('asks pre-control with the saved limits (typed ones only when the card values sheet has them) and the OC curve with the plan numbers', () => {
    expect(requestFor(SOURCES[55], SELECTION)).toEqual({ path: '/api/v1/parameters/7/pre-control', query: { from: 'a', to: 'b', machine_id: 'M1', product_id: 'P1' } });
    expect(requestFor(SOURCES[55], { ...SELECTION, limits: { lsl: '45', usl: '55' } }).query).toMatchObject({ lsl: '45', usl: '55' });
    expect(requestFor(SOURCES[164], SELECTION).why).toMatch(/sampling plan/);
    expect(requestFor(SOURCES[164], { ...SELECTION, plan: { n: '50', c: '1', lot_size: '1000' } })).toEqual({ path: '/api/v1/sampling/oc-curve', body: { n: 50, c: 1, lot_size: 1000 } });
    expect(requestFor(SOURCES[164], { ...SELECTION, plan: { n: '50', c: '0', lot_size: '' } }).body).toEqual({ n: 50, c: 0 });          // an accept number of 0 is a plan
  });
  it('draws pre-control, the OC curve, the V-mask and the moving centre line only from numbers in the answers', () => {
    const pc = shapePanel('preControl', { lsl: 45, usl: 55, pc_low: 47.5, pc_high: 52.5, one_sided: false, label: 'not a control chart',
      points: [{ t: '2026-01-01T00:00:00Z', value: 50, colour: 'green', side: null }, { t: '2026-01-01T00:01:00Z', value: 56, colour: 'red', side: 'high' }], decisions: [{ decision: 'stop_red' }] });
    expect(pc.panel).toMatchObject({ y: [50, 56], cols: ['g', 'r'], red: [1] });
    expect(pc.panel.lines.map((l) => l.n)).toEqual(['LSL', 'USL', 'Pre-control line', 'Pre-control line']);
    expect(shapePanel('preControl', { points: [] })).toBeNull();
    const oc = shapePanel('ocCurve', { model: 'binomial', curve: [{ p: 0, pa: 1 }, { p: 0.1, pa: 0.4 }], p_at_95: 0.01, p_at_50: 0.05, p_at_10: 0.2, note: null });
    expect(oc.panel).toMatchObject({ kind: 'xy', xs: [0, 0.1], ys: [1, 0.4] });
    expect(shapePanel('ocCurve', { curve: [] })).toBeNull();
    const point = (i, extra = {}) => ({ point_id: String(i), t: `2026-01-01T00:0${i}:00Z`, i: i + 1, cusum: i * 2, value: 10, cl: 10, ucl: 12, lcl: 8, signals: [], is_excluded: false, ...extra });
    const vmask = mainPanels('CUSUM', { points: [0, 1].map((i) => point(i)), limits: [], mask: { upper_arm: [[2, 9], [1, 7]], lower_arm: [[2, -9], [1, -7]] } }, 'vmask')[0];
    expect(vmask.y).toEqual([0, 2]);
    expect(vmask.lines.map((l) => l.v)).toEqual([[7, 9], [-7, -9]]);
    expect(vmask.state[0][0]).toBe('Trial limits: no signal listed');
    const moving = mainPanels('EWMA_PRED', { points: [point(0, { error: 1, value: 11 })], limits: [] }, 'moving_cl')[0];
    expect(moving.y).toEqual([11]);
    expect(mainPanels('EWMA_PRED', { points: [point(0, { error: 1, value: 11 })], limits: [] })[0].y).toEqual([1]);
  });
  it('asks for fixed limits (Phase II) only with a baseline end, and for the fast start with the backend head start', () => {
    expect(requestFor(SOURCES[34], SELECTION).why).toMatch(/baseline/);
    expect(requestFor(SOURCES[34], { ...SELECTION, baselineTo: '2026-01-01T00:30:00.000Z' }).query).toMatchObject({ chart_type: 'I_MR', baseline_to: '2026-01-01T00:30:00.000Z' });
    expect(requestFor(SOURCES[61], { ...SELECTION, design: STARTING_DESIGN }).query).toMatchObject({ chart_type: 'CUSUM', fir_fraction: '0.5' });
  });
  it('asks Pareto and gauge stability only for the chosen parameter, product and time', () => {
    expect(requestFor(SOURCES[148], SELECTION)).toEqual({ path: '/api/v1/quality/pareto', query: { param_id: 7, dimension: 'defect_class', from: 'a', to: 'b' } });
    expect(requestFor(SOURCES[157], SELECTION)).toEqual({ path: '/api/v1/parameters/7/gauge-stability', query: { from: 'a', to: 'b', machine_id: 'M1', product_id: 'P1' } });
  });
  it('draws Pareto and gauge stability only from numbers in the answers', () => {
    const rows = [{ category: 'SCRATCH', value: 8, pct: 80, cum_pct: 80, is_other: false }, { category: 'DENT', value: 2, pct: 20, cum_pct: 100, is_other: false }];
    const pareto = shapePanel('pareto', { total: 10, weight: 'count', rows, vital_few: ['SCRATCH'], empty: false }).panel;
    expect(pareto).toMatchObject({ kind: 'pareto', cats: [['SCRATCH', 8], ['DENT', 2]], vital: 1, cum: [80, 100] });
    expect(shapePanel('pareto', { total: 0, weight: 'count', rows: [], vital_few: [], empty: true })).toBeNull();
    const gauge = shapePanel('gaugeStability', { points: [{ index: 1, value: 10, mr: null, signals: [] }, { index: 2, value: 12, mr: 2, signals: ['N1'] }],
      times: ['2026-01-01T00:00:00Z', '2026-01-01T00:01:00Z'], limits: { cl: 10, ucl: 11, lcl: 9, sigma: 0.3, mr_bar: 0.4, mr_ucl: 1.3, is_trial: true },
      reference: null, bias_estimate: null, drift: { mann_kendall_p: null }, status: 'signal', can_freeze: false }).panel;
    expect(gauge.y).toEqual([10, 12]);
    expect(gauge.red).toEqual([1]);
    expect(gauge.lines.map((l) => l.v[0])).toEqual([11, 10, 9]);
    expect(gauge.state[0][0]).toBe('Trial limits: no signal listed');
    expect(gauge.verdict).toContain('no target');
  });
  it('draws the OC curve over the whole height of its chart: a chance of 1 at the top, not flat along the bottom', () => {
    const panel = shapePanel('ocCurve', { model: 'binomial', curve: [{ p: 0, pa: 1 }, { p: 0.05, pa: 0.5 }, { p: 0.1, pa: 0 }], p_at_95: 0.01, p_at_50: 0.05, p_at_10: 0.09, note: null }).panel;
    expect(panel).toMatchObject({ ymax: 1, dp: 2 });
    const { container } = render(<Draw panel={panel} height={200} label="OC curve" />);
    const ys = [...container.querySelector('path[stroke-width="2.2"]').getAttribute('d').matchAll(/[ML]([\d.]+) ([\d.]+)/g)].map((m) => Number(m[2]));
    expect(ys).toHaveLength(3);
    expect(ys[0]).toBeLessThan(ys[1]);                                  // 1 is higher on the screen than 0.5 ...
    expect(ys[1]).toBeLessThan(ys[2]);                                  // ... and 0.5 higher than 0
    expect(ys[2] - ys[0]).toBeGreaterThan(100);                         // the curve uses the height of the chart
    const labels = [...container.querySelectorAll('text')].map((t) => t.textContent);
    expect(labels).toEqual(expect.arrayContaining(['0', '0.25', '0.5', '0.75', '1', '0.05', '0.1']));      // clear axis numbers, none rounded to a wrong one
  });
  it('draws data shapes only from numbers in the answer', () => {
    const hist = { n: 3, bin_width: 1, mean: 1.5, sigma_overall: 1, bins: [{ lo: 0, hi: 1, count: 1 }, { lo: 1, hi: 2, count: 2 }], curve: { x: [-5, 0.5, 1.5, 9], y_overall: [0, 1, 2, 0] } };
    expect(shapePanel('histogram', hist).panel).toMatchObject({ edges: [0, 1, 2], counts: [1, 2] });
    expect(shapePanel('normalCurve', hist).panel.curve).toEqual([[0.5, 1], [1.5, 2]]);
    expect(shapePanel('normalCurve', { ...hist, curve: null })).toBeNull();
    expect(shapePanel('boxPlot', { groups: [] })).toBeNull();
    expect(shapePanel('probabilityPlot', { points: [] })).toBeNull();
    expect(shapePanel('runChart', { points: [] })).toBeNull();
  });
});

describe('Charts page', () => {
  it('draws from the readings with GETs only, and gives a reason for what it cannot draw', async () => {
    const calls = [];
    const parameters = [{ param_id: 7, tag: 'T7', machine_id: 'M1', uom: null, products: [{ product_id: 'P1', first_at: '2026-01-01T00:00:00Z', last_at: '2026-01-01T00:02:00Z', n_readings: 3 }] }];
    const point = (i) => ({ point_id: String(i), t: `2026-01-01T00:0${i}:00Z`, value: 10 + i, z: null, cl: 11, ucl: 14, lcl: 8, limit_id: null, signals: [], is_excluded: false });
    vi.stubGlobal('fetch', vi.fn(async (url, options) => {
      calls.push([String(url), options?.method ?? 'GET']);
      const reply = (data, status = 200) => new Response(JSON.stringify(data), { status });
      if (String(url) === '/api/v1/parameters') return reply({ data: parameters, meta: {} });
      if (String(url) === '/api/v1/charts') return reply({ data: [], meta: {} });
      if (String(url).includes('chart_type=I_MR') && !String(url).includes('panel=')) return reply({ data: { chart_type: 'I_MR', points: [0, 1, 2].map(point), limits: [], warnings: [] }, meta: {} });
      if (String(url).includes('/charts/preview/') || String(url).includes('/parameters/')) return reply({ code: 'INSUFFICIENT_DATA', detail: 'Found 3 usable rows' }, 409);
      return reply({ data: [], meta: {} });
    }));
    render(<App />);
    await screen.findByRole('navigation', { name: 'Main' });
    fireEvent.click(within(screen.getByRole('navigation', { name: 'Main' })).getByRole('button', { name: /^All charts/ }));
    await waitFor(() => expect(document.querySelectorAll('[data-chart]').length + document.querySelectorAll('[data-entry-not-drawn]').length).toBe(CHARTS.length), { timeout: 5000 });
    expect([...document.querySelectorAll('[data-chart]')].map((e) => Number(e.dataset.chart))).toEqual([33, 34, 42]);      // the only requests this backend answers (34: Phase II, the same individuals chart with a baseline)
    expect(document.querySelector('[data-entry-not-drawn="36"]')).toHaveTextContent('Found 3 usable rows');
    expect(document.querySelector('[data-entry-not-drawn="77"]')).toHaveTextContent('two or more parameters');
    expect(screen.queryByText(/SAMPLE DATA/)).toBeNull();
    // (the two POSTs only calculate: the Statistics start page's automatic t-test, and the OC curve of the starting sampling plan)
    for (const [url, method] of calls) if (!['/api/v1/analysis/t-test/one-sample', '/api/v1/sampling/oc-curve'].includes(url)) expect([url, method]).toEqual([url, 'GET']);
    expect(calls.filter(([u]) => u.includes('chart_type=I_MR') && !u.includes('panel=') && !u.includes('baseline_to'))).toHaveLength(1);                 // shared by entries 33, 42 and 44
  });
});

describe('Charts page, choosing another parameter', () => {
  it('draws the new choice at once, and says which data it shows', async () => {
    const calls = [];
    const stream = { product_id: 'P1', first_at: '2026-01-01T00:00:00Z', last_at: '2026-01-01T00:59:00Z', n_readings: 60 };
    const parameters = [{ param_id: 7, tag: 'FIRST', machine_id: 'M1', uom: null, products: [stream] }, { param_id: 8, tag: 'SECOND', machine_id: 'M2', uom: null, products: [stream] }];
    vi.stubGlobal('fetch', vi.fn(async (url, options) => {
      calls.push([String(url), options?.method ?? 'GET']);
      const reply = (data, status = 200) => new Response(JSON.stringify(data), { status });
      if (String(url) === '/api/v1/parameters') return reply({ data: parameters, meta: {} });
      if (String(url) === '/api/v1/charts') return reply({ data: [], meta: {} });
      return reply({ code: 'INSUFFICIENT_DATA', detail: 'Found 3 usable rows' }, 409);
    }));
    render(<App />);
    await screen.findByRole('navigation', { name: 'Main' });
    fireEvent.click(within(screen.getByRole('navigation', { name: 'Main' })).getByRole('button', { name: /^All charts/ }));
    await waitFor(() => expect(document.querySelector('[data-showing]')).toHaveTextContent('FIRST (ID 7)'), { timeout: 5000 });
    expect(document.querySelector('[data-showing]')).toHaveTextContent('machine M1');
    const before = calls.length;
    fireEvent.change(within(screen.getByRole('form', { name: 'Readings to chart' })).getByLabelText('Parameter'), { target: { value: '8' } });          // no press of "Draw from readings"
    await waitFor(() => expect(calls.slice(before).some(([u]) => u.includes('param_id=8') || u.includes('/parameters/8/'))).toBe(true), { timeout: 5000 });
    await waitFor(() => expect(document.querySelector('[data-showing]')).toHaveTextContent('SECOND (ID 8)'), { timeout: 5000 });
    expect(document.querySelector('[data-showing]')).toHaveTextContent('machine M2');
    expect(calls.slice(before).some(([u]) => u.includes('param_id=7'))).toBe(false);                               // nothing of the earlier choice is asked again
  });
});

describe('chart and warning code', () => {
  it('has no request or storage code (the stored-warnings list is separate) and never inserts HTML text', () => {
    expect(Object.keys(sources).length).toBe(10);
    for (const [file, text] of Object.entries(sources)) expect([file, /fetch\(|request\(|localStorage|XMLHttpRequest|sendBeacon|dangerouslySetInnerHTML|innerHTML/.exec(text)?.[0] ?? null]).toEqual([file, null]);
  });
});
