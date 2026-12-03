// Plant health, the limited connected version, with a mocked fetch: what it asks for and what it never claims. This does not verify the backend.
import { fireEvent, render, screen, within } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import App from './App.jsx';
import { notClosed } from './pages/PlantHealth.jsx';

const CATALOG = ['M2', 'M1', 'M1', null].map((m, i) => ({ param_id: i + 1, machine_id: m, tag: `T${i}`, uom: null, products: [] }));
const warning = (id, status, at, more = {}) => ({ signal_id: id, chart_id: 3, point_id: String(id), rule_code: 'beyond_limit', rule_name: 'One point beyond the control limits',
  status, severity: 'high', detected_at: at, ...more });
const M1 = [warning(2, 'acknowledged', '2026-01-02T00:00:00Z', { rule_codes: ['beyond_limit', 'R4_RUN_8'] }), warning(1, 'open', '2026-01-01T00:00:00Z'), warning(3, 'closed', '2026-01-01T00:00:00Z'),
  warning(4, 'closed_no_cause', '2026-01-01T00:00:00Z')];
const reply = (body, status = 200) => new Response(JSON.stringify(body), { status });

const chart = (health, reason, id = 3, param = 2) => ({ chart_id: id, param_id: param, chart_type: 'I_MR', health, reason, open_warnings: health === 'unhealthy' ? 1 : 0, last_reading_at: null });
const CHECKS = {
  M1: { line_id: 'M1', health: 'unhealthy', charts: [chart('unhealthy', '1 unacknowledged warning in the latest 25 points.')] },
  M2: { line_id: 'M2', health: 'not_checked', charts: [] },
};
const checkReply = (machine) => reply({ data: CHECKS[machine], meta: {} });

async function open(signals = (machine) => reply({ data: machine === 'M1' ? M1 : [], meta: {} }), check = checkReply) {
  const calls = [];
  vi.stubGlobal('fetch', vi.fn(async (url, options = {}) => {
    calls.push({ url: String(url), method: options.method || 'GET', body: options.body, headers: options.headers });
    const line = String(url).match(/^\/api\/v1\/lines\/([^/]+)\/health-check$/);
    if (line) return check(decodeURIComponent(line[1]));
    if (String(url).startsWith('/api/v1/signals')) return signals(new URL(String(url), 'http://page').searchParams.get('line_id'));
    return reply({ data: String(url) === '/api/v1/parameters' ? CATALOG : [], meta: {} });
  }));
  render(<App />);
  const menu = screen.getByRole('navigation', { name: 'Main' });
  fireEvent.click(within(menu).getByRole('button', { name: 'Plant health' }));
  await screen.findByText('All machines', {}, { timeout: 5000 });
  return { calls, menu };
}
const text = () => document.querySelector('main').textContent;

describe('saved warnings that are not closed', () => {
  it('leaves out closed ones and puts the oldest first', () => {
    expect(notClosed(M1).map((c) => c.signal_id)).toEqual([1, 2]);
  });
});

describe('Plant health (limited, connected)', () => {
  it('shows each machine once with its saved warnings, using only read-only requests', async () => {
    const { calls } = await open();
    expect(document.querySelector('[data-headline]')).toHaveTextContent('2 saved warnings not closed, on 1 of 2 machines');
    expect([...document.querySelectorAll('[data-machine]')].map((e) => e.dataset.machine)).toEqual(['M1']);
    const rows = [...document.querySelectorAll('main ol li')].map((e) => e.textContent);
    expect(rows).toHaveLength(2);
    expect(rows[0]).toContain('first saved 2026-01-01 00:00:00 UTC');
    expect(rows[1]).toContain('(and 1 more on this point)');
    const asked = calls.filter((c) => c.url.startsWith('/api/v1/signals'));
    expect(asked.map((c) => c.url).sort()).toEqual(['/api/v1/signals?line_id=M1&status=any', '/api/v1/signals?line_id=M2&status=any']);
    expect(calls.every((c) => c.method === 'GET' && !c.body && !c.headers && !/\/status(\?|$)|\/charts\/\d+\/signals/.test(c.url))).toBe(true);
  });
  it('counts the backend’s results and shows why', async () => {
    await open();
    const count = (name) => document.querySelector(`[data-health-count="${name}"] dd`).textContent;
    expect([count('Healthy'), count('Unhealthy')]).toEqual(['0', '1']);
    expect(document.querySelector('[data-health-count="Not checked"]')).toBeNull();
    expect(document.querySelector('[data-machine="M1"] [data-health]')).toHaveTextContent('Unhealthy');
    expect(document.querySelector('[data-machine="M2"]')).toBeNull();
    expect(document.querySelector('[data-machine="M1"]')).toHaveTextContent('Chart 3: 1 unacknowledged warning in the latest 25 points.');
    expect(document.querySelector('[data-machine="M1"]')).toHaveTextContent('1 measurement without a chart: not judged.');
  });
  it('shows a machine as healthy only when the backend says so', async () => {
    await open(() => reply({ data: [], meta: {} }), (m) => reply({ data: { line_id: m, health: 'healthy', charts: [chart('healthy', 'No unacknowledged warning in the latest 25 points.')] }, meta: {} }));
    expect(document.querySelector('[data-health-count="Healthy"] dd').textContent).toBe('2');
    expect(document.querySelector('[data-machine="M1"] [data-health]')).toHaveTextContent('Healthy');
    expect(text()).toContain('They say nothing about Cpk, OEE or faults of the equipment.');
  });
  it('calls a machine not checked when its health check cannot be run', async () => {
    await open(() => reply({ data: [], meta: {} }), () => reply({ code: 'INTERNAL_ERROR', detail: 'Internal server error' }, 500));
    expect(document.querySelector('[data-health-count="Healthy"] dd').textContent).toBe('0');
    expect(document.querySelector('[data-health-count="Not checked"]')).toBeNull();
    expect(document.querySelector('[data-machine]')).toBeNull();
  });
  it('without a healthy answer shows no healthy label, and shows a dash with a reason for what has no source', async () => {
    await open();
    expect(document.querySelector('[data-machine="M1"]')).toHaveTextContent('Cpk—OEE (estimate)—Warnings1');
    expect(text()).not.toContain('Not checked');
    expect(text()).not.toMatch(/Needs action|Healthy machines|\bWatch\b|Lowest Cpk|Filling line|\d+%/);
    expect(text()).toContain('This is not an order of urgency.');
  });
  it('does not give a total when one machine cannot be read, and can try again', async () => {
    let broken = true;
    await open((machine) => (broken && machine === 'M2' ? reply({ code: 'INTERNAL_ERROR', detail: 'Internal server error' }, 500) : reply({ data: [], meta: {} })));
    expect(document.querySelector('[data-headline]')).toHaveTextContent('The saved warnings are incomplete');
    expect(screen.getByRole('alert')).toHaveTextContent('Warnings could not be read for M2.');
    expect(document.querySelector('[data-machine="M2"]')).toBeNull();
    broken = false;
    fireEvent.click(within(screen.getByRole('alert')).getByRole('button', { name: 'Try again' }));
    await screen.findByText('0 saved warnings not closed, on 0 of 2 machines', {}, { timeout: 5000 });
    expect(text()).toContain('This does not show that the plant is healthy.');
  });
  it('leads to Warnings and to Charts', async () => {
    const { menu } = await open();
    fireEvent.click(screen.getAllByRole('button', { name: /^Open Warnings/ })[0]);
    expect(await screen.findByRole('heading', { name: 'Stored warnings' }, { timeout: 5000 })).toBeInTheDocument();
    fireEvent.click(within(menu).getByRole('button', { name: 'Plant health' }));
    fireEvent.click((await screen.findAllByRole('button', { name: /^See charts/ }, { timeout: 5000 }))[0]);
    expect(await screen.findByRole('heading', { level: 1, name: 'Charts' }, { timeout: 5000 })).toBeInTheDocument();
  });
});
