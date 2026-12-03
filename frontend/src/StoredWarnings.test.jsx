// The stored warnings list, with a mocked fetch: what it asks for and what it says. This does not verify the backend or Snowflake.
import { fireEvent, render, screen, within } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import App from './App.jsx';

const CATALOG = [{ param_id: 1, machine_id: 'M2', tag: 'B', uom: null, products: [] }, { param_id: 2, machine_id: 'M1', tag: 'A', uom: null, products: [] }, { param_id: 3, machine_id: 'M1', tag: 'C', uom: null, products: [] }];
const CASE = { signal_id: 5, chart_id: 3, point_id: '100020', rule_code: 'beyond_limit', rule_codes: ['beyond_limit', 'R4_RUN_8'], rule_name: 'One point beyond a limit', side: 'upper', severity: 'high',
  status: 'in_action', is_overdue: true, detected_at: '2026-01-01T08:20:00Z', acknowledged_by: 'olga', cause_code: 'TOOL', action_text: 'changed the tool' };
const reply = (body, status = 200) => new Response(JSON.stringify(body), { status });

async function open(signals = () => reply({ data: [CASE], meta: {} })) {
  const calls = [];
  vi.stubGlobal('fetch', vi.fn(async (url, options = {}) => {
    calls.push({ url: String(url), method: options.method || 'GET', headers: options.headers, body: options.body });
    if (String(url).startsWith('/api/v1/signals')) return signals(new URL(String(url), 'http://page').searchParams);
    return reply({ data: String(url) === '/api/v1/parameters' ? CATALOG : [], meta: {} });
  }));
  render(<App />);
  fireEvent.click(within(screen.getByRole('navigation', { name: 'Main' })).getByRole('button', { name: /^All rules/ }));
  await screen.findByRole('heading', { name: 'Stored warnings' });
  const asked = () => calls.filter((c) => c.url.startsWith('/api/v1/signals'));
  return { calls, asked };
}

describe('stored warnings', () => {
  it('asks for the open warnings of the first machine, and shows what the backend answers', async () => {
    const { asked, calls } = await open();
    const row = (await screen.findByText('One point beyond a limit')).closest('tr');
    expect(asked()[0].url).toBe('/api/v1/signals?line_id=M1&status=open');
    for (const text of ['100020', 'In action', 'Overdue', 'olga', 'TOOL', 'changed the tool', '2026-01-01 08:20:00 UTC', 'and 1 more on this point']) expect(row).toHaveTextContent(text);
    expect(screen.getByText('Names cannot be trusted until sign-in is secure.')).toBeInTheDocument();
    expect(screen.getAllByRole('option').map((o) => o.textContent)).toEqual(expect.arrayContaining(['M1', 'M2', 'All']));
    expect(calls.every((c) => c.method === 'GET' && !c.headers && !c.body)).toBe(true);
    expect(screen.queryByRole('button', { name: /acknowledge|close/i })).toBeNull();
  });

  it('asks again for another machine or status, and never uses a request that saves signals', async () => {
    const { asked, calls } = await open();
    await screen.findByText('One point beyond a limit');
    fireEvent.change(screen.getByLabelText('Machine'), { target: { value: 'M2' } });
    await screen.findByText('One point beyond a limit');
    fireEvent.change(screen.getByLabelText('Status'), { target: { value: 'any' } });
    await screen.findByText('One point beyond a limit');
    expect(asked().map((c) => c.url)).toEqual(['/api/v1/signals?line_id=M1&status=open', '/api/v1/signals?line_id=M2&status=open', '/api/v1/signals?line_id=M2&status=any']);
    for (const c of calls) expect(c.url).not.toMatch(/\/charts\/\d+\/(signals|status|adjustment-audit)|\/lines\/[^/]+\/status/);
  });

  it('does not say a machine is fine when the list is empty', async () => {
    await open(() => reply({ data: [], meta: {} }));
    expect(await screen.findByText(/No stored warnings for machine M1/)).toHaveTextContent('This does not show that the machine is fine.');
  });

  it('shows a failure with a working retry, and keeps the rule examples', async () => {
    let broken = true;
    await open(() => (broken ? reply({ code: 'INTERNAL_ERROR', detail: 'Internal server error' }, 500) : reply({ data: [CASE], meta: {} })));
    expect(await screen.findByRole('alert')).toHaveTextContent('The warnings could not be loaded');
    expect(document.querySelectorAll('[data-chart]')).toHaveLength(19);
    broken = false;
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
    expect(await screen.findByText('One point beyond a limit')).toBeInTheDocument();
  });

  it('hides the list while a rule is open', async () => {
    await open();
    await screen.findByText('One point beyond a limit');
    fireEvent.click(document.querySelector('[data-chart]'));
    expect(screen.queryByRole('heading', { name: 'Stored warnings' })).toBeNull();
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.getByRole('heading', { name: 'Stored warnings' })).toBeInTheDocument();
  });
});
