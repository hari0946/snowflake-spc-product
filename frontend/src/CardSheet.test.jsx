// The card values sheet is chosen on Upload CSV while Statistics is already loaded (only hidden): Statistics must use it WITHOUT a page reload.
// Made-up backend answers: this does not verify the backend.
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import App from './App.jsx';
import { RESULT_KEYS } from './stats/requests.js';

const meta = { n_used: 3, n_excluded: 0, n_null: 0 };
const parameters = [{ param_id: 7, tag: 'T7', machine_id: 'M1', uom: null, products: [{ product_id: 'P1', first_at: '2026-01-01T00:00:00Z', last_at: '2026-01-01T00:02:00Z', n_readings: 3 }] }];
const SHEET = 'CARD,FIELD,VALUE\nOEE,planned_min,480\nOEE,run_min,420\nOEE,total_count,800\nOEE,good_count,780\nOEE,ideal_cycle_min,0.5\nSpecification limits,parameter,T7\nSpecification limits,lsl,45\n';

describe('the card values sheet', () => {
  it('is used by Statistics as soon as it is chosen on Upload CSV, and forgotten as soon as it is removed', async () => {
    const calls = [];
    vi.stubGlobal('fetch', vi.fn(async (url, options = {}) => {
      calls.push([String(url), options.method || 'GET']);
      const reply = (data) => new Response(JSON.stringify({ data, meta }));
      if (String(url) === '/api/v1/parameters') return reply(parameters);
      if (String(url) === '/api/v1/calculators/oee') return reply({ totals: { oee: 0.812, availability: 0.875, performance: 0.952, quality: 0.975 } });
      if (String(url).includes('page-statistics')) {
        const none = { status: 409, body: { code: 'INSUFFICIENT_DATA', detail: 'no data' } };
        return reply({ results: Object.fromEntries(Object.values(RESULT_KEYS).flat().map((k) => [k, none])) });
      }
      return new Response(JSON.stringify({ code: 'INSUFFICIENT_DATA', detail: 'no data' }), { status: 409 });
    }));
    render(<App />);
    await waitFor(() => expect(document.querySelector('[data-card="OEE"]')).not.toBeNull());
    const menu = within(screen.getByRole('navigation', { name: 'Main' }));
    fireEvent.click(menu.getByRole('button', { name: 'Upload CSV' }));
    fireEvent.change(await screen.findByLabelText('Card values file'), { target: { files: [new File([SHEET], 'mine.csv', { type: 'text/csv' })] } });
    await waitFor(() => expect(document.querySelector('[data-card-sheet]')).toHaveTextContent('mine.csv'));
    fireEvent.click(screen.getByRole('button', { name: 'See statistics' }));
    await waitFor(() => expect(document.querySelector('[data-card="OEE"]')).toHaveTextContent('0.812'));
    await waitFor(() => expect(calls.some(([u]) => u.includes('page-statistics') && u.includes('lsl=45'))).toBe(true));
    await waitFor(() => expect(document.querySelector('[data-file-summary]')).toHaveTextContent('1 of 1 filled cards calculated'));
    expect(document.querySelector('[data-card="OEE"]')).toHaveTextContent('0.812');
    fireEvent.click(menu.getByRole('button', { name: 'Upload CSV' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Remove sheet' }));
    await waitFor(() => expect(document.querySelector('[data-file-summary]')).toBeNull());
    expect(document.querySelector('[data-card="OEE"]')).not.toHaveTextContent('0.812');
    expect(screen.getByLabelText('Lower limit (LSL)').value).toBe('');
  });
});
