// The Save limits window: it must send nothing that writes until everything is filled in, never erase a stored limit, and never retry. Made-up answers.
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import SaveLimitsDialog, { newLimits } from './components/SaveLimitsDialog.jsx';

const PARAMETER = { param_id: 7, tag: 'T7', machine_id: 'M1' };
const reply = (body, status = 200) => new Response(JSON.stringify(body), { status });

function open({ stored = [{ lsl: 7, usl: 13, target: null }], patch = () => reply({ data: {}, meta: {} }), typed = {} } = {}) {
  const calls = [];
  let reads = 0;
  vi.stubGlobal('fetch', vi.fn(async (url, options = {}) => {
    calls.push({ url: String(url), method: options.method || 'GET', body: options.body && JSON.parse(options.body), headers: options.headers });
    if (options.method === 'PATCH') return patch();
    const values = stored[Math.min(reads, stored.length - 1)];
    reads += 1;
    return reply({ data: { param_id: 7, ...values }, meta: {} });
  }));
  const onSaved = vi.fn();
  render(<SaveLimitsDialog parameter={PARAMETER} typed={typed} onClose={() => {}} onSaved={onSaved} />);
  return { calls, onSaved };
}
const type = (label, v) => fireEvent.change(screen.getByLabelText(label), { target: { value: v } });
const save = () => fireEvent.click(screen.getByRole('button', { name: 'Save to database' }));
const fill = () => { type('Your name', 'alice'); type(/^Reason/, 'customer drawing revision C'); fireEvent.click(screen.getByRole('checkbox')); };
const writes = (calls) => calls.filter((c) => c.method !== 'GET');

describe('new limits', () => {
  it('keep every stored value whose box is empty', () => {
    expect(newLimits({ lsl: 7, usl: 13, target: 10 }, { lsl: '', usl: '14', target: '' }).next).toEqual({ lsl: 7, usl: 14, target: 10 });
    expect(newLimits({ lsl: 7, usl: 13, target: 10 }, { usl: '6' }).problem).toMatch(/below the upper/);
    expect(newLimits({ lsl: null, usl: null, target: null }, { lsl: '1', usl: '2', target: '3' }).problem).toMatch(/inside/);
    expect(newLimits({ lsl: null, usl: null, target: null }, { lsl: 'abc' }).problem).toMatch(/number/);
  });
});

describe('the Save limits window', () => {
  it('writes only after a change, a name, a reason, the declaration and the button; then sends all three values once', async () => {
    const { calls, onSaved } = open({ typed: { usl: '14' } });
    await screen.findAllByText('13');
    expect(writes(calls)).toEqual([]);
    save();
    expect(screen.getByRole('alert')).toHaveTextContent('Enter your name');
    type('Your name', 'alice'); type(/^Reason/, 'short'); save();
    expect(screen.getByRole('alert')).toHaveTextContent('at least 10');
    type(/^Reason/, 'customer drawing revision C'); save();
    expect(screen.getByRole('alert')).toHaveTextContent('declare your role');
    expect(writes(calls)).toEqual([]);
    fireEvent.click(screen.getByRole('checkbox'));
    const button = screen.getByRole('button', { name: 'Save to database' });
    fireEvent.click(button); fireEvent.click(button);                                  // a double click
    await waitFor(() => expect(onSaved).toHaveBeenCalledWith({ lsl: 7, usl: 14, target: null }));
    expect(writes(calls)).toHaveLength(1);
    expect(writes(calls)[0]).toMatchObject({ url: '/api/v1/parameters/7/specification', method: 'PATCH',
      body: { lsl: 7, usl: 14, target: null, reason: 'customer drawing revision C' }, headers: expect.objectContaining({ 'X-User': 'alice', 'X-Role': 'quality_engineer' }) });
  });
  it('cannot save when nothing changes', async () => {
    open();
    await screen.findAllByText('13');
    expect(screen.getByRole('button', { name: 'Save to database' })).toBeDisabled();
  });
  it('stops when the stored limits changed meanwhile', async () => {
    const { calls } = open({ typed: { usl: '14' }, stored: [{ lsl: 7, usl: 13, target: null }, { lsl: 5, usl: 13, target: null }] });
    await screen.findAllByText('13');
    fill(); save();
    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('changed while this window was open'));
    expect(writes(calls)).toEqual([]);
  });
  it('says it does not know after a server failure, and does not retry', async () => {
    const { calls, onSaved } = open({ typed: { usl: '14' }, patch: () => reply({ code: 'INTERNAL_ERROR', detail: 'boom' }, 500) });
    await screen.findAllByText('13');
    fill(); save();
    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('We do not know whether the limits were saved'));
    expect(writes(calls)).toHaveLength(1);
    expect(onSaved).not.toHaveBeenCalled();
  });
});
