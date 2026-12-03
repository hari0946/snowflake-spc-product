// Upload CSV is connected to POST /api/v1/readings/csv, which saves. These tests use a mocked fetch: they check WHEN the page sends, what it sends and what
// it says about each answer. They do not verify the backend or Snowflake.
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import App from './App.jsx';
import { COUNT_EXAMPLE_CSV, EXAMPLE_CSV, REQUIRED, cells, preview } from './upload/columns.js';

const GOOD = 'machine_id,tag,ts,value,quality,product_id\nM1,TEMP,2026-01-01 08:00:00,50.2,192,P1\n';
const OK = { data: { rows_loaded: 1, parameters: [{ param_id: 7, machine_id: 'M1', tag: 'TEMP' }], from: '2026-01-01T08:00:00Z', to: '2026-01-01T08:00:00Z' }, meta: {} };
const reply = (body, status = 200) => new Response(JSON.stringify(body), { status });

describe('first lines of a file', () => {
  it('match the backend columns whatever their letter case, with quoted cells', () => {
    expect(REQUIRED.map(([n]) => n)).toEqual(['MACHINE_ID', 'TAG', 'TS', 'VALUE', 'QUALITY']);
    expect(cells('a,"b,c","d""e", f ')).toEqual(['a', 'b,c', 'd"e', 'f']);
    const p = preview(`﻿${GOOD}`);
    expect(p.required.every((c) => c.found)).toBe(true);
    expect([p.optional[0].found, p.optional[0].first, p.hasData]).toEqual([true, 'P1', true]);
    expect(preview('MACHINE_ID,TAG\n').required.filter((c) => !c.found).map((c) => c.name)).toEqual(['TS', 'VALUE', 'QUALITY']);
    expect(preview(EXAMPLE_CSV).required.every((c) => c.found)).toBe(true);
  });
});

async function open(upload = () => reply(OK, 201)) {
  const calls = [];
  vi.stubGlobal('fetch', vi.fn(async (url, options = {}) => {
    calls.push({ url: String(url), method: options.method || 'GET', body: options.body });
    if (String(url).startsWith('/api/v1/readings/csv') || String(url).startsWith('/api/v1/defect-records/csv')) return upload(String(url), calls);
    return reply({ data: [], meta: {} });
  }));
  render(<App />);
  await screen.findByText('No parameters yet');
  const menu = screen.getByRole('navigation', { name: 'Main' });
  fireEvent.click(within(menu).getByRole('button', { name: 'Upload CSV' }));
  return { menu, calls, writes: () => calls.filter((c) => c.method !== 'GET') };
}
const press = (name) => fireEvent.click(screen.getByRole('button', { name }));
const choose = (...files) => fireEvent.change(screen.getByLabelText('CSV file'), { target: { files } });
const file = (name, text = GOOD) => {
  const f = new File([text], name, { type: 'text/csv' });
  f.slice = () => ({ text: async () => text });                                    // jsdom's slice() has no text()
  return f;
};
const toCheck = async (name = 'mine.csv') => {
  choose(file(name));
  await screen.findByRole('heading', { name: 'Match your columns' });
  press('Check my file');
};

describe('Upload CSV', () => {
  it('sends nothing until the person presses the upload button', async () => {
    const { writes } = await open();
    await toCheck();
    expect(screen.getByRole('heading', { name: 'Before you upload' })).toBeInTheDocument();
    expect(screen.getByText('Nothing has been sent yet.')).toBeInTheDocument();
    expect(writes()).toHaveLength(0);
  });

  it('uploads the chosen file once, shows what the backend saved, and refreshes Statistics', async () => {
    let release;
    const slow = new Promise((r) => { release = r; });
    const { writes, calls } = await open(() => slow.then(() => reply(OK, 201)));
    await toCheck();
    const button = screen.getByRole('button', { name: 'Upload and save' });
    fireEvent.click(button); fireEvent.click(button);                                       // a double press
    expect(screen.getByRole('button', { name: 'Uploading…' })).toBeDisabled();
    release();
    await screen.findByRole('heading', { name: 'Your file is uploaded' });
    expect(writes()).toHaveLength(1);
    expect([writes()[0].url, writes()[0].method]).toEqual(['/api/v1/readings/csv', 'POST']);
    expect(writes()[0].body.get('file').name).toBe('mine.csv');
    expect(screen.getByRole('cell', { name: 'TEMP' })).toBeInTheDocument();
    await waitFor(() => expect(calls.filter((c) => c.url === '/api/v1/parameters')).toHaveLength(2));
    expect(screen.getByRole('button', { name: /Check results/ })).toBeDisabled();            // no way back to send the same file again
    press('See statistics');
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('Statistics');
  });

  it('says nothing was saved when the backend refuses rows, and shows its reason', async () => {
    await open(() => reply({ code: 'INVALID_INPUT', detail: 'VALUE is not a number on row(s) [3]' }, 400));
    await toCheck();
    press('Upload and save');
    const alert = await screen.findByRole('alert');
    expect(alert).toHaveTextContent('Nothing was saved');
    expect(alert).toHaveTextContent('VALUE is not a number on row(s) [3]');
  });

  it('replaces earlier uploads only after the person agrees to delete them', async () => {
    const { writes } = await open((url) => (url.includes('replace=true') ? reply(OK, 201)
      : reply({ code: 'DATA_EXISTS', detail: "Uploaded readings already exist for [('M1', 'TEMP')]; send replace=true to reload them" }, 409)));
    await toCheck();
    press('Upload and save');
    expect(await screen.findByRole('alert')).toHaveTextContent('Replacing deletes ALL readings uploaded earlier');
    expect(screen.queryByRole('button', { name: 'Upload and save' })).toBeNull();
    expect(screen.getByRole('button', { name: 'Delete and replace' })).toBeDisabled();
    expect(writes().map((c) => c.url)).toEqual(['/api/v1/readings/csv']);
    fireEvent.click(screen.getByRole('checkbox'));
    press('Delete and replace');
    await screen.findByRole('heading', { name: 'Your file is uploaded' });
    expect(writes().map((c) => c.url)).toEqual(['/api/v1/readings/csv', '/api/v1/readings/csv?replace=true']);
  });

  it.each([
    ['a server error', () => reply({ code: 'INTERNAL_ERROR', detail: 'Internal server error' }, 500)],
    ['a lost connection', () => Promise.reject(new TypeError('network'))],
  ])('does not claim anything after %s, and does not retry by itself', async (_, answer) => {
    const { writes } = await open(answer);
    await toCheck();
    press('Upload and save');
    const alert = await screen.findByRole('alert');
    expect(alert).toHaveTextContent('We do not know whether the file was saved');
    expect(alert).toHaveTextContent('Check Statistics for these readings before you upload this file again.');
    expect(alert).not.toHaveTextContent('Nothing was saved');
    expect(writes()).toHaveLength(1);
  });

  it('stops at the columns when one is missing, and warns when there is no product column', async () => {
    const { writes } = await open();
    choose(file('bad.csv', 'MACHINE_ID,TAG,VALUE\nM1,T,1\n'));
    expect(await screen.findByRole('alert')).toHaveTextContent('Missing columns: TS, QUALITY');
    expect(screen.getByText(/cannot be chosen on Statistics/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Check my file' })).toBeDisabled();
    expect(screen.getByRole('button', { name: /Check results/ })).toBeDisabled();
    expect(writes()).toHaveLength(0);
  });

  it('refuses other file types, empty files and more than one file, also when dropped', async () => {
    const { writes } = await open();
    choose(file('notes.xlsx'));
    expect(await screen.findByRole('alert')).toHaveTextContent('is not a .csv file');
    choose(file('a.csv'), file('b.csv'));
    expect(screen.getByRole('alert')).toHaveTextContent('one file at a time');
    choose(file('empty.csv', ''));
    expect(screen.getByRole('alert')).toHaveTextContent('is empty');
    fireEvent.drop(screen.getByTestId('drop'), { dataTransfer: { files: [file('dropped.CSV')] } });
    expect(await screen.findByText('dropped.CSV')).toBeInTheDocument();
    expect(writes()).toHaveLength(0);
  });

  it('lists the columns of the defect file when that kind is chosen', async () => {
    await open();
    fireEvent.click(screen.getByRole('radio', { name: /Defect records/ }));
    expect(screen.getByRole('button', { name: 'Choose file' })).toBeInTheDocument();
    expect(screen.getByRole('region', { name: 'Columns a defect records file needs' })).toHaveTextContent('RECORD_TYPE');
    expect(screen.queryByText(/the backend has no upload for them/)).toBeNull();
  });
});

describe('Upload CSV, defect records', () => {
  const RECORDS = 'record_type,machine_id,tag,ts,sample_size,defectives,defects\nINSPECTION,M1,CHECK,2026-01-01 08:00:00,50,2,3\n';
  const pickRecords = () => fireEvent.click(screen.getByRole('radio', { name: /Defect records/ }));

  it('knows the columns of the backend: a record type and a machine, then the columns of each kind', () => {
    expect(preview(RECORDS, 'counts').required.every((c) => c.found)).toBe(true);
    expect(preview('MACHINE_ID,TAG\nM1,A\n', 'counts').required.filter((c) => !c.found).map((c) => c.name)).toEqual(['RECORD_TYPE']);
    expect(preview(COUNT_EXAMPLE_CSV, 'counts').required.every((c) => c.found)).toBe(true);
    expect(COUNT_EXAMPLE_CSV.split('\r\n').filter(Boolean).map((l) => l.split(',').length)).toEqual([15, 15, 15, 15]);            // every row has a cell for every column
    expect(preview(RECORDS).required.filter((c) => !c.found).map((c) => c.name)).toEqual(['VALUE', 'QUALITY']);          // the same file is not a readings file
  });

  it('sends the defect file to its own route, only when the person presses upload', async () => {
    const { writes } = await open(() => reply({ data: { rows_loaded: 1, items: ['inspections of M1 / CHECK'], from: '2026-01-01T08:00:00Z', to: '2026-01-01T08:00:00Z' }, meta: {} }, 201));
    pickRecords();
    choose(file('defects.csv', RECORDS));
    await screen.findByRole('heading', { name: 'Match your columns' });
    press('Check my file');
    expect(writes()).toHaveLength(0);
    press('Upload and save');
    await screen.findByRole('heading', { name: 'Your file is uploaded' });
    expect(writes().map((c) => [c.url, c.method])).toEqual([['/api/v1/defect-records/csv', 'POST']]);
    expect(screen.getByRole('cell', { name: 'inspections of M1 / CHECK' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'See statistics' })).toBeNull();
  });

  it('does not let a file without a RECORD_TYPE column go on', async () => {
    const { writes } = await open();
    pickRecords();
    choose(file('defects.csv', 'machine_id,tag,ts\nM1,CHECK,2026-01-01 08:00:00\n'));
    await screen.findByRole('heading', { name: 'Match your columns' });
    expect(screen.getByRole('alert')).toHaveTextContent('RECORD_TYPE');
    expect(screen.getByRole('button', { name: 'Check my file' })).toBeDisabled();
    expect(writes()).toHaveLength(0);
  });

  it('never offers to replace records that already exist', async () => {
    const { writes } = await open(() => reply({ code: 'DATA_EXISTS', detail: 'Event records already exist for M1 / BREAKDOWN. Nothing was saved.' }, 409));
    pickRecords();
    choose(file('defects.csv', RECORDS));
    await screen.findByRole('heading', { name: 'Match your columns' });
    press('Check my file');
    press('Upload and save');
    expect(await screen.findByRole('alert')).toHaveTextContent('Records of this file are already saved');
    expect(screen.queryByRole('button', { name: 'Delete and replace' })).toBeNull();
    expect(screen.queryByRole('button', { name: 'Upload and save' })).toBeNull();
    expect(writes()).toHaveLength(1);
  });
});
