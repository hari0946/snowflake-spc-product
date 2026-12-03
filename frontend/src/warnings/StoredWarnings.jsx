// The stored warnings of a machine, CONNECTED to the backend and READ ONLY: GET /api/v1/parameters (for the machine names) and GET /api/v1/signals.
// The list shows what was last saved by other chart checks; this page never makes the backend check or save anything. Acknowledging and closing are not
// offered: they write, and sign-in is not connected.
import { useCallback, useEffect, useState } from 'react';
import { request } from '../lib/api.js';
import { words } from '../lib/format.js';

const STATUSES = [['open', 'Open'], ['acknowledged', 'Acknowledged'], ['in_action', 'In action'], ['closed', 'Closed'], ['closed_no_cause', 'Closed, no cause found'], ['any', 'All']];
const STATUS_NAME = Object.fromEntries(STATUSES);
const CONTROL = 'min-h-[40px] w-full rounded-[10px] border border-line bg-card px-3 text-[13px] text-fg';
const TH = 'whitespace-nowrap border-b border-line px-2.5 py-2 text-left text-[11.5px] text-mut';
const TD = 'border-b border-line px-2.5 py-2 text-left align-top';
const utc = (iso) => (iso ? String(iso).replace('T', ' ').replace(/(\.\d+)?Z$/, ' UTC') : '—');
const dash = (v) => (v === null || v === undefined || v === '' ? '—' : v);

/** {status: 'loading'|'ok'|'error'} of a GET; `reload` asks again. A new path abandons the old request. */
function useGet(path, query) {
  const key = path ? JSON.stringify([path, query]) : null;
  const [attempt, setAttempt] = useState(0);
  const [state, setState] = useState({ key: null });
  const wanted = key ? `${key}#${attempt}` : null;
  useEffect(() => {
    if (!wanted) return undefined;
    const [url, q] = JSON.parse(wanted.slice(0, wanted.lastIndexOf('#')));
    const ctrl = new AbortController();
    request(url, { query: q, signal: ctrl.signal })
      .then((json) => setState({ key: wanted, status: 'ok', data: json.data }))
      .catch((error) => { if (error.name !== 'AbortError') setState({ key: wanted, status: 'error', error }); });
    return () => ctrl.abort();
  }, [wanted]);
  const reload = useCallback(() => setAttempt((n) => n + 1), []);
  return [state.key === wanted && wanted ? state : { status: 'loading' }, reload];
}

const Problem = ({ title, error, retry }) => (
  <div role="alert" className="rounded-[12px] border border-[#c9302a] px-3.5 py-3 text-[13.5px]">
    <b className="block text-bad">{title}</b>{error.detail}
    <div className="mt-2"><button type="button" onClick={retry} className="rounded-full border border-solid bg-solid px-4 py-2 text-[12.5px] text-white">Try again</button></div>
  </div>
);

export default function StoredWarnings() {
  const [catalog, reloadCatalog] = useGet('/api/v1/parameters', {});
  const machines = catalog.status === 'ok' ? [...new Set(catalog.data.map((p) => p.machine_id).filter(Boolean))].sort() : [];
  const [chosen, setChosen] = useState(null);
  const [status, setStatus] = useState('open');
  const machine = chosen && machines.includes(chosen) ? chosen : machines[0] ?? null;
  const [list, reload] = useGet(machine ? '/api/v1/signals' : null, { line_id: machine, status });

  return (
    <section aria-labelledby="stored-title" className="chart-box min-w-0 rounded-[18px_8px] border border-line bg-card px-[18px] py-4">
      <h2 id="stored-title" className="m-0 mb-1 text-[17px] font-bold">Stored warnings</h2>
      <p className="m-0 mb-3 text-[13px] leading-normal text-mut">
        These are the warnings the backend has saved. They can be out of date: looking here does not check the readings again, and changes nothing. Acknowledging a warning is not connected yet.
      </p>
      {catalog.status === 'loading' && <p role="status" className="m-0 text-[13.5px] text-mut">Loading machines…</p>}
      {catalog.status === 'error' && <Problem title="The machines could not be loaded" error={catalog.error} retry={reloadCatalog} />}
      {catalog.status === 'ok' && !machine && <p className="m-0 text-[13.5px]">No parameter has a machine yet, so there are no warnings to show.</p>}
      {machine && (
        <>
          <div className="mb-3 grid grid-cols-[repeat(auto-fit,minmax(min(200px,100%),1fr))] items-end gap-3">
            <label className="text-xs font-bold">Machine
              <select className={`${CONTROL} mt-1`} value={machine} onChange={(e) => setChosen(e.target.value)}>{machines.map((m) => <option key={m}>{m}</option>)}</select>
            </label>
            <label className="text-xs font-bold">Status
              <select className={`${CONTROL} mt-1`} value={status} onChange={(e) => setStatus(e.target.value)}>{STATUSES.map(([k, n]) => <option key={k} value={k}>{n}</option>)}</select>
            </label>
            <button type="button" onClick={reload} className="min-h-[40px] justify-self-start rounded-full border border-line bg-card px-4 text-[12.5px] text-fg">Read the list again</button>
          </div>
          {list.status === 'loading' && <p role="status" className="m-0 text-[13.5px] text-mut">Loading warnings…</p>}
          {list.status === 'error' && <Problem title="The warnings could not be loaded" error={list.error} retry={reload} />}
          {list.status === 'ok' && !list.data.length && (
            <p className="m-0 text-[13.5px]">No stored warnings for machine {machine} with the status “{STATUS_NAME[status]}”. This does not show that the machine is fine.</p>
          )}
          {list.status === 'ok' && list.data.length > 0 && (
            <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="Stored warnings">
              <table className="w-full border-collapse text-[13px]">
                <thead><tr>{['Rule', 'Chart', 'Point ID', 'Severity', 'Status', 'First found', 'Acknowledged by', 'Cause', 'Action'].map((h) => <th key={h} className={TH}>{h}</th>)}</tr></thead>
                <tbody>
                  {list.data.map((s) => (
                    <tr key={s.signal_id} data-signal={s.signal_id}>
                      <td className={TD}>{s.rule_name || s.rule_code}{s.rule_codes?.length > 1 && <small className="block text-mut">and {s.rule_codes.length - 1} more on this point</small>}</td>
                      <td className={`${TD} font-mono`}>{s.chart_id}</td>
                      <td className={`${TD} font-mono`}>{s.point_id}</td>
                      <td className={TD}>{dash(words(s.severity))}</td>
                      <td className={TD}>{STATUS_NAME[s.status] ?? s.status}{s.is_overdue && <b className="block text-bad">Overdue</b>}</td>
                      <td className={`${TD} whitespace-nowrap font-mono text-[12px]`}>{utc(s.detected_at)}</td>
                      <td className={TD}>{dash(s.acknowledged_by)}</td>
                      <td className={TD}>{dash(s.cause_code)}</td>
                      <td className={TD}>{dash(s.action_text)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {list.status === 'ok' && list.data.some((s) => s.acknowledged_by) && <p className="m-0 mt-2 text-[12px] text-orange-ink">Names cannot be trusted until sign-in is secure.</p>}
        </>
      )}
    </section>
  );
}
