// The stored warnings of a machine, CONNECTED to the backend and READ ONLY: GET /api/v1/parameters (for the machine names) and GET /api/v1/signals.
// The list shows what was last saved by other chart checks; this page never makes the backend check or save anything. Acknowledging and closing are not
// offered: they write, and sign-in is not connected.
// Bring in the React tools for callbacks, effects and state.
import { useCallback, useEffect, useState } from 'react';
// Bring in the helper that sends requests to the backend.
import { request } from '../lib/api.js';
// Bring in the helper that turns code words into readable words.
import { words } from '../lib/format.js';

// The warning states the person can choose, with their readable names.
const STATUSES = [['open', 'Open'], ['acknowledged', 'Acknowledged'], ['in_action', 'In action'], ['closed', 'Closed'], ['closed_no_cause', 'Closed, no cause found'], ['any', 'All']];
// A table to look up the readable name of a state.
const STATUS_NAME = Object.fromEntries(STATUSES);
// The look of the drop-down boxes.
const CONTROL = 'min-h-[40px] w-full rounded-[10px] border border-line bg-card px-3 text-[13px] text-fg';
// The look of table header cells.
const TH = 'whitespace-nowrap border-b border-line px-2.5 py-2 text-left text-[11.5px] text-mut';
// The look of table cells.
const TD = 'border-b border-line px-2.5 py-2 text-left align-top';
// Helper that writes a time in plain text, or a dash.
const utc = (iso) => (iso ? String(iso).replace('T', ' ').replace(/(\.\d+)?Z$/, ' UTC') : '—');
// Helper that shows a dash for an empty value.
const dash = (v) => (v === null || v === undefined || v === '' ? '—' : v);

/** {status: 'loading'|'ok'|'error'} of a GET; `reload` asks again. A new path abandons the old request. */
// Start a helper that loads data from the backend and can reload it.
function useGet(path, query) {
  // Make a key from the address and query so changes can be noticed.
  const key = path ? JSON.stringify([path, query]) : null;
  // Remember how many times a reload was asked.
  const [attempt, setAttempt] = useState(0);
  // Remember the answer.
  const [state, setState] = useState({ key: null });
  // Make a name for this request that also includes the reload number.
  const wanted = key ? `${key}#${attempt}` : null;
  // Run this when the request changes.
  useEffect(() => {
    // If there is no request, do nothing.
    if (!wanted) return undefined;
    // Take the address and the query back out of the name.
    const [url, q] = JSON.parse(wanted.slice(0, wanted.lastIndexOf('#')));
    // Make a switch that can cancel the request.
    const ctrl = new AbortController();
    // Send the request.
    request(url, { query: q, signal: ctrl.signal })
      // When the answer comes, keep the data.
      .then((json) => setState({ key: wanted, status: 'ok', data: json.data }))
      // If the request fails (but was not cancelled), keep the error.
      .catch((error) => { if (error.name !== 'AbortError') setState({ key: wanted, status: 'error', error }); });
    // When the component goes away, cancel the request.
    return () => ctrl.abort();
  // Run again when the request changes.
  }, [wanted]);
  // Helper that asks for a reload.
  const reload = useCallback(() => setAttempt((n) => n + 1), []);
  // Return the answer (or "loading" if it is not for the current request) and the reload function.
  return [state.key === wanted && wanted ? state : { status: 'loading' }, reload];
}

// Start a small component that shows an error with a "Try again" button.
const Problem = ({ title, error, retry }) => (
  // The red box.
  <div role="alert" className="rounded-[12px] border border-[#c9302a] px-3.5 py-3 text-[13.5px]">
    {/* The title and the error text. */}
    <b className="block text-bad">{title}</b>{error.detail}
    {/* The button that runs the retry function. */}
    <div className="mt-2"><button type="button" onClick={retry} className="rounded-full border border-solid bg-solid px-4 py-2 text-[12.5px] text-white">Try again</button></div>
  </div>
);

// Export StoredWarnings, the box that lists warnings saved in the database.
export default function StoredWarnings() {
  // Load the list of parameters.
  const [catalog, reloadCatalog] = useGet('/api/v1/parameters', {});
  // List the machines from the parameters.
  const machines = catalog.status === 'ok' ? [...new Set(catalog.data.map((p) => p.machine_id).filter(Boolean))].sort() : [];
  // Remember the machine the person picked.
  const [chosen, setChosen] = useState(null);
  // Remember the warning status the person picked.
  const [status, setStatus] = useState('open');
  // Choose the picked machine, or the first one.
  const machine = chosen && machines.includes(chosen) ? chosen : machines[0] ?? null;
  // Load the warnings of the chosen machine and status.
  const [list, reload] = useGet(machine ? '/api/v1/signals' : null, { line_id: machine, status });

  // Return the box.
  return (
    // The section.
    <section aria-labelledby="stored-title" className="chart-box min-w-0 rounded-[18px_8px] border border-line bg-card px-[18px] py-4">
      {/* The heading. */}
      <h2 id="stored-title" className="m-0 mb-1 text-[17px] font-bold">Stored warnings</h2>
      {/* The explanation text. */}
      <p className="m-0 mb-3 text-[13px] leading-normal text-mut">
        These are the warnings the backend has saved. They can be out of date: looking here does not check the readings again, and changes nothing. Acknowledging a warning is not connected yet.
      </p>
      {/* While loading, show a message. */}
      {catalog.status === 'loading' && <p role="status" className="m-0 text-[13.5px] text-mut">Loading machines…</p>}
      {/* If loading failed, show an error with a button. */}
      {catalog.status === 'error' && <Problem title="The machines could not be loaded" error={catalog.error} retry={reloadCatalog} />}
      {/* If there are no machines, show a message. */}
      {catalog.status === 'ok' && !machine && <p className="m-0 text-[13.5px]">No parameter has a machine yet, so there are no warnings to show.</p>}
      {/* If a machine is chosen, show the controls and list. */}
      {machine && (
        // Start a group without an extra wrapper.
        <>
          {/* The row of controls. */}
          <div className="mb-3 grid grid-cols-[repeat(auto-fit,minmax(min(200px,100%),1fr))] items-end gap-3">
            {/* The label of the machine drop-down. */}
            <label className="text-xs font-bold">Machine
              {/* The machine drop-down, which keeps the pick. */}
              <select className={`${CONTROL} mt-1`} value={machine} onChange={(e) => setChosen(e.target.value)}>{machines.map((m) => <option key={m}>{m}</option>)}</select>
            </label>
            {/* The label of the status drop-down. */}
            <label className="text-xs font-bold">Status
              {/* The status drop-down, which keeps the pick. */}
              <select className={`${CONTROL} mt-1`} value={status} onChange={(e) => setStatus(e.target.value)}>{STATUSES.map(([k, n]) => <option key={k} value={k}>{n}</option>)}</select>
            </label>
            {/* The button that reads the list again. */}
            <button type="button" onClick={reload} className="min-h-[40px] justify-self-start rounded-full border border-line bg-card px-4 text-[12.5px] text-fg">Read the list again</button>
          </div>
          {/* While the warnings load, show a message. */}
          {list.status === 'loading' && <p role="status" className="m-0 text-[13.5px] text-mut">Loading warnings…</p>}
          {/* If the warnings failed, show an error. */}
          {list.status === 'error' && <Problem title="The warnings could not be loaded" error={list.error} retry={reload} />}
          {/* If there are no warnings, show a message. */}
          {list.status === 'ok' && !list.data.length && (
            // The message saying none exist and that this does not prove the machine is fine.
            <p className="m-0 text-[13.5px]">No stored warnings for machine {machine} with the status “{STATUS_NAME[status]}”. This does not show that the machine is fine.</p>
          )}
          {/* If there are warnings, show the table. */}
          {list.status === 'ok' && list.data.length > 0 && (
            // The box that can be scrolled sideways.
            <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="Stored warnings">
              {/* The table. */}
              <table className="w-full border-collapse text-[13px]">
                {/* The header row. */}
                <thead><tr>{['Rule', 'Chart', 'Point ID', 'Severity', 'Status', 'First found', 'Acknowledged by', 'Cause', 'Action'].map((h) => <th key={h} className={TH}>{h}</th>)}</tr></thead>
                {/* The body. */}
                <tbody>
                  {/* Go through each warning. */}
                  {list.data.map((s) => (
                    // One row for the warning.
                    <tr key={s.signal_id} data-signal={s.signal_id}>
                      {/* The rule, with a note when more rules fired on the same point. */}
                      <td className={TD}>{s.rule_name || s.rule_code}{s.rule_codes?.length > 1 && <small className="block text-mut">and {s.rule_codes.length - 1} more on this point</small>}</td>
                      {/* The chart number. */}
                      <td className={`${TD} font-mono`}>{s.chart_id}</td>
                      {/* The point id. */}
                      <td className={`${TD} font-mono`}>{s.point_id}</td>
                      {/* The severity. */}
                      <td className={TD}>{dash(words(s.severity))}</td>
                      {/* The status, with a label if it is overdue. */}
                      <td className={TD}>{STATUS_NAME[s.status] ?? s.status}{s.is_overdue && <b className="block text-bad">Overdue</b>}</td>
                      {/* The time it was first found. */}
                      <td className={`${TD} whitespace-nowrap font-mono text-[12px]`}>{utc(s.detected_at)}</td>
                      {/* Who acknowledged it. */}
                      <td className={TD}>{dash(s.acknowledged_by)}</td>
                      {/* The cause. */}
                      <td className={TD}>{dash(s.cause_code)}</td>
                      {/* The action. */}
                      <td className={TD}>{dash(s.action_text)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {/* If a name was given when acknowledging, warn that names cannot be trusted yet. */}
          {list.status === 'ok' && list.data.some((s) => s.acknowledged_by) && <p className="m-0 mt-2 text-[12px] text-orange-ink">Names cannot be trusted until sign-in is secure.</p>}
        </>
      )}
    </section>
  );
}
