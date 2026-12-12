// Plant health from the STORED HISTORY (an uploaded file, say): the readings of a NEW period compared with those of a BASE period, both chosen on a calendar.
// READ ONLY: GET /api/v1/lines/{id}/history-check. The rule and every number are the backend's. It is kept apart from the live check below.
import { useEffect, useState } from 'react';
import { request } from '../lib/api.js';
import { inputToMs, toInput } from '../lib/time.js';

const CARD = 'plant-card min-w-0 rounded-[22px_8px] border border-side-edge bg-card shadow-[0_18px_34px_-28px_rgba(44,46,45,.55)]';
const CONTROL = 'mt-1 block min-h-[40px] w-full min-w-0 rounded-[10px] border border-line bg-card px-3 text-[13px] text-fg';
const NAMES = { healthy: 'Healthy', unhealthy: 'Unhealthy' };
const BOXES = [['base_from', 'Base readings: from'], ['base_to', 'Base readings: to'], ['new_from', 'New readings: from'], ['new_to', 'New readings: to']];
const utc = (iso) => (iso ? String(iso).replace('T', ' ').replace(/(\.\d+)?Z$/, ' UTC') : 'time not recorded');

export default function HistoryHealth({ ids, onShown }) {
  const [draft, setDraft] = useState({ base_from: '', base_to: '', new_from: '', new_to: '' });
  const [applied, setApplied] = useState({});                    // empty: the backend's starting periods, which then fill the boxes
  const [state, setState] = useState({ status: 'loading' });
  const [problem, setProblem] = useState(null);
  const key = ids.join('\n');

  useEffect(() => {
    const ctrl = new AbortController();
    setState({ status: 'loading' });
    Promise.all(ids.map((id) => request(`/api/v1/lines/${encodeURIComponent(id)}/history-check`, { query: applied, signal: ctrl.signal }).then((json) => json.data)))
      .then((answers) => {
        const machines = answers.filter((m) => m?.measurements?.length);
        setState({ status: 'ok', machines });
        onShown?.(machines.length > 0);
        if (machines.length) setDraft((d) => Object.fromEntries(BOXES.map(([name]) => [name, d[name] || toInput(machines[0][name])])));
      })
      .catch((error) => { if (error.name !== 'AbortError') setState({ status: 'error', error }); });
    return () => ctrl.abort();
  }, [key, applied]);       // eslint-disable-line react-hooks/exhaustive-deps  (key holds the machines)

  const submit = (event) => {
    event.preventDefault();
    const at = Object.fromEntries(BOXES.map(([name]) => [name, inputToMs(draft[name])]));
    const wrong = Object.values(at).some(Number.isNaN) ? 'Enter all four dates and times.'
      : at.base_from >= at.base_to || at.new_from > at.new_to ? 'Each period must start before it ends.'
        : at.new_to - at.new_from > 31 * 86400000 ? 'The new period may be at most 31 days.' : null;
    setProblem(wrong);
    if (!wrong) setApplied(Object.fromEntries(BOXES.map(([name]) => [name, new Date(at[name]).toISOString()])));
  };

  const machines = state.status === 'ok' ? state.machines : [];
  if (state.status === 'ok' && !machines.length) return null;
  const count = (health) => machines.reduce((sum, m) => sum + m.measurements.filter((x) => x.health === health).length, 0);

  return (
    <section aria-label="Health from your uploaded history" data-history className="flex flex-col gap-3.5">
      <h2 className="m-0 text-xl font-bold">From your uploaded history <span className="text-xs font-normal text-mut">your stored readings, not today’s plant</span></h2>
      <form onSubmit={submit} noValidate className={`${CARD} grid grid-cols-[repeat(auto-fit,minmax(min(210px,100%),1fr))] items-end gap-3 px-[18px] py-3.5`}>
        {BOXES.map(([name, label]) => (
          <label key={name} className="text-xs font-bold">{label} (UTC)
            <input type="datetime-local" step="1" className={CONTROL} value={draft[name]} onChange={(e) => setDraft({ ...draft, [name]: e.target.value })} />
          </label>
        ))}
        <button type="submit" className="min-h-[40px] justify-self-start rounded-full border border-solid bg-solid px-5 text-[13px] text-white">Check history</button>
        <p className="col-span-full m-0 text-[12px] leading-snug text-mut">
          A measurement is unhealthy when a new reading is outside the average ± 3 standard deviations of the base readings, when a value that never varied in the base period changes,
          or when one of the two periods has no readings. These are not approved control limits. The starting periods (the last 2 hours, and the 7 days before them) were chosen by the
          developer: change them to your own. Nothing is saved.
        </p>
        {problem && <p role="alert" className="col-span-full m-0 text-[13px] font-semibold text-bad">{problem}</p>}
      </form>
      {state.status === 'loading' && <p role="status" className="m-0 text-mut">Checking your history…</p>}
      {state.status === 'error' && <div role="alert" className={`${CARD} px-[18px] py-3.5`}><b className="block text-bad">The history could not be checked</b>{state.error.detail}</div>}
      {state.status === 'ok' && (
        <>
          <dl aria-label="History health counts" className="m-0 grid grid-cols-[repeat(auto-fit,minmax(min(200px,100%),1fr))] gap-3.5">
            {['healthy', 'unhealthy'].map((health) => (
              <div key={health} data-history-count={health} className={`${CARD} px-[18px] py-3.5`}>
                <dt className="text-[13px] font-bold">{NAMES[health]} (history)</dt>
                <dd className="m-0 font-mono text-[32px] font-bold leading-tight">{count(health)}</dd>
                <dd className="m-0 text-[12px] text-mut">{count(health) === 1 ? 'measurement' : 'measurements'}</dd>
              </div>
            ))}
          </dl>
          {machines.map((m) => {
            const of = (health) => m.measurements.filter((x) => x.health === health);
            return (
              <article key={m.line_id} data-history-machine={m.line_id} className={`${CARD} px-[18px] py-3.5`}>
                <h3 className="m-0 text-[15px] font-bold">{m.line_id} · {NAMES[m.health]} (history)</h3>
                <p className="m-0 mt-1 text-[12.5px] text-mut">
                  New readings {utc(m.new_from)} to {utc(m.new_to)}, compared with {utc(m.base_from)} to {utc(m.base_to)}.
                </p>
                <ul className="m-0 mt-2 list-none p-0 text-[12.5px] leading-normal">
                  {of('unhealthy').map((x) => <li key={`${x.param_id} ${x.product_id}`} className="border-b border-line py-1.5 last:border-b-0"><b>{x.tag}</b> — {x.reason}</li>)}
                </ul>
              </article>
            );
          })}
        </>
      )}
    </section>
  );
}
