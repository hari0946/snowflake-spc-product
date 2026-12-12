// Plant health. For each machine: the backend's READ-ONLY health check (GET /api/v1/lines/{id}/health-check: healthy / unhealthy / not checked, from the
// machine's saved charts) and the warnings the backend has SAVED (GET /api/v1/signals?line_id=). It does NOT ask for a machine's status (that request saves
// signals). The rule is the backend's; here results are only counted. "Healthy" is about the chart checks only, and there is no health colour.
import { useCallback, useEffect, useState } from 'react';
import { request } from '../lib/api.js';
import { words } from '../lib/format.js';
import HistoryHealth from '../components/HistoryHealth.jsx';

const CARD = 'plant-card min-w-0 rounded-[22px_8px] border border-side-edge bg-card shadow-[0_18px_34px_-28px_rgba(44,46,45,.55)]';
const PILL = 'whitespace-nowrap rounded-full border border-solid bg-card px-3.5 py-2 text-xs text-fg hover:bg-solid hover:text-white';
const CLOSED = new Set(['closed', 'closed_no_cause']);
const STATUS = { open: 'Open', acknowledged: 'Acknowledged', in_action: 'In action' };
const utc = (iso) => (iso ? String(iso).replace('T', ' ').replace(/(\.\d+)?Z$/, ' UTC') : 'time not recorded');

const HEALTH = { healthy: 'Healthy', unhealthy: 'Unhealthy', not_checked: 'Not checked' };
/** Only the backend's own answer can make a machine healthy or unhealthy; without one it is not checked. */
export const healthOf = (machine) => HEALTH[machine.check?.health] ?? 'Not checked';

/** Why the machine got its result, in the backend's words. */
export function reasonsOf(machine) {
  if (!machine.check) return [`The health check could not be run: ${machine.checkError?.detail ?? 'no answer'}`];
  if (!machine.check.charts.length) return ['No saved chart, so there is nothing to check.'];
  return machine.check.charts.map((c) => `Chart ${c.chart_id}: ${c.reason}`);
}

/** The saved warning cases of one machine that are not closed, oldest first. */
export const notClosed = (cases) => cases.filter((c) => !CLOSED.has(c.status)).sort((a, b) => String(a.detected_at).localeCompare(String(b.detected_at)) || a.signal_id - b.signal_id);

function useMachines() {
  const [state, setState] = useState({ status: 'loading' });
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const ctrl = new AbortController();
    setState({ status: 'loading' });
    (async () => {
      let ids;
      let catalogue;
      try {
        const catalog = await request('/api/v1/parameters', { signal: ctrl.signal });
        catalogue = catalog.data;
        ids = [...new Set(catalogue.map((p) => p.machine_id).filter(Boolean))].sort();
      } catch (error) {
        if (error.name !== 'AbortError') setState({ status: 'error', error });
        return;
      }
      const machines = await Promise.all(ids.map(async (id) => {
        const [saved, checked] = await Promise.allSettled([
          request('/api/v1/signals', { query: { line_id: id, status: 'any' }, signal: ctrl.signal }),
          request(`/api/v1/lines/${encodeURIComponent(id)}/health-check`, { signal: ctrl.signal }),
        ]);
        const unchartedFrom = (check) => {
          const charted = new Set(check.charts.map((c) => c.param_id));
          return catalogue.filter((p) => p.machine_id === id && !charted.has(p.param_id)).length;
        };
        return {
          id,
          ...(saved.status === 'fulfilled' ? { cases: notClosed(saved.value.data) } : { cases: null, error: saved.reason }),
          ...(checked.status === 'fulfilled' && checked.value.data?.charts
            ? { check: checked.value.data, uncharted: unchartedFrom(checked.value.data) }
            : { check: null, checkError: checked.reason }),
        };
      }));
      if (!ctrl.signal.aborted) setState({ status: 'ok', machines });
    })();
    return () => ctrl.abort();
  }, [attempt]);
  return [state, useCallback(() => setAttempt((n) => n + 1), [])];
}

const Heading = ({ title, extra }) => (
  <div className="flex flex-wrap items-baseline gap-2.5 border-b-2 border-line pt-1 pb-[7px]">
    <h2 className="m-0 text-[17px] font-bold">{title}</h2><span className="text-xs text-mut">{extra}</span>
  </div>
);
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

export default function PlantHealth({ onOpen }) {
  const [state, reload] = useMachines();
  const [history, setHistory] = useState(false);             // the history section has something to show
  const machines = state.status === 'ok' ? state.machines : [];
  const loaded = machines.filter((m) => m.cases);
  const failed = machines.filter((m) => !m.cases);
  const all = loaded.flatMap((m) => m.cases.map((c) => ({ ...c, machine: m.id }))).sort((a, b) => String(a.detected_at).localeCompare(String(b.detected_at)) || a.signal_id - b.signal_id);
  const withWarnings = loaded.filter((m) => m.cases.length).length;
  const number = (name) => machines.filter((m) => healthOf(m) === name).length;
  const counts = [
    ['Healthy', number('Healthy'), 'Every saved chart has fixed limits, a reading from the last 24 hours and no unacknowledged warning in its latest 25 points.'],
    ['Unhealthy', number('Unhealthy'), 'A chart has an unacknowledged warning in its latest 25 points.'],
  ];

  const live = number('Healthy') + number('Unhealthy') > 0;      // at least one machine could be judged on current readings

  return (
    <div className="flex flex-col gap-3.5">
      {state.status === 'loading' && <p role="status" className="m-0 text-mut">Loading machines and saved warnings…</p>}
      {state.status === 'error' && (
        <div role="alert" className={`${CARD} px-[18px] py-3.5`}>
          <b className="block text-bad">The machines could not be loaded</b>{state.error.detail}
          <div className="mt-2"><button type="button" onClick={reload} className={PILL}>Try again</button></div>
        </div>
      )}
      {state.status === 'ok' && !machines.length && <div className={`${CARD} px-[18px] py-3.5`}>No parameter has a machine yet.</div>}

      {state.status === 'ok' && machines.length > 0 && (
        <>
          <HistoryHealth ids={machines.map((m) => m.id)} onShown={setHistory} />
          {history && <h2 className="m-0 mt-2 text-xl font-bold">Live check <span className="text-xs font-normal text-mut">needs saved charts with fixed limits and a reading from the last 24 hours</span></h2>}
          {history && !live && <p className="m-0 text-[13.5px]">No machine can be checked live: your readings are not current. Use the history result above.</p>}
          {(!history || live) && <dl aria-label="Machine health counts" className="m-0 grid grid-cols-[repeat(auto-fit,minmax(min(200px,100%),1fr))] gap-3.5">
            {counts.map(([name, n, meaning]) => (
              <div key={name} data-health-count={name} className={`${CARD} px-[18px] py-3.5`}>
                <dt className="text-[13px] font-bold">{name}</dt>
                <dd className="m-0 font-mono text-[32px] font-bold leading-tight">{n}</dd>
                <dd className="m-0 text-[12px] leading-snug text-mut">{meaning}</dd>
              </div>
            ))}
          </dl>}
          <p className="m-0 text-[12.5px] leading-normal text-mut">Healthy and unhealthy come from the chart checks only. They say nothing about Cpk, OEE or faults of the equipment. Checking saves nothing.</p>
          <div className={`${CARD} px-[22px] py-5`}>
            <h2 className="m-0 mb-1.5 text-2xl font-bold leading-tight" data-headline>
              {failed.length ? 'The saved warnings are incomplete' : `${plural(all.length, 'saved warning')} not closed, on ${withWarnings} of ${plural(machines.length, 'machine')}`}
            </h2>
            <p className="m-0 text-[13.5px] leading-relaxed text-mut">
              These are warnings the backend has saved. This list can be out of date and can differ from the health result above, which checks the readings now and
              saves nothing. A machine is not healthy only because it has no saved warning.
            </p>
            {failed.length > 0 && (
              <div role="alert" className="mt-2 text-[13.5px] font-semibold text-bad">
                Warnings could not be read for {failed.map((m) => m.id).join(', ')}. <button type="button" onClick={reload} className={PILL}>Try again</button>
              </div>
            )}
            <button type="button" onClick={reload} className={`${PILL} mt-3`}>Read again</button>
          </div>

          <Heading title="Saved warnings not closed" extra="Oldest first. This is not an order of urgency." />
          <div className={CARD}>
            {!all.length && <p className="m-0 px-[18px] py-3.5 text-[13.5px]">{failed.length ? 'None among the machines that could be read.' : 'No saved warning is waiting.'} This does not show that the plant is healthy.</p>}
            <ol className="m-0 list-none px-[18px] py-1.5 empty:hidden">
              {all.map((c, i) => (
                <li key={c.signal_id} className="grid grid-cols-[30px_minmax(0,1fr)] items-center gap-3.5 border-b border-line py-[13px] last:border-b-0 min-[901px]:grid-cols-[30px_minmax(0,1fr)_auto]">
                  <span className="grid size-7 place-items-center rounded-full bg-solid font-mono text-xs font-bold text-white">{i + 1}</span>
                  <div>
                    <b className="block text-sm">{c.machine} · chart {c.chart_id}</b>
                    <small className="mt-[3px] block text-xs text-mut">
                      {c.rule_name || words(c.rule_code)}{c.rule_codes?.length > 1 ? ` (and ${c.rule_codes.length - 1} more on this point)` : ''} · {STATUS[c.status] ?? c.status}{c.severity ? ` · severity ${c.severity}` : ''} · first saved {utc(c.detected_at)}
                    </small>
                  </div>
                  <button type="button" className={`${PILL} col-start-2 justify-self-start min-[901px]:col-start-auto`} onClick={() => onOpen('rules')} aria-label={`Open Warnings: ${c.machine} chart ${c.chart_id}`}>Open Warnings</button>
                </li>
              ))}
            </ol>
          </div>

          {(!history || live) && <Heading title="All machines" extra={plural(machines.filter((m) => healthOf(m) !== 'Not checked').length, 'machine')} />}
          <div className="grid grid-cols-[repeat(auto-fill,minmax(min(240px,100%),1fr))] gap-3.5">
            {machines.filter((m) => healthOf(m) !== 'Not checked').map((m) => (
              <article key={m.id} data-machine={m.id} className={`${CARD} flex flex-col gap-2.5 px-4 py-3.5`}>
                <h3 className="m-0 text-[15px] font-bold">{m.id}</h3>
                <p data-health className="m-0 self-start rounded-full border border-line bg-soft px-2.5 py-1 text-[12px] font-bold">{healthOf(m)}</p>
                <p className="m-0 min-h-[38px] text-[12.5px] leading-normal text-mut">
                  {!m.cases ? `Warnings could not be read: ${m.error.detail}` : m.cases.length ? `${plural(m.cases.length, 'saved warning')} not closed.` : 'No saved warning is waiting.'}
                </p>
                <ul data-reasons className="m-0 list-none p-0 text-[12.5px] leading-normal">
                  {reasonsOf(m).map((line) => <li key={line}>{line}</li>)}
                  {m.uncharted > 0 && <li className="text-mut">{plural(m.uncharted, 'measurement')} without a chart: not judged.</li>}
                </ul>
                <dl className="m-0 grid grid-cols-3 gap-1.5">
                  {[['Cpk', Number.isFinite(m.check?.cpk) ? m.check.cpk.toFixed(2) : '—'], ['OEE (estimate)', Number.isFinite(m.check?.oee) ? `${(m.check.oee * 100).toFixed(0)} %` : '—'], ['Warnings', m.check ? String(m.check.charts.reduce((sum, c) => sum + c.open_warnings, 0)) : '—']].map(([name, value]) => (
                    <div key={name} className="rounded-[10px] bg-soft px-2 py-1.5"><dt className="text-[10.5px] text-mut">{name}</dt><dd className="m-0 font-mono text-sm font-bold">{value}</dd></div>
                  ))}
                </dl>
                <p className="m-0 text-[11.5px] leading-snug text-mut">Cpk is the lowest among this machine's charts whose measurement has a lower and upper limit, from its latest {100} readings. OEE is an estimate from the readings (time between readings, good quality and inside the limits), not from production counts.</p>
                <button type="button" className={`${PILL} self-start`} onClick={() => onOpen('charts')} aria-label={`See charts (all machines), from ${m.id}`}>See charts</button>
              </article>
            ))}
          </div>
        </>
      )}
    </div>
  );
}
