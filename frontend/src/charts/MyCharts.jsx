// "Your charts": the configured charts of a parameter, CONNECTED and READ ONLY. It asks only GET /api/v1/charts and GET /api/v1/charts/{id}/series (also
// with panel=...). It never asks for a chart's signals or status: those requests save.
import { useCallback, useEffect, useMemo, useState } from 'react';
import { request } from '../lib/api.js';
import { apiWindow, toInput, validateWindow } from '../lib/time.js';
import { dot } from '../lib/format.js';
import { SECOND_PANELS, toItem, WIDE_NOTE } from './fromSeries.js';
import Viewer from './Viewer.jsx';

const CONCURRENCY = 3;
const CONTROL = 'mt-1 min-h-[40px] w-full min-w-0 rounded-[10px] border border-line bg-card px-3 text-[13px] text-fg';
const GROUPS = [['mine', 'Configured charts']];

const Problem = ({ title, text, retry }) => (
  <div role="alert" className="rounded-[12px] border border-[#c9302a] px-3.5 py-3 text-[13.5px]">
    <b className="block text-bad">{title}</b>{text}
    <div className="mt-2"><button type="button" onClick={retry} className="rounded-full border border-solid bg-solid px-4 py-2 text-[12.5px] text-white">Try again</button></div>
  </div>
);

/** The charts grouped by parameter, in the order of the list. */
export function byParameter(charts) {
  const out = new Map();
  for (const c of charts) {
    if (!out.has(c.param_id)) out.set(c.param_id, { id: c.param_id, tag: c.tag, machine: c.machine_id, charts: [] });
    out.get(c.param_id).charts.push(c);
  }
  return [...out.values()];
}

const drawable = (parameter) => parameter.charts.some((c) => c.first_at);

/** The time range that covers every chart of the parameter. */
function fullRange(parameter) {
  const firsts = parameter.charts.map((c) => c.first_at).filter(Boolean).sort();
  const lasts = parameter.charts.map((c) => c.last_at).filter(Boolean).sort();
  return firsts.length ? { start: toInput(firsts[0]), end: toInput(lasts[lasts.length - 1], { roundUp: true }) } : { start: '', end: '' };
}

async function drawOne(chart, window, signal) {
  if (!chart.first_at) return { chart, problem: chart.source ? `There are no ${chart.source} to draw this chart from.` : `The backend does not know the chart type ${chart.chart_type}.` };
  const path = `/api/v1/charts/${chart.chart_id}/series`;
  let series;
  try {
    series = (await request(path, { query: window, signal })).data;
  } catch (error) {
    if (error.name === 'AbortError') throw error;
    return { chart, problem: error.detail, code: error.code };
  }
  const seconds = [];
  const problems = [];
  for (const name of SECOND_PANELS[chart.chart_type] || []) {
    try {
      seconds.push({ name, data: (await request(path, { query: { ...window, panel: name }, signal })).data });
    } catch (error) {
      if (error.name === 'AbortError') throw error;
      problems.push(`A second panel could not be drawn: ${error.detail}`);
    }
  }
  const item = toItem(chart, series, seconds, problems);
  if (item && series.warnings?.includes('WIDE_LIMITS_FOR_DRIFT')) {
    item.name = `${item.name} · wide limits (drifting data)`;
    item.note = `${WIDE_NOTE} ${item.note}`;
  }
  return item ? { chart, item } : { chart, problem: 'The backend returned no points that can be drawn for this time range.' };
}

/** The saved (watched) charts of the measurement chosen in the form above. It has no form of its own: the parameter and the time range come from the page's one form. */
export default function MyCharts({ paramId, from, to, widen, onTitle, reloadKey }) {
  const [list, setList] = useState({ status: 'loading' });
  const [attempt, setAttempt] = useState(0);
  const [drawn, setDrawn] = useState({ key: null, results: {} });
  const [search, setSearch] = useState('');
  const [open, setOpen] = useState(false);

  useEffect(() => {
    const ctrl = new AbortController();
    setList({ status: 'loading' });
    request('/api/v1/charts', { signal: ctrl.signal })
      .then((json) => setList({ status: 'ok', charts: json.data }))
      .catch((error) => { if (error.name !== 'AbortError') setList({ status: 'error', error }); });
    return () => ctrl.abort();
  }, [attempt, reloadKey]);

  const parameter = useMemo(() => (list.status === 'ok' ? byParameter(list.charts).find((p) => p.id === paramId) : undefined), [list, paramId]);
  const key = parameter && from && to ? JSON.stringify({ paramId, from, to, widen, ids: parameter.charts.map((c) => c.chart_id) }) : null;

  useEffect(() => {
    if (!key) return undefined;
    const ctrl = new AbortController();
    setDrawn({ key, results: {} });
    const queue = [...parameter.charts];
    const worker = async () => {
      while (queue.length && !ctrl.signal.aborted) {
        const chart = queue.shift();
        try {
          const result = await drawOne(chart, { from, to, ...(widen ? { widen_drift: true } : {}) }, ctrl.signal);
          if (!ctrl.signal.aborted) setDrawn((d) => (d.key === key ? { key, results: { ...d.results, [chart.chart_id]: result } } : d));
        } catch (error) {
          if (error.name !== 'AbortError') setDrawn((d) => (d.key === key ? { key, results: { ...d.results, [chart.chart_id]: { chart, problem: 'This chart could not be read.' } } } : d));
        }
      }
    };
    for (let i = 0; i < CONCURRENCY; i += 1) worker();
    return () => ctrl.abort();
  }, [key]);       // eslint-disable-line react-hooks/exhaustive-deps  (key holds the parameter and the window)

  const results = drawn.key === key ? drawn.results : {};
  const done = parameter ? parameter.charts.map((c) => results[c.chart_id]).filter(Boolean) : [];
  const waiting = parameter ? parameter.charts.length - done.length : 0;
  const items = useMemo(() => done.filter((r) => r.item).map((r) => r.item).sort((a, b) => a.num - b.num), [drawn, key]);      // eslint-disable-line react-hooks/exhaustive-deps
  const failed = done.filter((r) => !r.item);
  const title = useCallback((name) => { setOpen(Boolean(name)); onTitle(name); }, [onTitle]);

  return (
    <section aria-label="Your charts" data-mine-section className="flex flex-col gap-3.5">
      <div className="flex flex-col gap-3.5 [&[hidden]]:hidden" hidden={open}>
        {list.status === 'error' && <Problem title="The list of charts could not be loaded" text={list.error.detail} retry={() => setAttempt((n) => n + 1)} />}
        {parameter && <h2 className="m-0 text-xl font-bold">Your charts <span className="text-xs font-normal text-mut">saved and checked for warnings for this measurement</span></h2>}
        {waiting > 0 && <p role="status" className="m-0 text-[13px] text-mut">Drawing {done.length} of {parameter.charts.length}…</p>}
      </div>

      {items.length > 0 && <Viewer items={items} groups={GROUPS} group="all" search={search} onSearch={setSearch} onTitle={title} noun="chart" backLabel="Your charts" attribute="data-mine" />}

      {failed.length > 0 && !open && (
        <div className="chart-box rounded-[18px_8px] border border-line bg-card px-[18px] py-3.5">
          <h3 className="m-0 mb-2 text-sm font-bold">Charts that cannot be drawn</h3>
          <ul className="m-0 list-none p-0 text-[13px] leading-relaxed">
            {failed.sort((a, b) => a.chart.chart_id - b.chart.chart_id).map((r) => (
              <li key={r.chart.chart_id} data-not-drawn={r.chart.chart_id} className="border-b border-line py-1.5 last:border-b-0"><b>{r.chart.chart_type} · chart {r.chart.chart_id}</b> — {r.problem}</li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
