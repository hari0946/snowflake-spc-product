// "Your charts": the configured charts of a parameter, CONNECTED and READ ONLY. It asks only GET /api/v1/charts and GET /api/v1/charts/{id}/series (also
// with panel=...). It never asks for a chart's signals or status: those requests save.
// Bring in the React tools for callbacks, effects, remembered values and state.
import { useCallback, useEffect, useMemo, useState } from 'react';
// Bring in the helper that sends requests to the backend.
import { request } from '../lib/api.js';
// Bring in helpers that handle the date and time range.
import { apiWindow, toInput, validateWindow } from '../lib/time.js';
// Bring in the helper that joins text with dots.
import { dot } from '../lib/format.js';
// Bring in the helpers that turn a backend answer into drawable panels.
import { SECOND_PANELS, toItem, WIDE_NOTE } from './fromSeries.js';
// Bring in the Viewer component that shows the charts.
import Viewer from './Viewer.jsx';

// The number of charts drawn at the same time.
const CONCURRENCY = 3;
// The look of input boxes.
const CONTROL = 'mt-1 min-h-[40px] w-full min-w-0 rounded-[10px] border border-line bg-card px-3 text-[13px] text-fg';
// The single group name used for the charts of this page.
const GROUPS = [['mine', 'Configured charts']];

// Start a small component that shows an error box with a "Try again" button.
const Problem = ({ title, text, retry }) => (
  // The red box itself, announced to screen readers as an alert.
  <div role="alert" className="rounded-[12px] border border-[#c9302a] px-3.5 py-3 text-[13.5px]">
    {/* The bold title of the error followed by its text. */}
    <b className="block text-bad">{title}</b>{text}
    {/* The button that runs the retry function. */}
    <div className="mt-2"><button type="button" onClick={retry} className="rounded-full border border-solid bg-solid px-4 py-2 text-[12.5px] text-white">Try again</button></div>
  </div>
);

/** The charts grouped by parameter, in the order of the list. */
// Export byParameter, which groups the list of charts by the measurement they belong to.
export function byParameter(charts) {
  // Start an empty map of groups.
  const out = new Map();
  // Go through each chart.
  for (const c of charts) {
    // If this measurement has no group yet, create it.
    if (!out.has(c.param_id)) out.set(c.param_id, { id: c.param_id, tag: c.tag, machine: c.machine_id, charts: [] });
    // Add the chart to the group of its measurement.
    out.get(c.param_id).charts.push(c);
  }
  // Return the groups as a list.
  return [...out.values()];
}

// Helper that says whether any chart of the measurement has readings to draw.
const drawable = (parameter) => parameter.charts.some((c) => c.first_at);

/** The time range that covers every chart of the parameter. */
// Start the function that finds the full time range of a measurement.
function fullRange(parameter) {
  // Collect and sort the first reading times of the charts.
  const firsts = parameter.charts.map((c) => c.first_at).filter(Boolean).sort();
  // Collect and sort the last reading times of the charts.
  const lasts = parameter.charts.map((c) => c.last_at).filter(Boolean).sort();
  // Return the earliest start and the latest end, or empty boxes if there are no readings.
  return firsts.length ? { start: toInput(firsts[0]), end: toInput(lasts[lasts.length - 1], { roundUp: true }) } : { start: '', end: '' };
}

// Start the function that draws one chart: asks the backend and returns the result or a problem.
async function drawOne(chart, window, signal) {
  // If the chart has no readings, return a problem text explaining why.
  if (!chart.first_at) return { chart, problem: chart.source ? `There are no ${chart.source} to draw this chart from.` : `The backend does not know the chart type ${chart.chart_type}.` };
  // Build the backend address of this chart's series.
  const path = `/api/v1/charts/${chart.chart_id}/series`;
  // Make a place to keep the answer.
  let series;
  // Try to ask the backend.
  try {
    // Send the request for the main series and keep its data.
    series = (await request(path, { query: window, signal })).data;
  // If the request failed, handle the error.
  } catch (error) {
    // If the request was cancelled on purpose, pass the cancellation up.
    if (error.name === 'AbortError') throw error;
    // Otherwise return the problem so it can be shown.
    return { chart, problem: error.detail, code: error.code };
  }
  // Start a list for the second panels.
  const seconds = [];
  // Start a list for problems.
  const problems = [];
  // Go through the second panels this chart type has.
  for (const name of SECOND_PANELS[chart.chart_type] || []) {
    // Try to ask the backend for this panel.
    try {
      // Ask the backend for the panel and keep its data.
      seconds.push({ name, data: (await request(path, { query: { ...window, panel: name }, signal })).data });
    // If that fails, handle the error.
    } catch (error) {
      // If the request was cancelled on purpose, pass it up.
      if (error.name === 'AbortError') throw error;
      // Otherwise remember the problem so it can be shown with the chart.
      problems.push(`A second panel could not be drawn: ${error.detail}`);
    }
  }
  // Turn the answers into an item for the viewer.
  const item = toItem(chart, series, seconds, problems);
  // If the readings drift and wide limits were used, change the item.
  if (item && series.warnings?.includes('WIDE_LIMITS_FOR_DRIFT')) {
    // Add a note to the name that wide limits were used.
    item.name = `${item.name} · wide limits (drifting data)`;
    // Put the wide-limit warning in front of the notes.
    item.note = `${WIDE_NOTE} ${item.note}`;
  }
  // Return the item if something can be drawn, otherwise return a problem.
  return item ? { chart, item } : { chart, problem: 'The backend returned no points that can be drawn for this time range.' };
}

/** The saved (watched) charts of the measurement chosen in the form above. It has no form of its own: the parameter and the time range come from the page's one form. */
// Export MyCharts, the component that shows all saved charts for a measurement.
export default function MyCharts({ paramId, from, to, widen, onTitle, reloadKey }) {
  // Remember the list of charts and whether it has loaded.
  const [list, setList] = useState({ status: 'loading' });
  // Remember how many times the person pressed "Try again".
  const [attempt, setAttempt] = useState(0);
  // Remember the drawn results.
  const [drawn, setDrawn] = useState({ key: null, results: {} });
  // Remember what the person typed in the search box.
  const [search, setSearch] = useState('');
  // Remember whether a chart is open in detail.
  const [open, setOpen] = useState(false);

  // Run this when the page opens, when "Try again" is pressed, or when the data must reload.
  useEffect(() => {
    // Make a switch that can cancel the request.
    const ctrl = new AbortController();
    // Show that the list is loading.
    setList({ status: 'loading' });
    // Ask the backend for the list of charts.
    request('/api/v1/charts', { signal: ctrl.signal })
      // When the list arrives, keep it.
      .then((json) => setList({ status: 'ok', charts: json.data }))
      // If the request fails (but was not cancelled), keep the error.
      .catch((error) => { if (error.name !== 'AbortError') setList({ status: 'error', error }); });
    // When the component goes away, cancel the request.
    return () => ctrl.abort();
  // Run this effect again when these values change.
  }, [attempt, reloadKey]);

  // Find the measurement chosen on the page from the loaded list.
  const parameter = useMemo(() => (list.status === 'ok' ? byParameter(list.charts).find((p) => p.id === paramId) : undefined), [list, paramId]);
  // Make a key out of the measurement, dates and chart ids, so changes can be noticed.
  const key = parameter && from && to ? JSON.stringify({ paramId, from, to, widen, ids: parameter.charts.map((c) => c.chart_id) }) : null;

  // Run this when the key changes.
  useEffect(() => {
    // If there is no key, do nothing.
    if (!key) return undefined;
    // Make a switch that can cancel the drawing.
    const ctrl = new AbortController();
    // Start with an empty set of results for this key.
    setDrawn({ key, results: {} });
    // Make a queue of charts to draw.
    const queue = [...parameter.charts];
    // Start a worker that takes charts from the queue one at a time.
    const worker = async () => {
      // Keep working while charts remain and the work was not cancelled.
      while (queue.length && !ctrl.signal.aborted) {
        // Take the next chart.
        const chart = queue.shift();
        // Try to draw it.
        try {
          // Draw the chart for the chosen dates, with wide limits if ticked.
          const result = await drawOne(chart, { from, to, ...(widen ? { widen_drift: true } : {}) }, ctrl.signal);
          // Save the result, unless the key has changed meanwhile.
          if (!ctrl.signal.aborted) setDrawn((d) => (d.key === key ? { key, results: { ...d.results, [chart.chart_id]: result } } : d));
        // If drawing failed unexpectedly, handle it.
        } catch (error) {
          // Save a problem for that chart, unless it was cancelled.
          if (error.name !== 'AbortError') setDrawn((d) => (d.key === key ? { key, results: { ...d.results, [chart.chart_id]: { chart, problem: 'This chart could not be read.' } } } : d));
        }
      }
    };
    // Start the workers, as many as the allowed number at the same time.
    for (let i = 0; i < CONCURRENCY; i += 1) worker();
    // When the effect is cleaned up, cancel the drawing.
    return () => ctrl.abort();
  // Run again only when the key changes.
  }, [key]);       // eslint-disable-line react-hooks/exhaustive-deps  (key holds the parameter and the window)

  // Take the results that belong to the current key.
  const results = drawn.key === key ? drawn.results : {};
  // List the charts that finished.
  const done = parameter ? parameter.charts.map((c) => results[c.chart_id]).filter(Boolean) : [];
  // Count how many charts are still waiting.
  const waiting = parameter ? parameter.charts.length - done.length : 0;
  // Build the sorted list of charts that can be shown.
  const items = useMemo(() => done.filter((r) => r.item).map((r) => r.item).sort((a, b) => a.num - b.num), [drawn, key]);      // eslint-disable-line react-hooks/exhaustive-deps
  // List the charts that failed.
  const failed = done.filter((r) => !r.item);
  // Helper that opens or closes the detail view and tells the page the chart name.
  const title = useCallback((name) => { setOpen(Boolean(name)); onTitle(name); }, [onTitle]);

  // Return the page section.
  return (
    // The section containing all chart cards.
    <section aria-label="Your charts" data-mine-section className="flex flex-col gap-3.5">
      {/* The part that hides when a chart is opened. */}
      <div className="flex flex-col gap-3.5 [&[hidden]]:hidden" hidden={open}>
        {/* Show an error box if the chart list could not be loaded. */}
        {list.status === 'error' && <Problem title="The list of charts could not be loaded" text={list.error.detail} retry={() => setAttempt((n) => n + 1)} />}
        {/* Show a heading when the measurement is found. */}
        {parameter && <h2 className="m-0 text-xl font-bold">Your charts <span className="text-xs font-normal text-mut">saved and checked for warnings for this measurement</span></h2>}
        {/* Show how many charts have been drawn so far. */}
        {waiting > 0 && <p role="status" className="m-0 text-[13px] text-mut">Drawing {done.length} of {parameter.charts.length}…</p>}
      </div>

      {/* Show the chart viewer when there is something to show. */}
      {items.length > 0 && <Viewer items={items} groups={GROUPS} group="all" search={search} onSearch={setSearch} onTitle={title} noun="chart" backLabel="Your charts" attribute="data-mine" />}

      {/* If some charts failed and no chart is open, show the failed list. */}
      {failed.length > 0 && !open && (
        // The box around the failed list.
        <div className="chart-box rounded-[18px_8px] border border-line bg-card px-[18px] py-3.5">
          {/* The title of the failed list. */}
          <h3 className="m-0 mb-2 text-sm font-bold">Charts that cannot be drawn</h3>
          {/* Start the list. */}
          <ul className="m-0 list-none p-0 text-[13px] leading-relaxed">
            {/* Go through the failed charts in order. */}
            {failed.sort((a, b) => a.chart.chart_id - b.chart.chart_id).map((r) => (
              // Show the chart type, number and reason for each failed chart.
              <li key={r.chart.chart_id} data-not-drawn={r.chart.chart_id} className="border-b border-line py-1.5 last:border-b-0"><b>{r.chart.chart_type} · chart {r.chart.chart_id}</b> — {r.problem}</li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
