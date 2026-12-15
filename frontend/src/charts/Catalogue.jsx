// The design's chart catalogue on REAL data. READ ONLY: it asks only GET requests (the chart preview, which saves nothing, and results about the readings).
// There is no sample data: an entry shows a drawing of the chosen readings, or it is listed with the reason why it cannot be drawn.
// Bring in the React tools for callbacks, effects, remembered values, references and state.
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
// Bring in the helper that sends requests to the backend.
import { request } from '../lib/api.js';
// Bring in the date and time helpers for the chosen range.
import { apiWindow, inputToMs, prettyUtc, toInput, validateWindow } from '../lib/time.js';
// Bring in the helper that joins text with dots.
import { dot } from '../lib/format.js';
// Bring in the names of the chart groups used in the menu.
import { CHART_GROUPS } from '../components/menu.js';
// Bring in the list of all chart entries of the design.
import CATALOGUE from './catalogue.json';
// Bring in the table of where each chart gets its data, and the helpers that build requests.
import { DESIGN_NAMES, SOURCES, STARTING_DESIGN, STARTING_PLAN, requestFor } from './catalogue.js';
// Bring in the helpers that turn the backend answers into drawable panels.
import { SECOND_PANELS, toItem, WIDE_NOTE } from './fromSeries.js';
// Bring in the helper that draws multi-parameter charts.
import { multivariatePanels } from './multivariate.js';
// Bring in the button that saves a chart to be watched.
import WatchChart from '../watch/WatchChart.jsx';
// Bring in the helper that reads the card values sheet.
import { readInputs } from '../stats/inputsFile.js';
// Bring in the helpers that remember the uploaded card values sheet.
import { onSheetChange, rememberedFile } from '../stats/useInputCards.js';
// Bring in the helper that draws shapes such as histograms.
import { shapePanel } from './shapes.js';
// Bring in the viewer that shows the chart cards.
import Viewer from './Viewer.jsx';

// The number of charts drawn at the same time.
const CONCURRENCY = 3;
// The look of input boxes.
const CONTROL = 'mt-1 min-h-[40px] w-full min-w-0 rounded-[10px] border border-line bg-card px-3 text-[13px] text-fg';
// The rule sets the person can choose from.
const RULE_SETS = [['WE', 'Western Electric'], ['NELSON', 'Nelson'], ['AIAG', 'AIAG'], ['WESTGARD', 'Westgard']];
// The note shown for charts drawn from counts, which carry no machine or product.
const COUNTS_NOTE = 'Counts carry no machine or product: this chart uses the parameter’s own inspection records in the time range, whatever product is chosen above.';
// The note shown on every preview, saying nothing is saved.
const PREVIEW_NOTE = 'PREVIEW of your readings, not a saved chart. Nothing is saved.';
// The note shown for fixed-limit charts, explaining how the baseline was used.
const PHASE2_NOTE = 'The limits were fixed from the readings of the baseline period you chose, in memory only (a real freeze would refuse the same baselines). The readings after it are judged against them.';
// The note shown for charts with a fast initial response.
const FIR_NOTE = 'Fast initial response: the totals start at half of H (the backend’s own head start, 0.5).';
// The start of the message for charts that need counts instead of readings.
const NEEDS_COUNTS = 'This chart is drawn from inspection counts or event records, not from readings.';
// Helper that adds the counts message in front of a reason when the chart uses counts.
const withNeed = (counts, why) => (counts ? `${NEEDS_COUNTS} ${why}` : why);

// Helper that lists the products (streams) of a parameter that have a product id.
const streamsOf = (p) => p.products.filter((s) => s.product_id !== null);
// The note shown for multi-parameter charts about which readings are used.
const MULTI_NOTE = 'These charts use all the products of the time range, and only readings taken at the same time in every chosen parameter.';

/** The limits the card values sheet gives for this parameter, or null. They are typed limits: used for this drawing only, saved nowhere. */
// Start the function that reads the specification limits from the card values sheet.
function sheetLimits(sheet, parameters, paramId) {
  // If there is no sheet, there are no limits.
  if (!sheet) return null;
  // Read the sheet text.
  const read = readInputs(sheet.text, { parameters, draft: {} });
  // If the sheet has an error or no limits, return nothing.
  if (read.error || !read.limits) return null;
  // Find which parameter the limits belong to.
  const owner = read.namesOwner ? read.limitsFor : sheet.paramId;
  // Return the lower and upper limits only if they belong to the chosen parameter.
  return owner === paramId && (read.limits.lsl || read.limits.usl) ? { lsl: read.limits.lsl, usl: read.limits.usl } : null;
}
/** n, c (and the lot size) written in the card “AOQ, AOQL, ATI” of the card values sheet, or null. */
// Start the function that reads the sampling plan numbers from the card values sheet.
function sheetPlan(sheet, parameters) {
  // If there is no sheet, there is no plan.
  if (!sheet) return null;
  // Read the sheet text.
  const read = readInputs(sheet.text, { parameters, draft: {} });
  // Find the card holding the sampling plan.
  const card = read.cards?.find((c) => c.name === 'AOQ, AOQL, ATI');
  // Return its sample size, accept number and lot size, or nothing if there is no such card.
  return card ? { n: card.typed.n, c: card.typed.c, lot_size: card.typed.lot_size } : null;
}
// Helper that lists the other parameters of the same machine, which can be used for multi-parameter charts.
const othersOf = (parameters, parameter) => parameters.filter((p) => p.param_id !== parameter.param_id && p.machine_id === parameter.machine_id).map((p) => p.param_id);

/** What “Also use” starts with: with several other measurements, only the next one in the list (all of them at once cannot be calculated). */
// Start the function that picks a second parameter to start with.
function startOthers(parameters, parameter) {
  // List the other parameters of the same machine.
  const others = othersOf(parameters, parameter);
  // Find the position of the chosen parameter in the list.
  const at = parameters.indexOf(parameter);
  // Find the next parameter after it that belongs to the other list.
  const next = [...parameters.slice(at + 1), ...parameters.slice(0, at)].find((p) => others.includes(p.param_id));
  // Return its id, or an empty list if there is none.
  return next ? [next.param_id] : [];
}

/** A longer stream starts with its latest part only (the developer’s choice, said on the page): the browser cannot draw every chart of a very long one. */
// The most readings the page draws at the start.
const START_READINGS = 2000;
// Start the helper that works out the start time so that only the latest readings are drawn.
const startFrom = (s) => (s.n_readings > START_READINGS
  // If there are more readings than allowed, go back from the last reading by that many readings.
  ? new Date(Date.parse(s.last_at) - ((Date.parse(s.last_at) - Date.parse(s.first_at)) * (START_READINGS - 1)) / (s.n_readings - 1)).toISOString()
  // Otherwise start at the first reading.
  : s.first_at);

/** Where a baseline of 40 % of the time range would end: only a starting value of the box, which the person changes. */
// Helper that works out a baseline end date 40 percent through the data.
const baselineFor = (first, last) => toInput(new Date(Date.parse(first) + 0.4 * (Date.parse(last) - Date.parse(first))).toISOString());

// Start the function that gives the starting values of the form for a parameter.
function defaultsFor(parameter, productId) {
  // List the products of the parameter.
  const streams = streamsOf(parameter);
  // Choose the wanted product, or the first one.
  const stream = streams.find((s) => s.product_id === productId) ?? streams[0];
  // If there is a product, build the values from it.
  return stream
    // Set the parameter, product, start, end and baseline end for the form.
    ? { paramId: parameter.param_id, productId: stream.product_id, start: toInput(startFrom(stream)), end: toInput(stream.last_at, { roundUp: true }), baselineFrom: '', baselineTo: baselineFor(startFrom(stream), stream.last_at) }
    // Otherwise return an empty form.
    : { paramId: parameter.param_id, productId: '', start: '', end: '', baselineFrom: '', baselineTo: '' };
}

/** One entry: its requests (shared between entries through `get`) turned into a drawing, or the reason there is none. */
// Start the function that draws one catalogue entry by asking the backend.
async function drawEntry(entry, selection, get) {
  // Find where this entry gets its data.
  const source = SOURCES[entry.num];
  // Build the request for it.
  const wanted = requestFor(source, selection);
  // If the request cannot be made, return the reason.
  if (wanted.why) return { entry, why: wanted.why };
  // Make a place to keep the answer.
  let answer;
  // Try to ask the backend.
  try {
    // Send the request and keep the answer.
    answer = await get(wanted.path, wanted.query, wanted.body);
  // If the request failed, handle the error.
  } catch (error) {
    // If the request was cancelled on purpose, pass the cancellation up.
    if (error.name === 'AbortError') throw error;
    // Otherwise return the reason it failed.
    return { entry, why: withNeed(source.preview?.counts, error.detail), code: error.code };
  }
  // If the entry is a sampling plan curve, draw it.
  if (source.oc) {
    // Build the curve drawing from the answer.
    const shaped = shapePanel('ocCurve', answer);
    // If it can be drawn, return it.
    return shaped
      // Return the item with its panel and note, adding the suffix to the name if there is one.
      ? { entry, item: { ...entry, ...(shaped.panel.suffix ? { name: `${entry.name}${shaped.panel.suffix}` } : {}), panels: [shaped.panel], note: shaped.note } }
      // Otherwise return the reason.
      : { entry, why: 'The backend returned no curve for these plan numbers.' };
  }
  // If the entry uses several parameters, draw it that way.
  if (source.multi) {
    // Build the panels from the answer.
    const drawn = multivariatePanels(source.multi, answer);
    // If they can be drawn, return the item.
    return drawn
      // Return the item with the preview note and multi-parameter notes.
      ? { entry, item: { ...entry, panels: drawn.panels, limits: 'trial', note: [PREVIEW_NOTE, MULTI_NOTE, drawn.note].join(' ') } }
      // Otherwise return the reason.
      : { entry, why: 'The backend returned no points that can be drawn for these parameters and this time range.' };
  }
  // If the entry is a shape (histogram, box plot ...), draw it.
  if (source.shape) {
    // Build the drawing from the answer.
    const shaped = shapePanel(source.shape, answer);
    // If it can be drawn, return it.
    return shaped
      // Return the item with its panel and note, adding the suffix to the name if there is one.
      ? { entry, item: { ...entry, ...(shaped.panel.suffix ? { name: `${entry.name}${shaped.panel.suffix}` } : {}), panels: [shaped.panel], note: shaped.note } }
      // Otherwise return the reason.
      : { entry, why: 'The backend returned nothing that can be drawn for these readings.' };
  }
  // Take the type, panel choice and counts flag of the preview.
  const { type, panels: part, counts } = source.preview;
  // Make a list for second panels.
  const seconds = [];
  // Make a list for problems.
  const problems = [];
  // If more than the main panel is wanted, ask for the second panels.
  if (part !== 'main') {
    // Go through the second panels of this chart type.
    for (const name of SECOND_PANELS[type] || []) {
      // Try to ask for the panel.
      try {
        // Ask the backend for the panel and keep its data.
        seconds.push({ name, data: await get(wanted.path, { ...wanted.query, panel: name }) });
      // If that fails, handle the error.
      } catch (error) {
        // If the request was cancelled on purpose, pass it up.
        if (error.name === 'AbortError') throw error;
        // Otherwise remember the problem so it is shown with the chart.
        problems.push(`A second panel could not be drawn: ${error.detail}`);
      }
    }
  }
  // Start building a chart description that the viewer understands.
  const chart = {
    // Fill in the chart number, type, group size, rule set and that it is active.
    chart_id: entry.num, chart_type: type, subgroup_size: source.preview.grouped ? selection.size : null, rule_set: selection.ruleSet, is_active: true,
    // Say it has no frozen limits, and give the machine, product and view.
    has_frozen_limits: false, chart_machine_id: counts ? null : selection.machineId, chart_product_id: counts ? null : selection.productId, view: source.preview.view,
  };
  // Turn the answers into an item.
  const built = toItem(chart, answer, seconds, problems);
  // If nothing can be drawn, return the reason.
  if (!built) return { entry, why: withNeed(counts, 'The backend returned no points that can be drawn for this time range.') };
  // Keep only the second panel when only that was wanted.
  const drawn = part === 'second' ? built.panels.slice(1) : built.panels;
  // If no panel is left, return the first problem or a message.
  if (!drawn.length) return { entry, why: problems[0] ?? 'The backend returned no points for this panel.' };
  // Check whether wide limits for drift were used.
  const wide = answer.warnings?.includes('WIDE_LIMITS_FOR_DRIFT');
  // Return the result.
  return {
    // The catalogue entry.
    entry,
    // The item for the viewer, with a note made of the wide-limit, preview, counts and other notes.
    item: { ...entry, ...(wide ? { name: `${entry.name} · wide limits (drifting data)` } : {}), panels: drawn, limits: built.limits, note: [wide ? WIDE_NOTE : null, PREVIEW_NOTE, counts ? COUNTS_NOTE : null, source.preview.phase2 ? PHASE2_NOTE : null, source.preview.query?.fir_fraction ? FIR_NOTE : null, built.note].filter(Boolean).join(' ') },
  };
}

// Export Catalogue, the component that shows all charts from the readings.
export default function Catalogue({ group, search, onSearch, onTitle, onWatched, saved }) {
  // Remember the list of parameters and whether it has loaded.
  const [list, setList] = useState({ status: 'loading' });
  // Remember how many times the person pressed "Try again".
  const [attempt, setAttempt] = useState(0);
  // Remember the form values the person is editing.
  const [draft, setDraft] = useState(null);
  // Remember the form values that were sent to draw the charts.
  const [applied, setApplied] = useState(null);
  // Remember the form error.
  const [formError, setFormError] = useState(null);
  // Remember the drawn results.
  const [results, setResults] = useState({ key: null, byNum: {} });
  // Remember whether a chart is open in detail.
  const [open, setOpen] = useState(false);
  // Keep a store of answers already received so they are not asked twice.
  const cache = useRef({ key: null, answers: new Map() });
  // Remember the card values sheet; only its limits are used here.
  const [sheet, setSheet] = useState(rememberedFile);        // the card values sheet added on Upload CSV: only its limits are used here
  // Update the sheet when it changes on the Upload page.
  useEffect(() => onSheetChange(() => setSheet(rememberedFile())), []);

  // Run this when the page opens or "Try again" is pressed.
  useEffect(() => {
    // Make a switch that can cancel the request.
    const ctrl = new AbortController();
    // Show that the list is loading.
    setList({ status: 'loading' });
    // Ask the backend for the list of parameters.
    request('/api/v1/parameters', { signal: ctrl.signal })
      // When it arrives, keep it.
      .then((json) => setList({ status: 'ok', parameters: json.data }))
      // If the request fails (but was not cancelled), keep the error.
      .catch((error) => { if (error.name !== 'AbortError') setList({ status: 'error', error }); });
    // When the component goes away, cancel the request.
    return () => ctrl.abort();
  // Run again when "Try again" is pressed.
  }, [attempt]);

  // Keep only the parameters that have products.
  const parameters = useMemo(() => (list.status === 'ok' ? list.parameters.filter((p) => streamsOf(p).length) : []), [list]);

  // Helper that sends the form values to be drawn.
  const apply = useCallback((d) => {
    // Find the chosen parameter.
    const parameter = parameters.find((p) => p.param_id === d.paramId);
    // Save the form values with the machine, the dates in the backend's format and the baseline dates.
    setApplied((a) => ({ ...d, machineId: parameter.machine_id, ...apiWindow(d.start, d.end), baselineFrom: d.baselineFrom ? new Date(inputToMs(d.baselineFrom)).toISOString() : '', baselineTo: d.baselineTo ? new Date(inputToMs(d.baselineTo)).toISOString() : '', run: (a?.run ?? 0) + 1 }));
  // Recreate the helper only when the parameters change.
  }, [parameters]);

  // Run this when the parameters are loaded.
  useEffect(() => {
    // If there are no parameters, do nothing.
    if (!parameters.length) return;
    // Build the starting form from the first parameter.
    const first = { ...defaultsFor(parameters[0]), size: 5, ruleSet: 'WE', widen: true, design: { ...STARTING_DESIGN }, others: startOthers(parameters, parameters[0]),
      // Add the sampling plan from the card values sheet, if there is one.
      plan: sheetPlan(rememberedFile(), parameters) ?? { ...STARTING_PLAN } };
    // Put those values in the form.
    setDraft(first);
    // Draw the charts with them.
    apply(first);
  // Run again when the parameters change.
  }, [parameters, apply]);

  // Choose the chart entries that belong to the chosen group.
  const entries = useMemo(() => CATALOGUE.filter((c) => group === 'all' || c.g === group), [group]);
  // Read the specification limits from the card values sheet for the chosen parameter.
  const limits = useMemo(() => (applied ? sheetLimits(sheet, list.parameters ?? [], applied.paramId) : null), [sheet, list, applied]);
  // Make a key out of everything chosen, so changes can be noticed.
  const key = applied ? JSON.stringify({ ...applied, limits }) : null;
  // Take the results that belong to the current key.
  const known = results.key === key ? results.byNum : {};

  // Run this when the key or entries change.
  useEffect(() => {
    // If there is no key, do nothing.
    if (!key) return undefined;
    // If the selection changed, start a new store and clear old results.
    if (cache.current.key !== key) { cache.current = { key, answers: new Map() }; setResults({ key, byNum: {} }); }
    // Make a switch that can cancel the drawing.
    const ctrl = new AbortController();
    // Take the store of answers.
    const { answers } = cache.current;
    // The same request is asked once, even when several entries draw from it. A request that was given up is forgotten, so that it is asked again.
    // Helper that asks the backend, but only once for the same request.
    const get = (path, query, body) => {
      // Build a name for the request out of its address, query and body.
      const id = `${path}?${JSON.stringify(query)}${JSON.stringify(body ?? null)}`;
      // If this request was not asked yet, ask it now.
      if (!answers.has(id)) {
        // Send the request and keep only the data.
        const asked = request(path, { query, body, signal: ctrl.signal }).then((json) => json.data);
        // If it was cancelled, forget it.
        asked.catch((error) => { if (error.name === 'AbortError') answers.delete(id); });
        // Save the request in the store.
        answers.set(id, asked);
      }
      // Return the answer, new or stored.
      return answers.get(id);
    };
    // Collect everything the drawing needs.
    const selection = { ...applied, limits };
    // Make a queue of the entries to draw.
    const queue = entries.slice();
    // Start a worker that takes entries from the queue one at a time.
    const worker = async () => {
      // Keep working while entries remain and the work was not cancelled.
      while (queue.length && !ctrl.signal.aborted) {
        // Take the next entry.
        const entry = queue.shift();
        // Make a place to keep the result.
        let result;
        // Try to draw it.
        try {
          // Draw the entry.
          result = await drawEntry(entry, selection, get);
        // If drawing failed, handle it.
        } catch (error) {
          // If it was cancelled, stop.
          if (error.name === 'AbortError') return;
          // Otherwise keep a reason that the chart could not be read.
          result = { entry, why: 'This chart could not be read.' };
        }
        // Save the result, unless the selection has changed meanwhile.
        if (!ctrl.signal.aborted) setResults((r) => (r.key === key ? { key, byNum: { ...r.byNum, [entry.num]: result } } : r));
      }
    };
    // Start the workers, as many as are allowed at the same time.
    for (let i = 0; i < CONCURRENCY; i += 1) worker();
    // When the effect is cleaned up, cancel the drawing.
    return () => ctrl.abort();
  // Run again when the key or entries change.
  }, [key, entries]);       // eslint-disable-line react-hooks/exhaustive-deps  (key holds the whole selection)

  // List the entries that have finished.
  const done = entries.map((e) => known[e.num]).filter(Boolean);
  // Build the list of items that can be shown.
  const items = useMemo(() => entries.map((e) => known[e.num]?.item).filter(Boolean), [entries, results, key]);      // eslint-disable-line react-hooks/exhaustive-deps
  // Take the search text in lower case.
  const q = search.trim().toLowerCase();
  // List the entries that could not be drawn and match the search.
  const notDrawn = done.filter((r) => !r.item && r.entry.name.toLowerCase().includes(q));
  // Count how many entries are still being drawn.
  const waiting = applied ? entries.length - done.length : 0;
  // Helper that opens or closes the detail view and tells the page the title.
  const title = useCallback((name) => { setOpen(Boolean(name)); onTitle(name); }, [onTitle]);

  // Find the parameter being edited.
  const parameter = parameters.find((p) => p.param_id === draft?.paramId);
  // Helper that changes some form values and clears the form error.
  const change = (patch) => { setDraft((d) => ({ ...d, ...patch })); setFormError(null); };
  /** Choosing another parameter or product draws at once (the charts below must never show an earlier choice). The other boxes wait for "Draw from readings". */
  // Helper that changes some form values and draws the charts again at once.
  const choose = (patch) => { const next = { ...draft, ...patch, size: Number(draft.size) || 5 }; setDraft(next); setFormError(null); apply(next); };
  // Start the function that runs when the person submits the form.
  const submit = (event) => {
    // Stop the page from reloading.
    event.preventDefault();
    // Read the group size as a number.
    const size = Number(draft.size);
    // Check the dates and the group size, and get an error message if something is wrong.
    const problem = validateWindow(draft.start, draft.end) ?? (Number.isInteger(size) && size >= 2 && size <= 25 ? null : 'Group size must be a whole number from 2 to 25.');
    // Show the error, or clear it.
    setFormError(problem);
    // If there is no problem, draw the charts.
    if (!problem) apply({ ...draft, size });
  };

  // Return the page section.
  return (
    // The section holding the form and charts.
    <section aria-label="All charts from your readings" data-catalogue className="flex flex-col gap-3.5">
      {/* The part that hides when a chart is opened. */}
      <div className="flex flex-col gap-3.5 [&[hidden]]:hidden" hidden={open}>
        {/* The page heading. */}
        <h2 className="m-0 mt-2 text-xl font-bold">Charts</h2>
        {/* While the list loads, show a loading message. */}
        {list.status === 'loading' && <p role="status" className="m-0 text-[13.5px] text-mut">Loading your parameters…</p>}
        {/* If the list failed, show an error box. */}
        {list.status === 'error' && (
          // The red error box.
          <div role="alert" className="rounded-[12px] border border-[#c9302a] px-3.5 py-3 text-[13.5px]">
            {/* The error title and its text. */}
            <b className="block text-bad">The parameters could not be loaded</b>{list.error.detail}
            {/* The "Try again" button. */}
            <div className="mt-2"><button type="button" onClick={() => setAttempt((n) => n + 1)} className="rounded-full border border-solid bg-solid px-4 py-2 text-[12.5px] text-white">Try again</button></div>
          </div>
        )}
        {/* If there are no parameters with products, tell the person to upload a CSV file. */}
        {list.status === 'ok' && !parameters.length && <p className="m-0 text-[13.5px]">There are no readings with a product yet. Upload a CSV file first.</p>}
        {/* When the form values exist, show the form. */}
        {draft && (
          // The form, which draws the charts when submitted.
          <form onSubmit={submit} noValidate aria-label="Readings to chart" className="chart-box rounded-[18px_8px] border border-line bg-card px-[18px] py-3.5">
            {/* The grid holding the form boxes. */}
            <div className="grid grid-cols-[repeat(auto-fit,minmax(min(170px,100%),1fr))] items-end gap-3">
              {/* The Parameter box. */}
              <label className="text-xs font-bold">Parameter
                {/* The drop-down of parameters; changing it loads that parameter's values. */}
                <select className={CONTROL} value={draft.paramId} onChange={(e) => { const p = parameters.find((x) => x.param_id === Number(e.target.value)); choose({ ...defaultsFor(p), others: startOthers(parameters, p) }); }}>
                  {/* One option for each parameter, with its machine. */}
                  {parameters.map((p) => <option key={p.param_id} value={p.param_id}>{dot(`${p.tag ?? 'Parameter'} (ID ${p.param_id})`, p.machine_id ? `machine ${p.machine_id}` : null)}</option>)}
                </select>
              </label>
              {/* The Product box. */}
              <label className="text-xs font-bold">Product
                {/* The drop-down of products; changing it loads that product's values. */}
                <select className={CONTROL} value={draft.productId} onChange={(e) => choose(defaultsFor(parameter, e.target.value))}>
                  {/* One option for each product, with its number of readings. */}
                  {streamsOf(parameter).map((s) => <option key={s.product_id} value={s.product_id}>{`${s.product_id} (${s.n_readings} readings)`}</option>)}
                </select>
              </label>
              {/* The Start box. */}
              <label className="text-xs font-bold">Start (UTC)
                {/* The date and time input for the start. */}
                <input type="datetime-local" step="1" className={CONTROL} value={draft.start} onChange={(e) => change({ start: e.target.value })} />
              </label>
              {/* The End box. */}
              <label className="text-xs font-bold">End (UTC)
                {/* The date and time input for the end. */}
                <input type="datetime-local" step="1" className={CONTROL} value={draft.end} onChange={(e) => change({ end: e.target.value })} />
              </label>
              {/* The Group size box. */}
              <label className="text-xs font-bold">Group size
                {/* The number input for the group size. */}
                <input type="number" min="2" max="25" className={CONTROL} value={draft.size} onChange={(e) => change({ size: e.target.value })} />
              </label>
              {/* The Rules box. */}
              <label className="text-xs font-bold">Rules
                {/* The drop-down of rule sets. */}
                <select className={CONTROL} value={draft.ruleSet} onChange={(e) => change({ ruleSet: e.target.value })}>
                  {/* One option for each rule set. */}
                  {RULE_SETS.map(([id, name]) => <option key={id} value={id}>{name}</option>)}
                </select>
              </label>
              {/* Go through the design settings (lambda, L, k and h). */}
              {Object.entries(DESIGN_NAMES).map(([field, name]) => (
                // The box of one setting.
                <label key={field} className="text-xs font-bold">{name}
                  {/* The number input of the setting. */}
                  <input type="number" step="any" placeholder="your value" className={CONTROL} value={draft.design[field]} onChange={(e) => change({ design: { ...draft.design, [field]: e.target.value } })} />
                </label>
              ))}
              {/* If there are other parameters on the machine, show the "Also use" boxes. */}
              {othersOf(parameters, parameter).length > 0 && (
                // A group box for the choice of other parameters.
                <fieldset className="m-0 min-w-0 border-0 p-0 text-xs font-bold">
                  {/* The title of the group. */}
                  <legend className="p-0">Also use (charts of several measurements)</legend>
                  {/* The row holding the tick boxes. */}
                  <div className="mt-1 flex flex-wrap gap-x-3.5 gap-y-1 text-[13px] font-normal">
                    {/* Go through each other parameter. */}
                    {othersOf(parameters, parameter).map((id) => {
                      // Find the parameter.
                      const p = parameters.find((x) => x.param_id === id);
                      // Return its tick box.
                      return (
                        // The label of the tick box.
                        <label key={id} className="flex items-center gap-1.5">
                          {/* The tick box, ticked when the parameter is chosen. */}
                          <input type="checkbox" className="size-4 accent-[#2c2e2d]" checked={draft.others.includes(id)}
                            // Add or remove the parameter from the chosen list when ticked.
                            onChange={(e) => change({ others: e.target.checked ? [...draft.others, id] : draft.others.filter((x) => x !== id) })} />
                          {/* The name of the parameter. */}
                          {`${p.tag ?? 'Parameter'} (ID ${id})`}
                        </label>
                      );
                    })}
                  </div>
                </fieldset>
              )}
              {/* The Baseline starts box. */}
              <label className="text-xs font-bold">Baseline starts (UTC)
                {/* The date and time input for the baseline start, which shows the start when empty. */}
                <input type="datetime-local" step="1" className={CONTROL} value={draft.baselineFrom || draft.start} onChange={(e) => change({ baselineFrom: e.target.value })} />
              </label>
              {/* The Baseline ends box. */}
              <label className="text-xs font-bold">Baseline ends (UTC)
                {/* The date and time input for the baseline end. */}
                <input type="datetime-local" step="1" className={CONTROL} value={draft.baselineTo} onChange={(e) => change({ baselineTo: e.target.value })} />
              </label>
              {/* Go through the sampling plan numbers (sample size, accept number, lot size). */}
              {[['n', 'Plan: sample size n'], ['c', 'Plan: accept number c'], ['lot_size', 'Plan: lot size (optional)']].map(([field, name]) => (
                // The box of one plan number.
                <label key={field} className="text-xs font-bold">{name}
                  {/* The number input of the plan number. */}
                  <input type="number" min="0" step="1" placeholder={field === 'lot_size' ? 'none' : 'your value'} className={CONTROL} value={draft.plan[field]}
                    // Save the typed number in the form.
                    onChange={(e) => change({ plan: { ...draft.plan, [field]: e.target.value } })} />
                </label>
              ))}
              {/* The label of the wide limits tick box. */}
              <label className="flex items-center gap-1.5 self-center text-xs font-bold">
                {/* The tick box for wide limits, which draws the charts again at once. */}
                <input type="checkbox" className="size-4 accent-[#2c2e2d]" checked={draft.widen} onChange={(e) => choose({ widen: e.target.checked })} />
                Wide limits when readings drift
              </label>
              {/* The "Draw from readings" button that submits the form. */}
              <button type="submit" className="min-h-[40px] justify-self-start rounded-full border border-solid bg-solid px-5 text-[13px] text-white">Draw from readings</button>
            </div>
            {/* If the form has an error, show it. */}
            {formError && <p role="alert" className="m-0 mt-2 text-[13px] font-semibold text-bad">{formError}</p>}
            {/* The small note under the form. */}
            <p className="m-0 mt-2 text-[12px] leading-snug text-mut">
              Every drawing uses your stored readings. These are previews with trial limits: they save nothing, and a point with no signal is not shown to be stable.
              The four EWMA and CUSUM boxes start with common textbook values (λ 0.2, L 3, k 0.5, h 5) that the developer chose, not the backend: change them to your own.
              The sampling plan boxes start with a common textbook example (n 50, c 1), or with the plan in the card values sheet; the baseline starts at your Start date and ends at 40 % of the time range until you change it.
              With more than {START_READINGS} readings, the dates start at about the latest {START_READINGS}: widen them if you need, but very long ranges can stop the browser.
              Under “Also use” only one other measurement is ticked to start: tick the ones that belong together.
              {/* If the card values sheet has limits, say they are used. */}
              {limits ? ` The specification limits of the card values sheet are used for “Modified limits” and pre-control.` : ''}
            </p>
          </form>
        )}
        {/* Show which parameter, machine and dates are being shown. */}
        {applied && <p data-showing className="m-0 text-[13px] font-semibold">Showing: {dot(`${parameters.find((p) => p.param_id === applied.paramId)?.tag ?? 'Parameter'} (ID ${applied.paramId})`, `machine ${applied.machineId}`, `product ${applied.productId}`, `${prettyUtc(applied.from)} to ${prettyUtc(applied.to)}`)}</p>}
        {/* The button that saves the chart to be watched. */}
        <WatchChart applied={applied} parameter={parameter} onSaved={onWatched} />
        {/* Show any saved-chart information the page gives. */}
        {applied && saved?.(applied)}
        {/* Show how many charts have been drawn so far. */}
        {waiting > 0 && <p role="status" className="m-0 text-[13px] text-mut">Drawing {done.length} of {entries.length}…</p>}
      </div>

      {/* Show the chart viewer when there is something to show. */}
      {items.length > 0 && <Viewer items={items} groups={CHART_GROUPS} group="all" search={search} onSearch={onSearch} onTitle={title} noun="chart" backLabel="All charts" />}

      {/* If some charts could not be drawn and none is open, show the list. */}
      {notDrawn.length > 0 && !open && (
        // The box around the list.
        <div className="chart-box rounded-[18px_8px] border border-line bg-card px-[18px] py-3.5">
          {/* The title with the number of charts that could not be drawn. */}
          <h3 className="m-0 mb-2 text-sm font-bold">Not drawn for these readings ({notDrawn.length})</h3>
          {/* Start the list. */}
          <ul className="m-0 list-none p-0 text-[13px] leading-relaxed">
            {/* Show the chart name and the reason for each one that could not be drawn. */}
            {notDrawn.map((r) => <li key={r.entry.num} data-entry-not-drawn={r.entry.num} className="border-b border-line py-1.5 last:border-b-0"><b>{r.entry.name}</b> — {r.why}</li>)}
          </ul>
        </div>
      )}
    </section>
  );
}
