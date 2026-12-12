// The design's chart catalogue on REAL data. READ ONLY: it asks only GET requests (the chart preview, which saves nothing, and results about the readings).
// There is no sample data: an entry shows a drawing of the chosen readings, or it is listed with the reason why it cannot be drawn.
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { request } from '../lib/api.js';
import { apiWindow, inputToMs, prettyUtc, toInput, validateWindow } from '../lib/time.js';
import { dot } from '../lib/format.js';
import { CHART_GROUPS } from '../components/menu.js';
import CATALOGUE from './catalogue.json';
import { DESIGN_NAMES, SOURCES, STARTING_DESIGN, STARTING_PLAN, requestFor } from './catalogue.js';
import { SECOND_PANELS, toItem, WIDE_NOTE } from './fromSeries.js';
import { multivariatePanels } from './multivariate.js';
import WatchChart from '../watch/WatchChart.jsx';
import { readInputs } from '../stats/inputsFile.js';
import { onSheetChange, rememberedFile } from '../stats/useInputCards.js';
import { shapePanel } from './shapes.js';
import Viewer from './Viewer.jsx';

const CONCURRENCY = 3;
const CONTROL = 'mt-1 min-h-[40px] w-full min-w-0 rounded-[10px] border border-line bg-card px-3 text-[13px] text-fg';
const RULE_SETS = [['WE', 'Western Electric'], ['NELSON', 'Nelson'], ['AIAG', 'AIAG'], ['WESTGARD', 'Westgard']];
const COUNTS_NOTE = 'Counts carry no machine or product: this chart uses the parameter’s own inspection records in the time range, whatever product is chosen above.';
const PREVIEW_NOTE = 'PREVIEW of your readings, not a saved chart. Nothing is saved.';
const PHASE2_NOTE = 'The limits were fixed from the readings of the baseline period you chose, in memory only (a real freeze would refuse the same baselines). The readings after it are judged against them.';
const FIR_NOTE = 'Fast initial response: the totals start at half of H (the backend’s own head start, 0.5).';
const NEEDS_COUNTS = 'This chart is drawn from inspection counts or event records, not from readings.';
const withNeed = (counts, why) => (counts ? `${NEEDS_COUNTS} ${why}` : why);

const streamsOf = (p) => p.products.filter((s) => s.product_id !== null);
const MULTI_NOTE = 'These charts use all the products of the time range, and only readings taken at the same time in every chosen parameter.';

/** The limits the card values sheet gives for this parameter, or null. They are typed limits: used for this drawing only, saved nowhere. */
function sheetLimits(sheet, parameters, paramId) {
  if (!sheet) return null;
  const read = readInputs(sheet.text, { parameters, draft: {} });
  if (read.error || !read.limits) return null;
  const owner = read.namesOwner ? read.limitsFor : sheet.paramId;
  return owner === paramId && (read.limits.lsl || read.limits.usl) ? { lsl: read.limits.lsl, usl: read.limits.usl } : null;
}
/** n, c (and the lot size) written in the card “AOQ, AOQL, ATI” of the card values sheet, or null. */
function sheetPlan(sheet, parameters) {
  if (!sheet) return null;
  const read = readInputs(sheet.text, { parameters, draft: {} });
  const card = read.cards?.find((c) => c.name === 'AOQ, AOQL, ATI');
  return card ? { n: card.typed.n, c: card.typed.c, lot_size: card.typed.lot_size } : null;
}
const othersOf = (parameters, parameter) => parameters.filter((p) => p.param_id !== parameter.param_id && p.machine_id === parameter.machine_id).map((p) => p.param_id);

/** What “Also use” starts with: with several other measurements, only the next one in the list (all of them at once cannot be calculated). */
function startOthers(parameters, parameter) {
  const others = othersOf(parameters, parameter);
  const at = parameters.indexOf(parameter);
  const next = [...parameters.slice(at + 1), ...parameters.slice(0, at)].find((p) => others.includes(p.param_id));
  return next ? [next.param_id] : [];
}

/** A longer stream starts with its latest part only (the developer’s choice, said on the page): the browser cannot draw every chart of a very long one. */
const START_READINGS = 2000;
const startFrom = (s) => (s.n_readings > START_READINGS
  ? new Date(Date.parse(s.last_at) - ((Date.parse(s.last_at) - Date.parse(s.first_at)) * (START_READINGS - 1)) / (s.n_readings - 1)).toISOString()
  : s.first_at);

/** Where a baseline of 40 % of the time range would end: only a starting value of the box, which the person changes. */
const baselineFor = (first, last) => toInput(new Date(Date.parse(first) + 0.4 * (Date.parse(last) - Date.parse(first))).toISOString());

function defaultsFor(parameter, productId) {
  const streams = streamsOf(parameter);
  const stream = streams.find((s) => s.product_id === productId) ?? streams[0];
  return stream
    ? { paramId: parameter.param_id, productId: stream.product_id, start: toInput(startFrom(stream)), end: toInput(stream.last_at, { roundUp: true }), baselineFrom: '', baselineTo: baselineFor(startFrom(stream), stream.last_at) }
    : { paramId: parameter.param_id, productId: '', start: '', end: '', baselineFrom: '', baselineTo: '' };
}

/** One entry: its requests (shared between entries through `get`) turned into a drawing, or the reason there is none. */
async function drawEntry(entry, selection, get) {
  const source = SOURCES[entry.num];
  const wanted = requestFor(source, selection);
  if (wanted.why) return { entry, why: wanted.why };
  let answer;
  try {
    answer = await get(wanted.path, wanted.query, wanted.body);
  } catch (error) {
    if (error.name === 'AbortError') throw error;
    return { entry, why: withNeed(source.preview?.counts, error.detail), code: error.code };
  }
  if (source.oc) {
    const shaped = shapePanel('ocCurve', answer);
    return shaped
      ? { entry, item: { ...entry, ...(shaped.panel.suffix ? { name: `${entry.name}${shaped.panel.suffix}` } : {}), panels: [shaped.panel], note: shaped.note } }
      : { entry, why: 'The backend returned no curve for these plan numbers.' };
  }
  if (source.multi) {
    const drawn = multivariatePanels(source.multi, answer);
    return drawn
      ? { entry, item: { ...entry, panels: drawn.panels, limits: 'trial', note: [PREVIEW_NOTE, MULTI_NOTE, drawn.note].join(' ') } }
      : { entry, why: 'The backend returned no points that can be drawn for these parameters and this time range.' };
  }
  if (source.shape) {
    const shaped = shapePanel(source.shape, answer);
    return shaped
      ? { entry, item: { ...entry, ...(shaped.panel.suffix ? { name: `${entry.name}${shaped.panel.suffix}` } : {}), panels: [shaped.panel], note: shaped.note } }
      : { entry, why: 'The backend returned nothing that can be drawn for these readings.' };
  }
  const { type, panels: part, counts } = source.preview;
  const seconds = [];
  const problems = [];
  if (part !== 'main') {
    for (const name of SECOND_PANELS[type] || []) {
      try {
        seconds.push({ name, data: await get(wanted.path, { ...wanted.query, panel: name }) });
      } catch (error) {
        if (error.name === 'AbortError') throw error;
        problems.push(`A second panel could not be drawn: ${error.detail}`);
      }
    }
  }
  const chart = {
    chart_id: entry.num, chart_type: type, subgroup_size: source.preview.grouped ? selection.size : null, rule_set: selection.ruleSet, is_active: true,
    has_frozen_limits: false, chart_machine_id: counts ? null : selection.machineId, chart_product_id: counts ? null : selection.productId, view: source.preview.view,
  };
  const built = toItem(chart, answer, seconds, problems);
  if (!built) return { entry, why: withNeed(counts, 'The backend returned no points that can be drawn for this time range.') };
  const drawn = part === 'second' ? built.panels.slice(1) : built.panels;
  if (!drawn.length) return { entry, why: problems[0] ?? 'The backend returned no points for this panel.' };
  const wide = answer.warnings?.includes('WIDE_LIMITS_FOR_DRIFT');
  return {
    entry,
    item: { ...entry, ...(wide ? { name: `${entry.name} · wide limits (drifting data)` } : {}), panels: drawn, limits: built.limits, note: [wide ? WIDE_NOTE : null, PREVIEW_NOTE, counts ? COUNTS_NOTE : null, source.preview.phase2 ? PHASE2_NOTE : null, source.preview.query?.fir_fraction ? FIR_NOTE : null, built.note].filter(Boolean).join(' ') },
  };
}

export default function Catalogue({ group, search, onSearch, onTitle, onWatched, saved }) {
  const [list, setList] = useState({ status: 'loading' });
  const [attempt, setAttempt] = useState(0);
  const [draft, setDraft] = useState(null);
  const [applied, setApplied] = useState(null);
  const [formError, setFormError] = useState(null);
  const [results, setResults] = useState({ key: null, byNum: {} });
  const [open, setOpen] = useState(false);
  const cache = useRef({ key: null, answers: new Map() });
  const [sheet, setSheet] = useState(rememberedFile);        // the card values sheet added on Upload CSV: only its limits are used here
  useEffect(() => onSheetChange(() => setSheet(rememberedFile())), []);

  useEffect(() => {
    const ctrl = new AbortController();
    setList({ status: 'loading' });
    request('/api/v1/parameters', { signal: ctrl.signal })
      .then((json) => setList({ status: 'ok', parameters: json.data }))
      .catch((error) => { if (error.name !== 'AbortError') setList({ status: 'error', error }); });
    return () => ctrl.abort();
  }, [attempt]);

  const parameters = useMemo(() => (list.status === 'ok' ? list.parameters.filter((p) => streamsOf(p).length) : []), [list]);

  const apply = useCallback((d) => {
    const parameter = parameters.find((p) => p.param_id === d.paramId);
    setApplied((a) => ({ ...d, machineId: parameter.machine_id, ...apiWindow(d.start, d.end), baselineFrom: d.baselineFrom ? new Date(inputToMs(d.baselineFrom)).toISOString() : '', baselineTo: d.baselineTo ? new Date(inputToMs(d.baselineTo)).toISOString() : '', run: (a?.run ?? 0) + 1 }));
  }, [parameters]);

  useEffect(() => {
    if (!parameters.length) return;
    const first = { ...defaultsFor(parameters[0]), size: 5, ruleSet: 'WE', widen: true, design: { ...STARTING_DESIGN }, others: startOthers(parameters, parameters[0]),
      plan: sheetPlan(rememberedFile(), parameters) ?? { ...STARTING_PLAN } };
    setDraft(first);
    apply(first);
  }, [parameters, apply]);

  const entries = useMemo(() => CATALOGUE.filter((c) => group === 'all' || c.g === group), [group]);
  const limits = useMemo(() => (applied ? sheetLimits(sheet, list.parameters ?? [], applied.paramId) : null), [sheet, list, applied]);
  const key = applied ? JSON.stringify({ ...applied, limits }) : null;
  const known = results.key === key ? results.byNum : {};

  useEffect(() => {
    if (!key) return undefined;
    if (cache.current.key !== key) { cache.current = { key, answers: new Map() }; setResults({ key, byNum: {} }); }
    const ctrl = new AbortController();
    const { answers } = cache.current;
    // The same request is asked once, even when several entries draw from it. A request that was given up is forgotten, so that it is asked again.
    const get = (path, query, body) => {
      const id = `${path}?${JSON.stringify(query)}${JSON.stringify(body ?? null)}`;
      if (!answers.has(id)) {
        const asked = request(path, { query, body, signal: ctrl.signal }).then((json) => json.data);
        asked.catch((error) => { if (error.name === 'AbortError') answers.delete(id); });
        answers.set(id, asked);
      }
      return answers.get(id);
    };
    const selection = { ...applied, limits };
    const queue = entries.slice();
    const worker = async () => {
      while (queue.length && !ctrl.signal.aborted) {
        const entry = queue.shift();
        let result;
        try {
          result = await drawEntry(entry, selection, get);
        } catch (error) {
          if (error.name === 'AbortError') return;
          result = { entry, why: 'This chart could not be read.' };
        }
        if (!ctrl.signal.aborted) setResults((r) => (r.key === key ? { key, byNum: { ...r.byNum, [entry.num]: result } } : r));
      }
    };
    for (let i = 0; i < CONCURRENCY; i += 1) worker();
    return () => ctrl.abort();
  }, [key, entries]);       // eslint-disable-line react-hooks/exhaustive-deps  (key holds the whole selection)

  const done = entries.map((e) => known[e.num]).filter(Boolean);
  const items = useMemo(() => entries.map((e) => known[e.num]?.item).filter(Boolean), [entries, results, key]);      // eslint-disable-line react-hooks/exhaustive-deps
  const q = search.trim().toLowerCase();
  const notDrawn = done.filter((r) => !r.item && r.entry.name.toLowerCase().includes(q));
  const waiting = applied ? entries.length - done.length : 0;
  const title = useCallback((name) => { setOpen(Boolean(name)); onTitle(name); }, [onTitle]);

  const parameter = parameters.find((p) => p.param_id === draft?.paramId);
  const change = (patch) => { setDraft((d) => ({ ...d, ...patch })); setFormError(null); };
  /** Choosing another parameter or product draws at once (the charts below must never show an earlier choice). The other boxes wait for "Draw from readings". */
  const choose = (patch) => { const next = { ...draft, ...patch, size: Number(draft.size) || 5 }; setDraft(next); setFormError(null); apply(next); };
  const submit = (event) => {
    event.preventDefault();
    const size = Number(draft.size);
    const problem = validateWindow(draft.start, draft.end) ?? (Number.isInteger(size) && size >= 2 && size <= 25 ? null : 'Group size must be a whole number from 2 to 25.');
    setFormError(problem);
    if (!problem) apply({ ...draft, size });
  };

  return (
    <section aria-label="All charts from your readings" data-catalogue className="flex flex-col gap-3.5">
      <div className="flex flex-col gap-3.5 [&[hidden]]:hidden" hidden={open}>
        <h2 className="m-0 mt-2 text-xl font-bold">Charts</h2>
        {list.status === 'loading' && <p role="status" className="m-0 text-[13.5px] text-mut">Loading your parameters…</p>}
        {list.status === 'error' && (
          <div role="alert" className="rounded-[12px] border border-[#c9302a] px-3.5 py-3 text-[13.5px]">
            <b className="block text-bad">The parameters could not be loaded</b>{list.error.detail}
            <div className="mt-2"><button type="button" onClick={() => setAttempt((n) => n + 1)} className="rounded-full border border-solid bg-solid px-4 py-2 text-[12.5px] text-white">Try again</button></div>
          </div>
        )}
        {list.status === 'ok' && !parameters.length && <p className="m-0 text-[13.5px]">There are no readings with a product yet. Upload a CSV file first.</p>}
        {draft && (
          <form onSubmit={submit} noValidate aria-label="Readings to chart" className="chart-box rounded-[18px_8px] border border-line bg-card px-[18px] py-3.5">
            <div className="grid grid-cols-[repeat(auto-fit,minmax(min(170px,100%),1fr))] items-end gap-3">
              <label className="text-xs font-bold">Parameter
                <select className={CONTROL} value={draft.paramId} onChange={(e) => { const p = parameters.find((x) => x.param_id === Number(e.target.value)); choose({ ...defaultsFor(p), others: startOthers(parameters, p) }); }}>
                  {parameters.map((p) => <option key={p.param_id} value={p.param_id}>{dot(`${p.tag ?? 'Parameter'} (ID ${p.param_id})`, p.machine_id ? `machine ${p.machine_id}` : null)}</option>)}
                </select>
              </label>
              <label className="text-xs font-bold">Product
                <select className={CONTROL} value={draft.productId} onChange={(e) => choose(defaultsFor(parameter, e.target.value))}>
                  {streamsOf(parameter).map((s) => <option key={s.product_id} value={s.product_id}>{`${s.product_id} (${s.n_readings} readings)`}</option>)}
                </select>
              </label>
              <label className="text-xs font-bold">Start (UTC)
                <input type="datetime-local" step="1" className={CONTROL} value={draft.start} onChange={(e) => change({ start: e.target.value })} />
              </label>
              <label className="text-xs font-bold">End (UTC)
                <input type="datetime-local" step="1" className={CONTROL} value={draft.end} onChange={(e) => change({ end: e.target.value })} />
              </label>
              <label className="text-xs font-bold">Group size
                <input type="number" min="2" max="25" className={CONTROL} value={draft.size} onChange={(e) => change({ size: e.target.value })} />
              </label>
              <label className="text-xs font-bold">Rules
                <select className={CONTROL} value={draft.ruleSet} onChange={(e) => change({ ruleSet: e.target.value })}>
                  {RULE_SETS.map(([id, name]) => <option key={id} value={id}>{name}</option>)}
                </select>
              </label>
              {Object.entries(DESIGN_NAMES).map(([field, name]) => (
                <label key={field} className="text-xs font-bold">{name}
                  <input type="number" step="any" placeholder="your value" className={CONTROL} value={draft.design[field]} onChange={(e) => change({ design: { ...draft.design, [field]: e.target.value } })} />
                </label>
              ))}
              {othersOf(parameters, parameter).length > 0 && (
                <fieldset className="m-0 min-w-0 border-0 p-0 text-xs font-bold">
                  <legend className="p-0">Also use (charts of several measurements)</legend>
                  <div className="mt-1 flex flex-wrap gap-x-3.5 gap-y-1 text-[13px] font-normal">
                    {othersOf(parameters, parameter).map((id) => {
                      const p = parameters.find((x) => x.param_id === id);
                      return (
                        <label key={id} className="flex items-center gap-1.5">
                          <input type="checkbox" className="size-4 accent-[#2c2e2d]" checked={draft.others.includes(id)}
                            onChange={(e) => change({ others: e.target.checked ? [...draft.others, id] : draft.others.filter((x) => x !== id) })} />
                          {`${p.tag ?? 'Parameter'} (ID ${id})`}
                        </label>
                      );
                    })}
                  </div>
                </fieldset>
              )}
              <label className="text-xs font-bold">Baseline starts (UTC)
                <input type="datetime-local" step="1" className={CONTROL} value={draft.baselineFrom || draft.start} onChange={(e) => change({ baselineFrom: e.target.value })} />
              </label>
              <label className="text-xs font-bold">Baseline ends (UTC)
                <input type="datetime-local" step="1" className={CONTROL} value={draft.baselineTo} onChange={(e) => change({ baselineTo: e.target.value })} />
              </label>
              {[['n', 'Plan: sample size n'], ['c', 'Plan: accept number c'], ['lot_size', 'Plan: lot size (optional)']].map(([field, name]) => (
                <label key={field} className="text-xs font-bold">{name}
                  <input type="number" min="0" step="1" placeholder={field === 'lot_size' ? 'none' : 'your value'} className={CONTROL} value={draft.plan[field]}
                    onChange={(e) => change({ plan: { ...draft.plan, [field]: e.target.value } })} />
                </label>
              ))}
              <label className="flex items-center gap-1.5 self-center text-xs font-bold">
                <input type="checkbox" className="size-4 accent-[#2c2e2d]" checked={draft.widen} onChange={(e) => choose({ widen: e.target.checked })} />
                Wide limits when readings drift
              </label>
              <button type="submit" className="min-h-[40px] justify-self-start rounded-full border border-solid bg-solid px-5 text-[13px] text-white">Draw from readings</button>
            </div>
            {formError && <p role="alert" className="m-0 mt-2 text-[13px] font-semibold text-bad">{formError}</p>}
            <p className="m-0 mt-2 text-[12px] leading-snug text-mut">
              Every drawing uses your stored readings. These are previews with trial limits: they save nothing, and a point with no signal is not shown to be stable.
              The four EWMA and CUSUM boxes start with common textbook values (λ 0.2, L 3, k 0.5, h 5) that the developer chose, not the backend: change them to your own.
              The sampling plan boxes start with a common textbook example (n 50, c 1), or with the plan in the card values sheet; the baseline starts at your Start date and ends at 40 % of the time range until you change it.
              With more than {START_READINGS} readings, the dates start at about the latest {START_READINGS}: widen them if you need, but very long ranges can stop the browser.
              Under “Also use” only one other measurement is ticked to start: tick the ones that belong together.
              {limits ? ` The specification limits of the card values sheet are used for “Modified limits” and pre-control.` : ''}
            </p>
          </form>
        )}
        {applied && <p data-showing className="m-0 text-[13px] font-semibold">Showing: {dot(`${parameters.find((p) => p.param_id === applied.paramId)?.tag ?? 'Parameter'} (ID ${applied.paramId})`, `machine ${applied.machineId}`, `product ${applied.productId}`, `${prettyUtc(applied.from)} to ${prettyUtc(applied.to)}`)}</p>}
        <WatchChart applied={applied} parameter={parameter} onSaved={onWatched} />
        {applied && saved?.(applied)}
        {waiting > 0 && <p role="status" className="m-0 text-[13px] text-mut">Drawing {done.length} of {entries.length}…</p>}
      </div>

      {items.length > 0 && <Viewer items={items} groups={CHART_GROUPS} group="all" search={search} onSearch={onSearch} onTitle={title} noun="chart" backLabel="All charts" />}

      {notDrawn.length > 0 && !open && (
        <div className="chart-box rounded-[18px_8px] border border-line bg-card px-[18px] py-3.5">
          <h3 className="m-0 mb-2 text-sm font-bold">Not drawn for these readings ({notDrawn.length})</h3>
          <ul className="m-0 list-none p-0 text-[13px] leading-relaxed">
            {notDrawn.map((r) => <li key={r.entry.num} data-entry-not-drawn={r.entry.num} className="border-b border-line py-1.5 last:border-b-0"><b>{r.entry.name}</b> — {r.why}</li>)}
          </ul>
        </div>
      )}
    </section>
  );
}
