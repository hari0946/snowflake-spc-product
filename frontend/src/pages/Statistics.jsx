import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import InputsSummary from '../components/InputsFile.jsx';
import Notice from '../components/Notice.jsx';
import ReadingsPanel from '../components/ReadingsPanel.jsx';
import SaveLimitsDialog, { LIMIT_NAMES, shown } from '../components/SaveLimitsDialog.jsx';
import StatCard from '../components/StatCard.jsx';
import { GROUP_NAME } from '../components/menu.js';
import { request } from '../lib/api.js';
import { apiWindow, toInput, validateWindow } from '../lib/time.js';
import { CARDS, cardState } from '../stats/cards.js';
import { FORMS } from '../stats/forms.js';
import { summarise, useStats } from '../stats/useStats.js';
import { onSheetChange, rememberedFile, useInputCards } from '../stats/useInputCards.js';
import { readInputs } from '../stats/inputsFile.js';

const DEFAULT_SIZE = 5;
const selectable = (parameter) => (parameter?.products ?? []).filter((x) => x.product_id !== null);

/** The full range of one product of one parameter. */
function draftFor(parameter, productId, size) {
  const list = selectable(parameter);
  const product = list.find((x) => x.product_id === productId) ?? list[0];
  return {
    paramId: parameter?.param_id ?? null,
    productId: product?.product_id ?? null,
    start: product ? toInput(product.first_at) : '',
    end: product ? toInput(product.last_at, { roundUp: true }) : '',
    size: String(size),
  };
}

function selectionFor(parameter, draft) {
  const product = selectable(parameter).find((x) => x.product_id === draft.productId);
  if (!product) return null;
  return {
    paramId: parameter.param_id, machineId: parameter.machine_id, productId: product.product_id,
    productCount: parameter.products.length, size: Number(draft.size), ...apiWindow(draft.start, draft.end), ...typedLimits(draft),
  };
}

const LIMITS = ['lsl', 'usl', 'target', 'resolution'];       // the last one comes only from the card values sheet
/** The limits that were typed, as numbers; empty boxes are left out, so that the stored limits (if any) are used. */
function typedLimits(draft) {
  return Object.fromEntries(LIMITS.filter((k) => String(draft[k] ?? '').trim() !== '').map((k) => [k, Number(draft[k])]));
}

function limitsProblem(draft) {
  const typed = typedLimits(draft);
  if (Object.values(typed).some((x) => !Number.isFinite(x))) return 'The limits and the target must be numbers.';
  if (typed.lsl !== undefined && typed.usl !== undefined && !(typed.lsl < typed.usl)) return 'The lower limit must be below the upper limit.';
  return null;
}

function useCatalog() {
  const [state, setState] = useState({ status: 'loading' });
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const ctrl = new AbortController();
    setState({ status: 'loading' });
    request('/api/v1/parameters', { signal: ctrl.signal })
      .then((json) => setState({ status: 'ok', parameters: json.data }))
      .catch((error) => { if (error.name !== 'AbortError') setState({ status: 'error', error }); });
    return () => ctrl.abort();
  }, [attempt]);
  return [state, useCallback(() => setAttempt((n) => n + 1), [])];
}

const retryButton = (onClick) => (
  <button type="button" onClick={onClick} className="min-h-[40px] rounded-full border border-solid bg-solid px-5 text-[13px] text-white">Try again</button>
);

export default function Statistics({ group, search, onSearch, onUpload }) {
  const [catalog, reloadCatalog] = useCatalog();
  const parameters = useMemo(() => (catalog.status === 'ok' ? catalog.parameters : []), [catalog]);
  const [draft, setDraft] = useState(null);
  const [applied, setApplied] = useState(null);
  const [formError, setFormError] = useState(null);
  const [attempt, setAttempt] = useState(0);
  const [inputs, setInputs] = useState(rememberedFile);     // the card values sheet added on Upload CSV, remembered by this browser
  useEffect(() => onSheetChange(() => setInputs(rememberedFile())), []);
  const [saving, setSaving] = useState(false);              // the Save limits window
  const [saved, setSaved] = useState(null);                 // {paramId, text} after a save
  const closeSaving = useCallback(() => setSaving(false), []);

  // Limits written in the inputs file belong to the parameter that was on screen when it was loaded: they come back only for that parameter.
  const fileLimits = useCallback((next) => {
    if (!inputs) return next;
    const read = readInputs(inputs.text, { parameters, draft: next });
    const owner = read.namesOwner ? read.limitsFor : inputs.paramId;
    return read.limits && owner === next.paramId ? { ...next, ...read.limits } : next;
  }, [inputs, parameters]);

  const apply = useCallback((parameter, next) => {
    setDraft(next);
    setFormError(null);
    setApplied(selectionFor(parameter, next));
  }, []);

  // First load: the first parameter that has readings, over its full range.
  useEffect(() => {
    if (!parameters.length) return;
    const first = parameters.find((p) => selectable(p).length) ?? parameters[0];
    apply(first, fileLimits(draftFor(first, null, DEFAULT_SIZE)));
  }, [parameters, apply]);       // eslint-disable-line react-hooks/exhaustive-deps  (first load only)

  const parameter = parameters.find((p) => p.param_id === draft?.paramId);
  // A sheet chosen or removed while this page is already loaded: its specification limits replace those of the earlier sheet.
  const sheetKey = inputs ? `${inputs.stamp}|${inputs.paramId ?? ''}` : '';
  const seenSheet = useRef(sheetKey);
  useEffect(() => {
    if (seenSheet.current === sheetKey) return;
    seenSheet.current = sheetKey;
    if (draft && parameter) apply(parameter, fileLimits({ ...draft, lsl: '', usl: '', target: '', resolution: '' }));
  }, [sheetKey, draft, parameter, apply, fileLimits]);
  const product = selectable(parameter).find((x) => x.product_id === draft?.productId) ?? null;
  const results = useStats(applied, attempt);
  // The input cards are calculated by the same "Show results": from the remembered file, and from the selection alone where that is enough.
  const chosen = parameters.find((p) => p.param_id === applied?.paramId);
  const run = useInputCards(inputs, applied ? `${JSON.stringify(applied)}|${attempt}` : null, { parameters, draft, machine: chosen?.machine_id });
  const summary = summarise(results);
  const dirty = Boolean(applied && draft && parameter && JSON.stringify(applied) !== JSON.stringify(selectionFor(parameter, draft)));

  const submit = () => {
    if (!product) return;
    const size = Number(draft.size);
    const bounds = { min: toInput(product.first_at), max: toInput(product.last_at, { roundUp: true }) };
    const problem = validateWindow(draft.start, draft.end, bounds)
      ?? (Number.isInteger(size) && size >= 2 && size <= 25 ? null : 'Group size must be a whole number from 2 to 25.')
      ?? limitsProblem(draft);
    setFormError(problem);
    if (problem) return;
    const next = selectionFor(parameter, draft);
    if (JSON.stringify(next) === JSON.stringify(applied)) setAttempt((n) => n + 1);
    else setApplied(next);
  };

  const term = search.trim().toLowerCase();
  // A card with an input form shows what was calculated from the typed values; it does not depend on the chosen readings.
  const stateOf = (card) => {
    // a card the readings can answer keeps that answer unless the sheet gives it its own values (Dixon's shorter range)
    if (!FORMS[card.name] || (card.from && !run.cards[card.name])) return cardState(card, results, applied);
    const shownValue = (result) => ({ kind: 'value', value: result.value, note: [result.note, result.source].filter(Boolean).join(' · '), typed: true });
    const entry = run.cards[card.name];
    if (entry?.status === 'loading') return { kind: 'loading' };
    if (entry?.status === 'ok') return shownValue(entry.result);
    if (entry?.status === 'problem') return { kind: 'none', reason: entry.text };
    return { kind: 'none', reason: `${card.needs ?? 'Needs values that you give.'} Write them in the card values sheet on Upload CSV.` };
  };
  const states = CARDS.map((card) => ({ card, state: stateOf(card) }));
  const visible = states.filter(({ card, state }) => (group === 'all' || card.g === group)
    && `${card.name} ${state.value ?? ''}`.toLowerCase().includes(term));
  const groups = [...new Set(visible.map((x) => x.card.g))];
  const showCards = catalog.status === 'ok' && applied && !summary.failed && !summary.empty;

  return (
    <>
      {catalog.status === 'loading' && <Notice title="Loading parameters">Asking the server which readings are available.</Notice>}
      {catalog.status === 'error' && (
        <Notice tone="error" title="The list of parameters could not be loaded" action={retryButton(reloadCatalog)}>{catalog.error.detail}</Notice>
      )}
      {catalog.status === 'ok' && !parameters.length && <Notice title="No parameters yet">Add a parameter and upload readings, then reload this page.</Notice>}

      {catalog.status === 'ok' && draft && (
        <ReadingsPanel parameters={parameters} draft={draft} product={product} error={formError} dirty={dirty} meta={summary.meta} progress={summary.failed || summary.empty ? null : summary}
          onParameter={(id) => { const p = parameters.find((x) => x.param_id === id); apply(p, fileLimits(draftFor(p, null, draft.size))); }}
          onProduct={(productId) => apply(parameter, fileLimits(draftFor(parameter, productId, draft.size)))}
          onChange={(patch) => { setDraft((d) => ({ ...d, ...patch })); setFormError(null); }}
          onSaveLimits={parameter ? () => setSaving(true) : undefined} saved={saved?.paramId === draft.paramId ? saved.text : null}
          onApply={submit} />
      )}

      {catalog.status === 'ok' && draft && <InputsSummary file={inputs} summary={run.summary} onUpload={onUpload} />}

      {catalog.status === 'ok' && draft && !applied && <Notice title="No readings">Choose a parameter that has readings with a product.</Notice>}
      {applied && summary.failed && (
        <Notice tone="error" title="The results could not be loaded" action={retryButton(() => setAttempt((n) => n + 1))}>{summary.failed.detail}</Notice>
      )}
      {applied && !summary.failed && summary.empty && <Notice title="No readings in this time window">Choose an earlier start or a later end, then press Show results.</Notice>}

      {showCards && (
        <div className="flex flex-wrap items-center justify-between gap-2.5">
          <p className="m-0 text-[12px] text-mut">A dash means there is no single number. The line under it says why.</p>
          <input type="search" value={search} onChange={(e) => onSearch(e.target.value)} placeholder="Find a result" aria-label="Search"
            className="w-[240px] max-w-full rounded-[10px] border border-line bg-card px-3 py-[9px] text-[13px] text-fg" />
        </div>
      )}

      {showCards && (
        <div className="grid grid-cols-[repeat(auto-fill,minmax(min(180px,100%),1fr))] gap-3">
          {groups.map((g) => {
            const inGroup = visible.filter((x) => x.card.g === g);
            return (
              <section key={g} className="contents" aria-label={GROUP_NAME[g]}>
                <div className="col-span-full flex items-baseline gap-2.5 border-b-2 border-line pt-2 pb-1.5">
                  <h2 className="m-0 text-[17px] font-bold">{GROUP_NAME[g]}</h2>
                  <span className="text-xs text-mut">{inGroup.length} result{inGroup.length > 1 ? 's' : ''}</span>
                </div>
                {inGroup.map(({ card, state }, i) => <StatCard key={card.name} card={card} state={state} index={i} />)}
              </section>
            );
          })}
          {!visible.length && <div className="col-span-full rounded-[14px] border border-dashed border-line p-[30px] text-center text-mut">Nothing matches. Clear the search.</div>}
        </div>
      )}
      {saving && parameter && (
        <SaveLimitsDialog key={parameter.param_id} parameter={parameter} typed={draft} onClose={closeSaving}
          onSaved={(limits) => {
            setSaving(false);
            setSaved({ paramId: parameter.param_id, text: `Saved. Stored now: ${LIMIT_NAMES.map(([k, name]) => `${name} ${shown(limits[k])}`).join(' · ')}.` });
            const next = { ...draft, lsl: '', usl: '', target: '' };            // the results now come from the stored limits
            setDraft(next);
            setFormError(null);
            if (product) setApplied(selectionFor(parameter, next));
            setAttempt((n) => n + 1);
          }} />
      )}
    </>
  );
}
