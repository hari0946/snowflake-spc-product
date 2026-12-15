// Bring in the React tools for callbacks, effects, remembered values, references and state.
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
// Bring in the box that summarises the card values sheet.
import InputsSummary from '../components/InputsFile.jsx';
// Bring in the notice box.
import Notice from '../components/Notice.jsx';
// Bring in the panel where the person picks the readings.
import ReadingsPanel from '../components/ReadingsPanel.jsx';
// Bring in the window for saving limits, with the names of the limits.
import SaveLimitsDialog, { LIMIT_NAMES, shown } from '../components/SaveLimitsDialog.jsx';
// Bring in the card that shows one result.
import StatCard from '../components/StatCard.jsx';
// Bring in the names of the result groups.
import { GROUP_NAME } from '../components/menu.js';
// Bring in the helper that sends requests to the backend.
import { request } from '../lib/api.js';
// Bring in the date and time helpers.
import { apiWindow, toInput, validateWindow } from '../lib/time.js';
// Bring in the list of result cards and the helper that works out the state of a card.
import { CARDS, cardState } from '../stats/cards.js';
// Bring in the forms for cards that need typed values.
import { FORMS } from '../stats/forms.js';
// Bring in the helpers that load and summarise the results.
import { summarise, useStats } from '../stats/useStats.js';
// Bring in the helpers for the card values sheet.
import { onSheetChange, rememberedFile, useInputCards } from '../stats/useInputCards.js';
// Bring in the helper that reads the sheet.
import { readInputs } from '../stats/inputsFile.js';

// The group size used at the start.
const DEFAULT_SIZE = 5;
// Helper that lists the products of a parameter that have a product id.
const selectable = (parameter) => (parameter?.products ?? []).filter((x) => x.product_id !== null);

/** The full range of one product of one parameter. */
// Start the function that builds the starting form values for a parameter.
function draftFor(parameter, productId, size) {
  // List its products.
  const list = selectable(parameter);
  // Choose the wanted product, or the first one.
  const product = list.find((x) => x.product_id === productId) ?? list[0];
  // Return the form values.
  return {
    // The parameter id.
    paramId: parameter?.param_id ?? null,
    // The product id.
    productId: product?.product_id ?? null,
    // The start, from the first reading.
    start: product ? toInput(product.first_at) : '',
    // The end, from the last reading.
    end: product ? toInput(product.last_at, { roundUp: true }) : '',
    // The group size as text.
    size: String(size),
  };
}

// Start the function that turns the form into a request for results.
function selectionFor(parameter, draft) {
  // Find the chosen product.
  const product = selectable(parameter).find((x) => x.product_id === draft.productId);
  // If there is none, there is no request.
  if (!product) return null;
  // Return the request.
  return {
    // The parameter, machine and product.
    paramId: parameter.param_id, machineId: parameter.machine_id, productId: product.product_id,
    // The number of products, the group size, the dates and the typed limits.
    productCount: parameter.products.length, size: Number(draft.size), ...apiWindow(draft.start, draft.end), ...typedLimits(draft),
  };
}

// The names of the limits and target that can be typed.
const LIMITS = ['lsl', 'usl', 'target', 'resolution'];       // the last one comes only from the card values sheet
/** The limits that were typed, as numbers; empty boxes are left out, so that the stored limits (if any) are used. */
// Start the function that reads the typed limits as numbers.
function typedLimits(draft) {
  // Keep only the limits that were typed and turn them into numbers.
  return Object.fromEntries(LIMITS.filter((k) => String(draft[k] ?? '').trim() !== '').map((k) => [k, Number(draft[k])]));
}

// Start the function that checks the typed limits.
function limitsProblem(draft) {
  // Read the typed limits.
  const typed = typedLimits(draft);
  // If any is not a number, return an error message.
  if (Object.values(typed).some((x) => !Number.isFinite(x))) return 'The limits and the target must be numbers.';
  // If the lower limit is not below the upper limit, return an error message.
  if (typed.lsl !== undefined && typed.usl !== undefined && !(typed.lsl < typed.usl)) return 'The lower limit must be below the upper limit.';
  // Otherwise there is no problem.
  return null;
}

// Start the function that loads the list of parameters.
function useCatalog() {
  // Remember the loading state.
  const [state, setState] = useState({ status: 'loading' });
  // Remember how many times "Try again" was pressed.
  const [attempt, setAttempt] = useState(0);
  // Run this when the page opens or "Try again" is pressed.
  useEffect(() => {
    // Make a switch that can cancel the request.
    const ctrl = new AbortController();
    // Show that the list is loading.
    setState({ status: 'loading' });
    // Ask the backend for the parameters.
    request('/api/v1/parameters', { signal: ctrl.signal })
      // When they arrive, keep them.
      .then((json) => setState({ status: 'ok', parameters: json.data }))
      // If the request fails (but was not cancelled), keep the error.
      .catch((error) => { if (error.name !== 'AbortError') setState({ status: 'error', error }); });
    // When the page goes away, cancel the request.
    return () => ctrl.abort();
  // Run again when "Try again" is pressed.
  }, [attempt]);
  // Return the state and a function that presses "Try again".
  return [state, useCallback(() => setAttempt((n) => n + 1), [])];
}

// Start a helper that makes a "Try again" button.
const retryButton = (onClick) => (
  // The button, which runs the function given to it.
  <button type="button" onClick={onClick} className="min-h-[40px] rounded-full border border-solid bg-solid px-5 text-[13px] text-white">Try again</button>
);

// Export Statistics, the page that shows the result cards.
export default function Statistics({ group, search, onSearch, onUpload }) {
  // Load the list of parameters.
  const [catalog, reloadCatalog] = useCatalog();
  // Take the parameters once loaded.
  const parameters = useMemo(() => (catalog.status === 'ok' ? catalog.parameters : []), [catalog]);
  // Remember the form values being edited.
  const [draft, setDraft] = useState(null);
  // Remember the values that were sent to get results.
  const [applied, setApplied] = useState(null);
  // Remember the form error.
  const [formError, setFormError] = useState(null);
  // Remember how many times the results were asked again.
  const [attempt, setAttempt] = useState(0);
  // Remember the card values sheet from the Upload page.
  const [inputs, setInputs] = useState(rememberedFile);     // the card values sheet added on Upload CSV, remembered by this browser
  // Update the sheet when it changes.
  useEffect(() => onSheetChange(() => setInputs(rememberedFile())), []);
  // Remember whether the Save limits window is open.
  const [saving, setSaving] = useState(false);              // the Save limits window
  // Remember the message shown after limits were saved.
  const [saved, setSaved] = useState(null);                 // {paramId, text} after a save
  // Helper that closes the Save limits window.
  const closeSaving = useCallback(() => setSaving(false), []);

  // Limits written in the inputs file belong to the parameter that was on screen when it was loaded: they come back only for that parameter.
  // Start the helper that adds limits from the sheet to the form values.
  const fileLimits = useCallback((next) => {
    // If there is no sheet, change nothing.
    if (!inputs) return next;
    // Read the sheet.
    const read = readInputs(inputs.text, { parameters, draft: next });
    // Find which parameter the limits belong to.
    const owner = read.namesOwner ? read.limitsFor : inputs.paramId;
    // If the limits are for the chosen parameter, add them.
    return read.limits && owner === next.paramId ? { ...next, ...read.limits } : next;
  // Recreate the helper only when the sheet or parameters change.
  }, [inputs, parameters]);

  // Start the helper that sends the form values to be drawn.
  const apply = useCallback((parameter, next) => {
    // Keep the form values.
    setDraft(next);
    // Clear the form error.
    setFormError(null);
    // Build the request and keep it.
    setApplied(selectionFor(parameter, next));
  // Recreate it only once.
  }, []);

  // First load: the first parameter that has readings, over its full range.
  // Run this when the parameters are loaded.
  useEffect(() => {
    // If there are no parameters, do nothing.
    if (!parameters.length) return;
    // Choose the first parameter that has readings with a product.
    const first = parameters.find((p) => selectable(p).length) ?? parameters[0];
    // Fill the form with it and ask for the results.
    apply(first, fileLimits(draftFor(first, null, DEFAULT_SIZE)));
  // Run only for the first load.
  }, [parameters, apply]);       // eslint-disable-line react-hooks/exhaustive-deps  (first load only)

  // Find the parameter being edited.
  const parameter = parameters.find((p) => p.param_id === draft?.paramId);
  // A sheet chosen or removed while this page is already loaded: its specification limits replace those of the earlier sheet.
  // Make a key that changes whenever a new sheet is added.
  const sheetKey = inputs ? `${inputs.stamp}|${inputs.paramId ?? ''}` : '';
  // Remember the last key seen.
  const seenSheet = useRef(sheetKey);
  // Run this when the sheet key changes.
  useEffect(() => {
    // If the key did not change, do nothing.
    if (seenSheet.current === sheetKey) return;
    // Remember the new key.
    seenSheet.current = sheetKey;
    // Ask for the results again with the new limits from the sheet.
    if (draft && parameter) apply(parameter, fileLimits({ ...draft, lsl: '', usl: '', target: '', resolution: '' }));
  // Run again when these values change.
  }, [sheetKey, draft, parameter, apply, fileLimits]);
  // Find the chosen product.
  const product = selectable(parameter).find((x) => x.product_id === draft?.productId) ?? null;
  // Load the results.
  const results = useStats(applied, attempt);
  // The input cards are calculated by the same "Show results": from the remembered file, and from the selection alone where that is enough.
  // Find the parameter whose results are shown.
  const chosen = parameters.find((p) => p.param_id === applied?.paramId);
  // Run the cards that use typed values from the sheet.
  const run = useInputCards(inputs, applied ? `${JSON.stringify(applied)}|${attempt}` : null, { parameters, draft, machine: chosen?.machine_id });
  // Summarise the results.
  const summary = summarise(results);
  // Work out whether the form differs from the shown results.
  const dirty = Boolean(applied && draft && parameter && JSON.stringify(applied) !== JSON.stringify(selectionFor(parameter, draft)));

  // Start the function that runs when the person presses the button.
  const submit = () => {
    // If there is no product, do nothing.
    if (!product) return;
    // Read the group size.
    const size = Number(draft.size);
    // Work out the first and last dates allowed.
    const bounds = { min: toInput(product.first_at), max: toInput(product.last_at, { roundUp: true }) };
    // Check the dates and get an error if something is wrong.
    const problem = validateWindow(draft.start, draft.end, bounds)
      // Also check the group size.
      ?? (Number.isInteger(size) && size >= 2 && size <= 25 ? null : 'Group size must be a whole number from 2 to 25.')
      // Also check the typed limits.
      ?? limitsProblem(draft);
    // Show the error or clear it.
    setFormError(problem);
    // If there is an error, stop.
    if (problem) return;
    // Build the request.
    const next = selectionFor(parameter, draft);
    // If it is the same as before, ask again.
    if (JSON.stringify(next) === JSON.stringify(applied)) setAttempt((n) => n + 1);
    // Otherwise show the new request.
    else setApplied(next);
  };

  // Take the search text in lower case.
  const term = search.trim().toLowerCase();
  // A card with an input form shows what was calculated from the typed values; it does not depend on the chosen readings.
  // Start the helper that works out what each card shows.
  const stateOf = (card) => {
    // a card the readings can answer keeps that answer unless the sheet gives it its own values (Dixon's shorter range)
    // If the card does not use a typed form, take its state from the results.
    if (!FORMS[card.name] || (card.from && !run.cards[card.name])) return cardState(card, results, applied);
    // Helper that builds how a typed value is shown.
    const shownValue = (result) => ({ kind: 'value', value: result.value, note: [result.note, result.source].filter(Boolean).join(' · '), typed: true });
    // Take the entry of the card.
    const entry = run.cards[card.name];
    // If it is loading, show that.
    if (entry?.status === 'loading') return { kind: 'loading' };
    // If it worked, show the value.
    if (entry?.status === 'ok') return shownValue(entry.result);
    // If there was a problem, show the reason.
    if (entry?.status === 'problem') return { kind: 'none', reason: entry.text };
    // Otherwise say which values are needed.
    return { kind: 'none', reason: `${card.needs ?? 'Needs values that you give.'} Write them in the card values sheet on Upload CSV.` };
  };
  // Build the list of cards with their states.
  const states = CARDS.map((card) => ({ card, state: stateOf(card) }));
  // Keep the cards in the group that match the search.
  const visible = states.filter(({ card, state }) => (group === 'all' || card.g === group)
    // Match the card name or value with the search text.
    && `${card.name} ${state.value ?? ''}`.toLowerCase().includes(term));
  // List the groups that have visible cards.
  const groups = [...new Set(visible.map((x) => x.card.g))];
  // Decide whether to show the cards.
  const showCards = catalog.status === 'ok' && applied && !summary.failed && !summary.empty;

  // Return the page.
  return (
    // Start a group without an extra wrapper.
    <>
      {/* While loading, show a notice. */}
      {catalog.status === 'loading' && <Notice title="Loading parameters">Asking the server which readings are available.</Notice>}
      {/* If loading failed, show an error notice with a button. */}
      {catalog.status === 'error' && (
        // The error notice and its text.
        <Notice tone="error" title="The list of parameters could not be loaded" action={retryButton(reloadCatalog)}>{catalog.error.detail}</Notice>
      )}
      {/* If there are no parameters, tell the person. */}
      {catalog.status === 'ok' && !parameters.length && <Notice title="No parameters yet">Add a parameter and upload readings, then reload this page.</Notice>}

      {/* When the form values exist, show the panel to pick readings. */}
      {catalog.status === 'ok' && draft && (
        // Give the panel the parameters, form values, product, error and results.
        <ReadingsPanel parameters={parameters} draft={draft} product={product} error={formError} dirty={dirty} meta={summary.meta} progress={summary.failed || summary.empty ? null : summary}
          // When the parameter changes, load its values.
          onParameter={(id) => { const p = parameters.find((x) => x.param_id === id); apply(p, fileLimits(draftFor(p, null, draft.size))); }}
          // When the product changes, load its values.
          onProduct={(productId) => apply(parameter, fileLimits(draftFor(parameter, productId, draft.size)))}
          // When a box changes, keep the new value.
          onChange={(patch) => { setDraft((d) => ({ ...d, ...patch })); setFormError(null); }}
          // Offer the Save limits window and show the saved message.
          onSaveLimits={parameter ? () => setSaving(true) : undefined} saved={saved?.paramId === draft.paramId ? saved.text : null}
          // Run the results when the button is pressed.
          onApply={submit} />
      )}

      {/* Show the summary of the card values sheet. */}
      {catalog.status === 'ok' && draft && <InputsSummary file={inputs} summary={run.summary} onUpload={onUpload} />}

      {/* If no readings can be used, tell the person. */}
      {catalog.status === 'ok' && draft && !applied && <Notice title="No readings">Choose a parameter that has readings with a product.</Notice>}
      {/* If the results failed, show an error notice. */}
      {applied && summary.failed && (
        // The error notice and its text.
        <Notice tone="error" title="The results could not be loaded" action={retryButton(() => setAttempt((n) => n + 1))}>{summary.failed.detail}</Notice>
      )}
      {/* If the time window has no readings, tell the person. */}
      {applied && !summary.failed && summary.empty && <Notice title="No readings in this time window">Choose an earlier start or a later end, then press Show results.</Notice>}

      {/* If cards can be shown, show the search row. */}
      {showCards && (
        // The row holding the note and the search box.
        <div className="flex flex-wrap items-center justify-between gap-2.5">
          {/* A note that a dash means there is no single number. */}
          <p className="m-0 text-[12px] text-mut">A dash means there is no single number. The line under it says why.</p>
          {/* The search box. */}
          <input type="search" value={search} onChange={(e) => onSearch(e.target.value)} placeholder="Find a result" aria-label="Search"
            // Style the search box.
            className="w-[240px] max-w-full rounded-[10px] border border-line bg-card px-3 py-[9px] text-[13px] text-fg" />
        </div>
      )}

      {/* If cards can be shown, show the grid of cards. */}
      {showCards && (
        // The grid.
        <div className="grid grid-cols-[repeat(auto-fill,minmax(min(180px,100%),1fr))] gap-3">
          {/* Go through the groups. */}
          {groups.map((g) => {
            // Take the cards of the group.
            const inGroup = visible.filter((x) => x.card.g === g);
            // Return the group.
            return (
              // The section of the group.
              <section key={g} className="contents" aria-label={GROUP_NAME[g]}>
                {/* The group heading row. */}
                <div className="col-span-full flex items-baseline gap-2.5 border-b-2 border-line pt-2 pb-1.5">
                  {/* The group name. */}
                  <h2 className="m-0 text-[17px] font-bold">{GROUP_NAME[g]}</h2>
                  {/* The number of results in the group. */}
                  <span className="text-xs text-mut">{inGroup.length} result{inGroup.length > 1 ? 's' : ''}</span>
                </div>
                {/* Show a card for each result. */}
                {inGroup.map(({ card, state }, i) => <StatCard key={card.name} card={card} state={state} index={i} />)}
              </section>
            );
          })}
          {/* If nothing matches, show a message. */}
          {!visible.length && <div className="col-span-full rounded-[14px] border border-dashed border-line p-[30px] text-center text-mut">Nothing matches. Clear the search.</div>}
        </div>
      )}
      {/* If the Save limits window is open, show it. */}
      {saving && parameter && (
        // Show the window with the parameter, typed values and close button.
        <SaveLimitsDialog key={parameter.param_id} parameter={parameter} typed={draft} onClose={closeSaving}
          // When the limits are saved, run this.
          onSaved={(limits) => {
            // Close the window.
            setSaving(false);
            // Show a message with the limits that are now stored.
            setSaved({ paramId: parameter.param_id, text: `Saved. Stored now: ${LIMIT_NAMES.map(([k, name]) => `${name} ${shown(limits[k])}`).join(' · ')}.` });
            // Clear the typed limits because the stored limits are used now.
            const next = { ...draft, lsl: '', usl: '', target: '' };            // the results now come from the stored limits
            // Keep the new form values.
            setDraft(next);
            // Clear the form error.
            setFormError(null);
            // If there is a product, ask for the results again.
            if (product) setApplied(selectionFor(parameter, next));
            // Ask for the results again.
            setAttempt((n) => n + 1);
          // End of the saved handler and the window.
          }} />
      )}
    </>
  );
}
