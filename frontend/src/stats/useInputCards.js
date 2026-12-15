// The input cards that are calculated with "Show results" (and when the page opens): every card filled in the remembered inputs file, and every card
// that needs nothing beyond the selection on screen. A card that needs a value nobody gave is NOT calculated: nothing is made up. Nothing is saved.
// Bring in the React tools for effects, references and state.
import { useEffect, useRef, useState } from 'react';
// Bring in the forms.
import { FORMS } from './forms.js';
// Bring in the helper that reads the card values sheet.
import { readInputs } from './inputsFile.js';
// Bring in the helpers that run a form and fill its starting values.
import { calculate, startValues } from './runForm.js';

// The number of cards calculated at the same time.
const CONCURRENCY = 3;
// The name under which the sheet is kept in the browser.
const STORE = 'ordyn.inputsFile';
// A place to keep the sheet when the browser refuses to store it.
let onlyInMemory = null;                                   // used when the browser refuses storage

/** Cards whose needed boxes are all filled by the selection on screen. */
// Export the list of cards that can be calculated automatically from the page.
export const AUTOMATIC = Object.keys(FORMS).filter((n) => FORMS[n].fields.some((x) => x.init) && FORMS[n].fields.every((x) => x.init || !x.required));

/** The remembered inputs file of THIS browser: {name, text, paramId} or null. A convenience only; the page works without it. */
// Export rememberedFile, which gives the remembered sheet.
export function rememberedFile() {
  // Try to read it from the browser, or use the copy in memory.
  try { const v = JSON.parse(localStorage.getItem(STORE)); return v && typeof v.text === 'string' ? v : onlyInMemory; } catch { return onlyInMemory; }
}
// A list of functions to call when the sheet changes.
const listeners = new Set();
/** Called whenever the sheet is chosen or removed: Statistics stays on the page (only hidden) while the Upload page changes it. */
// Export onSheetChange, which adds a function to that list.
export function onSheetChange(listener) {
  // Add the function.
  listeners.add(listener);
  // Return a function that removes it again.
  return () => listeners.delete(listener);
}
// Export rememberFile, which keeps or forgets the sheet.
export function rememberFile(file) {
  // Clear the copy in memory.
  onlyInMemory = null;
  // Try to store the sheet, or remove it; keep it in memory if the browser refuses.
  try { if (file) localStorage.setItem(STORE, JSON.stringify(file)); else localStorage.removeItem(STORE); } catch { onlyInMemory = file; /* kept until the page is closed */ }
  // Tell everyone listening that the sheet changed.
  listeners.forEach((listener) => listener());
}

/** What to calculate: the file's cards, then the automatic cards it does not mention. */
// Export plan, which decides which cards to calculate.
export function plan(file, context) {
  // Read the sheet, if there is one.
  const read = file ? readInputs(file.text, context) : null;
  // Use it only if it has no error.
  const usable = read && !read.error ? read : null;
  // Take the cards of the sheet and mark them as from the sheet.
  const fromFile = (usable?.cards ?? []).map((c) => ({ ...c, source: 'From your inputs file' }));
  // List the names of cards that are taken by the sheet.
  const taken = new Set([...fromFile.map((c) => c.name), ...(usable?.problems ?? []).map((p) => p.card)]);
  // Add the automatic cards that the sheet does not take.
  const automatic = AUTOMATIC.filter((n) => !taken.has(n)).map((name) => ({ name, typed: startValues(FORMS[name], context), source: 'Calculated for the parameter and time range on screen' }));
  // Copy the problems found in the sheet.
  const problems = [...(usable?.problems ?? [])];
  // If limits were found but the sheet does not say which parameter they belong to, add a problem.
  if (usable && Object.keys(usable.limits).length && !usable.namesOwner && !file.paramId) {
    // Add the message that explains how to fix it.
    problems.push({ card: 'Specification limits', text: 'not used: the sheet does not say which parameter they are for. Fill the row “Specification limits, parameter”.' });
  }
  // Return the plan: error, tasks, number of cards from the sheet, problems and blank rows.
  return { error: read?.error ?? null, tasks: [...fromFile, ...automatic], inFile: fromFile.length, problems, blank: usable?.blank ?? null };
}

/**
 * Runs the plan whenever `runKey` or the file changes. `context` must describe the selection of that run.
 * Returns {cards: {name: {status: 'loading' | 'ok' | 'problem', typed, result, text}}, summary}.
 */
// Export useInputCards, which calculates the cards of the sheet.
export function useInputCards(file, runKey, context) {
  // Make a key from the run and the sheet.
  const key = runKey ? `${runKey}|${file ? `${file.name}|${file.stamp}` : ''}` : null;
  // Remember the cards and the summary.
  const [state, setState] = useState({ key: null, cards: {}, summary: null });
  // Keep the latest context in a reference.
  const latest = useRef(context);
  // Update it.
  latest.current = context;

  // Run this when the key changes.
  useEffect(() => {
    // If there is no key, do nothing.
    if (!key) return undefined;
    // Make a switch that can cancel the work.
    const ctrl = new AbortController();
    // Work out what to calculate.
    const todo = plan(file, latest.current);
    // List the names of the cards that come from the sheet.
    const names = new Set(todo.tasks.slice(0, todo.inFile).map((t) => t.name));
    // Copy the problems.
    const problems = [...todo.problems];
    // Count the cards finished.
    let done = 0;
    // Count the cards calculated.
    let calculated = 0;
    // Helper that builds the summary of the work.
    const summary = () => (file ? { file: file.name, error: todo.error, asked: todo.inFile, done, calculated, blank: todo.blank, problems: [...problems], running: done < todo.inFile } : null);
    // Show every card as "loading".
    setState({ key, cards: Object.fromEntries(todo.tasks.map((t) => [t.name, { status: 'loading' }])), summary: summary() });
    // Make a queue of the cards to calculate.
    const queue = [...todo.tasks];
    // Start a worker that takes cards from the queue one at a time.
    const worker = async () => {
      // Keep working while cards remain and the work was not cancelled.
      while (queue.length && !ctrl.signal.aborted) {
        // Take the next card.
        const task = queue.shift();
        // Make a place for the result.
        let entry;
        // Try to calculate the card.
        try {
          // Calculate it and keep the result or the problem.
          const out = await calculate(task.name, task.typed, ctrl.signal);
          // Save a "problem" or an "ok" entry.
          entry = out.problem ? { status: 'problem', typed: task.typed, text: out.problem } : { status: 'ok', typed: task.typed, result: { ...out.result, source: task.source } };
        // If calculating failed, handle the error.
        } catch (error) {
          // If it was cancelled on purpose, stop.
          if (error.name === 'AbortError') return;
          // Otherwise save a problem for the card.
          entry = { status: 'problem', typed: task.typed, text: 'This result could not be read.' };
        }
        // If the card comes from the sheet, count it.
        if (names.has(task.name)) {
          // Count it as done.
          done += 1;
          // Count it as calculated, or add its problem.
          if (entry.status === 'ok') calculated += 1; else problems.push({ card: task.name, text: entry.text });
        }
        // Save the entry and the summary, unless the work was cancelled.
        if (!ctrl.signal.aborted) setState((s) => (s.key === key ? { key, cards: { ...s.cards, [task.name]: entry }, summary: summary() } : s));
      }
    };
    // Start the workers, as many as are allowed at the same time.
    for (let i = 0; i < CONCURRENCY; i += 1) worker();
    // When the effect is cleaned up, cancel the work.
    return () => ctrl.abort();
  // Run again when the key changes.
  }, [key]);       // eslint-disable-line react-hooks/exhaustive-deps  (key holds the run and the file)

  // Return the state, or an empty state if it belongs to an earlier run.
  return state.key === key ? state : { key, cards: {}, summary: null };       // results of an earlier run are never shown for a new one
}
