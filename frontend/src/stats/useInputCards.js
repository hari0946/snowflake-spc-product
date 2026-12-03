// The input cards that are calculated with "Show results" (and when the page opens): every card filled in the remembered inputs file, and every card
// that needs nothing beyond the selection on screen. A card that needs a value nobody gave is NOT calculated: nothing is made up. Nothing is saved.
import { useEffect, useRef, useState } from 'react';
import { FORMS } from './forms.js';
import { readInputs } from './inputsFile.js';
import { calculate, startValues } from './runForm.js';

const CONCURRENCY = 3;
const STORE = 'ordyn.inputsFile';
let onlyInMemory = null;                                   // used when the browser refuses storage

/** Cards whose needed boxes are all filled by the selection on screen. */
export const AUTOMATIC = Object.keys(FORMS).filter((n) => FORMS[n].fields.some((x) => x.init) && FORMS[n].fields.every((x) => x.init || !x.required));

/** The remembered inputs file of THIS browser: {name, text, paramId} or null. A convenience only; the page works without it. */
export function rememberedFile() {
  try { const v = JSON.parse(localStorage.getItem(STORE)); return v && typeof v.text === 'string' ? v : onlyInMemory; } catch { return onlyInMemory; }
}
const listeners = new Set();
/** Called whenever the sheet is chosen or removed: Statistics stays on the page (only hidden) while the Upload page changes it. */
export function onSheetChange(listener) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}
export function rememberFile(file) {
  onlyInMemory = null;
  try { if (file) localStorage.setItem(STORE, JSON.stringify(file)); else localStorage.removeItem(STORE); } catch { onlyInMemory = file; /* kept until the page is closed */ }
  listeners.forEach((listener) => listener());
}

/** What to calculate: the file's cards, then the automatic cards it does not mention. */
export function plan(file, context) {
  const read = file ? readInputs(file.text, context) : null;
  const usable = read && !read.error ? read : null;
  const fromFile = (usable?.cards ?? []).map((c) => ({ ...c, source: 'From your inputs file' }));
  const taken = new Set([...fromFile.map((c) => c.name), ...(usable?.problems ?? []).map((p) => p.card)]);
  const automatic = AUTOMATIC.filter((n) => !taken.has(n)).map((name) => ({ name, typed: startValues(FORMS[name], context), source: 'Calculated for the parameter and time range on screen' }));
  const problems = [...(usable?.problems ?? [])];
  if (usable && Object.keys(usable.limits).length && !usable.namesOwner && !file.paramId) {
    problems.push({ card: 'Specification limits', text: 'not used: the sheet does not say which parameter they are for. Fill the row “Specification limits, parameter”.' });
  }
  return { error: read?.error ?? null, tasks: [...fromFile, ...automatic], inFile: fromFile.length, problems, blank: usable?.blank ?? null };
}

/**
 * Runs the plan whenever `runKey` or the file changes. `context` must describe the selection of that run.
 * Returns {cards: {name: {status: 'loading' | 'ok' | 'problem', typed, result, text}}, summary}.
 */
export function useInputCards(file, runKey, context) {
  const key = runKey ? `${runKey}|${file ? `${file.name}|${file.stamp}` : ''}` : null;
  const [state, setState] = useState({ key: null, cards: {}, summary: null });
  const latest = useRef(context);
  latest.current = context;

  useEffect(() => {
    if (!key) return undefined;
    const ctrl = new AbortController();
    const todo = plan(file, latest.current);
    const names = new Set(todo.tasks.slice(0, todo.inFile).map((t) => t.name));
    const problems = [...todo.problems];
    let done = 0;
    let calculated = 0;
    const summary = () => (file ? { file: file.name, error: todo.error, asked: todo.inFile, done, calculated, blank: todo.blank, problems: [...problems], running: done < todo.inFile } : null);
    setState({ key, cards: Object.fromEntries(todo.tasks.map((t) => [t.name, { status: 'loading' }])), summary: summary() });
    const queue = [...todo.tasks];
    const worker = async () => {
      while (queue.length && !ctrl.signal.aborted) {
        const task = queue.shift();
        let entry;
        try {
          const out = await calculate(task.name, task.typed, ctrl.signal);
          entry = out.problem ? { status: 'problem', typed: task.typed, text: out.problem } : { status: 'ok', typed: task.typed, result: { ...out.result, source: task.source } };
        } catch (error) {
          if (error.name === 'AbortError') return;
          entry = { status: 'problem', typed: task.typed, text: 'This result could not be read.' };
        }
        if (names.has(task.name)) {
          done += 1;
          if (entry.status === 'ok') calculated += 1; else problems.push({ card: task.name, text: entry.text });
        }
        if (!ctrl.signal.aborted) setState((s) => (s.key === key ? { key, cards: { ...s.cards, [task.name]: entry }, summary: summary() } : s));
      }
    };
    for (let i = 0; i < CONCURRENCY; i += 1) worker();
    return () => ctrl.abort();
  }, [key]);       // eslint-disable-line react-hooks/exhaustive-deps  (key holds the run and the file)

  return state.key === key ? state : { key, cards: {}, summary: null };       // results of an earlier run are never shown for a new one
}
