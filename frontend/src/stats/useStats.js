// Fetches the results of a selection. A new selection aborts the old requests, so late answers are never shown. Nothing is kept between selections:
// every selection, and every "Show results", asks the backend again.
// Bring in the React tools for effects, remembered values and state.
import { useEffect, useMemo, useState } from 'react';
// Bring in the error type and the helper that sends requests.
import { ApiError, request } from '../lib/api.js';
// Bring in the result groups and the request builder.
import { RESULT_KEYS, buildRequests } from './requests.js';

/** Every result of a selection in its starting state. */
// Start the function that builds the starting state, where every result is "loading".
function startState() {
  // Build a loading state for every result.
  return Object.fromEntries(Object.values(RESULT_KEYS).flat().map((k) => [k, { status: 'loading' }]));
}

/** One result inside a combined answer: {status, body} of the result's own route. */
// Export toResult, which turns one backend answer into a result.
export function toResult(answer) {
  // If there is no answer, return an error.
  if (!answer?.body) return { status: 'error', error: new ApiError(0, 'BAD_RESPONSE', 'The server sent no answer for this result.') };
  // Take the status and the body of the answer.
  const { status, body } = answer;
  // If the answer is good and has data, return it.
  if (status < 400 && 'data' in body) return { status: 'ok', data: body.data, meta: body.meta };
  // Otherwise return an error with the message of the backend.
  return { status: 'error', error: new ApiError(status, body.code || `HTTP_${status}`, body.detail || `The server answered ${status}.`, body) };
}

// Export useStats, which loads all results for a selection.
export function useStats(ctx, attempt = 0) {
  // Remember the key and the results.
  const [state, setState] = useState({ key: null, results: null });
  // Make a key from the selection and the attempt number.
  const key = ctx ? JSON.stringify([ctx, attempt]) : null;

  // Run this when the key changes.
  useEffect(() => {
    // If there is no key, do nothing.
    if (!key) return undefined;
    // Take the selection back from the key.
    const [selection] = JSON.parse(key);
    // Build the requests.
    const specs = buildRequests(selection);
    // Make a switch that can cancel the requests.
    const ctrl = new AbortController();
    // Set all results to "loading".
    setState({ key, results: startState() });
    // Helper that saves results unless the work was cancelled or the key changed.
    const put = (values) => {
      // If the work was not cancelled and the key still matches, add the new results to the state.
      if (!ctrl.signal.aborted) setState((s) => (s.key === key ? { key, results: { ...s.results, ...values } } : s));
    };
    // Send each request.
    Object.entries(specs).forEach(async ([group, spec]) => {
      // Helper that makes one value for every result of the group.
      const each = (make) => Object.fromEntries(RESULT_KEYS[group].map((k) => [k, make(k)]));
      // Try to ask the backend.
      try {
        // Send the request and wait for the answer.
        const json = await request(spec.path, { query: spec.query, signal: ctrl.signal });
        // Save the results of the group.
        put(each((k) => toResult(json.data?.results?.[k])));
      // If the request failed, handle the error.
      } catch (error) {
        // If it was cancelled on purpose, stop.
        if (error.name === 'AbortError') return;
        // Otherwise build an error for every result of the group.
        const failed = error.status === undefined ? { status: 0, code: 'CLIENT', detail: 'This result could not be read.' } : error;
        // Save the error results.
        put(each(() => ({ status: 'error', error: failed })));
      }
    });
    // When the page goes away, cancel the requests.
    return () => ctrl.abort();
  // Run again when the key changes.
  }, [key]);

  // Results of an earlier selection are never returned for the current one: until the new requests start, the new selection is simply "loading"
  // (without this, the first frame of a new selection showed every card as having no value).
  // Build the loading state for a new key.
  const pending = useMemo(() => (key ? startState() : null), [key]);
  // Return the current results, or the loading state if they belong to an older key.
  return state.key === key ? state.results : pending;
}

/** A page-level view of the results: is anything still running, did nothing work, is the window empty? */
// Export summarise, which counts how many results are done.
export function summarise(results) {
  // If there are no results, return an empty summary.
  if (!results) return { loading: false, done: 0, total: 0, failed: null, empty: false, meta: null };
  // List the results that were not skipped.
  const all = Object.values(results).filter((r) => r.status !== 'skipped');
  // Count the ones that finished.
  const done = all.filter((r) => r.status !== 'loading').length;
  // Take the mean result.
  const mean = results.mean;
  // Work out whether there are no readings at all.
  const empty = Boolean(mean && (
    // The mean is fine but used no readings.
    (mean.status === 'ok' && mean.meta?.n_used === 0) ||
    // Or the mean failed because no readings were found.
    (mean.status === 'error' && mean.error.code === 'INSUFFICIENT_DATA' && mean.error.extra?.n_found === 0)));
  // "Could not load": the main request failed because the server or network failed (not because the data cannot give a result).
  // Work out whether the main result is broken (server error, no connection or not found).
  const broken = mean?.status === 'error' && (mean.error.status >= 500 || mean.error.status === 0 || mean.error.status === 404) ? mean.error : null;
  // Return the summary.
  return { loading: done < all.length, done, total: all.length, failed: broken, empty, meta: mean?.status === 'ok' ? mean.meta : null };
}
