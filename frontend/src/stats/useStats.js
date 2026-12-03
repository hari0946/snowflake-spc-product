// Fetches the results of a selection. A new selection aborts the old requests, so late answers are never shown. Nothing is kept between selections:
// every selection, and every "Show results", asks the backend again.
import { useEffect, useMemo, useState } from 'react';
import { ApiError, request } from '../lib/api.js';
import { RESULT_KEYS, buildRequests } from './requests.js';

/** Every result of a selection in its starting state. */
function startState() {
  return Object.fromEntries(Object.values(RESULT_KEYS).flat().map((k) => [k, { status: 'loading' }]));
}

/** One result inside a combined answer: {status, body} of the result's own route. */
export function toResult(answer) {
  if (!answer?.body) return { status: 'error', error: new ApiError(0, 'BAD_RESPONSE', 'The server sent no answer for this result.') };
  const { status, body } = answer;
  if (status < 400 && 'data' in body) return { status: 'ok', data: body.data, meta: body.meta };
  return { status: 'error', error: new ApiError(status, body.code || `HTTP_${status}`, body.detail || `The server answered ${status}.`, body) };
}

export function useStats(ctx, attempt = 0) {
  const [state, setState] = useState({ key: null, results: null });
  const key = ctx ? JSON.stringify([ctx, attempt]) : null;

  useEffect(() => {
    if (!key) return undefined;
    const [selection] = JSON.parse(key);
    const specs = buildRequests(selection);
    const ctrl = new AbortController();
    setState({ key, results: startState() });
    const put = (values) => {
      if (!ctrl.signal.aborted) setState((s) => (s.key === key ? { key, results: { ...s.results, ...values } } : s));
    };
    Object.entries(specs).forEach(async ([group, spec]) => {
      const each = (make) => Object.fromEntries(RESULT_KEYS[group].map((k) => [k, make(k)]));
      try {
        const json = await request(spec.path, { query: spec.query, signal: ctrl.signal });
        put(each((k) => toResult(json.data?.results?.[k])));
      } catch (error) {
        if (error.name === 'AbortError') return;
        const failed = error.status === undefined ? { status: 0, code: 'CLIENT', detail: 'This result could not be read.' } : error;
        put(each(() => ({ status: 'error', error: failed })));
      }
    });
    return () => ctrl.abort();
  }, [key]);

  // Results of an earlier selection are never returned for the current one: until the new requests start, the new selection is simply "loading"
  // (without this, the first frame of a new selection showed every card as having no value).
  const pending = useMemo(() => (key ? startState() : null), [key]);
  return state.key === key ? state.results : pending;
}

/** A page-level view of the results: is anything still running, did nothing work, is the window empty? */
export function summarise(results) {
  if (!results) return { loading: false, done: 0, total: 0, failed: null, empty: false, meta: null };
  const all = Object.values(results).filter((r) => r.status !== 'skipped');
  const done = all.filter((r) => r.status !== 'loading').length;
  const mean = results.mean;
  const empty = Boolean(mean && (
    (mean.status === 'ok' && mean.meta?.n_used === 0) ||
    (mean.status === 'error' && mean.error.code === 'INSUFFICIENT_DATA' && mean.error.extra?.n_found === 0)));
  // "Could not load": the main request failed because the server or network failed (not because the data cannot give a result).
  const broken = mean?.status === 'error' && (mean.error.status >= 500 || mean.error.status === 0 || mean.error.status === 404) ? mean.error : null;
  return { loading: done < all.length, done, total: all.length, failed: broken, empty, meta: mean?.status === 'ok' ? mean.meta : null };
}
