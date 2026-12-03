// What the Statistics page sends and asks for. Both lists are also read by the backend tests: page-requests.json (sent as they are, checking that nothing
// is saved) and page-results.json (the routes the backend runs for them). If the page changes, these tests fail until the shared lists are updated.
import { describe, expect, it } from 'vitest';
import PAGE_REQUESTS from '../test/page-requests.json';
import PAGE_RESULTS from '../test/page-results.json';
import { RESULT_KEYS, buildRequests } from './requests.js';
import AUTOMATIC_REQUESTS from '../test/page-requests-automatic.json';
import { FORMS, readForm } from './forms.js';
import { plan } from './useInputCards.js';

const specs = buildRequests({ paramId: '{param}', machineId: '{machine}', productId: '{product}', productCount: 1, from: '{from}', to: '{to}', size: '{size}' });
const sources = import.meta.glob(['../**/*.{js,jsx}', '!../**/*.test.{js,jsx}'], { query: '?raw', import: 'default', eager: true });

describe('page requests', () => {
  it('are exactly the list that the backend no-save test sends: the parameter list and two combined GETs', () => {
    const built = Object.entries(specs).map(([key, s]) => ({ key, method: s.method || (s.body ? 'POST' : 'GET'), path: s.path,
      query: Object.fromEntries(Object.entries(s.query).map(([k, v]) => [k, String(v)])) }));
    expect([{ key: 'list', method: 'GET', path: '/api/v1/parameters', query: {} }, ...built]).toEqual(PAGE_REQUESTS);
  });
  it('add, for the cards that need nothing but the selection, exactly the shared list the backend no-save test sends', () => {
    const context = { parameters: [], draft: { paramId: 7, start: '2026-01-01T08:00:00', end: '2026-01-01T09:00:00' }, machine: 'M1' };
    const sent = plan(null, context).tasks.map(({ name, typed }) => {
      const r = FORMS[name].request(readForm(FORMS[name], typed).values);
      const text = JSON.stringify({ card: name, method: r.body ? 'POST' : 'GET', path: r.path, query: r.query ?? {}, body: r.body ?? null });
      return JSON.parse(text.replace(/"param_id":"?7"?/g, '"param_id":"{param}"').replaceAll('/assets/M1/', '/assets/{machine}/')
        .replaceAll('2026-01-01T08:00:00.000Z', '{from}').replaceAll('2026-01-01T09:00:01.000Z', '{to}'));
    });
    expect(sent).toEqual(AUTOMATIC_REQUESTS);
  });
  it('ask for exactly the 39 results the backend runs, each once', () => {
    const keys = Object.values(RESULT_KEYS).flat();
    expect(new Set(keys).size).toBe(39);
    expect([...keys].sort()).toEqual(PAGE_RESULTS.map((r) => r.key).sort());
  });
  it('never send min_n or an override reason, no body and no headers', () => {
    for (const [key, s] of Object.entries(specs)) {
      expect([key, Object.keys(s.query).filter((k) => /min_n|override/i.test(k)), s.body, s.headers, /min_n|override/i.test(s.path)])
        .toEqual([key, [], undefined, undefined, false]);
    }
    for (const r of PAGE_RESULTS) expect([r.key, Object.keys(r.query).filter((k) => /min_n|override/i.test(k))]).toEqual([r.key, []]);
  });
  it('have no code anywhere in the page that mentions min_n or an override reason; role headers only in the Save limits window', () => {
    expect(Object.keys(sources).length).toBeGreaterThan(10);
    for (const [file, text] of Object.entries(sources)) expect([file, /min_?n\b|override_?reason/i.exec(text)?.[0] ?? null]).toEqual([file, null]);
    // The one place that claims a role: saving specification limits, which sends nothing until the person presses Save (SaveLimits.test.jsx).
    expect(Object.entries(sources).filter(([, text]) => /x-user|x-role/i.test(text)).map(([file]) => file)).toEqual(['../components/SaveLimitsDialog.jsx']);
    expect(Object.entries(sources).filter(([, text]) => text.includes('/specification`')).map(([file]) => file)).toEqual(['../components/SaveLimitsDialog.jsx']);
  });
});
