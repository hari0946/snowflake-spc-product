// Developer probe: calls every request of the page against a running backend and prints what each card would show.
// Import the function that builds the requests of the page.
import { buildRequests } from '../src/stats/requests.js';
// Import the list of cards and the function that works out a card's state.
import { CARDS, cardState } from '../src/stats/cards.js';
// Import the function that builds a web address with a query.
import { buildUrl } from '../src/lib/api.js';

// Read the backend address from the settings, with a default.
const BASE = process.env.API || 'http://127.0.0.1:8002';
// Define a function that runs every request of the page for one selection.
async function run(ctx, verbose) {
  // Start an empty object for the results.
  const results = {};
  // Start an empty list of problems.
  const bad = [];
  // Loop over every request that the page would send.
  for (const s of Object.values(buildRequests(ctx))) {
    // Send the request to the backend.
    const res = await fetch(BASE + buildUrl(s.path, s.query));
    // Read the answer as JSON.
    const j = await res.json();
    // If the request failed, note the problem and move on.
    if (!res.ok) { bad.push(`${s.query.group} ${res.status} ${j.code}: ${String(j.detail).slice(0, 130)}`); continue; }
    // Loop over the result of each card request.
    for (const [k, r] of Object.entries(j.data.results)) {
      // If the result is fine, store its data.
      if (r.status < 400) results[k] = { status: 'ok', data: r.body.data, meta: r.body.meta };
      // Otherwise, store the error and note the problem.
      else { results[k] = { status: 'error', error: { status: r.status, code: r.body.code, detail: r.body.detail } }; bad.push(`${k} ${r.status} ${r.body.code}: ${String(r.body.detail).slice(0, 130)}`); }
    }
  }
  // Print which selection this is.
  console.log(`\n=== param ${ctx.paramId} ${ctx.productId} size ${ctx.size} ${ctx.from}..${ctx.to}`);
  // Print the problems, or that all requests were answered.
  console.log(bad.join('\n') || 'all requests answered 200');
  // Start counting the cards that have a value.
  let n = 0;
  // Loop over every card.
  for (const c of CARDS) {
    // Skip cards that need other data.
    if (c.needs) continue;
    // Work out what the card would show.
    const s = cardState(c, results);
    // Count the card if it has a value.
    if (s.kind === 'value') n += 1;
    // If asked for details, print the card's value or reason.
    if (verbose) console.log(`  ${c.name.padEnd(48)} ${s.kind === 'value' ? s.value : '— ' + s.reason.slice(0, 90)}`);
  }
  // Print how many cards have a value.
  console.log(`cards with a value: ${n} of ${CARDS.filter((c) => !c.needs).length} computable`);
}
// Set the settings shared by all runs.
const base = { machineId: 'M1', from: '2026-01-01T00:00:00.000Z', to: '2026-01-02T00:00:00.000Z', size: 5 };
// Run for parameter 1 with details.
await run({ ...base, paramId: 1, productId: 'P1', productCount: 1 }, true);
// Run for parameter 2.
await run({ ...base, paramId: 2, productId: 'P1', productCount: 1 }, false);
// Run for parameter 3.
await run({ ...base, paramId: 3, productId: 'A', productCount: 2 }, false);
// Run for parameter 4.
await run({ ...base, paramId: 4, productId: 'P1', productCount: 1 }, false);
// Run for parameter 1 again in a later window.
await run({ ...base, paramId: 1, productId: 'P1', productCount: 1, from: '2026-03-01T00:00:00.000Z', to: '2026-03-02T00:00:00.000Z' }, false);
