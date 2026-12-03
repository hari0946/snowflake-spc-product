// Developer probe: calls every request of the page against a running backend and prints what each card would show.
import { buildRequests } from '../src/stats/requests.js';
import { CARDS, cardState } from '../src/stats/cards.js';
import { buildUrl } from '../src/lib/api.js';

const BASE = process.env.API || 'http://127.0.0.1:8002';
async function run(ctx, verbose) {
  const results = {};
  const bad = [];
  for (const s of Object.values(buildRequests(ctx))) {
    const res = await fetch(BASE + buildUrl(s.path, s.query));
    const j = await res.json();
    if (!res.ok) { bad.push(`${s.query.group} ${res.status} ${j.code}: ${String(j.detail).slice(0, 130)}`); continue; }
    for (const [k, r] of Object.entries(j.data.results)) {
      if (r.status < 400) results[k] = { status: 'ok', data: r.body.data, meta: r.body.meta };
      else { results[k] = { status: 'error', error: { status: r.status, code: r.body.code, detail: r.body.detail } }; bad.push(`${k} ${r.status} ${r.body.code}: ${String(r.body.detail).slice(0, 130)}`); }
    }
  }
  console.log(`\n=== param ${ctx.paramId} ${ctx.productId} size ${ctx.size} ${ctx.from}..${ctx.to}`);
  console.log(bad.join('\n') || 'all requests answered 200');
  let n = 0;
  for (const c of CARDS) {
    if (c.needs) continue;
    const s = cardState(c, results);
    if (s.kind === 'value') n += 1;
    if (verbose) console.log(`  ${c.name.padEnd(48)} ${s.kind === 'value' ? s.value : '— ' + s.reason.slice(0, 90)}`);
  }
  console.log(`cards with a value: ${n} of ${CARDS.filter((c) => !c.needs).length} computable`);
}
const base = { machineId: 'M1', from: '2026-01-01T00:00:00.000Z', to: '2026-01-02T00:00:00.000Z', size: 5 };
await run({ ...base, paramId: 1, productId: 'P1', productCount: 1 }, true);
await run({ ...base, paramId: 2, productId: 'P1', productCount: 1 }, false);
await run({ ...base, paramId: 3, productId: 'A', productCount: 2 }, false);
await run({ ...base, paramId: 4, productId: 'P1', productCount: 1 }, false);
await run({ ...base, paramId: 1, productId: 'P1', productCount: 1, from: '2026-03-01T00:00:00.000Z', to: '2026-03-02T00:00:00.000Z' }, false);
