// End to end: upload a CSV through the page, then check that Statistics, Charts, Warnings and Plant health show ITS data. Runs ONLY against an EMPTY
// in-memory backend (backend/tests/ui_sqlite_server.py: the real upload route and the real SQL, no Snowflake). It writes, so it stops on anything else.
// Expected values are worked out here from the CSV file itself, not taken from the backend.
//   APP=http://localhost:5175 node e2e/upload-to-pages.e2e.mjs
import { mkdirSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import { num as statNum } from '../src/lib/format.js';        // only to write my own numbers the way the cards write them

const APP = process.env.APP || 'http://localhost:5175';
const CSV = fileURLToPath(new URL('../../backend/tests/data/ordyn_upload_test.csv', import.meta.url));
const SHOTS = new URL('./shots/', import.meta.url);
mkdirSync(SHOTS, { recursive: true });
let failures = 0;
const check = (ok, label, extra = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${extra ? `  (${extra})` : ''}`); if (!ok) failures += 1; };

const before = await (await fetch(`${APP}/api/v1/parameters`)).json();
if (!Array.isArray(before.data) || before.data.length !== 0) {
  console.log('STOPPED: the backend behind this app is not the EMPTY in-memory test backend. This test writes, so it does not run.');
  process.exit(2);
}

const rows = readFileSync(CSV, 'utf-8').trim().split('\n').slice(1).map((l) => l.split(','));
const x = rows.map((r) => Number(r[3]));
const n = x.length;
const sorted = [...x].sort((a, b) => a - b);
const mean = x.reduce((a, b) => a + b, 0) / n;
const variance = x.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1);
const median = (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
const range = sorted[n - 1] - sorted[0];

const browser = await chromium.launch({ channel: 'msedge', headless: true });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
const errors = [];
const sent = [];
const serverErrors = [];
page.on('pageerror', (e) => errors.push(e.message));
page.on('request', (r) => { if (r.url().includes('/api/')) sent.push(`${r.method()} ${new URL(r.url()).pathname}${new URL(r.url()).search}`); });
page.on('response', (r) => { if (r.url().includes('/api/') && r.status() >= 500) serverErrors.push(`${r.status()} ${r.url()}`); });
const shot = (name, full = false) => page.screenshot({ path: fileURLToPath(new URL(`e2e-${name}.png`, SHOTS)), fullPage: full });
const menu = (name) => page.locator('nav[aria-label="Main"]').getByRole('button', { name }).first().click();
const main = () => page.locator('main').innerText();

// 1. upload through the page
await page.goto(APP);
await page.getByText('No parameters yet').waitFor({ timeout: 120000 });
await menu('Upload CSV');
const [chooser] = await Promise.all([page.waitForEvent('filechooser'), page.getByRole('button', { name: 'Choose file', exact: true }).click()]);
await chooser.setFiles(CSV);
await page.getByRole('heading', { name: 'Match your columns' }).waitFor();
await page.getByRole('button', { name: 'Check my file' }).click();
check(!sent.some((s) => s.startsWith('POST')), 'nothing is sent before the upload button is pressed');
await page.getByRole('button', { name: 'Upload and save' }).click();
await page.getByRole('heading', { name: 'Your file is uploaded' }).waitFor({ timeout: 60000 });
const done = await main();
check(new RegExp(`Rows saved\\s*${n}\\b`).test(done) && done.includes('ORDYN_TEST') && done.includes('ORDYN_UPLOAD_CHECK'), `the upload saved all ${n} rows of the file`);
check(done.includes('2026-01-02 08:00:00 UTC to 2026-01-02 08:39:00 UTC'), 'the first and last reading times are those of the file');
await shot('1-uploaded');

// 2. Statistics shows the uploaded data
await page.getByRole('button', { name: 'See statistics' }).click();
await page.waitForFunction(() => document.querySelector('[data-card]') && !document.querySelector('[data-state="loading"]') && !/Calculating \d/.test(document.body.innerText), null, { timeout: 400000 });
const form = await page.locator('form[aria-label="Readings used"]').innerText();
check(form.includes('ORDYN_UPLOAD_CHECK') && new RegExp(`Used ${n} `).test(form), `Statistics lists the new parameter and uses all ${n} readings`);
const card = async (name) => (await page.locator(`[data-card="${name}"]`).innerText()).split('\n').map((s) => s.trim()).filter(Boolean);
for (const [name, mine] of [['Mean', mean], ['Median', median], ['Sample variance', variance], ['Sample standard deviation', Math.sqrt(variance)], ['Range', range]]) {
  const shown = (await card(name))[1];
  check(shown === statNum(mine), `Statistics "${name}" equals my own calculation from the file`, `page ${shown}, file ${statNum(mine)}`);
}
const states = await page.$$eval('[data-card]', (els) => els.map((e) => [e.dataset.card, e.dataset.state, e.innerText.replace(/\s+/g, ' ')]));
const valued = states.filter(([, s]) => s === 'value').length;
const silent = states.filter(([, s, text]) => s === 'none' && text.split('—')[1]?.trim().length < 5);
check(states.length === 117 && valued > 30 && silent.length === 0, 'every one of the 117 cards has a value or a dash with a reason', `${valued} with a value`);
check((await card('Cp')).join(' ').includes('specification'), 'no specification limits were uploaded, so capability says why it has no value');
await shot('2-statistics', true);

// 3. Charts: a new parameter has no chart until one is configured
await menu(/^All charts/);
await page.getByRole('heading', { name: 'Your charts' }).waitFor();
await page.getByText('No chart is configured yet.').waitFor({ timeout: 60000 });
check(true, 'Charts says that no chart is configured for the uploaded data yet');
// configure one and freeze its limits through the backend (this page cannot create charts); first 25 readings as the baseline
const paramId = (await (await fetch(`${APP}/api/v1/parameters`)).json()).data[0].param_id;
const post = async (path, body, headers = {}) => { const r = await fetch(APP + path, { method: 'POST', headers: { 'Content-Type': 'application/json', ...headers }, body: JSON.stringify(body) }); return [r.status, await r.json()]; };
const [made, chart] = await post('/api/v1/charts', { param_id: paramId, chart_type: 'I_MR', subgroup_mode: 'column', rule_set: 'WE', baseline_from: '2026-01-02T08:00:00Z', baseline_to: '2026-01-02T08:25:00Z' });
check(made === 201, 'test setup: the backend creates an I-MR chart', `${made} ${chart.code || ''}`);
const chartId = chart.data?.chart_id;
const [froze, limit] = await post(`/api/v1/charts/${chartId}/limits/freeze`, {}, { 'X-User': 'e2e test', 'X-Role': 'quality_engineer' });
check(froze === 201, 'test setup: the backend freezes its limits from the first 25 readings, with no override', `${froze} ${limit.code || ''} ${String(limit.detail || '').slice(0, 120)}`);
// the standard individuals-chart limits, from the file: centre = mean, sigma = average moving range / 1.128
const base = x.slice(0, 25);
const centre = base.reduce((a, b) => a + b, 0) / base.length;
const mrBar = base.slice(1).reduce((a, v, i) => a + Math.abs(v - base[i]), 0) / (base.length - 1);
const ucl = centre + (3 * mrBar) / 1.128;
const lcl = centre - (3 * mrBar) / 1.128;
check(Math.abs(limit.data.cl - centre) < 0.001 && Math.abs(limit.data.ucl - ucl) < 0.005 && Math.abs(limit.data.lcl - lcl) < 0.005, 'the frozen limits equal my own calculation from the file',
  `backend CL ${limit.data?.cl?.toFixed(3)} UCL ${limit.data?.ucl?.toFixed(3)}, file CL ${centre.toFixed(3)} UCL ${ucl.toFixed(3)}`);

await menu(/^All charts/);
await page.locator(`[data-mine="${chartId}"]`).waitFor({ timeout: 120000 });
await page.locator(`[data-mine="${chartId}"]`).click();
await page.locator('[data-detail]').waitFor();
await page.waitForTimeout(300);
const tables = await page.$$eval('[data-detail] table', (els) => els.map((t) => [...t.querySelectorAll('tbody tr')].map((r) => [...r.children].map((c) => c.textContent))));
const shownValues = tables[0].map((r) => Number(r[2].replace('−', '-')));
check(tables[0].length === n && shownValues.every((v, i) => Math.abs(v - x[i]) <= 0.0051), `Charts draws all ${n} readings with the values of the file`, `${tables[0].length} rows`);
const mr = x.slice(1).map((v, i) => Math.abs(v - x[i]));
check(tables.length === 2 && tables[1].length === n - 1 && tables[1].every((r, i) => Math.abs(Number(r[2]) - mr[i]) <= 0.0051), 'its moving-range panel equals the differences between the readings of the file');
const outside = x.flatMap((v, i) => (v > ucl || v < lcl ? [i] : []));
const flagged = tables[0].flatMap((r, i) => (r[3].startsWith('Signal') ? [i] : []));
check(outside.every((i) => flagged.includes(i)), 'every reading outside the limits is shown as a signal', `outside: readings ${outside.map((i) => i + 1).join(', ')}; signals: ${flagged.map((i) => i + 1).join(', ')}`);
check(tables[0][30][3].startsWith('Signal'), 'the unusual reading of the file (reading 31) is a signal');
check((await main()).includes('Frozen limits.'), 'the chart says its limits are frozen');
await shot('3-chart', true);
await page.keyboard.press('Escape');

// 4. Warnings and Plant health show only SAVED warnings; looking at the chart saved none
await menu(/^All rules/);
await page.getByRole('heading', { name: 'Stored warnings' }).waitFor();
await page.getByText(/No stored warnings for machine ORDYN_TEST/).waitFor({ timeout: 60000 });
check(true, 'looking at Charts saved no warning');
const checked = await fetch(`${APP}/api/v1/charts/${chartId}/signals?from=2026-01-02T08:00:00Z&to=2026-01-02T08:40:00Z`);
const saved = (await checked.json()).data.signals;
check(checked.status === 200 && saved.length > 0, 'test setup: the backend chart check (the request that saves) stores the warnings', `${saved.length} signal(s)`);
const cases = new Set(saved.map((s) => s.point_id)).size;
await page.getByRole('button', { name: 'Read the list again' }).click();
await page.locator('tr[data-signal]').first().waitFor({ timeout: 60000 });
check(await page.locator('tr[data-signal]').count() === cases, 'Warnings lists the stored warnings of the uploaded data', `${cases} case(s)`);
await shot('4-warnings', true);
await menu('Plant health');
await page.locator('[data-machine="ORDYN_TEST"]').waitFor({ timeout: 60000 });
check((await page.locator('[data-headline]').innerText()) === `${cases} saved warning${cases === 1 ? '' : 's'} not closed, on 1 of 1 machine`, 'Plant health counts them for the uploaded machine');
await shot('5-plant', true);

const pageWrites = sent.filter((s) => !s.startsWith('GET '));
check(JSON.stringify(pageWrites) === JSON.stringify(['POST /api/v1/readings/csv']), 'the only thing the pages sent that saves is the one upload', pageWrites.join(' ; '));
check(!sent.some((s) => /\/charts\/\d+\/(signals|status|adjustment-audit)|\/lines\/[^/]+\/status/.test(s)), 'the pages never sent a request that saves warnings');
check(serverErrors.length === 0, 'no server errors', serverErrors.slice(0, 3).join(' | '));
check(errors.length === 0, 'no page errors', errors.slice(0, 3).join(' | '));
await browser.close();
console.log(failures ? `\n${failures} check(s) failed` : '\nAll upload-to-pages checks passed');
process.exit(failures ? 1 : 0);
