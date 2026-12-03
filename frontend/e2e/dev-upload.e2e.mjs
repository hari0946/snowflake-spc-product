// ONE approved upload of the test file to SPC_APP.DEV through the page, then Statistics and Plant health on that data. The backend MUST be one that lets
// only the approved changes through (and logs to GUARD_LOG). The upload button is pressed once; nothing is retried. Stops at once if the new parameter ID
// is already in use or anything is blocked.
//   APP=http://localhost:5174 GUARD_LOG=<statements.jsonl> OLD_IDS=1,101,... node e2e/dev-upload.e2e.mjs
import { existsSync, mkdirSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import { num as statNum } from '../src/lib/format.js';        // only to write my own numbers the way the cards write them

const APP = process.env.APP || 'http://localhost:5174';
const GUARD_LOG = process.env.GUARD_LOG;
const OLD_IDS = new Set((process.env.OLD_IDS || '').split(',').filter(Boolean).map(Number));
if (!GUARD_LOG || OLD_IDS.size === 0) throw new Error('GUARD_LOG and OLD_IDS are required');
const CSV = fileURLToPath(new URL('../../backend/tests/data/ordyn_upload_test.csv', import.meta.url));
const SHOTS = new URL('./shots/', import.meta.url);
mkdirSync(SHOTS, { recursive: true });
let failures = 0;
const check = (ok, label, extra = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${extra ? `  (${extra})` : ''}`); if (!ok) failures += 1; };
const log = () => (existsSync(GUARD_LOG) ? readFileSync(GUARD_LOG, 'utf-8').split('\n').filter(Boolean).map((l) => JSON.parse(l)) : []);
const stop = (why) => { console.log(`STOPPED: ${why}`); process.exit(3); };
const stopIfBlocked = (where) => { const b = log().filter((r) => r.blocked); if (b.length) stop(`a statement was blocked (${where}): ${JSON.stringify(b.slice(0, 3))}`); };

const x = readFileSync(CSV, 'utf-8').trim().split('\n').slice(1).map((l) => Number(l.split(',')[3]));
const n = x.length;
const sorted = [...x].sort((a, b) => a - b);
const mean = x.reduce((a, b) => a + b, 0) / n;
const variance = x.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1);

const browser = await chromium.launch({ channel: 'msedge', headless: true });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
const errors = [];
const sent = [];
const serverErrors = [];
page.on('pageerror', (e) => errors.push(e.message));
page.on('request', (r) => { if (r.url().includes('/api/')) sent.push(`${r.method()} ${new URL(r.url()).pathname}${new URL(r.url()).search}`); });
page.on('response', (r) => { if (r.url().includes('/api/') && r.status() >= 500) serverErrors.push(`${r.status()} ${r.url()}`); });
const shot = (name, full = false) => page.screenshot({ path: fileURLToPath(new URL(`devup-${name}.png`, SHOTS)), fullPage: full });
const menu = (name) => page.locator('nav[aria-label="Main"]').getByRole('button', { name }).first().click();

await page.goto(APP);
await page.waitForSelector('#f-param', { timeout: 600000 });
await menu('Upload CSV');
const [chooser] = await Promise.all([page.waitForEvent('filechooser'), page.getByRole('button', { name: 'Choose file', exact: true }).click()]);
await chooser.setFiles(CSV);
await page.getByRole('heading', { name: 'Match your columns' }).waitFor();
await page.getByRole('button', { name: 'Check my file' }).click();
stopIfBlocked('before the upload');
check(!sent.some((s) => s.startsWith('POST') && s.includes('/readings')) && !log().some((r) => /approved/.test(r.kind || '')), 'nothing was sent or written before the upload button');
await shot('1-before');

await page.getByRole('button', { name: 'Upload and save' }).click();
await Promise.race([page.getByRole('heading', { name: 'Your file is uploaded' }).waitFor({ timeout: 600000 }), page.getByRole('alert').waitFor({ timeout: 600000 })]);
if (await page.getByRole('alert').count()) { await shot('failed', true); stop(`the page shows: ${await page.getByRole('alert').innerText()} | blocked: ${log().filter((r) => r.blocked).length}`); }
stopIfBlocked('during the upload');
const result = await page.locator('main').innerText();
const row = await page.locator('main table tbody tr').first().locator('td').allInnerTexts();
const paramId = Number(row[2]);
await shot('2-uploaded', true);
console.log(`new parameter: machine ${row[0]}, tag ${row[1]}, PARAM_ID ${row[2]}`);
if (!Number.isInteger(paramId) || OLD_IDS.has(paramId)) stop(`the new PARAM_ID ${row[2]} is ALREADY IN USE (or not a number). Nothing else is checked.`);
check(true, `the new PARAM_ID ${paramId} was not used before`);
check(new RegExp(`Rows saved\\s*${n}\\b`).test(result) && result.includes('2026-01-02 08:00:00 UTC to 2026-01-02 08:39:00 UTC'), `the page shows ${n} rows saved with the file's first and last time`);

await page.getByRole('button', { name: 'See statistics' }).click();
await page.waitForSelector('#f-param', { timeout: 600000 });
await page.selectOption('#f-param', String(paramId));
await page.waitForFunction(() => document.querySelector('[data-card]') && !document.querySelector('[data-state="loading"]') && !/Calculating \d/.test(document.body.innerText), null, { timeout: 600000 });
stopIfBlocked('statistics');
const form = await page.locator('form[aria-label="Readings used"]').innerText();
check(form.includes('ORDYN_UPLOAD_CHECK') && new RegExp(`Used ${n} `).test(form), `Statistics on Snowflake uses all ${n} uploaded readings`);
const value = async (name) => (await page.locator(`[data-card="${name}"]`).innerText()).split('\n').map((s) => s.trim()).filter(Boolean)[1];
for (const [name, mine] of [['Mean', mean], ['Median', (sorted[n / 2 - 1] + sorted[n / 2]) / 2], ['Sample variance', variance], ['Sample standard deviation', Math.sqrt(variance)], ['Range', sorted[n - 1] - sorted[0]]]) {
  const shown = await value(name);
  check(shown === statNum(mine), `Statistics "${name}" equals my own calculation from the file`, `page ${shown}, file ${statNum(mine)}`);
}
const states = await page.$$eval('[data-card]', (els) => els.map((e) => e.dataset.state));
check(states.length === 117, 'all 117 cards are shown', `${states.filter((s) => s === 'value').length} with a value`);
await shot('3-statistics', true);

await menu('Plant health');
await page.locator('[data-machine="ORDYN_TEST"]').waitFor({ timeout: 600000 });
check((await page.locator('[data-machine="ORDYN_TEST"]').innerText()).includes('No saved warning is waiting'), 'Plant health shows the new machine, with no saved warning and no health rating');
await shot('4-plant', true);
const charts = await (await page.request.get(`${APP}/api/v1/charts`)).json();
check(!charts.data.some((c) => c.param_id === paramId), 'the upload created no chart', `${charts.data.length} charts, none of the new parameter`);

stopIfBlocked('at the end');
const writes = log().filter((r) => r.kind?.startsWith('approved'));
check(JSON.stringify(writes.map((r) => r.kind).filter((k) => k !== 'approved rows')) === JSON.stringify(['approved parameter', 'approved rows (bulk)', 'approved audit']), 'exactly the three approved changes went to Snowflake, each once', writes.map((r) => r.kind).join(', '));
check(sent.filter((s) => s.startsWith('POST')).length === 1, 'the pages sent one upload request', sent.filter((s) => s.startsWith('POST')).join(' ; '));
check(serverErrors.length === 0, 'no server errors', serverErrors.slice(0, 3).join(' | '));
check(errors.length === 0, 'no page errors', errors.slice(0, 3).join(' | '));
await browser.close();
console.log(failures ? `\n${failures} check(s) failed` : '\nThe DEV upload checks passed');
process.exit(failures ? 1 : 0);
