// The user asked for it: ONE upload of MADE-UP test readings through the Upload page into SPC_APP.DEV on the new account, then Statistics (with the test card
// sheet) and Charts on that data. The backend MUST be the one that allows only the upload's writes and logs them to GUARD_LOG. Nothing is retried.
// UPLOAD=no repeats only the page checks on the data already there.
//   APP=http://localhost:5174 GUARD_LOG=<statements.jsonl> node e2e/new-account-check.e2e.mjs
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import { num as statNum } from '../src/lib/format.js';
import { TEST_CSV } from './testValues.mjs';

const APP = process.env.APP || 'http://localhost:5174';
const GUARD_LOG = process.env.GUARD_LOG;
const UPLOAD = process.env.UPLOAD !== 'no';
if (!GUARD_LOG) throw new Error('GUARD_LOG is required');
const CSV = fileURLToPath(new URL('../../test_data/TEST_ONLY_readings.csv', import.meta.url));
const SHEET = fileURLToPath(new URL('../../test_data/TEST_ONLY_made_up_inputs.csv', import.meta.url));
const RESULTS = fileURLToPath(new URL('../../test_data/TEST_ONLY_statistics_results.csv', import.meta.url));
mkdirSync(new URL('./shots/', import.meta.url), { recursive: true });
let failures = 0;
const check = (ok, label, extra = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${extra ? `  (${extra})` : ''}`); if (!ok) failures += 1; };
const log = () => (existsSync(GUARD_LOG) ? readFileSync(GUARD_LOG, 'utf-8').split('\n').filter(Boolean).map((l) => JSON.parse(l)) : []);
const stop = (why) => { console.log(`STOPPED: ${why}`); process.exit(3); };
const stopIfBlocked = (where) => { const b = log().filter((r) => r.blocked); if (b.length) stop(`a statement was blocked (${where}): ${JSON.stringify(b.slice(0, 3))}`); };
const parameters = async () => (await (await fetch(`${APP}/api/v1/parameters`)).json()).data;

if (UPLOAD) {
  if ((await parameters()).length) stop('the app already has parameters: nothing is uploaded');
  writeFileSync(CSV, `${TEST_CSV}\n`, 'utf-8');
}
const rows = readFileSync(CSV, 'utf-8').trim().split('\n').slice(1).map((l) => l.split(','));

const browser = await chromium.launch({ channel: 'msedge', headless: true });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
const errors = []; const serverErrors = [];
page.on('pageerror', (e) => errors.push(e.message));
page.on('response', (r) => { if (r.url().includes('/api/') && r.status() >= 500) serverErrors.push(`${r.status()} ${new URL(r.url()).pathname}`); });
const shot = (name) => page.screenshot({ path: fileURLToPath(new URL(`./shots/new-${name}.png`, import.meta.url)), fullPage: true });
const menu = (name) => page.locator('nav[aria-label="Main"]').getByRole('button', { name }).first().click();
const LONG = 900000;

await page.goto(APP);
await menu('Upload CSV');
if (UPLOAD) {
  const [chooser] = await Promise.all([page.waitForEvent('filechooser'), page.getByRole('button', { name: 'Choose file', exact: true }).click()]);
  await chooser.setFiles(CSV);
  await page.getByRole('heading', { name: 'Match your columns' }).waitFor();
  await page.getByRole('button', { name: 'Check my file' }).click();
  await page.getByRole('button', { name: 'Upload and save' }).click();
  await Promise.race([page.getByRole('heading', { name: 'Your file is uploaded' }).waitFor({ timeout: LONG }), page.getByRole('alert').waitFor({ timeout: LONG })]);
  if (await page.getByRole('alert').count()) { await shot('failed'); stop(`the page shows: ${await page.getByRole('alert').innerText()}`); }
  stopIfBlocked('upload');
  await shot('1-uploaded');
  check(new RegExp(`Rows saved\\s*${rows.length}\\b`).test(await page.locator('main').innerText()), `the Upload page shows ${rows.length} rows saved`);
}
const stored = await parameters();
console.log(`   parameters: ${stored.map((p) => `${p.machine_id}/${p.tag} ID ${p.param_id}`).join('; ')}`);
const ids = stored.map((p) => p.param_id);
check(stored.length === 2 && new Set(ids).size === 2, 'two parameters, each with its own ID');

await page.getByLabel('Card values file').setInputFiles(SHEET);
await page.locator('[data-card-sheet]').waitFor({ timeout: 30000 });
await menu('Statistics');
await page.waitForSelector('#f-param', { timeout: LONG });
await page.getByRole('button', { name: /All statistics/ }).first().click();
const settled = () => page.waitForFunction(() => document.querySelector('[data-card]') && !document.querySelector('[data-state="loading"]') && !/Calculating \d|calculating \d/.test(document.body.innerText)
  && (!document.querySelector('[data-file-summary]') || document.querySelector('[data-file-summary]').dataset.running === 'no'), null, { timeout: LONG });
await page.waitForTimeout(1500); await settled();
const started = Date.now();
await page.getByRole('button', { name: 'Show results' }).click();
await page.waitForTimeout(1500); await settled();
console.log(`   Show results finished in ${Math.round((Date.now() - started) / 1000)} s`);
stopIfBlocked('statistics');
await shot('2-statistics');
const summary = await page.locator('[data-file-summary] [role="status"]').innerText().catch(() => 'no sheet summary');
console.log(`   ${summary}`);
const states = await page.$$eval('[data-card]', (els) => els.map((e) => [e.dataset.card, e.dataset.state, e.querySelector('p[title]')?.getAttribute('title') || '', e.innerText]));
const quote = (v) => (/[",\r\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v);
writeFileSync(RESULTS, `﻿${[['CARD', 'STATE', 'TEXT ON THE CARD (made-up test data)'], ...states.map(([c, s, , t]) => [c, s, t.split('\n').slice(1).join(' | ')])].map((r) => r.map(quote).join(',')).join('\r\n')}\r\n`, 'utf-8');
const withValue = states.filter((x) => x[1] === 'value');
check(states.length === 117 && withValue.length === 117, `${withValue.length} of ${states.length} cards show a value`);
for (const [card, state, why, text] of states.filter((x) => x[1] !== 'value')) console.log(`     ${card} [${state}] ${(why || text.split('\n').slice(1).join(' ')).slice(0, 200)}`);
check(!states.some((x) => x[1] === 'value' && /NaN|undefined|\[object/.test(x[3])), 'no card shows NaN, undefined or [object');

// my own calculation from the file, for the parameter and time range the page shows
const form = await page.locator('form[aria-label="Readings used"]').innerText();
console.log(`   ${(form.match(/Used [^\n]*/) || ['(no "Used" line)'])[0]}`);
const chosenId = await page.inputValue('#f-param');
const chosen = stored.find((p) => String(p.param_id) === chosenId);
const used = Number((form.match(/Used (\d+) /) || [])[1]);
const product = await page.inputValue('#f-product').catch(() => '');
const x = rows.filter((r) => r[1] === chosen.tag && (!product || r[5] === product)).map((r) => Number(r[3]));
if (x.length === used) {
  const mean = x.reduce((a, b) => a + b, 0) / x.length;
  const variance = x.reduce((a, b) => a + (b - mean) ** 2, 0) / (x.length - 1);
  const value = async (name) => (await page.locator(`[data-card="${name}"]`).innerText()).split('\n').map((s) => s.trim()).filter(Boolean)[1];
  for (const [name, mine] of [['Mean', mean], ['Sample variance', variance], ['Sample standard deviation', Math.sqrt(variance)]]) {
    const shown = await value(name);
    check(shown === statNum(mine), `"${name}" equals my own calculation from the file`, `page ${shown}, file ${statNum(mine)}`);
  }
} else check(false, 'the number of readings used matches the file', `page ${used}, file ${x.length}, ${chosen.tag} ${product}`);

await menu(/^All charts/);
await page.locator('[data-catalogue]').waitFor({ timeout: LONG });
await page.waitForTimeout(3000);
await page.waitForFunction(() => !/Drawing \d+ of \d+|Loading your/.test(document.body.innerText), null, { timeout: LONG });
await shot('3-charts');
const notDrawn = await page.$$eval('[data-catalogue] [data-entry-not-drawn]', (els) => els.map((e) => e.innerText));
const drawn = await page.locator('[data-catalogue] [data-chart]').count();
console.log(`   charts drawn from the readings: ${drawn}; not drawn: ${notDrawn.length}`);
for (const line of notDrawn) console.log(`     ${line.slice(0, 220)}`);
check(drawn + notDrawn.length === 57, 'every one of the 57 charts is drawn or has a reason');

stopIfBlocked('end');
const writes = log().filter((r) => !r.blocked).map((r) => r.kind);
console.log(`   writes sent to Snowflake by this server so far: ${writes.join(', ') || 'none'}`);
check(serverErrors.length === 0, 'no server errors', [...new Set(serverErrors)].slice(0, 6).join(' | '));
check(errors.length === 0, 'no page errors', errors.slice(0, 3).join(' | '));
await browser.close();
console.log(failures ? `\n${failures} check(s) failed` : '\nAll checks passed');
process.exit(failures ? 1 : 0);
