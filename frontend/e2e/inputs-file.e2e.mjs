// The user's flow: on Upload CSV download the blank card values sheet and choose the filled one; on Statistics press ONLY Show results. Made-up TEST values.
// ONLY for the in-memory backend: it first uploads a made-up two-parameter readings file.
//   APP=http://localhost:5175 node e2e/inputs-file.e2e.mjs
import { mkdirSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import { FORMS } from '../src/stats/forms.js';
import { parseCsv } from '../src/stats/inputsFile.js';
import { TEST_CSV } from './testValues.mjs';

const APP = process.env.APP || 'http://localhost:5175';
mkdirSync(new URL('./shots/', import.meta.url), { recursive: true });
let failures = 0;
const check = (ok, label, extra = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${extra ? `  (${extra})` : ''}`); if (!ok) failures += 1; };
const parameters = async () => (await (await fetch(`${APP}/api/v1/parameters`)).json()).data;
if ((await parameters()).some((p) => p.machine_id !== 'ORDYN_TEST' && p.machine_id !== 'ORDYN_FORMS')) throw new Error('this test only runs against the in-memory test backend');
if (!(await parameters()).some((p) => p.tag === 'TEST_X')) {
  const body = new FormData();
  body.append('file', new Blob([TEST_CSV], { type: 'text/csv' }), 'forms_test.csv');
  const r = await fetch(`${APP}/api/v1/readings/csv`, { method: 'POST', body });
  if (r.status !== 201) throw new Error(`could not load the test file: ${r.status}`);
}
const browser = await chromium.launch({ channel: 'msedge', headless: true });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, acceptDownloads: true });
const errors = []; const serverErrors = []; const saves = [];
page.on('pageerror', (e) => errors.push(e.message));
page.on('response', (r) => { if (r.url().includes('/api/') && r.status() >= 500) serverErrors.push(`${r.status()} ${new URL(r.url()).pathname}`); });
page.on('request', (r) => { const p = new URL(r.url()).pathname; if (p.startsWith('/api/') && r.method() !== 'GET' && !/^\/api\/v1\/(analysis|calculators|sampling|reliability|doe)\/|\/msa\/studies\/preview\/|\/quality\/preview\/|\/reliability-preview$|(box-cox|johnson)\/fit|distribution-fit/.test(p)) saves.push(`${r.method()} ${p}`); });
await page.goto(APP);
await page.waitForSelector('#f-param', { timeout: 300000 });
await page.getByRole('button', { name: /All statistics/ }).first().click();
await page.locator('[data-card="Bias"]').waitFor({ timeout: 300000 });
const settled = () => page.waitForFunction(() => document.querySelector('[data-card]') && !document.querySelector('[data-state="loading"]') && !/Calculating \d|calculating \d/.test(document.body.innerText)
  && (!document.querySelector('[data-file-summary]') || document.querySelector('[data-file-summary]').dataset.running === 'no'), null, { timeout: 500000 });
await settled();
const buttonsOnStatistics = () => page.getByRole('button', { name: /Enter values|Change values|Load inputs file/ }).count();
check(await buttonsOnStatistics() === 0, 'Statistics has no "Enter values" and no "Load inputs file" button');
check((await page.locator('[data-no-sheet]').innerText()).includes('No card values sheet'), 'without a sheet, Statistics says where to add it');

await page.locator('nav[aria-label="Main"]').getByRole('button', { name: 'Upload CSV' }).first().click();
const [download] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'Download blank card values sheet' }).click()]);
const rows = parseCsv(readFileSync(await download.path(), 'utf-8'));
check(rows.length > 150 && rows.slice(1).every((r) => r[2] === ''), 'Upload CSV gives a blank card values sheet with every box and no value', `${rows.length - 1} rows`);
const sent = [];
// choosing the sheet starts its calculations in the background: none of them may save (and no readings may be uploaded)
const listen = (r) => { if (r.url().includes('/api/') && r.method() !== 'GET' && !/\/api\/v1\/(analysis|calculators|sampling|reliability|doe)\/|\/msa\/studies\/preview\/|\/quality\/preview\/|\/reliability-preview|(box-cox|johnson)\/fit|distribution-fit/.test(r.url())) sent.push(r.url()); };
page.on('request', listen);
await page.getByLabel('Card values file').setInputFiles('../test_data/TEST_ONLY_made_up_inputs.csv');
await page.locator('[data-card-sheet]').waitFor({ timeout: 30000 });
await page.waitForTimeout(500);
page.off('request', listen);
check(sent.length === 0, 'choosing the sheet on Upload CSV uploads and saves nothing', await page.locator('[data-card-sheet] span').innerText());
await page.screenshot({ path: fileURLToPath(new URL('./shots/upload-sheet.png', import.meta.url)), fullPage: true });

await page.getByRole('button', { name: 'See statistics' }).click();
await page.waitForTimeout(800); await settled();
check(await page.locator('[data-file-summary]').count() === 1 && (await page.locator('[data-card="OEE"]').getAttribute('data-state')) === 'value'
  && await page.inputValue('#f-lsl') === '45', 'WITHOUT any reload, Statistics already uses the sheet chosen on Upload CSV', await page.locator('[data-file-summary] [role="status"]').innerText().catch(() => 'no summary'));
await page.reload();                                                  // later visit: the sheet is still known
await page.waitForSelector('#f-param', { timeout: 300000 });
await page.getByRole('button', { name: /All statistics/ }).first().click();
await page.waitForTimeout(800); await settled();
const asked = [];
const count = (r) => { if (/\/api\/v1\/(calculators|analysis|sampling|reliability|doe|msa|quality|assets)/.test(r.url())) asked.push(r.url()); };
page.on('request', count);
await page.getByRole('button', { name: 'Show results' }).click();
await page.waitForTimeout(800); await settled();
page.off('request', count);
const summary = await page.locator('[data-file-summary] [role="status"]').innerText();
const problems = await page.locator('[data-file-problem]').evaluateAll((els) => els.map((e) => [e.dataset.fileProblem, e.textContent]));
console.log(`   ${summary}`);
const NEEDS_OTHER_DATA = new Set();                                       // the sheet and the test readings now cover every card
check(problems.every(([card]) => NEEDS_OTHER_DATA.has(card)), 'only cards whose data a readings file cannot hold are left', problems.map(([c]) => c).join('; '));
const states = await page.$$eval('[data-card]', (els) => els.map((e) => [e.dataset.card, e.dataset.state, e.querySelector('p[title]')?.getAttribute('title') || '', e.innerText]));
const bad = states.filter(([card, state, , text]) => FORMS[card] && !problems.some(([p]) => p === card) && (state !== 'value' || /NaN|undefined|\bnull\b|\[object/.test(text)));
const dashes = states.filter(([, state, , text]) => state === 'value' && /(^|\n)[^\n]*\u2014/.test(text.split('\n')[1] ?? ''));
console.log(`   cards whose VALUE still contains a dash: ${dashes.map(([c]) => c).join('; ') || 'none'}`);
check(states.every((x) => x[1] === 'value'), `every one of the ${states.length} cards shows a value`);
check(bad.length === 0 && asked.length >= 40, 'pressing only Show results calculates the sheet’s cards', `${asked.length} card requests; ${bad.map(([c]) => c).join(', ')}`);
check(await page.inputValue('#f-lsl') === '45' && await page.inputValue('#f-usl') === '55', 'the sheet’s limits are used for its parameter');
console.log(`   after Show results: ${states.filter((x) => x[1] === 'value').length} of ${states.length} cards show a value; the others:`);
for (const [card, state, why] of states.filter((x) => x[1] !== 'value')) console.log(`     ${card} — ${why.slice(0, 120)}`);
check(await buttonsOnStatistics() === 0, 'still no card buttons on Statistics');
await page.screenshot({ path: fileURLToPath(new URL('./shots/show-results-all.png', import.meta.url)), fullPage: true });

await page.locator('nav[aria-label="Main"]').getByRole('button', { name: 'Upload CSV' }).first().click();
await page.getByRole('button', { name: 'Remove sheet' }).click();
check(await page.locator('[data-card-sheet]').count() === 0, 'Remove sheet forgets it');
// leave the sheet chosen? No: the person chooses it themselves.
check(saves.length === 0, 'no request that saves was sent', saves.slice(0, 3).join(' | '));
check(serverErrors.length === 0, 'no server errors', serverErrors.slice(0, 3).join(' | '));
check(errors.length === 0, 'no page errors', errors.slice(0, 3).join(' | '));
await browser.close();
console.log(failures ? `\n${failures} check(s) failed` : '\nAll inputs-file checks passed');
process.exit(failures ? 1 : 0);
