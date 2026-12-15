// The user's flow: on Upload CSV download the blank card values sheet and choose the filled one; on Statistics press ONLY Show results. Made-up TEST values.
// ONLY for the in-memory backend: it first uploads a made-up two-parameter readings file.
//   APP=http://localhost:5175 node e2e/inputs-file.e2e.mjs
// Import tools to create a folder and read a file.
import { mkdirSync, readFileSync } from 'node:fs';
// Import a tool that turns a file address into a normal path.
import { fileURLToPath } from 'node:url';
// Import Playwright's Chromium, which drives a real browser for the test.
import { chromium } from 'playwright-core';
// Import the list of card forms.
import { FORMS } from '../src/stats/forms.js';
// Import the function that reads a CSV file.
import { parseCsv } from '../src/stats/inputsFile.js';
// Import the made-up readings file text.
import { TEST_CSV } from './testValues.mjs';

// Read the app address from the settings, with a default for local work.
const APP = process.env.APP || 'http://localhost:5175';
// Create the folder for the screenshots.
mkdirSync(new URL('./shots/', import.meta.url), { recursive: true });
// Start a count of failed checks.
let failures = 0;
// Define a check function that prints PASS or FAIL for each check and counts failures.
const check = (ok, label, extra = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${extra ? `  (${extra})` : ''}`); if (!ok) failures += 1; };
// Define a function that asks the API for the list of parameters.
const parameters = async () => (await (await fetch(`${APP}/api/v1/parameters`)).json()).data;
// Stop with an error if the backend holds any other parameters, because the test is only for the test backend.
if ((await parameters()).some((p) => p.machine_id !== 'ORDYN_TEST' && p.machine_id !== 'ORDYN_FORMS')) throw new Error('this test only runs against the in-memory test backend');
// Check whether the test parameter is missing.
if (!(await parameters()).some((p) => p.tag === 'TEST_X')) {
  // If so, make a form for the upload.
  const body = new FormData();
  // Add the test readings as a file.
  body.append('file', new Blob([TEST_CSV], { type: 'text/csv' }), 'forms_test.csv');
  // Send it to the app.
  const r = await fetch(`${APP}/api/v1/readings/csv`, { method: 'POST', body });
  // Stop with an error if the upload failed.
  if (r.status !== 201) throw new Error(`could not load the test file: ${r.status}`);
}
// Start the Edge browser without a visible window.
const browser = await chromium.launch({ channel: 'msedge', headless: true });
// Open a new page with a desktop sized window that accepts downloads.
const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, acceptDownloads: true });
// Start empty lists for errors, server errors and requests that save.
const errors = []; const serverErrors = []; const saves = [];
// Remember every error that the page raises.
page.on('pageerror', (e) => errors.push(e.message));
// Remember every answer that is a server error.
page.on('response', (r) => { if (r.url().includes('/api/') && r.status() >= 500) serverErrors.push(`${r.status()} ${new URL(r.url()).pathname}`); });
// Remember every request that saves something.
page.on('request', (r) => { const p = new URL(r.url()).pathname; if (p.startsWith('/api/') && r.method() !== 'GET' && !/^\/api\/v1\/(analysis|calculators|sampling|reliability|doe)\/|\/msa\/studies\/preview\/|\/quality\/preview\/|\/reliability-preview$|(box-cox|johnson)\/fit|distribution-fit/.test(p)) saves.push(`${r.method()} ${p}`); });
// Open the app.
await page.goto(APP);
// Wait for the parameter list.
await page.waitForSelector('#f-param', { timeout: 300000 });
// Click "All statistics".
await page.getByRole('button', { name: /All statistics/ }).first().click();
// Wait for the Bias card.
await page.locator('[data-card="Bias"]').waitFor({ timeout: 300000 });
// Define a function that waits until every card has settled.
const settled = () => page.waitForFunction(() => document.querySelector('[data-card]') && !document.querySelector('[data-state="loading"]') && !/Calculating \d|calculating \d/.test(document.body.innerText)
  // Also wait until the file of values has been worked through.
  && (!document.querySelector('[data-file-summary]') || document.querySelector('[data-file-summary]').dataset.running === 'no'), null, { timeout: 500000 });
// Wait until the page has settled.
await settled();
// Define a function that counts the buttons for entering values.
const buttonsOnStatistics = () => page.getByRole('button', { name: /Enter values|Change values|Load inputs file/ }).count();
// Check that Statistics has no such buttons.
check(await buttonsOnStatistics() === 0, 'Statistics has no "Enter values" and no "Load inputs file" button');
// Check that Statistics says where to add a card values sheet.
check((await page.locator('[data-no-sheet]').innerText()).includes('No card values sheet'), 'without a sheet, Statistics says where to add it');

// Open the Upload CSV page.
await page.locator('nav[aria-label="Main"]').getByRole('button', { name: 'Upload CSV' }).first().click();
// Click the button that downloads the blank sheet.
const [download] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'Download blank card values sheet' }).click()]);
// Read the downloaded sheet.
const rows = parseCsv(readFileSync(await download.path(), 'utf-8'));
// Check that it has many rows and that every value box is empty.
check(rows.length > 150 && rows.slice(1).every((r) => r[2] === ''), 'Upload CSV gives a blank card values sheet with every box and no value', `${rows.length - 1} rows`);
// Start an empty list of requests that save.
const sent = [];
// choosing the sheet starts its calculations in the background: none of them may save (and no readings may be uploaded)
// Define a function that remembers any request that would save something.
const listen = (r) => { if (r.url().includes('/api/') && r.method() !== 'GET' && !/\/api\/v1\/(analysis|calculators|sampling|reliability|doe)\/|\/msa\/studies\/preview\/|\/quality\/preview\/|\/reliability-preview|(box-cox|johnson)\/fit|distribution-fit/.test(r.url())) sent.push(r.url()); };
// Start listening for requests.
page.on('request', listen);
// Choose the filled card values file.
await page.getByLabel('Card values file').setInputFiles('../test_data/TEST_ONLY_made_up_inputs.csv');
// Wait for the sheet to be shown.
await page.locator('[data-card-sheet]').waitFor({ timeout: 30000 });
// Wait half a second.
await page.waitForTimeout(500);
// Stop listening.
page.off('request', listen);
// Check that choosing the sheet saved and uploaded nothing.
check(sent.length === 0, 'choosing the sheet on Upload CSV uploads and saves nothing', await page.locator('[data-card-sheet] span').innerText());
// Save a screenshot.
await page.screenshot({ path: fileURLToPath(new URL('./shots/upload-sheet.png', import.meta.url)), fullPage: true });

// Click "See statistics".
await page.getByRole('button', { name: 'See statistics' }).click();
// Wait a little and then wait until the cards have settled.
await page.waitForTimeout(800); await settled();
// Check that the sheet is used without reloading the page.
check(await page.locator('[data-file-summary]').count() === 1 && (await page.locator('[data-card="OEE"]').getAttribute('data-state')) === 'value'
  // Check that the lower limit comes from the sheet.
  && await page.inputValue('#f-lsl') === '45', 'WITHOUT any reload, Statistics already uses the sheet chosen on Upload CSV', await page.locator('[data-file-summary] [role="status"]').innerText().catch(() => 'no summary'));
// Reload the page.
await page.reload();                                                  // later visit: the sheet is still known
// Wait for the parameter list.
await page.waitForSelector('#f-param', { timeout: 300000 });
// Click "All statistics".
await page.getByRole('button', { name: /All statistics/ }).first().click();
// Wait a little and then wait until the cards have settled.
await page.waitForTimeout(800); await settled();
// Start an empty list of card requests.
const asked = [];
// Define a function that remembers the card requests.
const count = (r) => { if (/\/api\/v1\/(calculators|analysis|sampling|reliability|doe|msa|quality|assets)/.test(r.url())) asked.push(r.url()); };
// Start listening for them.
page.on('request', count);
// Click "Show results".
await page.getByRole('button', { name: 'Show results' }).click();
// Wait a little and then wait until the cards have settled.
await page.waitForTimeout(800); await settled();
// Stop listening.
page.off('request', count);
// Read the summary of the sheet.
const summary = await page.locator('[data-file-summary] [role="status"]').innerText();
// Read the problems that the page reports for the sheet.
const problems = await page.locator('[data-file-problem]').evaluateAll((els) => els.map((e) => [e.dataset.fileProblem, e.textContent]));
// Print the summary.
console.log(`   ${summary}`);
// List the cards that need other data (none are left).
const NEEDS_OTHER_DATA = new Set();                                       // the sheet and the test readings now cover every card
// Check that only those cards are left with a problem.
check(problems.every(([card]) => NEEDS_OTHER_DATA.has(card)), 'only cards whose data a readings file cannot hold are left', problems.map(([c]) => c).join('; '));
// Read the state of every card.
const states = await page.$$eval('[data-card]', (els) => els.map((e) => [e.dataset.card, e.dataset.state, e.querySelector('p[title]')?.getAttribute('title') || '', e.innerText]));
// Find the cards with a bad value.
const bad = states.filter(([card, state, , text]) => FORMS[card] && !problems.some(([p]) => p === card) && (state !== 'value' || /NaN|undefined|\bnull\b|\[object/.test(text)));
// Find the cards whose value still contains a dash.
const dashes = states.filter(([, state, , text]) => state === 'value' && /(^|\n)[^\n]*\u2014/.test(text.split('\n')[1] ?? ''));
// Print those cards.
console.log(`   cards whose VALUE still contains a dash: ${dashes.map(([c]) => c).join('; ') || 'none'}`);
// Check that every card shows a value.
check(states.every((x) => x[1] === 'value'), `every one of the ${states.length} cards shows a value`);
// Check that pressing only "Show results" calculates the cards of the sheet.
check(bad.length === 0 && asked.length >= 40, 'pressing only Show results calculates the sheet’s cards', `${asked.length} card requests; ${bad.map(([c]) => c).join(', ')}`);
// Check that the limits of the sheet are used.
check(await page.inputValue('#f-lsl') === '45' && await page.inputValue('#f-usl') === '55', 'the sheet’s limits are used for its parameter');
// Print how many cards show a value.
console.log(`   after Show results: ${states.filter((x) => x[1] === 'value').length} of ${states.length} cards show a value; the others:`);
// Print each card that does not show a value, with its reason.
for (const [card, state, why] of states.filter((x) => x[1] !== 'value')) console.log(`     ${card} — ${why.slice(0, 120)}`);
// Check that there are still no card buttons on Statistics.
check(await buttonsOnStatistics() === 0, 'still no card buttons on Statistics');
// Save a screenshot.
await page.screenshot({ path: fileURLToPath(new URL('./shots/show-results-all.png', import.meta.url)), fullPage: true });

// Open the Upload CSV page.
await page.locator('nav[aria-label="Main"]').getByRole('button', { name: 'Upload CSV' }).first().click();
// Click "Remove sheet".
await page.getByRole('button', { name: 'Remove sheet' }).click();
// Check that the sheet is forgotten.
check(await page.locator('[data-card-sheet]').count() === 0, 'Remove sheet forgets it');
// leave the sheet chosen? No: the person chooses it themselves.
// Check that no request that saves was sent.
check(saves.length === 0, 'no request that saves was sent', saves.slice(0, 3).join(' | '));
// Check that there were no server errors.
check(serverErrors.length === 0, 'no server errors', serverErrors.slice(0, 3).join(' | '));
// Check that the page had no errors.
check(errors.length === 0, 'no page errors', errors.slice(0, 3).join(' | '));
// Close the browser.
await browser.close();
// Print how many checks failed, or that all passed.
console.log(failures ? `\n${failures} check(s) failed` : '\nAll inputs-file checks passed');
// Exit with 1 if any check failed, otherwise 0.
process.exit(failures ? 1 : 0);
