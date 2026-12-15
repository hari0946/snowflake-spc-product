// The user asked for it: ONE upload of MADE-UP test readings through the Upload page into SPC_APP.DEV on the new account, then Statistics (with the test card
// sheet) and Charts on that data. The backend MUST be the one that allows only the upload's writes and logs them to GUARD_LOG. Nothing is retried.
// UPLOAD=no repeats only the page checks on the data already there.
//   APP=http://localhost:5174 GUARD_LOG=<statements.jsonl> node e2e/new-account-check.e2e.mjs
// Import tools to check a file, create a folder, read a file and write a file.
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
// Import a tool that turns a file address into a normal path.
import { fileURLToPath } from 'node:url';
// Import Playwright's Chromium, which drives a real browser for the test.
import { chromium } from 'playwright-core';
// Import the number formatter that the app's cards use.
import { num as statNum } from '../src/lib/format.js';
// Import the made-up readings file text.
import { TEST_CSV } from './testValues.mjs';

// Read the app address from the settings, with a default for local work.
const APP = process.env.APP || 'http://localhost:5174';
// Read the path of the log file written by the write blocker.
const GUARD_LOG = process.env.GUARD_LOG;
// Work out whether to upload, unless UPLOAD=no was given.
const UPLOAD = process.env.UPLOAD !== 'no';
// Stop with an error if there is no log path.
if (!GUARD_LOG) throw new Error('GUARD_LOG is required');
// Point to the readings test file.
const CSV = fileURLToPath(new URL('../../test_data/TEST_ONLY_readings.csv', import.meta.url));
// Point to the card values sheet.
const SHEET = fileURLToPath(new URL('../../test_data/TEST_ONLY_made_up_inputs.csv', import.meta.url));
// Point to the results file that this test writes.
const RESULTS = fileURLToPath(new URL('../../test_data/TEST_ONLY_statistics_results.csv', import.meta.url));
// Create the folder for the screenshots.
mkdirSync(new URL('./shots/', import.meta.url), { recursive: true });
// Start a count of failed checks.
let failures = 0;
// Define a check function that prints PASS or FAIL for each check and counts failures.
const check = (ok, label, extra = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${extra ? `  (${extra})` : ''}`); if (!ok) failures += 1; };
// Define a function that reads the log and returns its rows.
const log = () => (existsSync(GUARD_LOG) ? readFileSync(GUARD_LOG, 'utf-8').split('\n').filter(Boolean).map((l) => JSON.parse(l)) : []);
// Define a function that prints why the test stopped and exits.
const stop = (why) => { console.log(`STOPPED: ${why}`); process.exit(3); };
// Define a function that stops the test if any statement was blocked.
const stopIfBlocked = (where) => { const b = log().filter((r) => r.blocked); if (b.length) stop(`a statement was blocked (${where}): ${JSON.stringify(b.slice(0, 3))}`); };
// Define a function that asks the API for the list of parameters.
const parameters = async () => (await (await fetch(`${APP}/api/v1/parameters`)).json()).data;

// Check whether an upload was asked for.
if (UPLOAD) {
  // If the app already has parameters, stop so that nothing is uploaded twice.
  if ((await parameters()).length) stop('the app already has parameters: nothing is uploaded');
  // Write the test readings to the file.
  writeFileSync(CSV, `${TEST_CSV}\n`, 'utf-8');
}
// Read the test file and split it into rows and columns, without the header.
const rows = readFileSync(CSV, 'utf-8').trim().split('\n').slice(1).map((l) => l.split(','));

// Start the Edge browser without a visible window.
const browser = await chromium.launch({ channel: 'msedge', headless: true });
// Open a new page with a desktop sized window.
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
// Start empty lists for errors and server errors.
const errors = []; const serverErrors = [];
// Remember every error that the page raises.
page.on('pageerror', (e) => errors.push(e.message));
// Remember every answer that is a server error.
page.on('response', (r) => { if (r.url().includes('/api/') && r.status() >= 500) serverErrors.push(`${r.status()} ${new URL(r.url()).pathname}`); });
// Define a function that saves a screenshot with a given name.
const shot = (name) => page.screenshot({ path: fileURLToPath(new URL(`./shots/new-${name}.png`, import.meta.url)), fullPage: true });
// Define a function that clicks a menu button by name.
const menu = (name) => page.locator('nav[aria-label="Main"]').getByRole('button', { name }).first().click();
// Set a long waiting time of 15 minutes.
const LONG = 900000;

// Open the app.
await page.goto(APP);
// Open the Upload CSV page.
await menu('Upload CSV');
// Check whether an upload was asked for.
if (UPLOAD) {
  // If so, click "Choose file" and catch the file chooser.
  const [chooser] = await Promise.all([page.waitForEvent('filechooser'), page.getByRole('button', { name: 'Choose file', exact: true }).click()]);
  // Give the file to the chooser.
  await chooser.setFiles(CSV);
  // Wait for the "Match your columns" step.
  await page.getByRole('heading', { name: 'Match your columns' }).waitFor();
  // Click the button that checks the file.
  await page.getByRole('button', { name: 'Check my file' }).click();
  // Click the button that uploads and saves.
  await page.getByRole('button', { name: 'Upload and save' }).click();
  // Wait until either the success heading or an error message appears.
  await Promise.race([page.getByRole('heading', { name: 'Your file is uploaded' }).waitFor({ timeout: LONG }), page.getByRole('alert').waitFor({ timeout: LONG })]);
  // If an error is shown, save a screenshot and stop.
  if (await page.getByRole('alert').count()) { await shot('failed'); stop(`the page shows: ${await page.getByRole('alert').innerText()}`); }
  // Stop if a statement was blocked.
  stopIfBlocked('upload');
  // Save a screenshot after the upload.
  await shot('1-uploaded');
  // Check that the page shows the right number of rows saved.
  check(new RegExp(`Rows saved\\s*${rows.length}\\b`).test(await page.locator('main').innerText()), `the Upload page shows ${rows.length} rows saved`);
}
// Read the parameters that are stored now.
const stored = await parameters();
// Print them.
console.log(`   parameters: ${stored.map((p) => `${p.machine_id}/${p.tag} ID ${p.param_id}`).join('; ')}`);
// Collect their ids.
const ids = stored.map((p) => p.param_id);
// Check that there are two parameters, each with its own id.
check(stored.length === 2 && new Set(ids).size === 2, 'two parameters, each with its own ID');

// Give the card values sheet to the Upload page.
await page.getByLabel('Card values file').setInputFiles(SHEET);
// Wait for the sheet to be shown.
await page.locator('[data-card-sheet]').waitFor({ timeout: 30000 });
// Open the Statistics page.
await menu('Statistics');
// Wait for the parameter list.
await page.waitForSelector('#f-param', { timeout: LONG });
// Click "All statistics".
await page.getByRole('button', { name: /All statistics/ }).first().click();
// Define a function that waits until every card has settled.
const settled = () => page.waitForFunction(() => document.querySelector('[data-card]') && !document.querySelector('[data-state="loading"]') && !/Calculating \d|calculating \d/.test(document.body.innerText)
  // Also wait until the file of values has been worked through.
  && (!document.querySelector('[data-file-summary]') || document.querySelector('[data-file-summary]').dataset.running === 'no'), null, { timeout: LONG });
// Wait a little and then wait until the cards have settled.
await page.waitForTimeout(1500); await settled();
// Note the start time.
const started = Date.now();
// Click "Show results".
await page.getByRole('button', { name: 'Show results' }).click();
// Wait a little and then wait until the cards have settled.
await page.waitForTimeout(1500); await settled();
// Print how long it took.
console.log(`   Show results finished in ${Math.round((Date.now() - started) / 1000)} s`);
// Stop if a statement was blocked.
stopIfBlocked('statistics');
// Save a screenshot of the statistics.
await shot('2-statistics');
// Read the summary of the sheet, or a default text.
const summary = await page.locator('[data-file-summary] [role="status"]').innerText().catch(() => 'no sheet summary');
// Print the summary.
console.log(`   ${summary}`);
// Read the state of every card.
const states = await page.$$eval('[data-card]', (els) => els.map((e) => [e.dataset.card, e.dataset.state, e.querySelector('p[title]')?.getAttribute('title') || '', e.innerText]));
// Define a helper that puts text in quotes.
const quote = (v) => (/[",\r\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v);
// Write the results of every card to a file.
writeFileSync(RESULTS, `﻿${[['CARD', 'STATE', 'TEXT ON THE CARD (made-up test data)'], ...states.map(([c, s, , t]) => [c, s, t.split('\n').slice(1).join(' | ')])].map((r) => r.map(quote).join(',')).join('\r\n')}\r\n`, 'utf-8');
// Collect the cards that show a value.
const withValue = states.filter((x) => x[1] === 'value');
// Check that all 117 cards show a value.
check(states.length === 117 && withValue.length === 117, `${withValue.length} of ${states.length} cards show a value`);
// Print each card that has no value, with its reason.
for (const [card, state, why, text] of states.filter((x) => x[1] !== 'value')) console.log(`     ${card} [${state}] ${(why || text.split('\n').slice(1).join(' ')).slice(0, 200)}`);
// Check that no card shows NaN, undefined or [object.
check(!states.some((x) => x[1] === 'value' && /NaN|undefined|\[object/.test(x[3])), 'no card shows NaN, undefined or [object');

// my own calculation from the file, for the parameter and time range the page shows
// Read the text of the form that says which readings are used.
const form = await page.locator('form[aria-label="Readings used"]').innerText();
// Print the line that says how many readings are used.
console.log(`   ${(form.match(/Used [^\n]*/) || ['(no "Used" line)'])[0]}`);
// Read the id of the parameter that is chosen.
const chosenId = await page.inputValue('#f-param');
// Find that parameter in the stored list.
const chosen = stored.find((p) => String(p.param_id) === chosenId);
// Read how many readings are used.
const used = Number((form.match(/Used (\d+) /) || [])[1]);
// Read the chosen product, if there is one.
const product = await page.inputValue('#f-product').catch(() => '');
// Collect the file's values for that parameter and product.
const x = rows.filter((r) => r[1] === chosen.tag && (!product || r[5] === product)).map((r) => Number(r[3]));
// Check whether the count matches the file.
if (x.length === used) {
  // If so, work out the mean of the file's values.
  const mean = x.reduce((a, b) => a + b, 0) / x.length;
  // Work out the sample variance.
  const variance = x.reduce((a, b) => a + (b - mean) ** 2, 0) / (x.length - 1);
  // Define a function that reads the value of a card.
  const value = async (name) => (await page.locator(`[data-card="${name}"]`).innerText()).split('\n').map((s) => s.trim()).filter(Boolean)[1];
  // Loop over three statistics that this test works out by itself.
  for (const [name, mine] of [['Mean', mean], ['Sample variance', variance], ['Sample standard deviation', Math.sqrt(variance)]]) {
    // Read the value that the page shows.
    const shown = await value(name);
    // Check that it equals the test's own calculation.
    check(shown === statNum(mine), `"${name}" equals my own calculation from the file`, `page ${shown}, file ${statNum(mine)}`);
  }
// Otherwise, report that the number of readings does not match the file.
} else check(false, 'the number of readings used matches the file', `page ${used}, file ${x.length}, ${chosen.tag} ${product}`);

// Open the All charts page.
await menu(/^All charts/);
// Wait for the catalogue of charts.
await page.locator('[data-catalogue]').waitFor({ timeout: LONG });
// Wait 3 seconds.
await page.waitForTimeout(3000);
// Wait until the page has finished drawing the charts.
await page.waitForFunction(() => !/Drawing \d+ of \d+|Loading your/.test(document.body.innerText), null, { timeout: LONG });
// Save a screenshot of the charts.
await shot('3-charts');
// Collect the charts that were not drawn.
const notDrawn = await page.$$eval('[data-catalogue] [data-entry-not-drawn]', (els) => els.map((e) => e.innerText));
// Count the charts that were drawn.
const drawn = await page.locator('[data-catalogue] [data-chart]').count();
// Print the counts.
console.log(`   charts drawn from the readings: ${drawn}; not drawn: ${notDrawn.length}`);
// Print each chart that was not drawn, with its reason.
for (const line of notDrawn) console.log(`     ${line.slice(0, 220)}`);
// Check that all 57 charts are drawn or have a reason.
check(drawn + notDrawn.length === 57, 'every one of the 57 charts is drawn or has a reason');

// Stop if a statement was blocked.
stopIfBlocked('end');
// Collect the writes that were allowed.
const writes = log().filter((r) => !r.blocked).map((r) => r.kind);
// Print them.
console.log(`   writes sent to Snowflake by this server so far: ${writes.join(', ') || 'none'}`);
// Check that there were no server errors.
check(serverErrors.length === 0, 'no server errors', [...new Set(serverErrors)].slice(0, 6).join(' | '));
// Check that the page had no errors.
check(errors.length === 0, 'no page errors', errors.slice(0, 3).join(' | '));
// Close the browser.
await browser.close();
// Print how many checks failed, or that all passed.
console.log(failures ? `\n${failures} check(s) failed` : '\nAll checks passed');
// Exit with 1 if any check failed, otherwise 0.
process.exit(failures ? 1 : 0);
