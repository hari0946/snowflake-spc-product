// ONE approved upload of the test file to SPC_APP.DEV through the page, then Statistics and Plant health on that data. The backend MUST be one that lets
// only the approved changes through (and logs to GUARD_LOG). The upload button is pressed once; nothing is retried. Stops at once if the new parameter ID
// is already in use or anything is blocked.
//   APP=http://localhost:5174 GUARD_LOG=<statements.jsonl> OLD_IDS=1,101,... node e2e/dev-upload.e2e.mjs
// Import tools to check a file, create a folder and read a file.
import { existsSync, mkdirSync, readFileSync } from 'node:fs';
// Import a tool that turns a file address into a normal path.
import { fileURLToPath } from 'node:url';
// Import Playwright's Chromium, which drives a real browser for the test.
import { chromium } from 'playwright-core';
// Import the number formatter that the app's cards use.
import { num as statNum } from '../src/lib/format.js';        // only to write my own numbers the way the cards write them

// Read the app address from the settings, with a default for local work.
const APP = process.env.APP || 'http://localhost:5174';
// Read the path of the log file written by the write blocker.
const GUARD_LOG = process.env.GUARD_LOG;
// Read the list of parameter ids that already exist.
const OLD_IDS = new Set((process.env.OLD_IDS || '').split(',').filter(Boolean).map(Number));
// Stop with an error if the log path or the list of ids is missing.
if (!GUARD_LOG || OLD_IDS.size === 0) throw new Error('GUARD_LOG and OLD_IDS are required');
// Point to the test CSV file.
const CSV = fileURLToPath(new URL('../../backend/tests/data/ordyn_upload_test.csv', import.meta.url));
// Set the folder for the screenshots.
const SHOTS = new URL('./shots/', import.meta.url);
// Create that folder if it does not exist.
mkdirSync(SHOTS, { recursive: true });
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

// Read the values of the file, which are in the fourth column.
const x = readFileSync(CSV, 'utf-8').trim().split('\n').slice(1).map((l) => Number(l.split(',')[3]));
// Count the values.
const n = x.length;
// Sort the values.
const sorted = [...x].sort((a, b) => a - b);
// Work out the mean.
const mean = x.reduce((a, b) => a + b, 0) / n;
// Work out the sample variance.
const variance = x.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1);

// Start the Edge browser without a visible window.
const browser = await chromium.launch({ channel: 'msedge', headless: true });
// Open a new page with a desktop sized window.
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
// Start an empty list of page errors.
const errors = [];
// Start an empty list of requests that were sent.
const sent = [];
// Start an empty list of server errors.
const serverErrors = [];
// Remember every error that the page raises.
page.on('pageerror', (e) => errors.push(e.message));
// Remember each request to the API.
page.on('request', (r) => { if (r.url().includes('/api/')) sent.push(`${r.method()} ${new URL(r.url()).pathname}${new URL(r.url()).search}`); });
// Remember each answer that is a server error.
page.on('response', (r) => { if (r.url().includes('/api/') && r.status() >= 500) serverErrors.push(`${r.status()} ${r.url()}`); });
// Define a function that saves a screenshot with a given name.
const shot = (name, full = false) => page.screenshot({ path: fileURLToPath(new URL(`devup-${name}.png`, SHOTS)), fullPage: full });
// Define a function that clicks a menu button by name.
const menu = (name) => page.locator('nav[aria-label="Main"]').getByRole('button', { name }).first().click();

// Open the app in the browser.
await page.goto(APP);
// Wait for the parameter list to appear.
await page.waitForSelector('#f-param', { timeout: 600000 });
// Open the Upload CSV page.
await menu('Upload CSV');
// Click "Choose file" and catch the file chooser.
const [chooser] = await Promise.all([page.waitForEvent('filechooser'), page.getByRole('button', { name: 'Choose file', exact: true }).click()]);
// Give the file to the chooser.
await chooser.setFiles(CSV);
// Wait for the "Match your columns" step.
await page.getByRole('heading', { name: 'Match your columns' }).waitFor();
// Click the button that checks the file.
await page.getByRole('button', { name: 'Check my file' }).click();
// Stop if a statement was blocked.
stopIfBlocked('before the upload');
// Check that nothing was sent or written before the upload button was pressed.
check(!sent.some((s) => s.startsWith('POST') && s.includes('/readings')) && !log().some((r) => /approved/.test(r.kind || '')), 'nothing was sent or written before the upload button');
// Save a screenshot before the upload.
await shot('1-before');

// Click "Upload and save", once.
await page.getByRole('button', { name: 'Upload and save' }).click();
// Wait until either the success heading or an error message appears.
await Promise.race([page.getByRole('heading', { name: 'Your file is uploaded' }).waitFor({ timeout: 600000 }), page.getByRole('alert').waitFor({ timeout: 600000 })]);
// If an error is shown, save a screenshot and stop.
if (await page.getByRole('alert').count()) { await shot('failed', true); stop(`the page shows: ${await page.getByRole('alert').innerText()} | blocked: ${log().filter((r) => r.blocked).length}`); }
// Stop if a statement was blocked.
stopIfBlocked('during the upload');
// Read the text of the result page.
const result = await page.locator('main').innerText();
// Read the cells of the first row of the result table.
const row = await page.locator('main table tbody tr').first().locator('td').allInnerTexts();
// Read the new parameter id.
const paramId = Number(row[2]);
// Save a screenshot of the result.
await shot('2-uploaded', true);
// Print the new parameter.
console.log(`new parameter: machine ${row[0]}, tag ${row[1]}, PARAM_ID ${row[2]}`);
// Stop if the new parameter id is already in use.
if (!Number.isInteger(paramId) || OLD_IDS.has(paramId)) stop(`the new PARAM_ID ${row[2]} is ALREADY IN USE (or not a number). Nothing else is checked.`);
// Check that the new parameter id was not used before.
check(true, `the new PARAM_ID ${paramId} was not used before`);
// Check that the page shows the number of rows saved and the first and last time.
check(new RegExp(`Rows saved\\s*${n}\\b`).test(result) && result.includes('2026-01-02 08:00:00 UTC to 2026-01-02 08:39:00 UTC'), `the page shows ${n} rows saved with the file's first and last time`);

// Click "See statistics".
await page.getByRole('button', { name: 'See statistics' }).click();
// Wait for the parameter list.
await page.waitForSelector('#f-param', { timeout: 600000 });
// Choose the new parameter.
await page.selectOption('#f-param', String(paramId));
// Wait until the statistics have been worked out.
await page.waitForFunction(() => document.querySelector('[data-card]') && !document.querySelector('[data-state="loading"]') && !/Calculating \d/.test(document.body.innerText), null, { timeout: 600000 });
// Stop if a statement was blocked.
stopIfBlocked('statistics');
// Read the text of the form that says which readings are used.
const form = await page.locator('form[aria-label="Readings used"]').innerText();
// Check that statistics use all the uploaded readings.
check(form.includes('ORDYN_UPLOAD_CHECK') && new RegExp(`Used ${n} `).test(form), `Statistics on Snowflake uses all ${n} uploaded readings`);
// Define a function that reads the value of a card.
const value = async (name) => (await page.locator(`[data-card="${name}"]`).innerText()).split('\n').map((s) => s.trim()).filter(Boolean)[1];
// Loop over several statistics that this test works out by itself.
for (const [name, mine] of [['Mean', mean], ['Median', (sorted[n / 2 - 1] + sorted[n / 2]) / 2], ['Sample variance', variance], ['Sample standard deviation', Math.sqrt(variance)], ['Range', sorted[n - 1] - sorted[0]]]) {
  // Read the value that the page shows.
  const shown = await value(name);
  // Check that it equals the test's own calculation.
  check(shown === statNum(mine), `Statistics "${name}" equals my own calculation from the file`, `page ${shown}, file ${statNum(mine)}`);
}
// Read the state of every card.
const states = await page.$$eval('[data-card]', (els) => els.map((e) => e.dataset.state));
// Check that all 117 cards are shown.
check(states.length === 117, 'all 117 cards are shown', `${states.filter((s) => s === 'value').length} with a value`);
// Save a screenshot of the statistics.
await shot('3-statistics', true);

// Open the Plant health page.
await menu('Plant health');
// Wait for the new machine to appear.
await page.locator('[data-machine="ORDYN_TEST"]').waitFor({ timeout: 600000 });
// Check that it shows no saved warning and no health rating.
check((await page.locator('[data-machine="ORDYN_TEST"]').innerText()).includes('No saved warning is waiting'), 'Plant health shows the new machine, with no saved warning and no health rating');
// Save a screenshot of Plant health.
await shot('4-plant', true);
// Ask the API for the list of charts.
const charts = await (await page.request.get(`${APP}/api/v1/charts`)).json();
// Check that the upload created no chart.
check(!charts.data.some((c) => c.param_id === paramId), 'the upload created no chart', `${charts.data.length} charts, none of the new parameter`);

// Stop if a statement was blocked.
stopIfBlocked('at the end');
// Collect the approved changes from the log.
const writes = log().filter((r) => r.kind?.startsWith('approved'));
// Check that exactly the three approved changes were made.
check(JSON.stringify(writes.map((r) => r.kind).filter((k) => k !== 'approved rows')) === JSON.stringify(['approved parameter', 'approved rows (bulk)', 'approved audit']), 'exactly the three approved changes went to Snowflake, each once', writes.map((r) => r.kind).join(', '));
// Check that the page sent one upload request.
check(sent.filter((s) => s.startsWith('POST')).length === 1, 'the pages sent one upload request', sent.filter((s) => s.startsWith('POST')).join(' ; '));
// Check that there were no server errors.
check(serverErrors.length === 0, 'no server errors', serverErrors.slice(0, 3).join(' | '));
// Check that the page had no errors.
check(errors.length === 0, 'no page errors', errors.slice(0, 3).join(' | '));
// Close the browser.
await browser.close();
// Print how many checks failed, or that all passed.
console.log(failures ? `\n${failures} check(s) failed` : '\nThe DEV upload checks passed');
// Exit with 1 if any check failed, otherwise 0.
process.exit(failures ? 1 : 0);
