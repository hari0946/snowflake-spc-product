// End to end: upload a CSV through the page, then check that Statistics, Charts, Warnings and Plant health show ITS data. Runs ONLY against an EMPTY
// in-memory backend (backend/tests/ui_sqlite_server.py: the real upload route and the real SQL, no Snowflake). It writes, so it stops on anything else.
// Expected values are worked out here from the CSV file itself, not taken from the backend.
//   APP=http://localhost:5175 node e2e/upload-to-pages.e2e.mjs
// Import tools to create a folder and read a file.
import { mkdirSync, readFileSync } from 'node:fs';
// Import a tool that turns a file address into a normal path.
import { fileURLToPath } from 'node:url';
// Import Playwright's Chromium, which drives a real browser for the test.
import { chromium } from 'playwright-core';
// Import the number formatter that the app's cards use.
import { num as statNum } from '../src/lib/format.js';        // only to write my own numbers the way the cards write them

// Read the app address from the settings, with a default for local work.
const APP = process.env.APP || 'http://localhost:5175';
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

// Ask the API for the parameters that exist now.
const before = await (await fetch(`${APP}/api/v1/parameters`)).json();
// Check whether the backend is not empty.
if (!Array.isArray(before.data) || before.data.length !== 0) {
  // If so, print that the test stops, because it writes.
  console.log('STOPPED: the backend behind this app is not the EMPTY in-memory test backend. This test writes, so it does not run.');
  // Stop with exit code 2.
  process.exit(2);
}

// Read the test file and split it into rows and columns, without the header.
const rows = readFileSync(CSV, 'utf-8').trim().split('\n').slice(1).map((l) => l.split(','));
// Collect the values, which are in the fourth column.
const x = rows.map((r) => Number(r[3]));
// Count the values.
const n = x.length;
// Sort the values.
const sorted = [...x].sort((a, b) => a - b);
// Work out the mean.
const mean = x.reduce((a, b) => a + b, 0) / n;
// Work out the sample variance.
const variance = x.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1);
// Work out the median.
const median = (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
// Work out the range.
const range = sorted[n - 1] - sorted[0];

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
const shot = (name, full = false) => page.screenshot({ path: fileURLToPath(new URL(`e2e-${name}.png`, SHOTS)), fullPage: full });
// Define a function that clicks a menu button by name.
const menu = (name) => page.locator('nav[aria-label="Main"]').getByRole('button', { name }).first().click();
// Define a function that reads the text of the main area.
const main = () => page.locator('main').innerText();

// 1. upload through the page
// Open the app.
await page.goto(APP);
// Wait for the message that there are no parameters yet.
await page.getByText('No parameters yet').waitFor({ timeout: 120000 });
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
// Check that nothing was posted before the upload button.
check(!sent.some((s) => s.startsWith('POST')), 'nothing is sent before the upload button is pressed');
// Click the button that uploads and saves.
await page.getByRole('button', { name: 'Upload and save' }).click();
// Wait for the success heading.
await page.getByRole('heading', { name: 'Your file is uploaded' }).waitFor({ timeout: 60000 });
// Read the text of the result.
const done = await main();
// Check that all rows were saved and that both machines are named.
check(new RegExp(`Rows saved\\s*${n}\\b`).test(done) && done.includes('ORDYN_TEST') && done.includes('ORDYN_UPLOAD_CHECK'), `the upload saved all ${n} rows of the file`);
// Check that the first and last times are those of the file.
check(done.includes('2026-01-02 08:00:00 UTC to 2026-01-02 08:39:00 UTC'), 'the first and last reading times are those of the file');
// Save a screenshot.
await shot('1-uploaded');

// 2. Statistics shows the uploaded data
// Click "See statistics".
await page.getByRole('button', { name: 'See statistics' }).click();
// Wait until the cards have settled.
await page.waitForFunction(() => document.querySelector('[data-card]') && !document.querySelector('[data-state="loading"]') && !/Calculating \d/.test(document.body.innerText), null, { timeout: 400000 });
// Read the text of the form that says which readings are used.
const form = await page.locator('form[aria-label="Readings used"]').innerText();
// Check that Statistics lists the new parameter and uses all readings.
check(form.includes('ORDYN_UPLOAD_CHECK') && new RegExp(`Used ${n} `).test(form), `Statistics lists the new parameter and uses all ${n} readings`);
// Define a function that reads the lines of a card.
const card = async (name) => (await page.locator(`[data-card="${name}"]`).innerText()).split('\n').map((s) => s.trim()).filter(Boolean);
// Loop over the statistics that this test works out by itself.
for (const [name, mine] of [['Mean', mean], ['Median', median], ['Sample variance', variance], ['Sample standard deviation', Math.sqrt(variance)], ['Range', range]]) {
  // Read the value that the page shows.
  const shown = (await card(name))[1];
  // Check that it equals the test's own calculation.
  check(shown === statNum(mine), `Statistics "${name}" equals my own calculation from the file`, `page ${shown}, file ${statNum(mine)}`);
}
// Read the state of every card.
const states = await page.$$eval('[data-card]', (els) => els.map((e) => [e.dataset.card, e.dataset.state, e.innerText.replace(/\s+/g, ' ')]));
// Count the cards that show a value.
const valued = states.filter(([, s]) => s === 'value').length;
// Find the cards that show a dash without a reason.
const silent = states.filter(([, s, text]) => s === 'none' && text.split('—')[1]?.trim().length < 5);
// Check that every card has a value or a dash with a reason.
check(states.length === 117 && valued > 30 && silent.length === 0, 'every one of the 117 cards has a value or a dash with a reason', `${valued} with a value`);
// Check that capability says why it has no value without limits.
check((await card('Cp')).join(' ').includes('specification'), 'no specification limits were uploaded, so capability says why it has no value');
// Save a screenshot.
await shot('2-statistics', true);

// 3. Charts: a new parameter has no chart until one is configured
// Open the All charts page.
await menu(/^All charts/);
// Wait for the "Your charts" heading.
await page.getByRole('heading', { name: 'Your charts' }).waitFor();
// Wait for the message that no chart is configured.
await page.getByText('No chart is configured yet.').waitFor({ timeout: 60000 });
// Record that Charts says no chart is configured yet.
check(true, 'Charts says that no chart is configured for the uploaded data yet');
// configure one and freeze its limits through the backend (this page cannot create charts); first 25 readings as the baseline
// Read the id of the uploaded parameter from the API.
const paramId = (await (await fetch(`${APP}/api/v1/parameters`)).json()).data[0].param_id;
// Define a helper that posts JSON to the API and returns the status and the answer.
const post = async (path, body, headers = {}) => { const r = await fetch(APP + path, { method: 'POST', headers: { 'Content-Type': 'application/json', ...headers }, body: JSON.stringify(body) }); return [r.status, await r.json()]; };
// Create an individuals chart with a baseline of the first 25 readings.
const [made, chart] = await post('/api/v1/charts', { param_id: paramId, chart_type: 'I_MR', subgroup_mode: 'column', rule_set: 'WE', baseline_from: '2026-01-02T08:00:00Z', baseline_to: '2026-01-02T08:25:00Z' });
// Check that the backend created the chart.
check(made === 201, 'test setup: the backend creates an I-MR chart', `${made} ${chart.code || ''}`);
// Read the id of the chart.
const chartId = chart.data?.chart_id;
// Freeze the limits of the chart.
const [froze, limit] = await post(`/api/v1/charts/${chartId}/limits/freeze`, {}, { 'X-User': 'e2e test', 'X-Role': 'quality_engineer' });
// Check that the backend froze the limits.
check(froze === 201, 'test setup: the backend freezes its limits from the first 25 readings, with no override', `${froze} ${limit.code || ''} ${String(limit.detail || '').slice(0, 120)}`);
// the standard individuals-chart limits, from the file: centre = mean, sigma = average moving range / 1.128
// Take the first 25 values as the baseline.
const base = x.slice(0, 25);
// Work out the centre line.
const centre = base.reduce((a, b) => a + b, 0) / base.length;
// Work out the average moving range.
const mrBar = base.slice(1).reduce((a, v, i) => a + Math.abs(v - base[i]), 0) / (base.length - 1);
// Work out the upper limit.
const ucl = centre + (3 * mrBar) / 1.128;
// Work out the lower limit.
const lcl = centre - (3 * mrBar) / 1.128;
// Check that the frozen limits equal the test's own calculation.
check(Math.abs(limit.data.cl - centre) < 0.001 && Math.abs(limit.data.ucl - ucl) < 0.005 && Math.abs(limit.data.lcl - lcl) < 0.005, 'the frozen limits equal my own calculation from the file',
  // Give the backend's and the file's values in the message.
  `backend CL ${limit.data?.cl?.toFixed(3)} UCL ${limit.data?.ucl?.toFixed(3)}, file CL ${centre.toFixed(3)} UCL ${ucl.toFixed(3)}`);

// Open the All charts page again.
await menu(/^All charts/);
// Wait for the new chart.
await page.locator(`[data-mine="${chartId}"]`).waitFor({ timeout: 120000 });
// Open the chart.
await page.locator(`[data-mine="${chartId}"]`).click();
// Wait for the detail view.
await page.locator('[data-detail]').waitFor();
// Wait a little.
await page.waitForTimeout(300);
// Read the tables of the detail view.
const tables = await page.$$eval('[data-detail] table', (els) => els.map((t) => [...t.querySelectorAll('tbody tr')].map((r) => [...r.children].map((c) => c.textContent))));
// Read the plotted values from the first table.
const shownValues = tables[0].map((r) => Number(r[2].replace('−', '-')));
// Check that all readings are drawn with the values of the file.
check(tables[0].length === n && shownValues.every((v, i) => Math.abs(v - x[i]) <= 0.0051), `Charts draws all ${n} readings with the values of the file`, `${tables[0].length} rows`);
// Work out the moving ranges from the file.
const mr = x.slice(1).map((v, i) => Math.abs(v - x[i]));
// Check that the moving range panel equals those differences.
check(tables.length === 2 && tables[1].length === n - 1 && tables[1].every((r, i) => Math.abs(Number(r[2]) - mr[i]) <= 0.0051), 'its moving-range panel equals the differences between the readings of the file');
// Find the readings outside the limits.
const outside = x.flatMap((v, i) => (v > ucl || v < lcl ? [i] : []));
// Find the readings shown as signals.
const flagged = tables[0].flatMap((r, i) => (r[3].startsWith('Signal') ? [i] : []));
// Check that every reading outside the limits is a signal.
check(outside.every((i) => flagged.includes(i)), 'every reading outside the limits is shown as a signal', `outside: readings ${outside.map((i) => i + 1).join(', ')}; signals: ${flagged.map((i) => i + 1).join(', ')}`);
// Check that the unusual reading 31 is a signal.
check(tables[0][30][3].startsWith('Signal'), 'the unusual reading of the file (reading 31) is a signal');
// Check that the chart says its limits are frozen.
check((await main()).includes('Frozen limits.'), 'the chart says its limits are frozen');
// Save a screenshot of the chart.
await shot('3-chart', true);
// Press Escape.
await page.keyboard.press('Escape');

// 4. Warnings and Plant health show only SAVED warnings; looking at the chart saved none
// Open the All rules page.
await menu(/^All rules/);
// Wait for the "Stored warnings" heading.
await page.getByRole('heading', { name: 'Stored warnings' }).waitFor();
// Wait for the message that no warnings are stored.
await page.getByText(/No stored warnings for machine ORDYN_TEST/).waitFor({ timeout: 60000 });
// Record that looking at Charts saved no warning.
check(true, 'looking at Charts saved no warning');
// Ask the backend to check the chart and save its warnings.
const checked = await fetch(`${APP}/api/v1/charts/${chartId}/signals?from=2026-01-02T08:00:00Z&to=2026-01-02T08:40:00Z`);
// Read the saved signals.
const saved = (await checked.json()).data.signals;
// Check that the backend stored the warnings.
check(checked.status === 200 && saved.length > 0, 'test setup: the backend chart check (the request that saves) stores the warnings', `${saved.length} signal(s)`);
// Count the cases, which are the different points.
const cases = new Set(saved.map((s) => s.point_id)).size;
// Click "Read the list again".
await page.getByRole('button', { name: 'Read the list again' }).click();
// Wait for the first warning row.
await page.locator('tr[data-signal]').first().waitFor({ timeout: 60000 });
// Check that Warnings lists the stored warnings.
check(await page.locator('tr[data-signal]').count() === cases, 'Warnings lists the stored warnings of the uploaded data', `${cases} case(s)`);
// Save a screenshot.
await shot('4-warnings', true);
// Open the Plant health page.
await menu('Plant health');
// Wait for the machine card.
await page.locator('[data-machine="ORDYN_TEST"]').waitFor({ timeout: 60000 });
// Check that the headline counts them for the machine.
check((await page.locator('[data-headline]').innerText()) === `${cases} saved warning${cases === 1 ? '' : 's'} not closed, on 1 of 1 machine`, 'Plant health counts them for the uploaded machine');
// Save a screenshot.
await shot('5-plant', true);

// Collect the requests that were not plain reads.
const pageWrites = sent.filter((s) => !s.startsWith('GET '));
// Check that the only request that saves is the one upload.
check(JSON.stringify(pageWrites) === JSON.stringify(['POST /api/v1/readings/csv']), 'the only thing the pages sent that saves is the one upload', pageWrites.join(' ; '));
// Check that the pages never sent a request that saves warnings.
check(!sent.some((s) => /\/charts\/\d+\/(signals|status|adjustment-audit)|\/lines\/[^/]+\/status/.test(s)), 'the pages never sent a request that saves warnings');
// Check that there were no server errors.
check(serverErrors.length === 0, 'no server errors', serverErrors.slice(0, 3).join(' | '));
// Check that the page had no errors.
check(errors.length === 0, 'no page errors', errors.slice(0, 3).join(' | '));
// Close the browser.
await browser.close();
// Print how many checks failed, or that all passed.
console.log(failures ? `\n${failures} check(s) failed` : '\nAll upload-to-pages checks passed');
// Exit with 1 if any check failed, otherwise 0.
process.exit(failures ? 1 : 0);
