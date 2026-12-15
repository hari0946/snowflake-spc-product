// The two made-up test files, uploaded through the Upload page (measurements, then defect records), then every one of the 57 charts on the Charts page.
// ONLY for a backend that holds nothing else (the in-memory test server), or, on Snowflake, with the owner's approval.
//   APP=http://localhost:5175 node e2e/all-charts-two-files.e2e.mjs [--no-upload]
// Import tools to check whether a file exists and to read a file.
import { existsSync, readFileSync } from 'node:fs';
// Import a tool that turns a file address into a normal path.
import { fileURLToPath } from 'node:url';
// Import Playwright's Chromium, which drives a real browser for the test.
import { chromium } from 'playwright-core';

// Read the app address from the settings, with a default for local work.
const APP = process.env.APP || 'http://localhost:5175';
// Work out whether to upload the files, unless the option --no-upload was given.
const UPLOAD = !process.argv.includes('--no-upload');
// Read the path of the log file written by the write blocker.
const GUARD_LOG = process.env.GUARD_LOG;                                               // on Snowflake: the write blocker's log; any blocked statement stops the run
// Define a function that reads that log and returns its rows, or an empty list if there is no log.
const log = () => (GUARD_LOG && existsSync(GUARD_LOG) ? readFileSync(GUARD_LOG, 'utf-8').split(/\r?\n/).filter(Boolean).map((l) => JSON.parse(l)) : []);
// Start the list of the two test files.
const FILES = {
  // Point to the measurements test file.
  measurements: fileURLToPath(new URL('../../test_data/TEST_ONLY_measurements_all_charts.csv', import.meta.url)),
  // Point to the defect records test file.
  defects: fileURLToPath(new URL('../../test_data/TEST_ONLY_defects_all_charts.csv', import.meta.url)),
};
// Start the Edge browser without a visible window.
const browser = await chromium.launch({ channel: 'msedge', headless: true });
// Open a new page with a desktop sized window.
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
// Start an empty list to collect errors.
const errors = [];
// Remember every error that the page raises.
page.on('pageerror', (e) => errors.push(e.message));
// Remember every answer from the app's API that is a server error (500 or above).
page.on('response', (r) => { if (r.url().includes('/api/') && r.status() >= 500) errors.push(`${r.status()} ${new URL(r.url()).pathname}`); });
// Open the app in the browser.
await page.goto(APP);
// Find the main menu of the page.
const nav = page.locator('nav[aria-label="Main"]');
// Wait for the menu to appear, up to 5 minutes.
await nav.waitFor({ timeout: 300000 });

// Define a function that uploads one file through the Upload page.
async function upload(kind, file, label) {
  // Click the Upload CSV button in the menu.
  await nav.getByRole('button', { name: 'Upload CSV' }).first().click();
  // Click "Upload another file" if the page offers it.
  if (page.url() && await page.getByRole('button', { name: 'Upload another file' }).count()) await page.getByRole('button', { name: 'Upload another file' }).click();
  // Choose the kind of file (measurements or defect records).
  await page.getByRole('radio', { name: kind }).check();
  // Give the file to the file chooser.
  await page.getByLabel('CSV file').setInputFiles(file);
  // Wait for the "Match your columns" step.
  await page.getByRole('heading', { name: 'Match your columns' }).waitFor({ timeout: 60000 });
  // Click the button that checks the file.
  await page.getByRole('button', { name: 'Check my file' }).click();
  // Click the button that uploads and saves, once.
  await page.getByRole('button', { name: 'Upload and save' }).click();                 // pressed once
  // Wait until either the success heading or an error message appears.
  await Promise.race([page.getByRole('heading', { name: 'Your file is uploaded' }).waitFor({ timeout: 900000 }), page.getByRole('alert').waitFor({ timeout: 900000 })]);
  // If an error is shown, print it and stop the test.
  if (await page.getByRole('alert').count()) { console.log(`${label}: STOPPED, the page shows: ${await page.getByRole('alert').innerText()}`); process.exit(3); }
  // Read the rows that the write blocker blocked.
  const blocked = log().filter((r) => r.blocked);
  // If any statement was blocked, print it and stop the test.
  if (blocked.length) { console.log(`${label}: STOPPED, a statement was blocked: ${JSON.stringify(blocked.slice(0, 3))}`); process.exit(3); }
  // Print how many rows were saved.
  console.log(`${label}: ${(await page.locator('main').innerText()).replace(/\s+/g, ' ').match(/Rows saved \d+/)?.[0]}`);
}
// Check whether uploading was asked for.
if (UPLOAD) {
  // If so, upload the measurements file.
  await upload(/Measurements/, FILES.measurements, 'measurement file');
  // Then upload the defect records file.
  await upload(/Defect records/, FILES.defects, 'defect file');
}

// Click the "All charts" menu item.
await nav.getByRole('button', { name: /^All charts/ }).first().click();
// Wait for the catalogue of charts to appear.
await page.locator('[data-catalogue]').waitFor({ timeout: 300000 });
// Wait until the page has finished drawing the charts.
await page.waitForFunction(() => !/Drawing \d+ of \d+|Loading your/.test(document.body.innerText), null, { timeout: 900000 });
// Find the form where the readings are chosen.
const form = page.locator('form[aria-label="Readings to chart"]');
// Find the position of the ALL_X measurement in the first drop-down list.
const idx = (await form.locator('select').first().locator('option').allInnerTexts()).findIndex((t) => t.startsWith('ALL_X'));
// If it is not in the list, print a message and stop.
if (idx < 0) { console.log('ALL_X is not in the parameter list'); process.exit(3); }
// Choose ALL_X in the list.
await form.locator('select').first().selectOption({ index: idx });
// Click the "Draw from readings" button.
await form.getByRole('button', { name: 'Draw from readings' }).click();
// Wait 3 seconds.
await page.waitForTimeout(3000);
// Wait until the page has finished drawing again.
await page.waitForFunction(() => !/Drawing \d+ of \d+/.test(document.body.innerText), null, { timeout: 900000 });
// Collect the numbers of the charts that were drawn.
const drawn = await page.$$eval('[data-catalogue] [data-chart]', (els) => els.map((e) => Number(e.dataset.chart)));
// Collect the text of the charts that were not drawn.
const not = await page.$$eval('[data-catalogue] [data-entry-not-drawn]', (els) => els.map((e) => e.innerText.replace(/\s+/g, ' ')));
// Print how many charts were drawn out of 57 and how many were not.
console.log(`\nCHARTS for ORDYN_ALL / ALL_X: drawn ${drawn.length} of 57, not drawn ${not.length}`);
// Print each chart that was not drawn, with its reason.
for (const line of not) console.log('  -', line.slice(0, 260));
// Print the errors that happened, or "none".
console.log('errors:', errors.length ? [...new Set(errors)].join(' | ') : 'none');
// Save a screenshot of the page.
await page.screenshot({ path: fileURLToPath(new URL('./shots/all-charts-two-files.png', import.meta.url)) });
// Close the browser.
await browser.close();
// Exit with 0 if all 57 charts were drawn without errors, otherwise with 1.
process.exit(drawn.length === 57 && !errors.length ? 0 : 1);
