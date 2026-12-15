// ONE approved upload of the made-up large readings file through the Upload page. Press once, retry nothing, stop at once on anything blocked.
// Import tools to check a file and to read a file.
import { existsSync, readFileSync } from 'node:fs';
// Import a tool that turns a file address into a normal path.
import { fileURLToPath } from 'node:url';
// Import Playwright's Chromium, which drives a real browser for the test.
import { chromium } from 'playwright-core';

// Read the app address from the settings, with a default for local work.
const APP = process.env.APP || 'http://localhost:5174';
// Read the path of the log file written by the write blocker.
const GUARD_LOG = process.env.GUARD_LOG;
// Stop with an error if there is no log path.
if (!GUARD_LOG) throw new Error('GUARD_LOG is required');
// Point to the large test file.
const FILE = fileURLToPath(new URL('../../test_data/TEST_ONLY_readings_large.csv', import.meta.url));
// Define a function that reads the log and returns its rows.
const log = () => (existsSync(GUARD_LOG) ? readFileSync(GUARD_LOG, 'utf-8').split('\n').filter(Boolean).map((l) => JSON.parse(l)) : []);
// Define a function that prints why the test stopped and exits.
const stop = (why) => { console.log(`STOPPED: ${why}`); process.exit(3); };
// Remember how many log rows there were before the test.
const before = log().length;
// Ask the API for the parameters that already exist.
const known = (await (await fetch(`${APP}/api/v1/parameters`)).json()).data;
// Stop if the test machine already exists, so that nothing is uploaded twice.
if (known.some((p) => p.machine_id === 'ORDYN_BIG')) stop('ORDYN_BIG already exists: nothing is uploaded');
// Start the Edge browser without a visible window.
const browser = await chromium.launch({ channel: 'msedge', headless: true });
// Open a new page with a desktop sized window.
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
// Start an empty list of upload requests.
const posts = [];
// Remember every request that posts readings.
page.on('request', (r) => { if (r.method() === 'POST' && r.url().includes('/api/v1/readings')) posts.push(r.url()); });
// Open the app.
await page.goto(APP);
// Find the main menu.
const nav = page.locator('nav[aria-label="Main"]');
// Wait for the menu to appear.
await nav.waitFor({ timeout: 120000 });
// Open the Upload CSV page.
await nav.getByRole('button', { name: 'Upload CSV' }).first().click();
// Give the file to the file chooser.
await page.getByLabel('CSV file').setInputFiles(FILE);
// Wait for the "Match your columns" step.
await page.getByRole('heading', { name: 'Match your columns' }).waitFor({ timeout: 60000 });
// Click the button that checks the file.
await page.getByRole('button', { name: 'Check my file' }).click();
// Stop if anything was written before the upload button.
if (log().length !== before) stop('something was written before the upload button');
// Click the button that uploads and saves, once.
await page.getByRole('button', { name: 'Upload and save' }).click();                  // pressed once
// Wait until either the success heading or an error message appears.
await Promise.race([page.getByRole('heading', { name: 'Your file is uploaded' }).waitFor({ timeout: 600000 }), page.getByRole('alert').waitFor({ timeout: 600000 })]);
// If an error is shown, stop.
if (await page.getByRole('alert').count()) stop(`the page shows: ${await page.getByRole('alert').innerText()}`);
// Read the rows that were blocked.
const blocked = log().filter((r) => r.blocked);
// If any statement was blocked, stop.
if (blocked.length) stop(`a statement was blocked: ${JSON.stringify(blocked.slice(0, 3))}`);
// Print what the page says.
console.log('page says:', (await page.locator('main').innerText()).replace(/\s+/g, ' ').replace(/^.*Upload done /, '').slice(0, 330));
// Print how many upload requests were sent and what was logged.
console.log('upload requests sent:', posts.length, '| writes logged:', log().slice(before).map((r) => r.kind).join(', '));
// Close the browser.
await browser.close();
