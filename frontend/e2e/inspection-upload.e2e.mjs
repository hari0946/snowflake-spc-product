// ONE approved upload of the made-up test inspection file through the Upload page, to SPC_APP.DEV on the new account. The backend MUST be the one that
// lets only the approved changes through (and logs to GUARD_LOG). The upload button is pressed once; nothing is retried. Stops at once if anything is blocked.
//   APP=http://localhost:5174 GUARD_LOG=<statements.jsonl> node e2e/inspection-upload.e2e.mjs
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
// Point to the test inspection file.
const FILE = fileURLToPath(new URL('../../test_data/TEST_ONLY_inspection_counts.csv', import.meta.url));
// Define a function that reads the log and returns its rows.
const log = () => (existsSync(GUARD_LOG) ? readFileSync(GUARD_LOG, 'utf-8').split('\n').filter(Boolean).map((l) => JSON.parse(l)) : []);
// Define a function that prints why the test stopped and exits.
const stop = (why) => { console.log(`STOPPED: ${why}`); process.exit(3); };
// Remember how many log rows there were before the test.
const before = log().length;

// Start the Edge browser without a visible window.
const browser = await chromium.launch({ channel: 'msedge', headless: true });
// Open a new page with a desktop sized window.
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
// Start an empty list of upload requests.
const posts = [];
// Remember every request that posts inspections.
page.on('request', (r) => { if (r.method() === 'POST' && r.url().includes('/api/v1/inspections')) posts.push(r.url()); });
// Open the app.
await page.goto(APP);
// Find the main menu.
const nav = page.locator('nav[aria-label="Main"]');
// Wait for the menu to appear.
await nav.waitFor({ timeout: 120000 });
// Open the Upload CSV page.
await nav.getByRole('button', { name: 'Upload CSV' }).first().click();
// Choose the kind "Inspection counts".
await page.getByRole('radio', { name: /Inspection counts/ }).check();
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
console.log('page says:', (await page.locator('main').innerText()).replace(/\s+/g, ' ').slice(0, 300));
// Print how many upload requests were sent.
console.log('upload requests sent:', posts.length);
// Print the writes that the blocker logged.
console.log('writes logged by the blocker:', log().slice(before).map((r) => r.kind).join(', '));
// Close the browser.
await browser.close();
