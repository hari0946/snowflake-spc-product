// Save specification limits through the page, then check that the results use them after a reload. ONLY for the in-memory backend (it writes).
//   APP=http://localhost:5175 node e2e/save-limits.e2e.mjs
// Import a tool to create a folder.
import { mkdirSync } from 'node:fs';
// Import a tool that turns a file address into a normal path.
import { fileURLToPath } from 'node:url';
// Import Playwright's Chromium, which drives a real browser for the test.
import { chromium } from 'playwright-core';

// Read the app address from the settings, with a default for local work.
const APP = process.env.APP || 'http://localhost:5175';
// Create the folder for the screenshots.
mkdirSync(new URL('./shots/', import.meta.url), { recursive: true });
// Start a count of failed checks.
let failures = 0;
// Define a check function that prints PASS or FAIL for each check and counts failures.
const check = (ok, label, extra = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${extra ? `  (${extra})` : ''}`); if (!ok) failures += 1; };
// Define a function that reads data from the API.
const get = async (path) => (await (await fetch(`${APP}${path}`)).json()).data;
// Read the list of parameters.
const list = await get('/api/v1/parameters');
// Stop with an error if the backend holds anything other than the test upload.
if (list.some((p) => p.machine_id !== 'ORDYN_TEST')) throw new Error('this test only runs against the in-memory test backend holding the test upload');
// Take the id of the first parameter.
const id = list[0].param_id;

// Start the Edge browser without a visible window.
const browser = await chromium.launch({ channel: 'msedge', headless: true });
// Open a new page with a desktop sized window.
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
// Start empty lists for writes and errors.
const writes = []; const errors = [];
// Remember every error that the page raises.
page.on('pageerror', (e) => errors.push(e.message));
// Remember every request that writes something.
page.on('request', (r) => { if (r.url().includes('/api/') && !['GET'].includes(r.method()) && !/fit$/.test(new URL(r.url()).pathname)) writes.push(`${r.method()} ${new URL(r.url()).pathname}`); });
// Define a function that waits until every card has settled.
const done = () => page.waitForFunction(() => document.querySelector('[data-card]') && !document.querySelector('[data-state="loading"]') && !/Calculating \d/.test(document.body.innerText), null, { timeout: 400000 });
// Define a function that opens the Statistics page and waits.
const open = async () => { await page.goto(APP); await page.waitForSelector('#f-param', { timeout: 300000 }); await page.getByRole('button', { name: /All statistics/ }).first().click(); await done(); };
// Define a function that reads the text of the Cp card.
const cp = () => page.locator('[data-card="Cp"]').innerText();

// Open the Statistics page.
await open();
// Check that Cp has no value before anything is saved.
check((await page.locator('[data-card="Cp"]').getAttribute('data-state')) !== 'value', 'before saving, Cp has no value (no limits stored)');
// Type the lower limit, upper limit and target.
await page.fill('#f-lsl', '45'); await page.fill('#f-usl', '55'); await page.fill('#f-target', '50');
// Click "Save limits".
await page.getByRole('button', { name: 'Save limits…' }).click();
// Find the question box.
const dialog = page.getByRole('dialog', { name: 'Save specification limits' });
// Wait for its table.
await dialog.locator('tbody tr').first().waitFor();
// Read the rows of the table.
const rows = await dialog.locator('tbody tr').allInnerTexts();
// Check that the box shows the stored values and what will be stored.
check(rows.every((r) => r.includes('not set')) && /45/.test(rows[0]) && /55/.test(rows[1]) && /50/.test(rows[2]), 'the window shows the stored values and what will be stored', rows.join(' / ').replace(/\s+/g, ' '));
// Check that opening the box wrote nothing.
check(writes.length === 0, 'opening the window writes nothing');
// Save a screenshot of the box.
await page.screenshot({ path: fileURLToPath(new URL('./shots/save-limits.png', import.meta.url)) });
// Click Cancel.
await dialog.getByRole('button', { name: 'Cancel' }).click();
// Check that Cancel wrote nothing.
check(writes.length === 0 && (await get(`/api/v1/parameters/${id}`)).lsl === null, 'Cancel writes nothing');

// Open the box again.
await page.getByRole('button', { name: 'Save limits…' }).click();
// Wait for its table.
await dialog.locator('tbody tr').first().waitFor();
// Click "Save to database".
await dialog.getByRole('button', { name: 'Save to database' }).click();
// Check that nothing is sent without a name, a reason and a declaration.
check(writes.length === 0, 'without name, reason and declaration nothing is sent', await dialog.getByRole('alert').innerText());
// Fill in the name.
await dialog.getByLabel('Your name').fill('test engineer');
// Fill in the reason.
await dialog.getByLabel(/^Reason/).fill('test limits for the in-memory check');
// Tick the declaration.
await dialog.getByRole('checkbox').check();
// Click "Save to database".
await dialog.getByRole('button', { name: 'Save to database' }).click();
// Wait for the box to close.
await dialog.waitFor({ state: 'detached', timeout: 60000 });
// Wait a little and then wait until the cards have settled.
await page.waitForTimeout(500); await done();
// Read the stored parameter from the API.
const stored = await get(`/api/v1/parameters/${id}`);
// Check that the three limits are stored.
check(stored.lsl === 45 && stored.usl === 55 && stored.target === 50, 'the three limits are stored', JSON.stringify([stored.lsl, stored.usl, stored.target]));
// Check that the page says what was saved.
check((await page.locator('[role="status"]').allInnerTexts()).some((t) => t.startsWith('Saved. Stored now:')), 'the page says what was saved');
// Check that Cp now uses the stored limits.
check(await page.inputValue('#f-lsl') === '' && (await page.locator('[data-card="Cp"]').getAttribute('data-state')) === 'value' && !(await cp()).includes('limits you typed'), 'Cp now comes from the stored limits, nothing typed', (await cp()).replace(/\n+/g, ' ').slice(0, 60));
// Check that exactly one write was sent.
check(JSON.stringify(writes) === JSON.stringify([`PATCH /api/v1/parameters/${id}/specification`]), 'exactly one write was sent', writes.join(' ; '));

// Open the Statistics page again.
await open();
// Check that Cp is still there after reloading.
check((await page.locator('[data-card="Cp"]').getAttribute('data-state')) === 'value', 'after reloading the page Cp is still there without typing anything');
// Check that the page had no errors.
check(errors.length === 0, 'no page errors', errors.slice(0, 2).join(' | '));
// Close the browser.
await browser.close();
// Print how many checks failed, or that all passed.
console.log(failures ? `\n${failures} check(s) failed` : '\nAll save-limits checks passed');
// Exit with 1 if any check failed, otherwise 0.
process.exit(failures ? 1 : 0);
