// Browser test of Upload CSV (CONNECTED). The upload route SAVES readings, so this test runs ONLY against the in-memory demo backend
// (backend/tests/ui_fake_server.py, which never connects to Snowflake) and stops if the backend is anything else.
// Import tools to create a folder, read a file and write a file.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
// Import a tool that turns a file address into a normal path.
import { fileURLToPath } from 'node:url';
// Import Playwright's Chromium, which drives a real browser for the test.
import { chromium } from 'playwright-core';

// Read the app address from the settings, with a default for local work.
const APP = process.env.APP || 'http://localhost:5173';
// Set the folder for the screenshots.
const SHOTS = new URL('./shots/', import.meta.url);
// Create that folder if it does not exist.
mkdirSync(SHOTS, { recursive: true });
// Start a count of failed checks.
let failures = 0;
// Define a check function that prints PASS or FAIL for each check and counts failures.
const check = (ok, label, extra = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${extra ? `  (${extra})` : ''}`); if (!ok) failures += 1; };

// Ask the API for the parameters that exist now.
const listed = await (await fetch(`${APP}/api/v1/parameters`)).json();
// Check whether the backend is not the demo backend.
if (!listed.data?.length || !listed.data.every((p) => String(p.tag).startsWith('DEMO_'))) {
  // If so, print that the test stops, because it uploads.
  console.log('STOPPED: the backend behind this app is not the in-memory demo backend. This test uploads, so it does not run.');
  // Stop with exit code 2.
  process.exit(2);
}

// Start the Edge browser without a visible window.
const browser = await chromium.launch({ channel: 'msedge', headless: true });
// Open a new page with a desktop sized window that accepts downloads.
const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, acceptDownloads: true });
// Start an empty list of errors.
const errors = [];
// Start an empty list of requests that write.
const writes = [];
// Keep a flag that is true while the test breaks the connection on purpose.
let breaking = false;
// Remember every error that the page raises.
page.on('pageerror', (e) => errors.push(e.message));
// Remember every console error, except 4xx messages and errors during the planned breakage.
page.on('console', (m) => { if (!breaking && m.type() === 'error' && !/status of 4\d\d/.test(m.text())) errors.push(m.text()); });
// Remember every request that is not a plain read.
page.on('request', (r) => { if (r.method() !== 'GET' && r.url().includes('/api/')) writes.push(`${r.method()} ${new URL(r.url()).pathname}${new URL(r.url()).search}`); });
// Define a function that saves a screenshot with a given name.
const shot = (name) => page.screenshot({ path: fileURLToPath(new URL(`${name}.png`, SHOTS)), fullPage: true });
// Define a function that measures how far the page scrolls sideways.
const overflow = () => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
// Define a function that writes a test file and returns its path.
const write = (name, text) => { const p = fileURLToPath(new URL(name, SHOTS)); writeFileSync(p, text); return p; };
// Define a function that chooses a file in the upload page.
const choose = async (path) => {
  // Click "Choose file" and catch the file chooser.
  const [chooser] = await Promise.all([page.waitForEvent('filechooser'), page.getByRole('button', { name: 'Choose file', exact: true }).click()]);
  // Give the file to the chooser.
  await chooser.setFiles(path);
  // Wait for the "Match your columns" step.
  await page.getByRole('heading', { name: 'Match your columns' }).waitFor();
};

// Open the app.
await page.goto(APP);
// Wait until the cards have appeared and nothing is loading.
await page.waitForFunction(() => document.querySelector('[data-card]') && !document.querySelector('[data-state="loading"]'), null, { timeout: 120000 });
// Open the Upload CSV page.
await page.locator('nav[aria-label="Main"]').getByRole('button', { name: 'Upload CSV' }).click();
// Wait a little.
await page.waitForTimeout(600);
// Save a screenshot.
await shot('upload-1-desktop');
// Click the button that downloads the example file.
const [download] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'Download example file' }).click()]);
// Check that the example file has the columns of the backend.
check(readFileSync(await download.path(), 'utf-8').startsWith('MACHINE_ID,TAG,TS,VALUE,QUALITY,PRODUCT_ID\r\n'), 'the example file downloads with the backend columns', download.suggestedFilename());

// a file with a wrong row: the real parser refuses it
// Choose a file that has a wrong row.
await choose(write('upload-bad.csv', 'MACHINE_ID,TAG,TS,VALUE,QUALITY\nM1,T,2026-01-01 00:00:00,abc,192\n'));
// Save a screenshot.
await shot('upload-2-desktop');
// Click the button that checks the file.
await page.getByRole('button', { name: 'Check my file' }).click();
// Wait a little.
await page.waitForTimeout(300);
// Check that choosing, matching and checking sent nothing.
check(writes.length === 0, 'choosing, matching and checking send nothing');
// Save a screenshot.
await shot('upload-3-desktop');
// Click "Upload and save".
await page.getByRole('button', { name: 'Upload and save' }).click();
// Wait for the error message.
await page.getByRole('alert').waitFor();
// Read the error message.
const refused = await page.getByRole('alert').innerText();
// Check that the reason is shown and that nothing is claimed saved.
check(/Nothing was saved/.test(refused) && /VALUE is not a number on row\(s\) \[2\]/.test(refused), 'a wrong row: the backend reason is shown and nothing is claimed saved');
// Save a screenshot.
await shot('upload-refused-desktop');

// a good file: the real route and parser accept it
// Click "Fix and choose again".
await page.getByRole('button', { name: 'Fix and choose again' }).click();
// Choose a good file.
await choose(write('upload-good.csv', 'MACHINE_ID,TAG,TS,VALUE,QUALITY,PRODUCT_ID\nM9,TEMP,2026-01-01 08:00:00,50.2,192,P1\nM9,TEMP,2026-01-01 08:01:00,50.4,192,P1\n'));
// Click the button that checks the file.
await page.getByRole('button', { name: 'Check my file' }).click();
// Click "Upload and save".
await page.getByRole('button', { name: 'Upload and save' }).click();
// Wait for the success heading.
await page.getByRole('heading', { name: 'Your file is uploaded' }).waitFor({ timeout: 30000 });
// Check that the saved rows and times come from the backend.
check((await page.locator('main').innerText()).includes('2026-01-01 08:00:00 UTC to 2026-01-01 08:01:00 UTC'), 'a good file: the saved rows and times come from the backend');
// Save a screenshot.
await shot('upload-4-desktop');
// Check that exactly one request was sent for each press of the upload button.
check(JSON.stringify(writes) === JSON.stringify(['POST /api/v1/readings/csv', 'POST /api/v1/readings/csv']), 'exactly one request per press of the upload button', writes.join(' ; '));

// a lost connection: nothing is claimed
// Click "Upload another file".
await page.getByRole('button', { name: 'Upload another file' }).click();
// Choose another good file.
await choose(write('upload-good2.csv', 'MACHINE_ID,TAG,TS,VALUE,QUALITY,PRODUCT_ID\nM9,TEMP,2026-01-01 09:00:00,1,192,P1\n'));
// Click the button that checks the file.
await page.getByRole('button', { name: 'Check my file' }).click();
// Set the flag that says the connection is broken on purpose.
breaking = true;
// Make the upload request fail.
await page.route('**/api/v1/readings/csv*', (r) => r.abort());
// Click "Upload and save".
await page.getByRole('button', { name: 'Upload and save' }).click();
// Wait for the error message.
await page.getByRole('alert').waitFor();
// Check that the page says it does not know whether the file was saved.
check(/We do not know whether the file was saved/.test(await page.getByRole('alert').innerText()), 'a lost connection: the page says it does not know');
// Stop making the request fail.
await page.unroute('**/api/v1/readings/csv*');
// Clear the flag.
breaking = false;

// Loop over four screen sizes.
for (const [label, viewport] of Object.entries({ desktop: { width: 1440, height: 900 }, tablet: { width: 900, height: 1000 }, phone: { width: 390, height: 844 }, small: { width: 320, height: 640 } })) {
  // Resize the window to the size.
  await page.setViewportSize(viewport);
  // Loop over the three upload steps.
  for (let n = 1; n <= 3; n += 1) {
    // Open the step.
    await page.locator('ol[aria-label="Upload steps"] button').nth(n - 1).click();
    // Wait a little.
    await page.waitForTimeout(250);
    // Check that the page does not scroll sideways.
    check(await overflow() <= 0, `no sideways scroll: step ${n} at ${viewport.width}px`, `${await overflow()}px`);
    // For the phone size, save a screenshot.
    if (label === 'phone') await shot(`upload-${n}-phone`);
  }
}
// Resize the window back to desktop size.
await page.setViewportSize({ width: 1440, height: 900 });
// Loop over two colour themes.
for (const theme of ['Control room', 'High contrast']) {
  // Switch to the theme, wait and save a screenshot.
  await page.getByRole('button', { name: theme }).click(); await page.waitForTimeout(500); await shot(`upload-theme-${theme.split(' ')[0].toLowerCase()}`);
}
// Switch back to the Light theme.
await page.getByRole('button', { name: 'Light' }).click();
// Check that there were no unexpected console errors.
check(errors.length === 0, 'no unexpected console errors', errors.slice(0, 3).join(' | '));
// Close the browser.
await browser.close();
// Print how many checks failed, or that all passed.
console.log(failures ? `\n${failures} check(s) failed` : '\nAll upload page checks passed');
// Exit with 1 if any check failed, otherwise 0.
process.exit(failures ? 1 : 0);
