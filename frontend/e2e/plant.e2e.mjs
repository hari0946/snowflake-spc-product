// Browser test of Plant health (limited, connected, read only). Compares what the page shows with the backend answers.
//   APP=http://localhost:5173 node e2e/plant.e2e.mjs
// Against a real backend, run it only through one that blocks every writing statement, and set GUARD_LOG to that server's statement log: the test stops if anything is blocked.
// Import tools to check a file, create a folder and read a file.
import { existsSync, mkdirSync, readFileSync } from 'node:fs';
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
// Define a function that reads the write blocker's log and returns the blocked statements.
const blocked = () => (process.env.GUARD_LOG && existsSync(process.env.GUARD_LOG) ? readFileSync(process.env.GUARD_LOG, 'utf-8').split('\n').filter((l) => l.includes('"blocked": true')) : []);

// Start the Edge browser without a visible window.
const browser = await chromium.launch({ channel: 'msedge', headless: true });
// Open a new page with a desktop sized window.
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
// Start an empty list of errors.
const errors = [];
// Start an empty list of requests that were sent.
const sent = [];
// Remember every error that the page raises.
page.on('pageerror', (e) => errors.push(e.message));
// Remember every console error except 4xx status messages.
page.on('console', (m) => { if (m.type() === 'error' && !/status of 4\d\d/.test(m.text())) errors.push(m.text()); });
// Define a function that saves a screenshot with a given name.
const shot = (name) => page.screenshot({ path: fileURLToPath(new URL(`${name}.png`, SHOTS)), fullPage: true });

// Open the app.
await page.goto(APP);
// Wait for the parameter list or the first card.
await page.waitForSelector('#f-param, [data-card]', { timeout: 600000 });
// Wait half a second.
await page.waitForTimeout(500);
// From now on, remember every request to the API.
page.on('request', (r) => { if (r.url().includes('/api/')) sent.push(`${r.method()} ${new URL(r.url()).pathname}${new URL(r.url()).search}`); });
// Click the Plant health menu item.
await page.locator('nav[aria-label="Main"]').getByRole('button', { name: 'Plant health' }).click();
// Wait for the first machine card.
await page.locator('[data-machine]').first().waitFor({ timeout: 600000 });

// Ask the API for the list of parameters.
const catalog = await (await page.request.get(`${APP}/api/v1/parameters`)).json();
// Collect the machine names, without repeats, in order.
const ids = [...new Set(catalog.data.map((p) => p.machine_id).filter(Boolean))].sort();
// Read the machines that the page shows.
const shownIds = await page.$$eval('[data-machine]', (els) => els.map((e) => e.dataset.machine));
// Check that every machine is shown once.
check(JSON.stringify(shownIds) === JSON.stringify(ids), `every machine of the backend is shown once (${ids.length})`);
// Start the total of open warnings at zero.
let total = 0;
// Start the count of machines with warnings at zero.
let withWarnings = 0;
// Start an empty list of wrong cards.
const wrong = [];
// Loop over each machine.
for (const id of ids) {
  // Ask the API for the stored warnings of the machine.
  const answer = await (await page.request.get(`${APP}/api/v1/signals?line_id=${encodeURIComponent(id)}&status=any`)).json();
  // Count the warnings that are not closed.
  const open = answer.data.filter((c) => !['closed', 'closed_no_cause'].includes(c.status)).length;
  // Add them to the total.
  total += open;
  // Count the machine if it has any.
  if (open) withWarnings += 1;
  // Read the text of the machine's card.
  const text = await page.locator(`[data-machine="${id}"] dl`).innerText();
  // Clean up the spaces in it.
  const words = text.split(/\s+/).filter(Boolean).join(' ');
  // If the card does not show the expected text, remember the machine.
  if (words !== `Cpk — OEE — Warnings ${open}`) wrong.push(`${id}: expected ${open}, card says "${words}"`);
}
// Check that every card shows the right count and dashes for Cpk and OEE.
check(wrong.length === 0, 'each machine card shows the backend count of saved warnings not closed, and dashes for Cpk and OEE', wrong.join(' ; '));
// Read the headline of the page.
const headline = await page.locator('[data-headline]').innerText();
// Check that the headline matches the API.
check(headline === `${total} saved warning${total === 1 ? '' : 's'} not closed, on ${withWarnings} of ${ids.length} machine${ids.length === 1 ? '' : 's'}`, 'the headline matches the backend', headline);
// Check that every open warning is listed.
check(await page.locator('main ol li').count() === total, 'every one of them is listed', `${total}`);
// Read the text of the page.
const body = await page.locator('main').innerText();
// Check that no machine is rated and that the page lists what is missing.
check(!/Needs action|Healthy machines|Lowest Cpk|Lowest OEE/.test(body) && body.includes('Not available yet'), 'no machine is rated, and what is missing is listed');
// Save a screenshot of the page.
await shot('plant-desktop');
// Check that the page only read the machines and the saved warnings.
check(sent.every((x) => /^GET \/api\/v1\/(parameters$|signals\?line_id=)/.test(x)), 'the page only read the machines and the saved warnings', [...new Set(sent)].slice(0, 3).join(' ; '));
// Check that nothing was blocked.
check(blocked().length === 0, 'nothing was blocked');

// Define a function that measures how far the page scrolls sideways.
const overflow = () => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
// Loop over four screen sizes.
for (const viewport of [{ width: 1440, height: 900 }, { width: 900, height: 1000 }, { width: 390, height: 844 }, { width: 320, height: 640 }]) {
  // Resize the window to the size.
  await page.setViewportSize(viewport);
  // Wait a little.
  await page.waitForTimeout(400);
  // Check that the page does not scroll sideways.
  check(await overflow() <= 0, `no sideways scroll at ${viewport.width}px`, `${await overflow()}px`);
  // For the phone size, save a screenshot.
  if (viewport.width === 390) await shot('plant-phone');
}
// Resize the window back to desktop size.
await page.setViewportSize({ width: 1440, height: 900 });
// Loop over two colour themes.
for (const theme of ['Control room', 'High contrast']) {
  // Switch to the theme, wait and save a screenshot.
  await page.getByRole('button', { name: theme }).click(); await page.waitForTimeout(500); await shot(`plant-theme-${theme.split(' ')[0].toLowerCase()}`);
}
// Switch back to the Light theme.
await page.getByRole('button', { name: 'Light' }).click();
// Check that no page or console errors happened.
check(errors.length === 0, 'no page or console errors', errors.slice(0, 3).join(' | '));
// Close the browser.
await browser.close();
// Print how many checks failed, or that all passed.
console.log(failures ? `\n${failures} check(s) failed` : '\nAll Plant health page checks passed');
// Exit with 1 if any check failed, otherwise 0.
process.exit(failures ? 1 : 0);
