// Browser test of the Statistics page. Needs the dev server (npm run dev) proxying to a backend.
// Against tests/ui_fake_server.py it uses IN-MEMORY data and does NOT verify Snowflake.
//   REFERENCE=<path to the design reference .html>  also screenshots the reference for visual comparison.
// Import a tool to create a folder.
import { mkdirSync } from 'node:fs';
// Import a tool that turns a file path into an address.
import { pathToFileURL } from 'node:url';
// Import Playwright's Chromium, which drives a real browser for the test.
import { chromium } from 'playwright-core';

// Read the app address from the settings, with a default for local work.
const APP = process.env.APP || 'http://localhost:5173';
// Set the folder for the screenshots.
const SHOTS = new URL('./shots/', import.meta.url);
// Create that folder if it does not exist.
mkdirSync(SHOTS, { recursive: true });
// Define a function that saves a screenshot of a page with a given name.
const shot = (page, name, full = false) => page.screenshot({ path: new URL(`${name}.png`, SHOTS).pathname.slice(1), fullPage: full });

// Start a count of failed checks.
let failures = 0;
// Define a check function that prints PASS or FAIL for each check.
const check = (ok, label, extra = '') => {
  // Print the result of the check.
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${extra ? `  (${extra})` : ''}`);
  // Count the check as a failure if it did not pass.
  if (!ok) failures += 1;
};

// Start the Edge browser without a visible window.
const browser = await chromium.launch({ channel: 'msedge', headless: true });
// Define the three screen sizes: desktop, tablet and phone.
const SIZES = { desktop: { width: 1440, height: 900 }, tablet: { width: 900, height: 1000 }, phone: { width: 390, height: 844 } };

// Check whether a design reference file was given.
if (process.env.REFERENCE) {
  // If so, loop over each screen size.
  for (const [label, viewport] of Object.entries(SIZES)) {
    // Open a page with that size.
    const page = await browser.newPage({ viewport });
    // Open the reference file.
    await page.goto(pathToFileURL(process.env.REFERENCE).href);
    // Wait a little more than a second.
    await page.waitForTimeout(1200);
    // Save a screenshot of the reference.
    await shot(page, `reference-${label}`);
    // Close the page.
    await page.close();
  }
}

// Create a browser context with a desktop sized window.
const context = await browser.newContext({ viewport: SIZES.desktop });
// Open a new page in it.
const page = await context.newPage();
// Start an empty list of console errors.
const consoleErrors = [];
// Keep a flag that is true while the test breaks the server on purpose.
let simulating = false;            // true while this test breaks the server on purpose
// Start an empty list of requests.
const requests = [];
// Remember every error that the page raises.
page.on('pageerror', (e) => consoleErrors.push(e.message));
// A 4xx answer is expected for cards whose data are too few; the browser logs it, so only other errors count.
// Remember every console error, except 4xx messages and errors during the planned breakage.
page.on('console', (m) => { if (!simulating && m.type() === 'error' && !/status of 4\d\d/.test(m.text())) consoleErrors.push(m.text()); });
// Remember every request to the API with its method.
page.on('request', (r) => { if (r.url().includes('/api/')) requests.push({ url: r.url(), method: r.method() }); });

// Define a function that waits until every card has finished calculating.
const settled = () => page.waitForFunction(() => document.querySelector('[data-card]') && !document.querySelector('[data-state="loading"]')
  // Add the condition that no "Calculating" text remains, with a 4 minute limit.
  && !/Calculating \d/.test(document.body.innerText), null, { timeout: 240000 });      // the demo's box-cox takes ~30 s, and the server finishes abandoned ones too
// Define a function that reads the text of a card by its name.
const cardText = (name) => page.locator(`[data-card="${name}"]`).innerText();

// Open the app.
await page.goto(APP);
// Wait until the cards have settled.
await settled();
// Wait a little.
await page.waitForTimeout(700);
// Check that all 117 cards are shown.
check(await page.locator('[data-card]').count() === 117, 'all 117 reference cards are shown');
// Ask the API for the mean directly.
const api = await (await page.request.get(`${APP}/api/v1/parameters/1/stats/mean?from=2026-01-01T00:00:00Z&to=2026-01-02T00:00:00Z&machine_id=M1&product_id=P1`)).json();
// Check that the Mean card matches the API answer.
check((await cardText('Mean')).includes(api.data.mean.toFixed(2).replace(/\.?0+$/, '')), 'the Mean card matches the backend answer', `backend ${api.data.mean}`);
// Check that the normality cards show the test names from the backend.
check(/Shapiro.*\n?p = /s.test(await cardText('Shapiro–Wilk test')), 'normality cards read the backend test names');
// Check that only GET requests were sent.
check(requests.every((r) => r.method === 'GET'), 'only GET requests were sent');
// Check that one selection sends two combined requests.
check(requests.filter((r) => /\/parameters\/1\/page-statistics\?/.test(r.url)).length === 2, 'one selection is two combined requests');
// Collect the readings requests that do not carry all four filters.
const unfiltered = requests.filter((r) => !/\/constants\/|\/api\/v1\/parameters(\?|$)/.test(r.url))
  // Keep only those missing at least one of machine, product, start or end.
  .filter((r) => !['machine_id', 'product_id', 'from', 'to'].every((k) => new URL(r.url).searchParams.has(k)));
// Check that every readings request carries machine, product, start and end.
check(unfiltered.length === 0, 'every readings request carries machine, product, start and end', unfiltered.slice(0, 2).map((r) => r.url).join(' '));
// Check that the tolerance interval card states its confidence and coverage.
check((await cardText('Tolerance interval')).includes('95 % confidence · 99 % coverage'), 'tolerance interval states confidence and coverage');
// Loop over four cards that depend on the stability check.
for (const name of ['Cp', 'Cpk', 'Capability confidence intervals', 'Prediction interval']) {
  // Read the text of the card.
  const text = await cardText(name);
  // Check that the card says that stability was not checked for the selection.
  check(text.includes('Stability not checked for this selection') && text.includes('ignores your machine, product and group size filters'),
    // Name the check after the card.
    `${name}: says stability was not checked for the selection and names the ignored filters`);
  // Check that the value of the card is greyed.
  check(await page.locator(`[data-card="${name}"] .font-mono.text-mut`).count() === 1, `${name}: the value is greyed`);
}
// Check that the trend card never reads "None".
check(!/None/.test(await cardText('Mann–Kendall trend test')), 'the trend card never reads "None"');
// Save a screenshot of the page.
await shot(page, 'app-desktop');
// Save a screenshot of the whole page.
await shot(page, 'app-desktop-full', true);

// Define a function that measures how far the page scrolls sideways.
const overflow = () => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
// Check that the page does not scroll sideways on desktop.
check(await overflow() <= 0, 'no sideways scroll on desktop');

// Window validation and a window with no readings between readings
// Type a start time that is after the end.
await page.fill('#f-start', '2026-01-01T01:00:00');
// Type the end time.
await page.fill('#f-end', '2026-01-01T00:00:00');
// Click "Show results".
await page.click('button:has-text("Show results")');
// Check that the page refuses a start after the end.
check(await page.locator('#f-error').innerText().then((t) => t.includes('must not be after')), 'start after end is refused');
// Type a start time before the first reading.
await page.fill('#f-start', '2025-12-01T00:00:00');
// Type the end time.
await page.fill('#f-end', '2026-01-01T01:00:00');
// Click "Show results".
await page.click('button:has-text("Show results")');
// Check that the page refuses a start before the first reading.
check(await page.locator('#f-error').innerText().then((t) => t.includes('inside the available')), 'a start before the first reading is refused');
// Save a screenshot of the refusal.
await shot(page, 'app-validation');
// Type a start time between two readings.
await page.fill('#f-start', '2026-01-01T00:00:30');
// Type an end time between the same two readings.
await page.fill('#f-end', '2026-01-01T00:00:40');
// Click "Show results".
await page.click('button:has-text("Show results")');
// Wait for the "No readings in this time window" message.
await page.getByText('No readings in this time window').waitFor({ timeout: 30000 });
// Record that an empty window shows the no-data message.
check(true, 'an empty window shows the no-data message');
// Save a screenshot.
await shot(page, 'app-empty-window');

// A narrower window really changes the numbers
// Type the start time.
await page.fill('#f-start', '2026-01-01T00:00:00');
// Type an end time 19 minutes later.
await page.fill('#f-end', '2026-01-01T00:19:00');
// Click "Show results".
await page.click('button:has-text("Show results")');
// Wait until the cards have settled.
await settled();
// Check that the chosen end time is included, giving 20 readings.
check((await page.locator('form[aria-label="Readings used"]').innerText()).includes('Used 20'), 'the chosen end time is included (20 readings from 00:00 to 00:19)');

// Parameters: two products, one reading, none
// Choose parameter 3.
await page.selectOption('#f-param', '3');
// Wait until the cards have settled.
await settled();
// Check that a test that cannot be filtered shows a reason.
check((await cardText('Grubbs outlier test')).includes('cannot be limited'), 'a test that cannot be filtered shows a reason, not a result');
// Remember the mean of the first product.
const meanA = await cardText('Mean');
// Choose product B.
await page.selectOption('#f-product', 'B');
// Wait until the cards have settled.
await settled();
// Check that the mean changed.
check(await cardText('Mean') !== meanA, 'choosing another product changes the result');
// Choose parameter 4.
await page.selectOption('#f-param', '4');
// Wait until the cards have settled.
await settled();
// Check that one reading gives dashes with a reason.
check((await cardText('Sample variance')).includes('—'), 'one reading: dashes with a reason');
// Choose parameter 5.
await page.selectOption('#f-param', '5');
// Wait for the message that a parameter with readings must be chosen.
await page.getByText('Choose a parameter that has readings').waitFor();
// Check that no cards are shown.
check(await page.locator('[data-card]').count() === 0, 'a parameter without readings shows no cards');
// Save a screenshot.
await shot(page, 'app-no-readings');
// Choose parameter 2.
await page.selectOption('#f-param', '2');
// Wait until the cards have settled.
await settled();
// Check that capability says why it has no value without specification limits.
check((await cardText('Cp')).includes('specification'), 'no specification limits: capability says why');

// Fast switching must end on the last choice
// Choose parameter 1.
await page.selectOption('#f-param', '1');
// Choose parameter 3.
await page.selectOption('#f-param', '3');
// Choose parameter 1 again, quickly.
await page.selectOption('#f-param', '1');
// Wait until the cards have settled.
await settled();
// Check that only the last selection is shown.
check((await cardText('Mean')).includes(api.data.mean.toFixed(2).replace(/\.?0+$/, '')), 'fast switching shows only the last selection');

// Server failure and retry
// Set the flag that says the server is broken on purpose.
simulating = true;
// Make the page's statistics request fail with a server error.
await page.route(/page-statistics\?.*group=quick/, (r) => r.fulfill({ status: 500, contentType: 'application/json', body: '{"code":"INTERNAL_ERROR","detail":"Internal server error"}' }));
// Click "Show results".
await page.click('button:has-text("Show results")');
// Wait for the message that the results could not be loaded.
await page.getByText('The results could not be loaded').waitFor();
// Save a screenshot of the error.
await shot(page, 'app-error');
// Stop making the request fail.
await page.unroute(/page-statistics\?.*group=quick/);
// Click "Try again".
await page.click('button:has-text("Try again")');
// Wait until the cards have settled.
await settled();
// Record that the error message and Try again work.
check(true, 'a server error shows a message and Try again recovers');

// Make the parameter list request fail.
await page.route('**/api/v1/parameters', (r) => r.abort());
// Reload the page.
await page.reload();
// Wait for the message that the list could not be loaded.
await page.getByText('The list of parameters could not be loaded').waitFor();
// Record that an unreachable server shows a message.
check(true, 'an unreachable server shows a message');
// Stop making the request fail.
await page.unroute('**/api/v1/parameters');
// Clear the flag.
simulating = false;
// Click "Try again".
await page.click('button:has-text("Try again")');
// Wait until the cards have settled.
await settled();

// Loading state
// Make the statistics request slow, by waiting 2.5 seconds before sending it on.
await page.route(/page-statistics\?/, async (r) => { await new Promise((x) => setTimeout(x, 2500)); await r.continue().catch(() => {}); });
// Reload the page.
await page.reload();
// Wait for the first loading placeholder.
await page.locator('[data-state="loading"]').first().waitFor();
// Wait a little.
await page.waitForTimeout(300);
// Save a screenshot of the loading state.
await shot(page, 'app-loading');
// Record that loading placeholders are shown.
check(true, 'loading placeholders are shown');
// Stop slowing the request.
await page.unroute(/page-statistics\?/);
// Reload the page.
await page.reload();
// Wait until the cards have settled.
await settled();

// Menu, search, themes, keyboard
// Click the "Capability and performance" menu item.
await page.click('nav button:has-text("Capability and performance")');
// Check that only the cards of that group are shown.
check(await page.locator('[data-card]').count() === 24, 'menu group filter');
// Type "cpk" in the search box.
await page.fill('input[type=search]', 'cpk');
// Check that the search shows one card.
check(await page.locator('[data-card]').count() === 1, 'search');
// Clear the search box.
await page.fill('input[type=search]', '');
// Wait a little.
await page.waitForTimeout(700);
// Save a screenshot.
await shot(page, 'app-capability');
// Click the "Quality fit" menu item.
await page.click('nav button:has-text("Quality fit")');
// Wait for the message that it is a later page.
await page.getByText('Quality fit is a later page.').waitFor({ state: 'visible', timeout: 5000 });
// Record that an unbuilt page says so.
check(true, 'unbuilt page says so');
// Click the "All statistics" menu item.
await page.click('nav button:has-text("All statistics")');
// Loop over two colour themes.
for (const theme of ['Control room', 'High contrast']) {
  // Switch to the theme.
  await page.click(`button:has-text("${theme}")`);
  // Wait a little.
  await page.waitForTimeout(700);
  // Save a screenshot for the theme.
  await shot(page, `app-theme-${theme.split(' ')[0].toLowerCase()}`);
}
// Reload the page.
await page.reload();
// Wait until the cards have settled.
await settled();
// Check that the theme is remembered.
check(await page.getAttribute('html', 'data-ui') === 'contrast', 'the theme is remembered');
// Switch back to the Light theme.
await page.click('button:has-text("Light")');
// Put the focus on the parameter field.
await page.focus('#f-param');
// Press Tab.
await page.keyboard.press('Tab');
// Check that the focus moves to the product field.
check(await page.evaluate(() => document.activeElement.id) === 'f-product', 'keyboard order follows the form');

// Loop over the three screen sizes.
for (const [label, viewport] of Object.entries(SIZES)) {
  // Resize the window to the size.
  await page.setViewportSize(viewport);
  // Wait a little.
  await page.waitForTimeout(800);
  // Check that the page does not scroll sideways.
  check(await overflow() <= 0, `no sideways scroll at ${viewport.width}px`, `overflow ${await overflow()}px`);
  // Count the cards whose content spills out of the card.
  const tiny = await page.evaluate(() => [...document.querySelectorAll('[data-card]')].filter((c) => c.scrollWidth > c.clientWidth + 1).length);
  // Check that there are none.
  check(tiny === 0, `no card content spills at ${viewport.width}px`, `${tiny}`);
  // Save a screenshot for the size.
  await shot(page, `app-${label}`);
}

// Check that no request carried a minimum count setting.
check(requests.length > 36 && requests.every((r) => !/min_n|override/i.test(r.url)), 'no request of the whole browser session carried min_n', `${requests.length} requests`);
// Check that there were no console errors.
check(consoleErrors.length === 0, 'no console errors', consoleErrors.slice(0, 3).join(' | '));
// Close the browser.
await browser.close();
// Print how many checks failed, or that all passed.
console.log(failures ? `\n${failures} check(s) failed` : '\nAll browser checks passed');
// Exit with 1 if any check failed, otherwise 0.
process.exit(failures ? 1 : 0);
