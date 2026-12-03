// Browser test of the Statistics page. Needs the dev server (npm run dev) proxying to a backend.
// Against tests/ui_fake_server.py it uses IN-MEMORY data and does NOT verify Snowflake.
//   REFERENCE=<path to the design reference .html>  also screenshots the reference for visual comparison.
import { mkdirSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { chromium } from 'playwright-core';

const APP = process.env.APP || 'http://localhost:5173';
const SHOTS = new URL('./shots/', import.meta.url);
mkdirSync(SHOTS, { recursive: true });
const shot = (page, name, full = false) => page.screenshot({ path: new URL(`${name}.png`, SHOTS).pathname.slice(1), fullPage: full });

let failures = 0;
const check = (ok, label, extra = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${extra ? `  (${extra})` : ''}`);
  if (!ok) failures += 1;
};

const browser = await chromium.launch({ channel: 'msedge', headless: true });
const SIZES = { desktop: { width: 1440, height: 900 }, tablet: { width: 900, height: 1000 }, phone: { width: 390, height: 844 } };

if (process.env.REFERENCE) {
  for (const [label, viewport] of Object.entries(SIZES)) {
    const page = await browser.newPage({ viewport });
    await page.goto(pathToFileURL(process.env.REFERENCE).href);
    await page.waitForTimeout(1200);
    await shot(page, `reference-${label}`);
    await page.close();
  }
}

const context = await browser.newContext({ viewport: SIZES.desktop });
const page = await context.newPage();
const consoleErrors = [];
let simulating = false;            // true while this test breaks the server on purpose
const requests = [];
page.on('pageerror', (e) => consoleErrors.push(e.message));
// A 4xx answer is expected for cards whose data are too few; the browser logs it, so only other errors count.
page.on('console', (m) => { if (!simulating && m.type() === 'error' && !/status of 4\d\d/.test(m.text())) consoleErrors.push(m.text()); });
page.on('request', (r) => { if (r.url().includes('/api/')) requests.push({ url: r.url(), method: r.method() }); });

const settled = () => page.waitForFunction(() => document.querySelector('[data-card]') && !document.querySelector('[data-state="loading"]')
  && !/Calculating \d/.test(document.body.innerText), null, { timeout: 240000 });      // the demo's box-cox takes ~30 s, and the server finishes abandoned ones too
const cardText = (name) => page.locator(`[data-card="${name}"]`).innerText();

await page.goto(APP);
await settled();
await page.waitForTimeout(700);
check(await page.locator('[data-card]').count() === 117, 'all 117 reference cards are shown');
const api = await (await page.request.get(`${APP}/api/v1/parameters/1/stats/mean?from=2026-01-01T00:00:00Z&to=2026-01-02T00:00:00Z&machine_id=M1&product_id=P1`)).json();
check((await cardText('Mean')).includes(api.data.mean.toFixed(2).replace(/\.?0+$/, '')), 'the Mean card matches the backend answer', `backend ${api.data.mean}`);
check(/Shapiro.*\n?p = /s.test(await cardText('Shapiro–Wilk test')), 'normality cards read the backend test names');
check(requests.every((r) => r.method === 'GET'), 'only GET requests were sent');
check(requests.filter((r) => /\/parameters\/1\/page-statistics\?/.test(r.url)).length === 2, 'one selection is two combined requests');
const unfiltered = requests.filter((r) => !/\/constants\/|\/api\/v1\/parameters(\?|$)/.test(r.url))
  .filter((r) => !['machine_id', 'product_id', 'from', 'to'].every((k) => new URL(r.url).searchParams.has(k)));
check(unfiltered.length === 0, 'every readings request carries machine, product, start and end', unfiltered.slice(0, 2).map((r) => r.url).join(' '));
check((await cardText('Tolerance interval')).includes('95 % confidence · 99 % coverage'), 'tolerance interval states confidence and coverage');
for (const name of ['Cp', 'Cpk', 'Capability confidence intervals', 'Prediction interval']) {
  const text = await cardText(name);
  check(text.includes('Stability not checked for this selection') && text.includes('ignores your machine, product and group size filters'),
    `${name}: says stability was not checked for the selection and names the ignored filters`);
  check(await page.locator(`[data-card="${name}"] .font-mono.text-mut`).count() === 1, `${name}: the value is greyed`);
}
check(!/None/.test(await cardText('Mann–Kendall trend test')), 'the trend card never reads "None"');
await shot(page, 'app-desktop');
await shot(page, 'app-desktop-full', true);

const overflow = () => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
check(await overflow() <= 0, 'no sideways scroll on desktop');

// Window validation and a window with no readings between readings
await page.fill('#f-start', '2026-01-01T01:00:00');
await page.fill('#f-end', '2026-01-01T00:00:00');
await page.click('button:has-text("Show results")');
check(await page.locator('#f-error').innerText().then((t) => t.includes('must not be after')), 'start after end is refused');
await page.fill('#f-start', '2025-12-01T00:00:00');
await page.fill('#f-end', '2026-01-01T01:00:00');
await page.click('button:has-text("Show results")');
check(await page.locator('#f-error').innerText().then((t) => t.includes('inside the available')), 'a start before the first reading is refused');
await shot(page, 'app-validation');
await page.fill('#f-start', '2026-01-01T00:00:30');
await page.fill('#f-end', '2026-01-01T00:00:40');
await page.click('button:has-text("Show results")');
await page.getByText('No readings in this time window').waitFor({ timeout: 30000 });
check(true, 'an empty window shows the no-data message');
await shot(page, 'app-empty-window');

// A narrower window really changes the numbers
await page.fill('#f-start', '2026-01-01T00:00:00');
await page.fill('#f-end', '2026-01-01T00:19:00');
await page.click('button:has-text("Show results")');
await settled();
check((await page.locator('form[aria-label="Readings used"]').innerText()).includes('Used 20'), 'the chosen end time is included (20 readings from 00:00 to 00:19)');

// Parameters: two products, one reading, none
await page.selectOption('#f-param', '3');
await settled();
check((await cardText('Grubbs outlier test')).includes('cannot be limited'), 'a test that cannot be filtered shows a reason, not a result');
const meanA = await cardText('Mean');
await page.selectOption('#f-product', 'B');
await settled();
check(await cardText('Mean') !== meanA, 'choosing another product changes the result');
await page.selectOption('#f-param', '4');
await settled();
check((await cardText('Sample variance')).includes('—'), 'one reading: dashes with a reason');
await page.selectOption('#f-param', '5');
await page.getByText('Choose a parameter that has readings').waitFor();
check(await page.locator('[data-card]').count() === 0, 'a parameter without readings shows no cards');
await shot(page, 'app-no-readings');
await page.selectOption('#f-param', '2');
await settled();
check((await cardText('Cp')).includes('specification'), 'no specification limits: capability says why');

// Fast switching must end on the last choice
await page.selectOption('#f-param', '1');
await page.selectOption('#f-param', '3');
await page.selectOption('#f-param', '1');
await settled();
check((await cardText('Mean')).includes(api.data.mean.toFixed(2).replace(/\.?0+$/, '')), 'fast switching shows only the last selection');

// Server failure and retry
simulating = true;
await page.route(/page-statistics\?.*group=quick/, (r) => r.fulfill({ status: 500, contentType: 'application/json', body: '{"code":"INTERNAL_ERROR","detail":"Internal server error"}' }));
await page.click('button:has-text("Show results")');
await page.getByText('The results could not be loaded').waitFor();
await shot(page, 'app-error');
await page.unroute(/page-statistics\?.*group=quick/);
await page.click('button:has-text("Try again")');
await settled();
check(true, 'a server error shows a message and Try again recovers');

await page.route('**/api/v1/parameters', (r) => r.abort());
await page.reload();
await page.getByText('The list of parameters could not be loaded').waitFor();
check(true, 'an unreachable server shows a message');
await page.unroute('**/api/v1/parameters');
simulating = false;
await page.click('button:has-text("Try again")');
await settled();

// Loading state
await page.route(/page-statistics\?/, async (r) => { await new Promise((x) => setTimeout(x, 2500)); await r.continue().catch(() => {}); });
await page.reload();
await page.locator('[data-state="loading"]').first().waitFor();
await page.waitForTimeout(300);
await shot(page, 'app-loading');
check(true, 'loading placeholders are shown');
await page.unroute(/page-statistics\?/);
await page.reload();
await settled();

// Menu, search, themes, keyboard
await page.click('nav button:has-text("Capability and performance")');
check(await page.locator('[data-card]').count() === 24, 'menu group filter');
await page.fill('input[type=search]', 'cpk');
check(await page.locator('[data-card]').count() === 1, 'search');
await page.fill('input[type=search]', '');
await page.waitForTimeout(700);
await shot(page, 'app-capability');
await page.click('nav button:has-text("Quality fit")');
await page.getByText('Quality fit is a later page.').waitFor({ state: 'visible', timeout: 5000 });
check(true, 'unbuilt page says so');
await page.click('nav button:has-text("All statistics")');
for (const theme of ['Control room', 'High contrast']) {
  await page.click(`button:has-text("${theme}")`);
  await page.waitForTimeout(700);
  await shot(page, `app-theme-${theme.split(' ')[0].toLowerCase()}`);
}
await page.reload();
await settled();
check(await page.getAttribute('html', 'data-ui') === 'contrast', 'the theme is remembered');
await page.click('button:has-text("Light")');
await page.focus('#f-param');
await page.keyboard.press('Tab');
check(await page.evaluate(() => document.activeElement.id) === 'f-product', 'keyboard order follows the form');

for (const [label, viewport] of Object.entries(SIZES)) {
  await page.setViewportSize(viewport);
  await page.waitForTimeout(800);
  check(await overflow() <= 0, `no sideways scroll at ${viewport.width}px`, `overflow ${await overflow()}px`);
  const tiny = await page.evaluate(() => [...document.querySelectorAll('[data-card]')].filter((c) => c.scrollWidth > c.clientWidth + 1).length);
  check(tiny === 0, `no card content spills at ${viewport.width}px`, `${tiny}`);
  await shot(page, `app-${label}`);
}

check(requests.length > 36 && requests.every((r) => !/min_n|override/i.test(r.url)), 'no request of the whole browser session carried min_n', `${requests.length} requests`);
check(consoleErrors.length === 0, 'no console errors', consoleErrors.slice(0, 3).join(' | '));
await browser.close();
console.log(failures ? `\n${failures} check(s) failed` : '\nAll browser checks passed');
process.exit(failures ? 1 : 0);
