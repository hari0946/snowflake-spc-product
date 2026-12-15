// Charts ("Your charts") and Warnings (stored list) against a REAL backend (SPC_APP.DEV), for reading only. The backend MUST block every writing
// statement and log to GUARD_LOG; this test stops at once if anything was blocked. Compare the database before and after separately.
//   APP=http://localhost:5174 GUARD_LOG=<statements.jsonl> node e2e/dev-charts.e2e.mjs
// Import tools to check a file, create a folder, read a file and write a file.
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
// Import a tool that turns a file address into a normal path.
import { fileURLToPath } from 'node:url';
// Import Playwright's Chromium, which drives a real browser for the test.
import { chromium } from 'playwright-core';

// Read the app address from the settings, with a default for local work.
const APP = process.env.APP || 'http://localhost:5174';
// Read the path of the log file written by the write blocker.
const GUARD_LOG = process.env.GUARD_LOG;
// Stop with an error if there is no log path, because the test must run only with the write blocker.
if (!GUARD_LOG) throw new Error('GUARD_LOG is required: this test only runs against the write-blocking backend');
// Set the folder for the screenshots.
const SHOTS = new URL('./shots/', import.meta.url);
// Create that folder if it does not exist.
mkdirSync(SHOTS, { recursive: true });
// Start a count of failed checks.
let failures = 0;
// Define a check function that prints PASS or FAIL for each check and counts failures.
const check = (ok, label, extra = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${extra ? `  (${extra})` : ''}`); if (!ok) failures += 1; };
// Define a function that reads the log and returns the blocked statements.
const blocked = () => (existsSync(GUARD_LOG) ? readFileSync(GUARD_LOG, 'utf-8').split('\n').filter((l) => l.includes('"blocked": true')) : []);
// Define a function that stops the test if anything was blocked.
const stopIfBlocked = (where) => {
  // If a statement was blocked, print it and stop.
  if (blocked().length) { console.log(`STOPPED after "${where}": a statement was blocked:\n${blocked().slice(0, 5).join('\n')}`); process.exit(2); }
};

// Start the Edge browser without a visible window.
const browser = await chromium.launch({ channel: 'msedge', headless: true });
// Open a new page with a desktop sized window.
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
// Start an empty list of requests to the API.
const log = [];
// Start an empty list of page errors.
const pageErrors = [];
// Remember every error that the page raises.
page.on('pageerror', (e) => pageErrors.push(e.message));
// Remember each answer from the API with its method, address and status.
page.on('response', async (r) => { if (r.url().includes('/api/')) log.push({ method: r.request().method(), url: r.url().replace(APP, ''), status: r.status() }); });
// Define a function that saves a screenshot with a given name.
const shot = (name, full = false) => page.screenshot({ path: fileURLToPath(new URL(`${name}.png`, SHOTS)), fullPage: full });

// Open the app in the browser.
await page.goto(APP);
// Wait for the parameter list to appear, up to 10 minutes.
await page.waitForSelector('#f-param', { timeout: 600000 });
// Statistics starts its own requests on opening; they are not part of this test
// Click the "All charts" menu item.
await page.locator('nav[aria-label="Main"]').getByRole('button', { name: /^All charts/ }).click();
// Find the section that shows the user's own charts.
const mine = page.locator('[data-mine-section]');
// Find the Parameter drop-down list in that section.
const select = mine.getByLabel('Parameter');
// Wait for it to appear.
await select.waitFor({ timeout: 600000 });
// Read all options of the list with their ids and texts.
const options = await select.locator('option').evaluateAll((els) => els.map((e) => ({ id: e.value, text: e.textContent })));
// Add up the number of charts that the options say they have.
const listed = options.reduce((n, o) => n + Number(/(\d+) charts?/.exec(o.text)[1]), 0);
// Check that all 59 configured charts are listed.
check(listed === 59, 'the list holds all 59 configured charts', `${listed} charts on ${options.length} parameters`);

// Define a function that waits until drawing has finished.
const settled = () => page.waitForFunction(() => !/Drawing \d+ of/.test(document.body.innerText) && !document.body.innerText.includes('Loading your charts'), null, { timeout: 600000 });
// Define a function that reads which charts were drawn and which were not.
const counts = () => page.evaluate(() => ({ drawn: [...document.querySelectorAll('[data-mine]')].map((e) => Number(e.dataset.mine)), not: [...document.querySelectorAll('[data-not-drawn]')].map((e) => [Number(e.dataset.notDrawn), e.textContent]) }));
// Start an empty set of drawn charts.
const drawn = new Set();
// Start an empty map of charts that were not drawn.
const notDrawn = new Map();
// Start an empty list of drawing times.
const times = [];
// Start an empty list of detail results.
const details = [];
// Start an empty set of chart types already seen.
const seenTypes = new Set();
// Loop over each parameter option.
for (const option of options) {
  // Note the start time.
  const t = performance.now();
  // Choose the option if it is not chosen yet.
  if (await select.inputValue() !== option.id) await select.selectOption(option.id);
  // Wait a little.
  await page.waitForTimeout(150);
  // Wait until drawing has finished.
  await settled();
  // Wait a little more.
  await page.waitForTimeout(300);
  // Stop if a statement was blocked.
  stopIfBlocked(`parameter ${option.id}`);
  // If the page crashed, print the errors and stop.
  if (pageErrors.length) { console.log(`STOPPED at parameter ${option.id}: the page crashed: ${pageErrors.slice(0, 3).join(" | ")}`); process.exit(3); }
  // Read which charts were drawn.
  const c = await counts();
  // Read how many charts this option should have.
  const expected = Number(/(\d+) charts?/.exec(option.text)[1]);
  // Remember how long it took.
  times.push([option.id, expected, (performance.now() - t) / 1000]);
  // Fail the check if the drawn and explained charts do not add up.
  if (c.drawn.length + c.not.length !== expected) check(false, `parameter ${option.id}: every chart is drawn or explained`, `${c.drawn.length} + ${c.not.length} of ${expected}`);
  // Add the drawn charts to the set.
  c.drawn.forEach((n) => drawn.add(n));
  // Add the charts that were not drawn to the map.
  c.not.forEach(([n, text]) => notDrawn.set(n, text));
  // open the first chart of each new type, and read its detail view
  // Read the names of the charts shown.
  const names = await page.locator('[data-mine] h3').allInnerTexts();
  // Loop over each chart.
  for (let i = 0; i < names.length; i += 1) {
    // Read its type.
    const type = names[i].split(' · ')[0];
    // Skip types that were already opened.
    if (seenTypes.has(type)) continue;
    // Remember the type.
    seenTypes.add(type);
    // Open the chart.
    await page.locator('[data-mine]').nth(i).click();
    // Wait for the detail view.
    await page.locator('[data-detail]').waitFor();
    // Wait a moment.
    await page.waitForTimeout(120);
    // Read what the detail view shows.
    const info = await page.evaluate(() => {
      // Find the detail view.
      const root = document.querySelector('[data-detail]');
      // Check whether any drawing has a broken number.
      const bad = [...root.querySelectorAll('svg *')].some((el) => [...el.attributes].some((a) => /NaN|Infinity|undefined/.test(a.value)));
      // Return the number of drawings, tables and rows, whether anything is broken, and the text.
      return { drawings: root.querySelectorAll('.chart-scroll svg').length, tables: root.querySelectorAll('table').length, rows: root.querySelectorAll('table tbody tr').length, bad, text: root.innerText };
    });
    // Remember the result for this type.
    details.push({ type, ...info });
    // For some chart types, save a screenshot.
    if (['I mr', 'Cusum', 'Ewma', 'Xbar r', 'P chart', 'Zmr'].includes(type)) await shot(`dev-chart-${type.replace(/\s+/g, '-').toLowerCase()}`, true);
    // Press Escape.
    await page.keyboard.press('Escape');
    // Wait for the list to come back.
    await page.locator('[data-mine]').first().waitFor();
  }
}
// Check that all 59 charts are either drawn or listed with a reason.
check(drawn.size + notDrawn.size === 59, 'all 59 charts are either drawn or listed with a reason', `${drawn.size} drawn, ${notDrawn.size} not`);
// Print the reason of each chart that was not drawn.
for (const [n, text] of [...notDrawn].sort((a, b) => a[0] - b[0])) console.log(`   not drawn: ${text.slice(0, 150)}`);
// Check that each chart type shows drawings, tables and no broken numbers.
check(details.length > 20 && details.every((d) => d.drawings >= 1 && d.tables >= 1 && d.rows > 0 && !d.bad), 'the detail view of each chart type has drawings, tables and no broken numbers',
  // Give the count of types and which ones are broken.
  `${details.length} types; broken: ${details.filter((d) => d.bad || !d.drawings || !d.rows).map((d) => d.type).join(', ') || 'none'}`);
// Check that no chart with only trial limits says "No signal".
check(details.filter((d) => /TRIAL|marks as TRIAL/.test(d.text)).every((d) => !/\bNo signal\b/.test(d.text.replace(/Where no signal is listed[^.]*\./g, ''))),
  // Give the check its name.
  'no chart with only trial limits says "No signal"');
// Pick the five slowest parameters.
const slowest = [...times].sort((a, b) => b[2] - a[2]).slice(0, 5);
// Print the median and the slowest drawing times.
console.log(`chart drawing times: median ${[...times].map((t) => t[2]).sort((a, b) => a - b)[Math.floor(times.length / 2)].toFixed(1)} s per parameter; slowest: ${slowest.map(([id, n, s]) => `${id} (${n} charts) ${s.toFixed(1)} s`).join(', ')}`);

// a narrower window on a parameter, chosen on the page
// Choose parameter 701.
await select.selectOption('701');
// Wait until drawing has finished.
await settled();
// Fill in a later start time.
await mine.getByLabel('Start (UTC)').fill('2026-01-01T08:10:00');
// Click the "Draw charts" button.
await mine.getByRole('button', { name: 'Draw charts' }).click();
// Wait a moment.
await page.waitForTimeout(200);
// Wait until drawing has finished.
await settled();
// Stop if a statement was blocked.
stopIfBlocked('701 from 08:10');
// Check that charts were drawn for the chosen window.
check((await counts()).drawn.length > 0, '701 from 08:10 draws charts for the chosen window');
// Save a screenshot.
await shot('dev-charts', false);

// Warnings: every machine, every stored status, compared with the backend answer
// Click the "All rules" menu item.
await page.locator('nav[aria-label="Main"]').getByRole('button', { name: /^All rules/ }).click();
// Wait for the "Stored warnings" heading.
await page.getByRole('heading', { name: 'Stored warnings' }).waitFor();
// Find the section of stored warnings.
const stored = page.locator('section[aria-labelledby="stored-title"]');
// Wait for its Machine list.
await stored.getByLabel('Machine').waitFor({ timeout: 600000 });
// Read the machine names.
const machines = await stored.getByLabel('Machine').locator('option').allInnerTexts();
// Define a function that waits until the warnings have loaded.
const wsettled = () => page.waitForFunction(() => !document.body.innerText.includes('Loading warnings'), null, { timeout: 600000 });
// Start the total count at zero.
let total = 0;
// Start an empty list of mismatches.
const mismatches = [];
// Show warnings of any status.
await stored.getByLabel('Status').selectOption('any');
// Loop over each machine.
for (const machine of machines) {
  // Choose the machine.
  await stored.getByLabel('Machine').selectOption(machine);
  // Wait a little.
  await page.waitForTimeout(150);
  // Wait until the warnings have loaded.
  await wsettled();
  // Stop if a statement was blocked.
  stopIfBlocked(`warnings ${machine}`);
  // Ask the API for the stored warnings of the machine.
  const api = await (await page.request.get(`${APP}/api/v1/signals?line_id=${encodeURIComponent(machine)}&status=any`)).json();
  // Count the warnings that the page shows.
  const shown = await stored.locator('tr[data-signal]').count();
  // If the page shows an error, remember it.
  if (await stored.getByRole('alert').count()) mismatches.push(`${machine}: the page shows an error`);
  // Otherwise, if the page count differs from the API count, remember it.
  else if (shown !== api.data.length) mismatches.push(`${machine}: shown ${shown}, backend ${api.data.length}`);
  // Add the shown count to the total.
  total += shown;
  // If there are warnings, save a screenshot.
  if (shown) await shot(`dev-warnings-${machine}`);
}
// Check that the stored warnings of all machines match the API.
check(mismatches.length === 0, `stored warnings of all ${machines.length} machines match the backend`, mismatches.slice(0, 4).join(' ; ') || `${total} warning case(s) shown`);

// Check that the write blocker blocked nothing.
check(blocked().length === 0, 'the write blocker blocked nothing');
// Collect the requests that ended in a server error.
const failed = log.filter((x) => x.status >= 500);
// Check that there were none.
check(failed.length === 0, 'no request ended in a server error', failed.slice(0, 5).map((x) => `${x.status} ${x.url}`).join(' ; '));
// Check that the page had no errors.
check(pageErrors.length === 0, 'no page errors', pageErrors.slice(0, 3).join(' | '));
// Collect the requests that were not plain reads, or that save signals.
const writing = log.filter((x) => x.method !== 'GET' || /\/charts\/\d+\/(signals|status|adjustment-audit)|\/lines\/[^/]+\/status/.test(x.url));
// Check that there were none.
check(writing.length === 0, 'only GETs were sent, and none of the requests that save signals', writing.slice(0, 3).map((x) => x.url).join(' ; '));
// Save the drawing times and the request log to a file.
writeFileSync(fileURLToPath(new URL('dev-charts-log.json', SHOTS)), JSON.stringify({ times, log }, null, 1));
// Close the browser.
await browser.close();
// Print how many checks failed, or that all passed.
console.log(failures ? `\n${failures} check(s) failed` : '\nAll DEV Charts and Warnings checks passed');
// Exit with 1 if any check failed, otherwise 0.
process.exit(failures ? 1 : 0);
