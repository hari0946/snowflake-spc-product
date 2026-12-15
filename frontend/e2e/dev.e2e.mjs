// Statistics page against a REAL backend (SPC_APP.DEV). Nothing is held back: every request of the page reaches the backend, including capability and
// prediction-interval for parameters with frozen chart limits. The backend MUST be one that blocks every writing statement and logs it to GUARD_LOG;
// this test stops at once if anything was blocked. Compare the database before and after separately.
//   APP=http://localhost:5174 GUARD_LOG=<statements.jsonl> FROZEN=101,102,... COVERED=101@2026-01-01T08:10:00,... VALUES_BEFORE=<404 card texts .json> node e2e/dev.e2e.mjs
// Import tools to check a file, create a folder, read a file and write a file.
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
// Import a tool that turns a file address into a normal path.
import { fileURLToPath } from 'node:url';
// Import Playwright's Chromium, which drives a real browser for the test.
import { chromium } from 'playwright-core';

// Read the list of parameters and start times that have valid frozen limits, and split each into two parts.
const COVERED = (process.env.COVERED || '').split(',').filter(Boolean).map((x) => x.split('@'));

// Read the app address from the settings, with a default for local work.
const APP = process.env.APP || 'http://localhost:5174';
// Read the path of the log file written by the write blocker.
const GUARD_LOG = process.env.GUARD_LOG;
// Read the list of parameter ids that have frozen limits.
const FROZEN = (process.env.FROZEN || '').split(',').filter(Boolean);
// Stop with an error if the log path or the list is missing, because the test must run only with the write blocker.
if (!GUARD_LOG || !FROZEN.length) throw new Error('GUARD_LOG and FROZEN are required: this test only runs against the write-blocking backend');
// Set the folder for the screenshots.
const SHOTS = new URL('./shots/', import.meta.url);
// Create that folder if it does not exist.
mkdirSync(SHOTS, { recursive: true });
// Define a function that saves a screenshot of a page with a given name.
const shot = (page, name, full = false) => page.screenshot({ path: fileURLToPath(new URL(`${name}.png`, SHOTS)), fullPage: full });

// Start a count of failed checks.
let failures = 0;
// Define a check function that prints PASS or FAIL for each check.
const check = (ok, label, extra = '') => {
  // Print the result of the check.
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${extra ? `  (${extra})` : ''}`);
  // Count the check as a failure if it did not pass.
  if (!ok) failures += 1;
};
// Define a function that reads the log and returns the blocked statements.
const blocked = () => (existsSync(GUARD_LOG) ? readFileSync(GUARD_LOG, 'utf-8').split('\n').filter((l) => l.includes('"blocked": true')) : []);
// Define a function that stops the test if anything was blocked.
const stopIfBlocked = (where) => {
  // Read the blocked statements.
  const b = blocked();
  // Check whether there are any.
  if (b.length) {
    // If so, print the first five.
    console.log(`STOPPED after "${where}": the backend tried to run a statement that was blocked:\n${b.slice(0, 5).join('\n')}`);
    // Stop the test with exit code 2.
    process.exit(2);
  }
};

// Start the Edge browser without a visible window.
const browser = await chromium.launch({ channel: 'msedge', headless: true });
// Open a new page with a desktop sized window.
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
// Start an empty list of requests that were answered.
const log = [];
// Start an empty list of page errors.
const pageErrors = [];
// Remember every error that the page raises.
page.on('pageerror', (e) => pageErrors.push(e.message));
// Start an empty map that remembers when each request started.
const started = new Map();
// Remember the start time of each request to the API.
page.on('request', (r) => { if (r.url().includes('/api/')) started.set(r, performance.now()); });
// When a request finishes, run the following steps.
page.on('requestfinished', async (r) => {
  // Skip requests that were not remembered.
  if (!started.has(r)) return;
  // Work out how long the request took.
  const t = performance.now() - started.get(r);
  // Wait for the answer.
  const res = await r.response();
  // Start with no body.
  let body = null;
  // For failed requests and statistics requests, read the answer as JSON, or mark it as unreadable.
  if (res.status() >= 400 || r.url().includes('/page-statistics?')) { try { body = await res.json(); } catch { body = { code: 'unreadable' }; } }
  // Read the results inside the body, or use an empty set.
  const results = body?.data?.results ?? {};
  // Define a helper that summarises one result: its status and error code.
  const answer = (key) => results[key] && { key, status: results[key].status, code: results[key].status >= 400 ? results[key].body.code : null,
    // Add the stability gate from the result.
    stability: results[key].body.data?.stability_gate ?? results[key].body.data?.gates?.stability ?? null,
    // Add the number of signals from the result.
    signals: results[key].body.data?.stability_result?.n_signals ?? results[key].body.data?.gates?.n_signals ?? null };
  // Add one entry to the log with the method, address, status, error code and time.
  log.push({ method: r.method(), url: r.url().replace(APP, ''), status: res.status(), code: res.status() >= 400 ? body?.code : null, ms: Math.round(t),
    // Add the stability answers and the results that had server errors.
    stability: [answer('prediction'), answer('capability')].filter(Boolean), serverErrors: Object.entries(results).filter(([, x]) => x.status >= 500).map(([k]) => k) });
});

// Define a function that waits until every card has finished calculating.
const settled = () => page.waitForFunction(() => document.querySelector('[data-card]') && !document.querySelector('[data-state="loading"]')
  // Add the condition that no "Calculating" text remains, with a 10 minute limit.
  && !/Calculating \d/.test(document.body.innerText), null, { timeout: 600000 });
// Define a function that reads the text of a card by its name.
const card = (name) => page.locator(`[data-card="${name}"]`).innerText().then((t) => t.replace(/\n+/g, ' | '));

// Start an empty list of timings.
const timings = [];
// Define a function that runs an action and measures how long the cards take to settle.
async function timed(label, action) {
  // Remember how many requests were logged before.
  const first = log.length;
  // Remember the clock time.
  const wallStart = Date.now() / 1000;
  // Remember the start time.
  const t = performance.now();
  // Run the action.
  await action();
  // Wait a little.
  await page.waitForTimeout(150);
  // Wait until the cards have settled.
  await settled();
  // Work out how many seconds it took.
  const seconds = (performance.now() - t - 150) / 1000;
  // Wait a little more.
  await page.waitForTimeout(400);
  // Stop if a statement was blocked.
  stopIfBlocked(label);
  // Take the requests that this action caused.
  const mine = log.slice(first);
  // Store the label, the seconds and the number of requests.
  timings.push({ label, seconds, requests: mine.length, from: wallStart, to: Date.now() / 1000 });
  // Return those requests.
  return mine;
}
// Define a function that turns the stability answers of some requests into one line of text.
const stabilityAnswers = (mine) => mine.flatMap((x) => x.stability)
  // Describe each answer with its key, status, code and number of signals.
  .map((a) => `${a.key} ${a.status}${a.code ? ` ${a.code}` : ''}${a.stability ? ` ${a.stability}, ${a.signals} signal(s)` : ''}`)
  // Sort the answers and join them with semicolons.
  .sort().join(' ; ');

// 1. opening the page: it selects its first parameter by itself
// Open the page and wait for the parameter list.
await timed('open the page', async () => { await page.goto(APP); await page.waitForSelector('#f-param', { timeout: 600000 }); });
// Read the options of the parameter list.
const options = await page.locator('#f-param option').allInnerTexts();
// Check that all 36 DEV parameters are listed.
check(options.length === 36, 'the list route returns all 36 DEV parameters', `${options.length}`);
// Read the parameter that the page chose by itself.
const first = await page.locator('#f-param').inputValue();
// Check that it is one with frozen limits and that its requests reached the backend.
check(FROZEN.includes(first), 'opening the page selects a parameter with frozen limits, and its requests all reached the backend', options[0]);
// Print the stability answers of the opening requests.
console.log(`   ${first}: ${stabilityAnswers(log)}`);
// Save a screenshot.
await shot(page, `dev-open-${first}`, true);

// 2. changing the selection of that parameter
// Type group size 4, using the label if the field cannot be found.
await page.fill('#f-size', '4').catch(async () => { await page.getByLabel('Group size').fill('4'); });
// Click "Show results" and measure it.
let mine = await timed(`${first} group size 4`, () => page.click('button:has-text("Show results")'));
// Print the stability answers for group size 4.
console.log(`   ${first}, group size 4: ${stabilityAnswers(mine)}`);
// Read the start and end of the window.
const [a, b] = [await page.inputValue('#f-start'), await page.inputValue('#f-end')];
// Work out the middle time of the window.
const mid = new Date((Date.parse(`${a}Z`) + Date.parse(`${b}Z`)) / 2).toISOString().slice(0, 19);
// Set the end to that middle time.
await page.fill('#f-end', mid);
// Click "Show results" and measure it.
mine = await timed(`${first} first half of the window`, () => page.click('button:has-text("Show results")'));
// Print the stability answers for the first half.
console.log(`   ${first}, first half: ${stabilityAnswers(mine)}`);

// 3. every parameter with frozen limits
// Start an empty list of results.
const ran = [];
// Loop over every parameter with frozen limits.
for (const id of FROZEN) {
  // Check whether the parameter is missing or has no readings.
  if (!(await page.locator(`#f-param option[value="${id}"]`).count()) || (await page.locator(`#f-param option[value="${id}"]`).innerText()).includes('no readings')) {
    // If so, print that the page sends nothing for it.
    console.log(`   ${id}: no readings, the page sends nothing for it`);
    // Move on to the next parameter.
    continue;
  }
  // Choose another parameter first, so that choosing the next one sends all of its requests.
  await page.selectOption('#f-param', '404');                 // leave the parameter first, so that selecting it sends all its requests
  // Wait until the cards have settled.
  await settled();
  // Choose the parameter and measure it.
  mine = await timed(`frozen ${id}`, () => page.selectOption('#f-param', id));
  // Collect the stability requests for this parameter.
  const asked = mine.filter((x) => new RegExp(`/parameters/${id}/page-statistics\\?`).test(x.url)).flatMap((x) => x.stability);
  // Remember the result.
  ran.push({ id, asked });
  // Print how many requests there were and the stability answers.
  console.log(`   ${id}: ${mine.length} requests | ${stabilityAnswers(mine)}`);
}
// Check that both stability requests reached the backend for every frozen parameter.
check(ran.length > 0 && ran.every((r) => r.asked.length === 2), 'for every frozen parameter with readings, both stability requests reached the backend', `${ran.length} parameters`);

// 3b. the same parameters from a start time at which their frozen limits are valid, chosen on the page: here the check gives a verdict
// Start an empty list of verdicts.
const verdicts = [];
// Loop over each parameter and its start time.
for (const [id, start] of COVERED) {
  // Choose another parameter first.
  await page.selectOption('#f-param', '404');
  // Wait until the cards have settled.
  await settled();
  // Choose the parameter.
  await page.selectOption('#f-param', id);
  // Wait until the cards have settled.
  await settled();
  // Fill in the start time.
  await page.fill('#f-start', start);
  // Click "Show results" and measure it.
  mine = await timed(`covered ${id}`, () => page.click('button:has-text("Show results")'));
  // Print the stability answers.
  console.log(`   ${id} from ${start.slice(11)}: ${stabilityAnswers(mine)}`);
  // Remember the verdicts that are stable or unstable.
  verdicts.push(...mine.flatMap((x) => x.stability).filter((a) => a.stability === 'stable' || a.stability === 'unstable'));
  // Read the text of the prediction interval card.
  const text = (await card('Prediction interval')).replace(/ \| /g, ' ');
  // If it shows an interval, check that it is labelled as not checked for this selection.
  if (/\d to /.test(text)) check(/Stability not checked for this selection\. The chart check ignores your machine, product and group size filters\./.test(text), `${id}: the interval is still labelled as not checked for the selection`);
}
// Check that the stability check gave at least one verdict.
check(verdicts.length > 0, 'the stability check gave a stable or unstable verdict on real frozen limits', `${verdicts.length} verdict(s)`);

// 4. values and shapes checked earlier
// Choose parameter 404 and measure it.
await timed('404, first time', () => page.selectOption('#f-param', '404'));
// Click "Show results" three more times and measure each.
for (let i = 1; i <= 3; i += 1) await timed(`404, repeat ${i}`, () => page.click('button:has-text("Show results")'));
// Start an empty object for the card values.
const values = {};
// Loop over the names of the cards to compare.
for (const name of ['Mean', 'Median', 'Sample standard deviation', 'Sample variance', 'Range', '90th percentile', 'Quartiles and IQR', 'Z-score: reading farthest from the mean',
  // Continue the list of card names.
  'Confidence interval for the mean', 'Confidence interval for the standard deviation', 'Tolerance interval', 'Prediction interval', 'Grand mean and average spread', 'd2(n)',
  // Finish the list and read each card's text.
  'Cp', 'Shapiro–Wilk test', 'Mann–Kendall trend test', 'DPU, DPO, DPMO', 'Grubbs outlier test']) values[name] = await card(name);
// Save the card values to a file.
writeFileSync(fileURLToPath(new URL('dev-values-404-after.json', SHOTS)), JSON.stringify(values, null, 1));
// Check whether a file of earlier values was given.
if (process.env.VALUES_BEFORE) {
  // If so, read it.
  const before = JSON.parse(readFileSync(process.env.VALUES_BEFORE, 'utf-8'));
  // Find the cards whose values changed.
  const changed = Object.keys(before).filter((k) => before[k] !== values[k]);
  // Check that no card changed.
  check(changed.length === 0, `404: the ${Object.keys(before).length} compared cards read exactly as before the combined request`, changed.join(', '));
}
// Save a screenshot.
await shot(page, 'dev-404');
// Fill in the start time.
await page.fill('#f-start', '2026-01-01T08:00:00');
// Fill in the end time.
await page.fill('#f-end', '2026-01-01T08:19:00');
// Click "Show results" for the first 20 minutes and measure it.
await timed('404, first 20 minutes', () => page.click('button:has-text("Show results")'));
// Check that the window used 20 readings.
check(/Used 20 /.test(await page.locator('form[aria-label="Readings used"]').innerText()), '404: the 08:00-08:19 window uses 20 readings');
// Choose each of three other parameters and measure each.
for (const id of ['405', '1201', '301']) await timed(id, () => page.selectOption('#f-param', id));
// Choose parameter 1201, then product B, and measure it.
await timed('1201 product B', async () => { await page.selectOption('#f-param', '1201'); await settled(); await page.selectOption('#f-product', 'B'); });
// Find a parameter without readings.
const noData = await page.locator('#f-param option', { hasText: 'no readings' }).first().getAttribute('value');
// Choose it.
await page.selectOption('#f-param', noData);
// Wait for the "no readings" message.
await page.getByText('Choose a parameter that has readings').waitFor({ timeout: 60000 });
// Wait half a second.
await page.waitForTimeout(500);
// Stop if a statement was blocked.
stopIfBlocked('no readings');
// Record that the message was shown.
check(true, `parameter ${noData} without readings shows the no-readings message`);

// Check that the write blocker blocked nothing.
check(blocked().length === 0, 'the write blocker blocked nothing');
// Collect the requests that ended in a server error.
const failed = log.filter((x) => x.status >= 500 || x.serverErrors.length);
// Check that there were none.
check(failed.length === 0, 'no request ended in a server error', failed.slice(0, 5).map((x) => `${x.status} ${x.url.split('?')[0]}`).join(' ; '));
// Check that the page had no errors.
check(pageErrors.length === 0, 'no page errors', pageErrors.slice(0, 3).join(' | '));
// Check that the page sent only reads of the parameter list and the combined statistics.
check(log.every((x) => x.method === 'GET' && /\/api\/v1\/parameters(\/\d+\/page-statistics\?|$)/.test(x.url)), 'the page sent only the parameter list and combined GET requests');
// Check that no request carried a minimum count setting.
check(log.every((x) => !/min_n|override/i.test(x.url)), 'no request carried min_n', `${log.length} requests`);

// Print the heading of the timing table.
console.log('\nSELECTION TIMES (action until every card is settled)');
// Print each timing.
for (const t of timings) console.log(`  ${t.label.padEnd(32)} ${t.seconds.toFixed(1).padStart(6)} s   ${t.requests} requests`);
// Save the timings and the log to a file.
writeFileSync(fileURLToPath(new URL('dev-log.json', SHOTS)), JSON.stringify({ timings, log }, null, 1));
// Close the browser.
await browser.close();
// Print how many checks failed, or that all passed.
console.log(failures ? `\n${failures} check(s) failed` : '\nAll DEV page checks passed');
// Exit with 1 if any check failed, otherwise 0.
process.exit(failures ? 1 : 0);
