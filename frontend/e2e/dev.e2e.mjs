// Statistics page against a REAL backend (SPC_APP.DEV). Nothing is held back: every request of the page reaches the backend, including capability and
// prediction-interval for parameters with frozen chart limits. The backend MUST be one that blocks every writing statement and logs it to GUARD_LOG;
// this test stops at once if anything was blocked. Compare the database before and after separately.
//   APP=http://localhost:5174 GUARD_LOG=<statements.jsonl> FROZEN=101,102,... COVERED=101@2026-01-01T08:10:00,... VALUES_BEFORE=<404 card texts .json> node e2e/dev.e2e.mjs
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const COVERED = (process.env.COVERED || '').split(',').filter(Boolean).map((x) => x.split('@'));

const APP = process.env.APP || 'http://localhost:5174';
const GUARD_LOG = process.env.GUARD_LOG;
const FROZEN = (process.env.FROZEN || '').split(',').filter(Boolean);
if (!GUARD_LOG || !FROZEN.length) throw new Error('GUARD_LOG and FROZEN are required: this test only runs against the write-blocking backend');
const SHOTS = new URL('./shots/', import.meta.url);
mkdirSync(SHOTS, { recursive: true });
const shot = (page, name, full = false) => page.screenshot({ path: fileURLToPath(new URL(`${name}.png`, SHOTS)), fullPage: full });

let failures = 0;
const check = (ok, label, extra = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${extra ? `  (${extra})` : ''}`);
  if (!ok) failures += 1;
};
const blocked = () => (existsSync(GUARD_LOG) ? readFileSync(GUARD_LOG, 'utf-8').split('\n').filter((l) => l.includes('"blocked": true')) : []);
const stopIfBlocked = (where) => {
  const b = blocked();
  if (b.length) {
    console.log(`STOPPED after "${where}": the backend tried to run a statement that was blocked:\n${b.slice(0, 5).join('\n')}`);
    process.exit(2);
  }
};

const browser = await chromium.launch({ channel: 'msedge', headless: true });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
const log = [];
const pageErrors = [];
page.on('pageerror', (e) => pageErrors.push(e.message));
const started = new Map();
page.on('request', (r) => { if (r.url().includes('/api/')) started.set(r, performance.now()); });
page.on('requestfinished', async (r) => {
  if (!started.has(r)) return;
  const t = performance.now() - started.get(r);
  const res = await r.response();
  let body = null;
  if (res.status() >= 400 || r.url().includes('/page-statistics?')) { try { body = await res.json(); } catch { body = { code: 'unreadable' }; } }
  const results = body?.data?.results ?? {};
  const answer = (key) => results[key] && { key, status: results[key].status, code: results[key].status >= 400 ? results[key].body.code : null,
    stability: results[key].body.data?.stability_gate ?? results[key].body.data?.gates?.stability ?? null,
    signals: results[key].body.data?.stability_result?.n_signals ?? results[key].body.data?.gates?.n_signals ?? null };
  log.push({ method: r.method(), url: r.url().replace(APP, ''), status: res.status(), code: res.status() >= 400 ? body?.code : null, ms: Math.round(t),
    stability: [answer('prediction'), answer('capability')].filter(Boolean), serverErrors: Object.entries(results).filter(([, x]) => x.status >= 500).map(([k]) => k) });
});

const settled = () => page.waitForFunction(() => document.querySelector('[data-card]') && !document.querySelector('[data-state="loading"]')
  && !/Calculating \d/.test(document.body.innerText), null, { timeout: 600000 });
const card = (name) => page.locator(`[data-card="${name}"]`).innerText().then((t) => t.replace(/\n+/g, ' | '));

const timings = [];
async function timed(label, action) {
  const first = log.length;
  const wallStart = Date.now() / 1000;
  const t = performance.now();
  await action();
  await page.waitForTimeout(150);
  await settled();
  const seconds = (performance.now() - t - 150) / 1000;
  await page.waitForTimeout(400);
  stopIfBlocked(label);
  const mine = log.slice(first);
  timings.push({ label, seconds, requests: mine.length, from: wallStart, to: Date.now() / 1000 });
  return mine;
}
const stabilityAnswers = (mine) => mine.flatMap((x) => x.stability)
  .map((a) => `${a.key} ${a.status}${a.code ? ` ${a.code}` : ''}${a.stability ? ` ${a.stability}, ${a.signals} signal(s)` : ''}`)
  .sort().join(' ; ');

// 1. opening the page: it selects its first parameter by itself
await timed('open the page', async () => { await page.goto(APP); await page.waitForSelector('#f-param', { timeout: 600000 }); });
const options = await page.locator('#f-param option').allInnerTexts();
check(options.length === 36, 'the list route returns all 36 DEV parameters', `${options.length}`);
const first = await page.locator('#f-param').inputValue();
check(FROZEN.includes(first), 'opening the page selects a parameter with frozen limits, and its requests all reached the backend', options[0]);
console.log(`   ${first}: ${stabilityAnswers(log)}`);
await shot(page, `dev-open-${first}`, true);

// 2. changing the selection of that parameter
await page.fill('#f-size', '4').catch(async () => { await page.getByLabel('Group size').fill('4'); });
let mine = await timed(`${first} group size 4`, () => page.click('button:has-text("Show results")'));
console.log(`   ${first}, group size 4: ${stabilityAnswers(mine)}`);
const [a, b] = [await page.inputValue('#f-start'), await page.inputValue('#f-end')];
const mid = new Date((Date.parse(`${a}Z`) + Date.parse(`${b}Z`)) / 2).toISOString().slice(0, 19);
await page.fill('#f-end', mid);
mine = await timed(`${first} first half of the window`, () => page.click('button:has-text("Show results")'));
console.log(`   ${first}, first half: ${stabilityAnswers(mine)}`);

// 3. every parameter with frozen limits
const ran = [];
for (const id of FROZEN) {
  if (!(await page.locator(`#f-param option[value="${id}"]`).count()) || (await page.locator(`#f-param option[value="${id}"]`).innerText()).includes('no readings')) {
    console.log(`   ${id}: no readings, the page sends nothing for it`);
    continue;
  }
  await page.selectOption('#f-param', '404');                 // leave the parameter first, so that selecting it sends all its requests
  await settled();
  mine = await timed(`frozen ${id}`, () => page.selectOption('#f-param', id));
  const asked = mine.filter((x) => new RegExp(`/parameters/${id}/page-statistics\\?`).test(x.url)).flatMap((x) => x.stability);
  ran.push({ id, asked });
  console.log(`   ${id}: ${mine.length} requests | ${stabilityAnswers(mine)}`);
}
check(ran.length > 0 && ran.every((r) => r.asked.length === 2), 'for every frozen parameter with readings, both stability requests reached the backend', `${ran.length} parameters`);

// 3b. the same parameters from a start time at which their frozen limits are valid, chosen on the page: here the check gives a verdict
const verdicts = [];
for (const [id, start] of COVERED) {
  await page.selectOption('#f-param', '404');
  await settled();
  await page.selectOption('#f-param', id);
  await settled();
  await page.fill('#f-start', start);
  mine = await timed(`covered ${id}`, () => page.click('button:has-text("Show results")'));
  console.log(`   ${id} from ${start.slice(11)}: ${stabilityAnswers(mine)}`);
  verdicts.push(...mine.flatMap((x) => x.stability).filter((a) => a.stability === 'stable' || a.stability === 'unstable'));
  const text = (await card('Prediction interval')).replace(/ \| /g, ' ');
  if (/\d to /.test(text)) check(/Stability not checked for this selection\. The chart check ignores your machine, product and group size filters\./.test(text), `${id}: the interval is still labelled as not checked for the selection`);
}
check(verdicts.length > 0, 'the stability check gave a stable or unstable verdict on real frozen limits', `${verdicts.length} verdict(s)`);

// 4. values and shapes checked earlier
await timed('404, first time', () => page.selectOption('#f-param', '404'));
for (let i = 1; i <= 3; i += 1) await timed(`404, repeat ${i}`, () => page.click('button:has-text("Show results")'));
const values = {};
for (const name of ['Mean', 'Median', 'Sample standard deviation', 'Sample variance', 'Range', '90th percentile', 'Quartiles and IQR', 'Z-score: reading farthest from the mean',
  'Confidence interval for the mean', 'Confidence interval for the standard deviation', 'Tolerance interval', 'Prediction interval', 'Grand mean and average spread', 'd2(n)',
  'Cp', 'Shapiro–Wilk test', 'Mann–Kendall trend test', 'DPU, DPO, DPMO', 'Grubbs outlier test']) values[name] = await card(name);
writeFileSync(fileURLToPath(new URL('dev-values-404-after.json', SHOTS)), JSON.stringify(values, null, 1));
if (process.env.VALUES_BEFORE) {
  const before = JSON.parse(readFileSync(process.env.VALUES_BEFORE, 'utf-8'));
  const changed = Object.keys(before).filter((k) => before[k] !== values[k]);
  check(changed.length === 0, `404: the ${Object.keys(before).length} compared cards read exactly as before the combined request`, changed.join(', '));
}
await shot(page, 'dev-404');
await page.fill('#f-start', '2026-01-01T08:00:00');
await page.fill('#f-end', '2026-01-01T08:19:00');
await timed('404, first 20 minutes', () => page.click('button:has-text("Show results")'));
check(/Used 20 /.test(await page.locator('form[aria-label="Readings used"]').innerText()), '404: the 08:00-08:19 window uses 20 readings');
for (const id of ['405', '1201', '301']) await timed(id, () => page.selectOption('#f-param', id));
await timed('1201 product B', async () => { await page.selectOption('#f-param', '1201'); await settled(); await page.selectOption('#f-product', 'B'); });
const noData = await page.locator('#f-param option', { hasText: 'no readings' }).first().getAttribute('value');
await page.selectOption('#f-param', noData);
await page.getByText('Choose a parameter that has readings').waitFor({ timeout: 60000 });
await page.waitForTimeout(500);
stopIfBlocked('no readings');
check(true, `parameter ${noData} without readings shows the no-readings message`);

check(blocked().length === 0, 'the write blocker blocked nothing');
const failed = log.filter((x) => x.status >= 500 || x.serverErrors.length);
check(failed.length === 0, 'no request ended in a server error', failed.slice(0, 5).map((x) => `${x.status} ${x.url.split('?')[0]}`).join(' ; '));
check(pageErrors.length === 0, 'no page errors', pageErrors.slice(0, 3).join(' | '));
check(log.every((x) => x.method === 'GET' && /\/api\/v1\/parameters(\/\d+\/page-statistics\?|$)/.test(x.url)), 'the page sent only the parameter list and combined GET requests');
check(log.every((x) => !/min_n|override/i.test(x.url)), 'no request carried min_n', `${log.length} requests`);

console.log('\nSELECTION TIMES (action until every card is settled)');
for (const t of timings) console.log(`  ${t.label.padEnd(32)} ${t.seconds.toFixed(1).padStart(6)} s   ${t.requests} requests`);
writeFileSync(fileURLToPath(new URL('dev-log.json', SHOTS)), JSON.stringify({ timings, log }, null, 1));
await browser.close();
console.log(failures ? `\n${failures} check(s) failed` : '\nAll DEV page checks passed');
process.exit(failures ? 1 : 0);
