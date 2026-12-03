// Charts ("Your charts") and Warnings (stored list) against a REAL backend (SPC_APP.DEV), for reading only. The backend MUST block every writing
// statement and log to GUARD_LOG; this test stops at once if anything was blocked. Compare the database before and after separately.
//   APP=http://localhost:5174 GUARD_LOG=<statements.jsonl> node e2e/dev-charts.e2e.mjs
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const APP = process.env.APP || 'http://localhost:5174';
const GUARD_LOG = process.env.GUARD_LOG;
if (!GUARD_LOG) throw new Error('GUARD_LOG is required: this test only runs against the write-blocking backend');
const SHOTS = new URL('./shots/', import.meta.url);
mkdirSync(SHOTS, { recursive: true });
let failures = 0;
const check = (ok, label, extra = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${extra ? `  (${extra})` : ''}`); if (!ok) failures += 1; };
const blocked = () => (existsSync(GUARD_LOG) ? readFileSync(GUARD_LOG, 'utf-8').split('\n').filter((l) => l.includes('"blocked": true')) : []);
const stopIfBlocked = (where) => {
  if (blocked().length) { console.log(`STOPPED after "${where}": a statement was blocked:\n${blocked().slice(0, 5).join('\n')}`); process.exit(2); }
};

const browser = await chromium.launch({ channel: 'msedge', headless: true });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
const log = [];
const pageErrors = [];
page.on('pageerror', (e) => pageErrors.push(e.message));
page.on('response', async (r) => { if (r.url().includes('/api/')) log.push({ method: r.request().method(), url: r.url().replace(APP, ''), status: r.status() }); });
const shot = (name, full = false) => page.screenshot({ path: fileURLToPath(new URL(`${name}.png`, SHOTS)), fullPage: full });

await page.goto(APP);
await page.waitForSelector('#f-param', { timeout: 600000 });
// Statistics starts its own requests on opening; they are not part of this test
await page.locator('nav[aria-label="Main"]').getByRole('button', { name: /^All charts/ }).click();
const mine = page.locator('[data-mine-section]');
const select = mine.getByLabel('Parameter');
await select.waitFor({ timeout: 600000 });
const options = await select.locator('option').evaluateAll((els) => els.map((e) => ({ id: e.value, text: e.textContent })));
const listed = options.reduce((n, o) => n + Number(/(\d+) charts?/.exec(o.text)[1]), 0);
check(listed === 59, 'the list holds all 59 configured charts', `${listed} charts on ${options.length} parameters`);

const settled = () => page.waitForFunction(() => !/Drawing \d+ of/.test(document.body.innerText) && !document.body.innerText.includes('Loading your charts'), null, { timeout: 600000 });
const counts = () => page.evaluate(() => ({ drawn: [...document.querySelectorAll('[data-mine]')].map((e) => Number(e.dataset.mine)), not: [...document.querySelectorAll('[data-not-drawn]')].map((e) => [Number(e.dataset.notDrawn), e.textContent]) }));
const drawn = new Set();
const notDrawn = new Map();
const times = [];
const details = [];
const seenTypes = new Set();
for (const option of options) {
  const t = performance.now();
  if (await select.inputValue() !== option.id) await select.selectOption(option.id);
  await page.waitForTimeout(150);
  await settled();
  await page.waitForTimeout(300);
  stopIfBlocked(`parameter ${option.id}`);
  if (pageErrors.length) { console.log(`STOPPED at parameter ${option.id}: the page crashed: ${pageErrors.slice(0, 3).join(" | ")}`); process.exit(3); }
  const c = await counts();
  const expected = Number(/(\d+) charts?/.exec(option.text)[1]);
  times.push([option.id, expected, (performance.now() - t) / 1000]);
  if (c.drawn.length + c.not.length !== expected) check(false, `parameter ${option.id}: every chart is drawn or explained`, `${c.drawn.length} + ${c.not.length} of ${expected}`);
  c.drawn.forEach((n) => drawn.add(n));
  c.not.forEach(([n, text]) => notDrawn.set(n, text));
  // open the first chart of each new type, and read its detail view
  const names = await page.locator('[data-mine] h3').allInnerTexts();
  for (let i = 0; i < names.length; i += 1) {
    const type = names[i].split(' · ')[0];
    if (seenTypes.has(type)) continue;
    seenTypes.add(type);
    await page.locator('[data-mine]').nth(i).click();
    await page.locator('[data-detail]').waitFor();
    await page.waitForTimeout(120);
    const info = await page.evaluate(() => {
      const root = document.querySelector('[data-detail]');
      const bad = [...root.querySelectorAll('svg *')].some((el) => [...el.attributes].some((a) => /NaN|Infinity|undefined/.test(a.value)));
      return { drawings: root.querySelectorAll('.chart-scroll svg').length, tables: root.querySelectorAll('table').length, rows: root.querySelectorAll('table tbody tr').length, bad, text: root.innerText };
    });
    details.push({ type, ...info });
    if (['I mr', 'Cusum', 'Ewma', 'Xbar r', 'P chart', 'Zmr'].includes(type)) await shot(`dev-chart-${type.replace(/\s+/g, '-').toLowerCase()}`, true);
    await page.keyboard.press('Escape');
    await page.locator('[data-mine]').first().waitFor();
  }
}
check(drawn.size + notDrawn.size === 59, 'all 59 charts are either drawn or listed with a reason', `${drawn.size} drawn, ${notDrawn.size} not`);
for (const [n, text] of [...notDrawn].sort((a, b) => a[0] - b[0])) console.log(`   not drawn: ${text.slice(0, 150)}`);
check(details.length > 20 && details.every((d) => d.drawings >= 1 && d.tables >= 1 && d.rows > 0 && !d.bad), 'the detail view of each chart type has drawings, tables and no broken numbers',
  `${details.length} types; broken: ${details.filter((d) => d.bad || !d.drawings || !d.rows).map((d) => d.type).join(', ') || 'none'}`);
check(details.filter((d) => /TRIAL|marks as TRIAL/.test(d.text)).every((d) => !/\bNo signal\b/.test(d.text.replace(/Where no signal is listed[^.]*\./g, ''))),
  'no chart with only trial limits says "No signal"');
const slowest = [...times].sort((a, b) => b[2] - a[2]).slice(0, 5);
console.log(`chart drawing times: median ${[...times].map((t) => t[2]).sort((a, b) => a - b)[Math.floor(times.length / 2)].toFixed(1)} s per parameter; slowest: ${slowest.map(([id, n, s]) => `${id} (${n} charts) ${s.toFixed(1)} s`).join(', ')}`);

// a narrower window on a parameter, chosen on the page
await select.selectOption('701');
await settled();
await mine.getByLabel('Start (UTC)').fill('2026-01-01T08:10:00');
await mine.getByRole('button', { name: 'Draw charts' }).click();
await page.waitForTimeout(200);
await settled();
stopIfBlocked('701 from 08:10');
check((await counts()).drawn.length > 0, '701 from 08:10 draws charts for the chosen window');
await shot('dev-charts', false);

// Warnings: every machine, every stored status, compared with the backend answer
await page.locator('nav[aria-label="Main"]').getByRole('button', { name: /^All rules/ }).click();
await page.getByRole('heading', { name: 'Stored warnings' }).waitFor();
const stored = page.locator('section[aria-labelledby="stored-title"]');
await stored.getByLabel('Machine').waitFor({ timeout: 600000 });
const machines = await stored.getByLabel('Machine').locator('option').allInnerTexts();
const wsettled = () => page.waitForFunction(() => !document.body.innerText.includes('Loading warnings'), null, { timeout: 600000 });
let total = 0;
const mismatches = [];
await stored.getByLabel('Status').selectOption('any');
for (const machine of machines) {
  await stored.getByLabel('Machine').selectOption(machine);
  await page.waitForTimeout(150);
  await wsettled();
  stopIfBlocked(`warnings ${machine}`);
  const api = await (await page.request.get(`${APP}/api/v1/signals?line_id=${encodeURIComponent(machine)}&status=any`)).json();
  const shown = await stored.locator('tr[data-signal]').count();
  if (await stored.getByRole('alert').count()) mismatches.push(`${machine}: the page shows an error`);
  else if (shown !== api.data.length) mismatches.push(`${machine}: shown ${shown}, backend ${api.data.length}`);
  total += shown;
  if (shown) await shot(`dev-warnings-${machine}`);
}
check(mismatches.length === 0, `stored warnings of all ${machines.length} machines match the backend`, mismatches.slice(0, 4).join(' ; ') || `${total} warning case(s) shown`);

check(blocked().length === 0, 'the write blocker blocked nothing');
const failed = log.filter((x) => x.status >= 500);
check(failed.length === 0, 'no request ended in a server error', failed.slice(0, 5).map((x) => `${x.status} ${x.url}`).join(' ; '));
check(pageErrors.length === 0, 'no page errors', pageErrors.slice(0, 3).join(' | '));
const writing = log.filter((x) => x.method !== 'GET' || /\/charts\/\d+\/(signals|status|adjustment-audit)|\/lines\/[^/]+\/status/.test(x.url));
check(writing.length === 0, 'only GETs were sent, and none of the requests that save signals', writing.slice(0, 3).map((x) => x.url).join(' ; '));
writeFileSync(fileURLToPath(new URL('dev-charts-log.json', SHOTS)), JSON.stringify({ times, log }, null, 1));
await browser.close();
console.log(failures ? `\n${failures} check(s) failed` : '\nAll DEV Charts and Warnings checks passed');
process.exit(failures ? 1 : 0);
