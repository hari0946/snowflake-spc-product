// Browser test of Charts (sample data, not connected). Every drawing, tile, sentence and table is compared with the DESIGN REFERENCE running beside it.
//   REFERENCE=<reference .html> APP=http://localhost:5173 PAGE=charts node e2e/charts.e2e.mjs        (PAGE=rules compares the Warnings page)
import { mkdirSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { chromium } from 'playwright-core';

const APP = process.env.APP || 'http://localhost:5173';
const PAGE = process.env.PAGE || 'charts';
const WHAT = PAGE === 'rules'
  ? { menu: 'All rules', title: 'Warnings', count: 19, noun: 'rule', back: 'All rules' }
  : { menu: 'All charts', title: 'Charts', count: 57, noun: 'chart', back: 'All charts' };
const SHOTS = new URL('./shots/', import.meta.url);
mkdirSync(SHOTS, { recursive: true });
let failures = 0;
const check = (ok, label, extra = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${extra ? `  (${extra})` : ''}`); if (!ok) failures += 1; };

const browser = await chromium.launch({ channel: 'msedge', headless: true });
const ref = await browser.newPage({ viewport: { width: 1440, height: 900 } });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
const errors = [];
const sent = [];
page.on('pageerror', (e) => errors.push(e.message));
page.on('console', (m) => { if (m.type() === 'error' && !/status of 4\d\d/.test(m.text())) errors.push(m.text()); });
const shot = (name, full = false) => page.screenshot({ path: fileURLToPath(new URL(`${name}.png`, SHOTS)), fullPage: full });

await ref.goto(pathToFileURL(process.env.REFERENCE).href);
await ref.waitForTimeout(1000);
await ref.evaluate((p) => document.querySelector(`#menu [data-p="${p}"]`).click(), PAGE);
await ref.waitForTimeout(800);
await page.goto(APP);
await page.waitForFunction(() => document.querySelector('[data-card]') && !document.querySelector('[data-state="loading"]'), null, { timeout: 120000 });
page.on('request', (r) => { if (/\/api\/|\/health/.test(new URL(r.url()).pathname)) sent.push(`${r.method()} ${r.url()}`); });
await page.locator('nav[aria-label="Main"]').getByRole('button', { name: new RegExp(`^${WHAT.menu}`) }).click();
await page.locator('[data-chart]').first().waitFor();
await page.waitForTimeout(800);
await shot(`${PAGE}-desktop`);

/** Every drawn element of the drawings under `root`: tag, the attributes that draw it, and its own text. Numbers rounded to 0.01. */
const drawings = (p, selector) => p.evaluate((sel) => {
  const keep = (a) => !a.startsWith('data-') && !['class', 'style', 'aria-label', 'role'].includes(a);
  const round = (v) => v.replace(/-?\d+\.\d+/g, (n) => String(Math.round(Number(n) * 100) / 100));
  return [...document.querySelectorAll(sel)].map((svg) => [svg.getAttribute('viewBox'), svg.getAttribute('aria-label'), ...[...svg.querySelectorAll('*')].map((el) => {
    const attrs = [...el.attributes].filter((a) => keep(a.name)).map((a) => `${a.name}=${round(a.value)}`).sort().join(' ');
    const own = [...el.childNodes].filter((n) => n.nodeType === 3).map((n) => n.textContent).join('');
    return `${el.tagName} ${attrs} ${own}`.trim();
  })].join('\n'));
}, selector);
const firstDifference = (a, b) => {
  if (a.length !== b.length) return `number of drawings ${a.length} vs ${b.length}`;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] === b[i]) continue;
    const x = a[i].split('\n'); const y = b[i].split('\n');
    const k = x.findIndex((line, j) => line !== y[j]);
    return `drawing ${i}, line ${k}: reference "${x[k]}" / app "${y[k]}"`;
  }
  return null;
};

const numbers = await ref.$$eval('.cc', (els) => els.map((e) => Number(e.dataset.n)));
const mine = await page.$$eval('[data-chart]', (els) => els.map((e) => Number(e.dataset.chart)));
check(numbers.length === WHAT.count && JSON.stringify(mine) === JSON.stringify(numbers), `the same ${WHAT.count} ${WHAT.noun}s in the same order`, `${mine.length}`);

const cardDiff = [];
for (const n of numbers) {
  const d = firstDifference(await drawings(ref, `.cc[data-n="${n}"] svg`), await drawings(page, `[data-chart="${n}"] svg`));
  if (d) cardDiff.push(`#${n} ${d}`);
}
check(cardDiff.length === 0, `all ${numbers.length} card drawings match the reference element by element`, cardDiff.slice(0, 3).join(' || '));
const groups = (p, sel) => p.$$eval(sel, (els) => els.map((e) => e.textContent.replace(/\s+/g, '')));
check(JSON.stringify(await groups(ref, '#grid .gh')) === JSON.stringify(await groups(page, 'main section:has([data-chart]) > div:first-child')), 'the same group headings and counts');

// every detail view: walk both with "Next"
await ref.click(`.cc[data-n="${numbers[0]}"]`);
await page.click(`[data-chart="${numbers[0]}"]`);
const diffs = { drawings: [], words: [], table: [], said: [] };
const clean = (s) => s.replace(/\s+/g, ' ').trim();
for (let i = 0; i < numbers.length; i += 1) {
  await page.locator(`[data-detail="${numbers[i]}"]`).waitFor();
  await page.waitForTimeout(30);
  const d = firstDifference(await drawings(ref, '#detail svg'), await drawings(page, '[data-detail] .chart-scroll svg'));
  if (d) diffs.drawings.push(`#${numbers[i]} ${d}`);
  const refWords = await ref.evaluate(() => [...document.querySelectorAll('#detail .two .box, #detail .tile, #detail .nt')].map((e) => e.textContent));
  const appWords = await page.evaluate(() => {
    const root = document.querySelector('[data-detail]');
    const use = [...root.children[1].children];
    const panels = [...root.querySelectorAll('.chart-scroll')].map((s) => s.parentElement);
    return [...use, ...panels.flatMap((p) => [...p.children[1].children, ...[...p.querySelectorAll(':scope > p:not([data-said])')]])].map((e) => e.textContent);
  });
  const sortedWords = (list) => JSON.stringify(list.map((s) => clean(s).replace(/ /g, '')).sort());
  if (sortedWords(refWords) !== sortedWords(appWords)) diffs.words.push(`#${numbers[i]} ${JSON.stringify(refWords).slice(0, 150)} / ${JSON.stringify(appWords).slice(0, 150)}`);
  const rows = (p, sel) => p.$$eval(sel, (els) => els.map((r) => [r.classList.contains('sig') || r.classList.contains('chart-bad'), ...[...r.children].map((c) => c.textContent)].join('|')));
  const a = await rows(ref, '#detail table.pts tr'); const b = await rows(page, '[data-detail] table tr');
  if (JSON.stringify(a) !== JSON.stringify(b)) diffs.table.push(`#${numbers[i]} ${a.find((r, k) => r !== b[k])} / ${b.find((r, k) => r !== a[k])}`);
  // press the first signal point (or the first point) / part of every drawing and compare the sentence
  const panels = await page.locator('[data-detail] .chart-scroll').count();
  for (let j = 0; j < panels; j += 1) {
    const press = (p, sel) => p.evaluate((s) => {
      const box = document.querySelectorAll(s)[0];
      const targets = [...box.querySelectorAll('circle.hit, [data-t]')];
      if (!targets.length) return false;
      targets[Math.floor(targets.length / 2)].dispatchEvent(new MouseEvent('click', { bubbles: true }));
      return true;
    }, sel);
    const had = await press(ref, `#detail .scroll[data-p="${j}"]`);
    await press(page, `[data-detail] .chart-scroll[aria-label="Chart ${j + 1}"]`);
    if (!had) continue;
    await page.waitForTimeout(20);
    const x = clean(await ref.locator(`#read${j}`).textContent()); const y = clean(await page.locator(`[data-detail] [data-said="${j}"]`).textContent());
    if (x !== y) diffs.said.push(`#${numbers[i]} panel ${j}: "${x}" / "${y}"`);
  }
  if (i === 0) await shot(`${PAGE}-detail-desktop`, true);
  if (i < numbers.length - 1) { await ref.click('#next'); await page.getByRole('button', { name: 'Next', exact: true }).click(); }
}
check(diffs.drawings.length === 0, `all ${numbers.length} detail drawings match the reference element by element`, diffs.drawings.slice(0, 3).join(' || '));
check(diffs.words.length === 0, 'the explanations, summary boxes and notes match', diffs.words.slice(0, 2).join(' || '));
check(diffs.table.length === 0, 'every table row and its marking match', diffs.table.slice(0, 3).join(' || '));
check(diffs.said.length === 0, 'the sentence for a pressed point matches', diffs.said.slice(0, 3).join(' || '));
check(await page.getByRole('button', { name: 'Next', exact: true }).isDisabled(), 'Next stops at the last one');
await page.keyboard.press('Escape');
await page.locator('[data-chart]').first().waitFor();
check(await page.evaluate(() => Number(document.activeElement.dataset.chart)) === numbers[numbers.length - 1], 'Escape returns to the list, on the card that was open');
check((await page.locator('main h1').first().innerText()) === WHAT.title, 'the banner shows the page name again');
await page.focus(`[data-chart="${numbers[1]}"]`);
await page.keyboard.press('Enter');
check(await page.locator(`[data-detail="${numbers[1]}"]`).count() === 1, 'the keyboard opens a card');
await page.getByRole('button', { name: new RegExp(`← ${WHAT.back}`) }).click();

const exampleSearch = page.locator('input[type=search]:visible').last();     // the last search box belongs to the examples
await exampleSearch.fill('zzzz');
check(await page.getByText('Nothing matches. Clear the search.').isVisible(), 'a search with no match says so');
await exampleSearch.fill('');
check((await page.getByRole('note').innerText()).startsWith('SAMPLE DATA, not connected'), 'the drawings are labelled as sample data');

const overflow = () => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
for (const [label, viewport] of Object.entries({ desktop: { width: 1440, height: 900 }, tablet: { width: 900, height: 1000 }, phone: { width: 390, height: 844 }, small: { width: 320, height: 640 } })) {
  await page.setViewportSize(viewport);
  await page.waitForTimeout(500);
  check(await overflow() <= 0, `no sideways scroll: list at ${viewport.width}px`, `${await overflow()}px`);
  if (label === 'phone') await shot(`${PAGE}-phone`);
  await page.locator('[data-chart]').first().click();
  await page.waitForTimeout(500);
  check(await overflow() <= 0, `no sideways scroll of the page: detail at ${viewport.width}px`, `${await overflow()}px`);
  if (label === 'phone') await shot(`${PAGE}-detail-phone`);
  await page.keyboard.press('Escape');
}
await page.setViewportSize({ width: 1440, height: 900 });
for (const theme of ['Control room', 'High contrast']) {
  await page.getByRole('button', { name: theme }).click(); await page.waitForTimeout(600);
  await shot(`${PAGE}-theme-${theme.split(' ')[0].toLowerCase()}`);
}
await page.getByRole('button', { name: 'Light' }).click();
const READS = PAGE === 'rules' ? /^GET \S+\/api\/v1\/(parameters$|signals\?line_id=)/ : /^GET \S+\/api\/v1\/charts($|\/\d+\/series\?)/;
const unexpected = sent.filter((x) => !READS.test(x));
check(unexpected.length === 0, PAGE === 'rules' ? 'the page only read the machines and the stored warnings' : 'the page only read the chart list and chart drawings', unexpected.slice(0, 3).join(' ; '));
check(errors.length === 0, 'no console errors', errors.slice(0, 3).join(' | '));
await browser.close();
console.log(failures ? `\n${failures} check(s) failed` : `\nAll ${WHAT.title} page checks passed`);
process.exit(failures ? 1 : 0);
