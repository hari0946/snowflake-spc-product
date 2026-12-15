// Browser test of Charts (sample data, not connected). Every drawing, tile, sentence and table is compared with the DESIGN REFERENCE running beside it.
//   REFERENCE=<reference .html> APP=http://localhost:5173 PAGE=charts node e2e/charts.e2e.mjs        (PAGE=rules compares the Warnings page)
// Import a tool to create a folder.
import { mkdirSync } from 'node:fs';
// Import tools that turn file paths into addresses and back.
import { fileURLToPath, pathToFileURL } from 'node:url';
// Import Playwright's Chromium, which drives a real browser for the test.
import { chromium } from 'playwright-core';

// Read the app address from the settings, with a default for local work.
const APP = process.env.APP || 'http://localhost:5173';
// Read which page to test: charts, or rules for the Warnings page.
const PAGE = process.env.PAGE || 'charts';
// Choose the words and numbers to expect for the page being tested.
const WHAT = PAGE === 'rules'
  // For the Warnings page, expect the menu name, title, 19 items and the word "rule".
  ? { menu: 'All rules', title: 'Warnings', count: 19, noun: 'rule', back: 'All rules' }
  // For the Charts page, expect the menu name, title, 57 items and the word "chart".
  : { menu: 'All charts', title: 'Charts', count: 57, noun: 'chart', back: 'All charts' };
// Set the folder for the screenshots.
const SHOTS = new URL('./shots/', import.meta.url);
// Create that folder if it does not exist.
mkdirSync(SHOTS, { recursive: true });
// Start a count of failed checks.
let failures = 0;
// Define a check function that prints PASS or FAIL for each check and counts failures.
const check = (ok, label, extra = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${extra ? `  (${extra})` : ''}`); if (!ok) failures += 1; };

// Start the Edge browser without a visible window.
const browser = await chromium.launch({ channel: 'msedge', headless: true });
// Open a page for the design reference.
const ref = await browser.newPage({ viewport: { width: 1440, height: 900 } });
// Open a page for the real app.
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
// Start an empty list to collect errors.
const errors = [];
// Start an empty list to collect the requests that the page sends.
const sent = [];
// Remember every error that the page raises.
page.on('pageerror', (e) => errors.push(e.message));
// Remember every console error except 4xx status messages.
page.on('console', (m) => { if (m.type() === 'error' && !/status of 4\d\d/.test(m.text())) errors.push(m.text()); });
// Define a function that saves a screenshot with a given name.
const shot = (name, full = false) => page.screenshot({ path: fileURLToPath(new URL(`${name}.png`, SHOTS)), fullPage: full });

// Open the design reference file.
await ref.goto(pathToFileURL(process.env.REFERENCE).href);
// Wait a second.
await ref.waitForTimeout(1000);
// Click the menu item of the page being tested in the reference.
await ref.evaluate((p) => document.querySelector(`#menu [data-p="${p}"]`).click(), PAGE);
// Wait a little.
await ref.waitForTimeout(800);
// Open the real app.
await page.goto(APP);
// Wait until the cards have appeared and nothing is loading.
await page.waitForFunction(() => document.querySelector('[data-card]') && !document.querySelector('[data-state="loading"]'), null, { timeout: 120000 });
// From now on, remember every request to the API or health check.
page.on('request', (r) => { if (/\/api\/|\/health/.test(new URL(r.url()).pathname)) sent.push(`${r.method()} ${r.url()}`); });
// Click the menu item of the page being tested in the app.
await page.locator('nav[aria-label="Main"]').getByRole('button', { name: new RegExp(`^${WHAT.menu}`) }).click();
// Wait for the first chart card.
await page.locator('[data-chart]').first().waitFor();
// Wait a little.
await page.waitForTimeout(800);
// Save a screenshot of the page.
await shot(`${PAGE}-desktop`);

/** Every drawn element of the drawings under `root`: tag, the attributes that draw it, and its own text. Numbers rounded to 0.01. */
// Define a function that collects every drawn element of the drawings, in text form.
const drawings = (p, selector) => p.evaluate((sel) => {
  // Define a helper that skips attributes that do not change how it is drawn.
  const keep = (a) => !a.startsWith('data-') && !['class', 'style', 'aria-label', 'role'].includes(a);
  // Define a helper that rounds numbers inside text to two decimal places.
  const round = (v) => v.replace(/-?\d+\.\d+/g, (n) => String(Math.round(Number(n) * 100) / 100));
  // Loop over each drawing and collect its view box, its label and its elements.
  return [...document.querySelectorAll(sel)].map((svg) => [svg.getAttribute('viewBox'), svg.getAttribute('aria-label'), ...[...svg.querySelectorAll('*')].map((el) => {
    // Collect the drawing attributes of each element, sorted.
    const attrs = [...el.attributes].filter((a) => keep(a.name)).map((a) => `${a.name}=${round(a.value)}`).sort().join(' ');
    // Collect the own text of each element.
    const own = [...el.childNodes].filter((n) => n.nodeType === 3).map((n) => n.textContent).join('');
    // Return one text line for each element.
    return `${el.tagName} ${attrs} ${own}`.trim();
  // Join the lines of each drawing together.
  })].join('\n'));
// Run this on the chosen selector.
}, selector);
// Define a function that finds the first difference between two lists of drawings.
const firstDifference = (a, b) => {
  // Report a different number of drawings.
  if (a.length !== b.length) return `number of drawings ${a.length} vs ${b.length}`;
  // Loop over each drawing.
  for (let i = 0; i < a.length; i += 1) {
    // Skip drawings that are the same.
    if (a[i] === b[i]) continue;
    // Split both drawings into lines.
    const x = a[i].split('\n'); const y = b[i].split('\n');
    // Find the first line that is different.
    const k = x.findIndex((line, j) => line !== y[j]);
    // Return where the difference is and what each side shows.
    return `drawing ${i}, line ${k}: reference "${x[k]}" / app "${y[k]}"`;
  }
  // Return nothing if there is no difference.
  return null;
};

// Read the chart numbers from the reference.
const numbers = await ref.$$eval('.cc', (els) => els.map((e) => Number(e.dataset.n)));
// Read the chart numbers from the app.
const mine = await page.$$eval('[data-chart]', (els) => els.map((e) => Number(e.dataset.chart)));
// Check that both show the same charts in the same order.
check(numbers.length === WHAT.count && JSON.stringify(mine) === JSON.stringify(numbers), `the same ${WHAT.count} ${WHAT.noun}s in the same order`, `${mine.length}`);

// Start an empty list of differences between cards.
const cardDiff = [];
// Loop over each chart number.
for (const n of numbers) {
  // Find the first difference between the reference card and the app card.
  const d = firstDifference(await drawings(ref, `.cc[data-n="${n}"] svg`), await drawings(page, `[data-chart="${n}"] svg`));
  // If there is a difference, remember it.
  if (d) cardDiff.push(`#${n} ${d}`);
}
// Check that all card drawings match the reference.
check(cardDiff.length === 0, `all ${numbers.length} card drawings match the reference element by element`, cardDiff.slice(0, 3).join(' || '));
// Define a function that reads the heading texts of each group.
const groups = (p, sel) => p.$$eval(sel, (els) => els.map((e) => e.textContent.replace(/\s+/g, '')));
// Check that the group headings and counts are the same.
check(JSON.stringify(await groups(ref, '#grid .gh')) === JSON.stringify(await groups(page, 'main section:has([data-chart]) > div:first-child')), 'the same group headings and counts');

// every detail view: walk both with "Next"
// Open the first chart in the reference.
await ref.click(`.cc[data-n="${numbers[0]}"]`);
// Open the first chart in the app.
await page.click(`[data-chart="${numbers[0]}"]`);
// Start empty lists for each kind of difference.
const diffs = { drawings: [], words: [], table: [], said: [] };
// Define a function that cleans up spaces in text.
const clean = (s) => s.replace(/\s+/g, ' ').trim();
// Loop over every chart.
for (let i = 0; i < numbers.length; i += 1) {
  // Wait for the detail view of the chart.
  await page.locator(`[data-detail="${numbers[i]}"]`).waitFor();
  // Wait a moment.
  await page.waitForTimeout(30);
  // Find the first difference between the detail drawings.
  const d = firstDifference(await drawings(ref, '#detail svg'), await drawings(page, '[data-detail] .chart-scroll svg'));
  // If there is a difference, remember it.
  if (d) diffs.drawings.push(`#${numbers[i]} ${d}`);
  // Read the explanation texts from the reference.
  const refWords = await ref.evaluate(() => [...document.querySelectorAll('#detail .two .box, #detail .tile, #detail .nt')].map((e) => e.textContent));
  // Read the explanation texts from the app.
  const appWords = await page.evaluate(() => {
    // Find the detail view of the app.
    const root = document.querySelector('[data-detail]');
    // Take its explanation boxes.
    const use = [...root.children[1].children];
    // Take its chart panels.
    const panels = [...root.querySelectorAll('.chart-scroll')].map((s) => s.parentElement);
    // Collect the texts of the boxes and notes.
    return [...use, ...panels.flatMap((p) => [...p.children[1].children, ...[...p.querySelectorAll(':scope > p:not([data-said])')]])].map((e) => e.textContent);
  });
  // Define a function that sorts texts without spaces so they can be compared.
  const sortedWords = (list) => JSON.stringify(list.map((s) => clean(s).replace(/ /g, '')).sort());
  // If the texts differ, remember the difference.
  if (sortedWords(refWords) !== sortedWords(appWords)) diffs.words.push(`#${numbers[i]} ${JSON.stringify(refWords).slice(0, 150)} / ${JSON.stringify(appWords).slice(0, 150)}`);
  // Define a function that reads the rows of a table with their markings.
  const rows = (p, sel) => p.$$eval(sel, (els) => els.map((r) => [r.classList.contains('sig') || r.classList.contains('chart-bad'), ...[...r.children].map((c) => c.textContent)].join('|')));
  // Read the table rows from the reference and from the app.
  const a = await rows(ref, '#detail table.pts tr'); const b = await rows(page, '[data-detail] table tr');
  // If the tables differ, remember the difference.
  if (JSON.stringify(a) !== JSON.stringify(b)) diffs.table.push(`#${numbers[i]} ${a.find((r, k) => r !== b[k])} / ${b.find((r, k) => r !== a[k])}`);
  // press the first signal point (or the first point) / part of every drawing and compare the sentence
  // Count the chart panels in the detail view.
  const panels = await page.locator('[data-detail] .chart-scroll').count();
  // Loop over each panel.
  for (let j = 0; j < panels; j += 1) {
    // Define a function that clicks a point of a drawing.
    const press = (p, sel) => p.evaluate((s) => {
      // Find the first drawing.
      const box = document.querySelectorAll(s)[0];
      // Find the points that can be clicked.
      const targets = [...box.querySelectorAll('circle.hit, [data-t]')];
      // If there are none, say so.
      if (!targets.length) return false;
      // Click the middle point.
      targets[Math.floor(targets.length / 2)].dispatchEvent(new MouseEvent('click', { bubbles: true }));
      // Say that a point was clicked.
      return true;
    // Run this on the chosen selector.
    }, sel);
    // Click a point in the reference panel.
    const had = await press(ref, `#detail .scroll[data-p="${j}"]`);
    // Click a point in the app panel.
    await press(page, `[data-detail] .chart-scroll[aria-label="Chart ${j + 1}"]`);
    // If the reference had no point, move on.
    if (!had) continue;
    // Wait a moment.
    await page.waitForTimeout(20);
    // Read the sentence that each side shows for the clicked point.
    const x = clean(await ref.locator(`#read${j}`).textContent()); const y = clean(await page.locator(`[data-detail] [data-said="${j}"]`).textContent());
    // If the sentences differ, remember the difference.
    if (x !== y) diffs.said.push(`#${numbers[i]} panel ${j}: "${x}" / "${y}"`);
  }
  // For the first chart, save a screenshot of the whole page.
  if (i === 0) await shot(`${PAGE}-detail-desktop`, true);
  // If this is not the last chart, click Next in both.
  if (i < numbers.length - 1) { await ref.click('#next'); await page.getByRole('button', { name: 'Next', exact: true }).click(); }
}
// Check that all detail drawings match the reference.
check(diffs.drawings.length === 0, `all ${numbers.length} detail drawings match the reference element by element`, diffs.drawings.slice(0, 3).join(' || '));
// Check that the explanations, summary boxes and notes match.
check(diffs.words.length === 0, 'the explanations, summary boxes and notes match', diffs.words.slice(0, 2).join(' || '));
// Check that every table row and its marking match.
check(diffs.table.length === 0, 'every table row and its marking match', diffs.table.slice(0, 3).join(' || '));
// Check that the sentence for a pressed point matches.
check(diffs.said.length === 0, 'the sentence for a pressed point matches', diffs.said.slice(0, 3).join(' || '));
// Check that Next is disabled at the last chart.
check(await page.getByRole('button', { name: 'Next', exact: true }).isDisabled(), 'Next stops at the last one');
// Press Escape.
await page.keyboard.press('Escape');
// Wait for the list of charts to come back.
await page.locator('[data-chart]').first().waitFor();
// Check that the focus returns to the card that was open.
check(await page.evaluate(() => Number(document.activeElement.dataset.chart)) === numbers[numbers.length - 1], 'Escape returns to the list, on the card that was open');
// Check that the page heading shows the page name again.
check((await page.locator('main h1').first().innerText()) === WHAT.title, 'the banner shows the page name again');
// Put the focus on the second card.
await page.focus(`[data-chart="${numbers[1]}"]`);
// Press Enter.
await page.keyboard.press('Enter');
// Check that the keyboard opened the card.
check(await page.locator(`[data-detail="${numbers[1]}"]`).count() === 1, 'the keyboard opens a card');
// Click the back button.
await page.getByRole('button', { name: new RegExp(`← ${WHAT.back}`) }).click();

// Find the search box of the examples.
const exampleSearch = page.locator('input[type=search]:visible').last();     // the last search box belongs to the examples
// Type text that matches nothing.
await exampleSearch.fill('zzzz');
// Check that the page says nothing matches.
check(await page.getByText('Nothing matches. Clear the search.').isVisible(), 'a search with no match says so');
// Clear the search box.
await exampleSearch.fill('');
// Check that the drawings are labelled as sample data.
check((await page.getByRole('note').innerText()).startsWith('SAMPLE DATA, not connected'), 'the drawings are labelled as sample data');

// Define a function that measures how far the page scrolls sideways.
const overflow = () => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
// Loop over four screen sizes: desktop, tablet, phone and small.
for (const [label, viewport] of Object.entries({ desktop: { width: 1440, height: 900 }, tablet: { width: 900, height: 1000 }, phone: { width: 390, height: 844 }, small: { width: 320, height: 640 } })) {
  // Resize the window to the size.
  await page.setViewportSize(viewport);
  // Wait half a second.
  await page.waitForTimeout(500);
  // Check that the list does not scroll sideways.
  check(await overflow() <= 0, `no sideways scroll: list at ${viewport.width}px`, `${await overflow()}px`);
  // For the phone size, save a screenshot.
  if (label === 'phone') await shot(`${PAGE}-phone`);
  // Open the first chart.
  await page.locator('[data-chart]').first().click();
  // Wait half a second.
  await page.waitForTimeout(500);
  // Check that the detail view does not scroll sideways.
  check(await overflow() <= 0, `no sideways scroll of the page: detail at ${viewport.width}px`, `${await overflow()}px`);
  // For the phone size, save a screenshot of the detail view.
  if (label === 'phone') await shot(`${PAGE}-detail-phone`);
  // Press Escape.
  await page.keyboard.press('Escape');
}
// Resize the window back to desktop size.
await page.setViewportSize({ width: 1440, height: 900 });
// Loop over two colour themes.
for (const theme of ['Control room', 'High contrast']) {
  // Switch to the theme and wait.
  await page.getByRole('button', { name: theme }).click(); await page.waitForTimeout(600);
  // Save a screenshot for the theme.
  await shot(`${PAGE}-theme-${theme.split(' ')[0].toLowerCase()}`);
}
// Switch back to the Light theme.
await page.getByRole('button', { name: 'Light' }).click();
// Describe which requests are allowed: only reading the list and the drawings.
const READS = PAGE === 'rules' ? /^GET \S+\/api\/v1\/(parameters$|signals\?line_id=)/ : /^GET \S+\/api\/v1\/charts($|\/\d+\/series\?)/;
// Collect the requests that are not allowed.
const unexpected = sent.filter((x) => !READS.test(x));
// Check that the page only read what it should.
check(unexpected.length === 0, PAGE === 'rules' ? 'the page only read the machines and the stored warnings' : 'the page only read the chart list and chart drawings', unexpected.slice(0, 3).join(' ; '));
// Check that no console errors happened.
check(errors.length === 0, 'no console errors', errors.slice(0, 3).join(' | '));
// Close the browser.
await browser.close();
// Print how many checks failed, or that all passed.
console.log(failures ? `\n${failures} check(s) failed` : `\nAll ${WHAT.title} page checks passed`);
// Exit with 1 if any check failed, otherwise 0.
process.exit(failures ? 1 : 0);
