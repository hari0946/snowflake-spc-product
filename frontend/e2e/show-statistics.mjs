// Does the whole flow in a VISIBLE browser window and leaves it open: Upload CSV -> choose the card values sheet -> Statistics -> Show results.
// Writes every card's result to test_data/. ONLY for an app that holds nothing but the made-up test machines. It sends nothing that saves.
//   APP=http://localhost:5174 node e2e/show-statistics.mjs
// Import a tool that writes a file.
import { writeFileSync } from 'node:fs';
// Import a tool that turns a file address into a normal path.
import { fileURLToPath } from 'node:url';
// Import Playwright's Chromium, which drives a real browser for the test.
import { chromium } from 'playwright-core';

// Read the app address from the settings, with a default for local work.
const APP = process.env.APP || 'http://localhost:5175';
// Point to the card values sheet.
const SHEET = fileURLToPath(new URL('../../test_data/TEST_ONLY_made_up_inputs.csv', import.meta.url));
// Ask the API for the list of parameters.
const list = (await (await fetch(`${APP}/api/v1/parameters`)).json()).data;
// Stop with an error if the app holds machines other than the test machines.
if (list.some((p) => !['ORDYN_TEST', 'ORDYN_FORMS'].includes(p.machine_id))) throw new Error('this app has other machines: the made-up card sheet is not for them');

// Start the Edge browser with a visible, maximised window.
const browser = await chromium.launch({ channel: 'msedge', headless: false, args: ['--start-maximized'] });
// Open a new page that uses the whole window.
const page = await browser.newPage({ viewport: null });
// Define a function that waits a moment, so that a person can follow.
const pause = () => page.waitForTimeout(1500);                       // slow enough to follow
// Define a function that waits until every card has settled.
const settled = () => page.waitForFunction(() => document.querySelector('[data-card]') && !document.querySelector('[data-state="loading"]') && !/Calculating \d|calculating \d/.test(document.body.innerText)
  // Also wait until the file of values has been worked through.
  && (!document.querySelector('[data-file-summary]') || document.querySelector('[data-file-summary]').dataset.running === 'no'), null, { timeout: 600000 });

// Open the app.
await page.goto(APP);
// Wait for the parameter list.
await page.waitForSelector('#f-param', { timeout: 300000 });
// Open the Upload CSV page.
await page.locator('nav[aria-label="Main"]').getByRole('button', { name: 'Upload CSV' }).first().click();
// Wait a moment.
await pause();
// Give the card values sheet to the Upload page.
await page.getByLabel('Card values file').setInputFiles(SHEET);
// Wait for the sheet to be shown.
await page.locator('[data-card-sheet]').waitFor();
// Scroll the sheet into view.
await page.locator('[data-card-sheet]').scrollIntoViewIfNeeded();
// Wait a moment.
await pause();
// Click "See statistics".
await page.getByRole('button', { name: 'See statistics' }).click();
// Wait a little.
await page.waitForTimeout(800);
// Wait until the cards have settled.
await settled();
// Click "Show results".
await page.getByRole('button', { name: 'Show results' }).click();
// Wait a little.
await page.waitForTimeout(800);
// Wait until the cards have settled.
await settled();

// Read every card: its group, name, value and note.
const cards = await page.$$eval('[data-card]', (els) => els.map((e) => {
  // Read the lines of the card's text.
  const lines = e.innerText.split('\n').map((s) => s.trim()).filter(Boolean);
  // Read the group that the card belongs to.
  const group = e.closest('section')?.getAttribute('aria-label') ?? '';
  // Return the group, name, value and note of the card.
  return { group, name: e.dataset.card, value: e.dataset.state === 'value' ? lines[1] ?? '' : '', note: lines.slice(2).join(' ') };
}));
// Define a helper that puts text in quotes.
const quote = (v) => `"${String(v).replace(/"/g, '""')}"`;
// Point to the results file.
const out = fileURLToPath(new URL('../../test_data/TEST_ONLY_statistics_results.csv', import.meta.url));
// Write the results of every card to the file.
writeFileSync(out, `﻿${[['GROUP', 'RESULT', 'VALUE', 'NOTE'], ...cards.map((c) => [c.group, c.name, c.value || 'NO VALUE', c.note])].map((r) => r.map(quote).join(',')).join('\r\n')}\r\n`, 'utf-8');
// Save a screenshot of the page.
await page.screenshot({ path: fileURLToPath(new URL('./shots/show-statistics-window.png', import.meta.url)), fullPage: true });
// Scroll back to the top.
await page.evaluate(() => window.scrollTo(0, 0));

// Print how many cards show a value and where the list is saved.
console.log(`SHOWN: ${cards.filter((c) => c.value).length} of ${cards.length} cards show a value. List: ${out}`);
// Loop over each group.
for (const g of [...new Set(cards.map((c) => c.group))]) {
  // Pick the cards of the group.
  const inGroup = cards.filter((c) => c.group === g);
  // Print how many of them show a value.
  console.log(`GROUP ${g}: ${inGroup.filter((c) => c.value).length}/${inGroup.length}`);
}
// Print the value of every card.
for (const c of cards) console.log(`${c.name} = ${c.value || '(no value)'}`);
// Print that the window is open.
console.log('WINDOW OPEN');
// Wait until the person closes the window.
await new Promise((resolve) => browser.on('disconnected', resolve));     // stays until the person closes the window
