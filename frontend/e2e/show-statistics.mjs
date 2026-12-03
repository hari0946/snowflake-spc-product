// Does the whole flow in a VISIBLE browser window and leaves it open: Upload CSV -> choose the card values sheet -> Statistics -> Show results.
// Writes every card's result to test_data/. ONLY for an app that holds nothing but the made-up test machines. It sends nothing that saves.
//   APP=http://localhost:5174 node e2e/show-statistics.mjs
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const APP = process.env.APP || 'http://localhost:5175';
const SHEET = fileURLToPath(new URL('../../test_data/TEST_ONLY_made_up_inputs.csv', import.meta.url));
const list = (await (await fetch(`${APP}/api/v1/parameters`)).json()).data;
if (list.some((p) => !['ORDYN_TEST', 'ORDYN_FORMS'].includes(p.machine_id))) throw new Error('this app has other machines: the made-up card sheet is not for them');

const browser = await chromium.launch({ channel: 'msedge', headless: false, args: ['--start-maximized'] });
const page = await browser.newPage({ viewport: null });
const pause = () => page.waitForTimeout(1500);                       // slow enough to follow
const settled = () => page.waitForFunction(() => document.querySelector('[data-card]') && !document.querySelector('[data-state="loading"]') && !/Calculating \d|calculating \d/.test(document.body.innerText)
  && (!document.querySelector('[data-file-summary]') || document.querySelector('[data-file-summary]').dataset.running === 'no'), null, { timeout: 600000 });

await page.goto(APP);
await page.waitForSelector('#f-param', { timeout: 300000 });
await page.locator('nav[aria-label="Main"]').getByRole('button', { name: 'Upload CSV' }).first().click();
await pause();
await page.getByLabel('Card values file').setInputFiles(SHEET);
await page.locator('[data-card-sheet]').waitFor();
await page.locator('[data-card-sheet]').scrollIntoViewIfNeeded();
await pause();
await page.getByRole('button', { name: 'See statistics' }).click();
await page.waitForTimeout(800);
await settled();
await page.getByRole('button', { name: 'Show results' }).click();
await page.waitForTimeout(800);
await settled();

const cards = await page.$$eval('[data-card]', (els) => els.map((e) => {
  const lines = e.innerText.split('\n').map((s) => s.trim()).filter(Boolean);
  const group = e.closest('section')?.getAttribute('aria-label') ?? '';
  return { group, name: e.dataset.card, value: e.dataset.state === 'value' ? lines[1] ?? '' : '', note: lines.slice(2).join(' ') };
}));
const quote = (v) => `"${String(v).replace(/"/g, '""')}"`;
const out = fileURLToPath(new URL('../../test_data/TEST_ONLY_statistics_results.csv', import.meta.url));
writeFileSync(out, `﻿${[['GROUP', 'RESULT', 'VALUE', 'NOTE'], ...cards.map((c) => [c.group, c.name, c.value || 'NO VALUE', c.note])].map((r) => r.map(quote).join(',')).join('\r\n')}\r\n`, 'utf-8');
await page.screenshot({ path: fileURLToPath(new URL('./shots/show-statistics-window.png', import.meta.url)), fullPage: true });
await page.evaluate(() => window.scrollTo(0, 0));

console.log(`SHOWN: ${cards.filter((c) => c.value).length} of ${cards.length} cards show a value. List: ${out}`);
for (const g of [...new Set(cards.map((c) => c.group))]) {
  const inGroup = cards.filter((c) => c.group === g);
  console.log(`GROUP ${g}: ${inGroup.filter((c) => c.value).length}/${inGroup.length}`);
}
for (const c of cards) console.log(`${c.name} = ${c.value || '(no value)'}`);
console.log('WINDOW OPEN');
await new Promise((resolve) => browser.on('disconnected', resolve));     // stays until the person closes the window
