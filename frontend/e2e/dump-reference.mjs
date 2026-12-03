// Reads the data the design reference holds for a page, from the running reference itself. REFERENCE=<.html> OUT=<folder> node e2e/dump-reference.mjs
import { writeFileSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { chromium } from 'playwright-core';

const SHOTS = new URL('./shots/', import.meta.url);
const browser = await chromium.launch({ channel: 'msedge', headless: true });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
await page.goto(pathToFileURL(process.env.REFERENCE).href);
await page.waitForTimeout(1200);
await page.evaluate(() => document.querySelector('#menu [data-p="charts"]').click());
await page.waitForTimeout(1500);
const data = await page.evaluate(() => ({
  charts: typeof CHARTS !== 'undefined' ? CHARTS : null, groups: typeof GROUPS !== 'undefined' ? GROUPS : null,
  first: document.querySelector('.cc')?.outerHTML.slice(0, 3000), cards: document.querySelectorAll('.cc').length,
  listHtml: document.getElementById('list').innerHTML.slice(0, 2500),
}));
writeFileSync(`${process.env.OUT}/charts.json`, JSON.stringify(data.charts));
console.log('cards on screen:', data.cards, '| entries:', data.charts?.length, '| groups:', JSON.stringify(data.groups));
console.log('--- one entry:', JSON.stringify(data.charts?.[0]).slice(0, 1500));
console.log('--- first card markup:', data.first);
console.log('--- list top:', data.listHtml.slice(0, 1200));
await page.screenshot({ path: fileURLToPath(new URL('ref-charts-desktop.png', SHOTS)) });
await page.setViewportSize({ width: 390, height: 844 });
await page.waitForTimeout(700);
await page.screenshot({ path: fileURLToPath(new URL('ref-charts-phone.png', SHOTS)) });
await browser.close();
