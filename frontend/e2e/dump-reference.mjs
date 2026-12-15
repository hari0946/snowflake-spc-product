// Reads the data the design reference holds for a page, from the running reference itself. REFERENCE=<.html> OUT=<folder> node e2e/dump-reference.mjs
// Import a tool that writes a file.
import { writeFileSync } from 'node:fs';
// Import tools that turn file paths into addresses and back.
import { fileURLToPath, pathToFileURL } from 'node:url';
// Import Playwright's Chromium, which drives a real browser for the test.
import { chromium } from 'playwright-core';

// Set the folder for the screenshots.
const SHOTS = new URL('./shots/', import.meta.url);
// Start the Edge browser without a visible window.
const browser = await chromium.launch({ channel: 'msedge', headless: true });
// Open a new page with a desktop sized window.
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
// Open the design reference file.
await page.goto(pathToFileURL(process.env.REFERENCE).href);
// Wait a little more than a second.
await page.waitForTimeout(1200);
// Click the Charts menu item in the reference.
await page.evaluate(() => document.querySelector('#menu [data-p="charts"]').click());
// Wait a little.
await page.waitForTimeout(1500);
// Read the data that the reference holds.
const data = await page.evaluate(() => ({
  // Read the list of charts and the groups, if they exist.
  charts: typeof CHARTS !== 'undefined' ? CHARTS : null, groups: typeof GROUPS !== 'undefined' ? GROUPS : null,
  // Read the first card and the number of cards.
  first: document.querySelector('.cc')?.outerHTML.slice(0, 3000), cards: document.querySelectorAll('.cc').length,
  // Read the start of the list's HTML.
  listHtml: document.getElementById('list').innerHTML.slice(0, 2500),
}));
// Save the list of charts to a file in the chosen folder.
writeFileSync(`${process.env.OUT}/charts.json`, JSON.stringify(data.charts));
// Print the number of cards, the number of entries and the groups.
console.log('cards on screen:', data.cards, '| entries:', data.charts?.length, '| groups:', JSON.stringify(data.groups));
// Print the first entry.
console.log('--- one entry:', JSON.stringify(data.charts?.[0]).slice(0, 1500));
// Print the markup of the first card.
console.log('--- first card markup:', data.first);
// Print the top of the list.
console.log('--- list top:', data.listHtml.slice(0, 1200));
// Save a desktop screenshot.
await page.screenshot({ path: fileURLToPath(new URL('ref-charts-desktop.png', SHOTS)) });
// Resize the window to a phone size.
await page.setViewportSize({ width: 390, height: 844 });
// Wait a little.
await page.waitForTimeout(700);
// Save a phone screenshot.
await page.screenshot({ path: fileURLToPath(new URL('ref-charts-phone.png', SHOTS)) });
// Close the browser.
await browser.close();
