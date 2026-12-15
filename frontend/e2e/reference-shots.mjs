// Screenshots of the design reference, to compare the pages against. REFERENCE=<reference .html> node e2e/reference-shots.mjs
// Import a tool to create a folder.
import { mkdirSync } from 'node:fs';
// Import tools that turn file paths into addresses and back.
import { fileURLToPath, pathToFileURL } from 'node:url';
// Import Playwright's Chromium, which drives a real browser for the test.
import { chromium } from 'playwright-core';

// Set the folder for the screenshots.
const SHOTS = new URL('./shots/', import.meta.url);
// Create that folder if it does not exist.
mkdirSync(SHOTS, { recursive: true });
// Start the Edge browser without a visible window.
const browser = await chromium.launch({ channel: 'msedge', headless: true });
// Loop over a desktop and a phone screen size.
for (const [label, viewport] of Object.entries({ desktop: { width: 1440, height: 900 }, phone: { width: 390, height: 844 } })) {
  // Open a new page with that size.
  const page = await browser.newPage({ viewport });
  // Open the design reference file.
  await page.goto(pathToFileURL(process.env.REFERENCE).href);
  // Wait a little more than a second.
  await page.waitForTimeout(1200);
  // Define a function that opens one of the sign-in screens.
  const open = async (k) => {
    // Click the button of the screen in the reference.
    await page.evaluate((key) => { const b = document.querySelector(`[data-auth="${key}"]`); b.click(); }, k);
    // Wait a little.
    await page.waitForTimeout(700);
  };
  // Define a function that saves a screenshot with a given name.
  const snap = (name, fullPage = true) => page.screenshot({ path: fileURLToPath(new URL(`ref-${name}-${label}.png`, SHOTS)), fullPage });
  // Loop over the four screens, open each and save a screenshot.
  for (const k of ['login', 'create', 'made', 'out']) { await open(k); await snap(`auth-${k}`, false); }
  // Hide the sign-in area.
  await page.evaluate(() => { document.getElementById('auth').hidden = true; });
  // Open the question box.
  await open('ask');
  // Save a screenshot of the question box.
  await snap('auth-ask', false);
  // Close the page.
  await page.close();
}
// Close the browser.
await browser.close();
// Print that the screenshots were written.
console.log('reference screenshots written');
