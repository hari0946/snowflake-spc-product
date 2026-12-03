// Screenshots of the design reference, to compare the pages against. REFERENCE=<reference .html> node e2e/reference-shots.mjs
import { mkdirSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { chromium } from 'playwright-core';

const SHOTS = new URL('./shots/', import.meta.url);
mkdirSync(SHOTS, { recursive: true });
const browser = await chromium.launch({ channel: 'msedge', headless: true });
for (const [label, viewport] of Object.entries({ desktop: { width: 1440, height: 900 }, phone: { width: 390, height: 844 } })) {
  const page = await browser.newPage({ viewport });
  await page.goto(pathToFileURL(process.env.REFERENCE).href);
  await page.waitForTimeout(1200);
  const open = async (k) => {
    await page.evaluate((key) => { const b = document.querySelector(`[data-auth="${key}"]`); b.click(); }, k);
    await page.waitForTimeout(700);
  };
  const snap = (name, fullPage = true) => page.screenshot({ path: fileURLToPath(new URL(`ref-${name}-${label}.png`, SHOTS)), fullPage });
  for (const k of ['login', 'create', 'made', 'out']) { await open(k); await snap(`auth-${k}`, false); }
  await page.evaluate(() => { document.getElementById('auth').hidden = true; });
  await open('ask');
  await snap('auth-ask', false);
  await page.close();
}
await browser.close();
console.log('reference screenshots written');
