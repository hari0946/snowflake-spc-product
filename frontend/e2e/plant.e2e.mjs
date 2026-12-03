// Browser test of Plant health (limited, connected, read only). Compares what the page shows with the backend answers.
//   APP=http://localhost:5173 node e2e/plant.e2e.mjs
// Against a real backend, run it only through one that blocks every writing statement, and set GUARD_LOG to that server's statement log: the test stops if anything is blocked.
import { existsSync, mkdirSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const APP = process.env.APP || 'http://localhost:5173';
const SHOTS = new URL('./shots/', import.meta.url);
mkdirSync(SHOTS, { recursive: true });
let failures = 0;
const check = (ok, label, extra = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${extra ? `  (${extra})` : ''}`); if (!ok) failures += 1; };
const blocked = () => (process.env.GUARD_LOG && existsSync(process.env.GUARD_LOG) ? readFileSync(process.env.GUARD_LOG, 'utf-8').split('\n').filter((l) => l.includes('"blocked": true')) : []);

const browser = await chromium.launch({ channel: 'msedge', headless: true });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
const errors = [];
const sent = [];
page.on('pageerror', (e) => errors.push(e.message));
page.on('console', (m) => { if (m.type() === 'error' && !/status of 4\d\d/.test(m.text())) errors.push(m.text()); });
const shot = (name) => page.screenshot({ path: fileURLToPath(new URL(`${name}.png`, SHOTS)), fullPage: true });

await page.goto(APP);
await page.waitForSelector('#f-param, [data-card]', { timeout: 600000 });
await page.waitForTimeout(500);
page.on('request', (r) => { if (r.url().includes('/api/')) sent.push(`${r.method()} ${new URL(r.url()).pathname}${new URL(r.url()).search}`); });
await page.locator('nav[aria-label="Main"]').getByRole('button', { name: 'Plant health' }).click();
await page.locator('[data-machine]').first().waitFor({ timeout: 600000 });

const catalog = await (await page.request.get(`${APP}/api/v1/parameters`)).json();
const ids = [...new Set(catalog.data.map((p) => p.machine_id).filter(Boolean))].sort();
const shownIds = await page.$$eval('[data-machine]', (els) => els.map((e) => e.dataset.machine));
check(JSON.stringify(shownIds) === JSON.stringify(ids), `every machine of the backend is shown once (${ids.length})`);
let total = 0;
let withWarnings = 0;
const wrong = [];
for (const id of ids) {
  const answer = await (await page.request.get(`${APP}/api/v1/signals?line_id=${encodeURIComponent(id)}&status=any`)).json();
  const open = answer.data.filter((c) => !['closed', 'closed_no_cause'].includes(c.status)).length;
  total += open;
  if (open) withWarnings += 1;
  const text = await page.locator(`[data-machine="${id}"] dl`).innerText();
  const words = text.split(/\s+/).filter(Boolean).join(' ');
  if (words !== `Cpk — OEE — Warnings ${open}`) wrong.push(`${id}: expected ${open}, card says "${words}"`);
}
check(wrong.length === 0, 'each machine card shows the backend count of saved warnings not closed, and dashes for Cpk and OEE', wrong.join(' ; '));
const headline = await page.locator('[data-headline]').innerText();
check(headline === `${total} saved warning${total === 1 ? '' : 's'} not closed, on ${withWarnings} of ${ids.length} machine${ids.length === 1 ? '' : 's'}`, 'the headline matches the backend', headline);
check(await page.locator('main ol li').count() === total, 'every one of them is listed', `${total}`);
const body = await page.locator('main').innerText();
check(!/Needs action|Healthy machines|Lowest Cpk|Lowest OEE/.test(body) && body.includes('Not available yet'), 'no machine is rated, and what is missing is listed');
await shot('plant-desktop');
check(sent.every((x) => /^GET \/api\/v1\/(parameters$|signals\?line_id=)/.test(x)), 'the page only read the machines and the saved warnings', [...new Set(sent)].slice(0, 3).join(' ; '));
check(blocked().length === 0, 'nothing was blocked');

const overflow = () => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
for (const viewport of [{ width: 1440, height: 900 }, { width: 900, height: 1000 }, { width: 390, height: 844 }, { width: 320, height: 640 }]) {
  await page.setViewportSize(viewport);
  await page.waitForTimeout(400);
  check(await overflow() <= 0, `no sideways scroll at ${viewport.width}px`, `${await overflow()}px`);
  if (viewport.width === 390) await shot('plant-phone');
}
await page.setViewportSize({ width: 1440, height: 900 });
for (const theme of ['Control room', 'High contrast']) {
  await page.getByRole('button', { name: theme }).click(); await page.waitForTimeout(500); await shot(`plant-theme-${theme.split(' ')[0].toLowerCase()}`);
}
await page.getByRole('button', { name: 'Light' }).click();
check(errors.length === 0, 'no page or console errors', errors.slice(0, 3).join(' | '));
await browser.close();
console.log(failures ? `\n${failures} check(s) failed` : '\nAll Plant health page checks passed');
process.exit(failures ? 1 : 0);
