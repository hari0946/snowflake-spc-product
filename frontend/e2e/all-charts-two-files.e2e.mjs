// The two made-up test files, uploaded through the Upload page (measurements, then defect records), then every one of the 57 charts on the Charts page.
// ONLY for a backend that holds nothing else (the in-memory test server), or, on Snowflake, with the owner's approval.
//   APP=http://localhost:5175 node e2e/all-charts-two-files.e2e.mjs [--no-upload]
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const APP = process.env.APP || 'http://localhost:5175';
const UPLOAD = !process.argv.includes('--no-upload');
const GUARD_LOG = process.env.GUARD_LOG;                                               // on Snowflake: the write blocker's log; any blocked statement stops the run
const log = () => (GUARD_LOG && existsSync(GUARD_LOG) ? readFileSync(GUARD_LOG, 'utf-8').split(/\r?\n/).filter(Boolean).map((l) => JSON.parse(l)) : []);
const FILES = {
  measurements: fileURLToPath(new URL('../../test_data/TEST_ONLY_measurements_all_charts.csv', import.meta.url)),
  defects: fileURLToPath(new URL('../../test_data/TEST_ONLY_defects_all_charts.csv', import.meta.url)),
};
const browser = await chromium.launch({ channel: 'msedge', headless: true });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
const errors = [];
page.on('pageerror', (e) => errors.push(e.message));
page.on('response', (r) => { if (r.url().includes('/api/') && r.status() >= 500) errors.push(`${r.status()} ${new URL(r.url()).pathname}`); });
await page.goto(APP);
const nav = page.locator('nav[aria-label="Main"]');
await nav.waitFor({ timeout: 300000 });

async function upload(kind, file, label) {
  await nav.getByRole('button', { name: 'Upload CSV' }).first().click();
  if (page.url() && await page.getByRole('button', { name: 'Upload another file' }).count()) await page.getByRole('button', { name: 'Upload another file' }).click();
  await page.getByRole('radio', { name: kind }).check();
  await page.getByLabel('CSV file').setInputFiles(file);
  await page.getByRole('heading', { name: 'Match your columns' }).waitFor({ timeout: 60000 });
  await page.getByRole('button', { name: 'Check my file' }).click();
  await page.getByRole('button', { name: 'Upload and save' }).click();                 // pressed once
  await Promise.race([page.getByRole('heading', { name: 'Your file is uploaded' }).waitFor({ timeout: 900000 }), page.getByRole('alert').waitFor({ timeout: 900000 })]);
  if (await page.getByRole('alert').count()) { console.log(`${label}: STOPPED, the page shows: ${await page.getByRole('alert').innerText()}`); process.exit(3); }
  const blocked = log().filter((r) => r.blocked);
  if (blocked.length) { console.log(`${label}: STOPPED, a statement was blocked: ${JSON.stringify(blocked.slice(0, 3))}`); process.exit(3); }
  console.log(`${label}: ${(await page.locator('main').innerText()).replace(/\s+/g, ' ').match(/Rows saved \d+/)?.[0]}`);
}
if (UPLOAD) {
  await upload(/Measurements/, FILES.measurements, 'measurement file');
  await upload(/Defect records/, FILES.defects, 'defect file');
}

await nav.getByRole('button', { name: /^All charts/ }).first().click();
await page.locator('[data-catalogue]').waitFor({ timeout: 300000 });
await page.waitForFunction(() => !/Drawing \d+ of \d+|Loading your/.test(document.body.innerText), null, { timeout: 900000 });
const form = page.locator('form[aria-label="Readings to chart"]');
const idx = (await form.locator('select').first().locator('option').allInnerTexts()).findIndex((t) => t.startsWith('ALL_X'));
if (idx < 0) { console.log('ALL_X is not in the parameter list'); process.exit(3); }
await form.locator('select').first().selectOption({ index: idx });
await form.getByRole('button', { name: 'Draw from readings' }).click();
await page.waitForTimeout(3000);
await page.waitForFunction(() => !/Drawing \d+ of \d+/.test(document.body.innerText), null, { timeout: 900000 });
const drawn = await page.$$eval('[data-catalogue] [data-chart]', (els) => els.map((e) => Number(e.dataset.chart)));
const not = await page.$$eval('[data-catalogue] [data-entry-not-drawn]', (els) => els.map((e) => e.innerText.replace(/\s+/g, ' ')));
console.log(`\nCHARTS for ORDYN_ALL / ALL_X: drawn ${drawn.length} of 57, not drawn ${not.length}`);
for (const line of not) console.log('  -', line.slice(0, 260));
console.log('errors:', errors.length ? [...new Set(errors)].join(' | ') : 'none');
await page.screenshot({ path: fileURLToPath(new URL('./shots/all-charts-two-files.png', import.meta.url)) });
await browser.close();
process.exit(drawn.length === 57 && !errors.length ? 0 : 1);
