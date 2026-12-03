// Browser test of Upload CSV (CONNECTED). The upload route SAVES readings, so this test runs ONLY against the in-memory demo backend
// (backend/tests/ui_fake_server.py, which never connects to Snowflake) and stops if the backend is anything else.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const APP = process.env.APP || 'http://localhost:5173';
const SHOTS = new URL('./shots/', import.meta.url);
mkdirSync(SHOTS, { recursive: true });
let failures = 0;
const check = (ok, label, extra = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${extra ? `  (${extra})` : ''}`); if (!ok) failures += 1; };

const listed = await (await fetch(`${APP}/api/v1/parameters`)).json();
if (!listed.data?.length || !listed.data.every((p) => String(p.tag).startsWith('DEMO_'))) {
  console.log('STOPPED: the backend behind this app is not the in-memory demo backend. This test uploads, so it does not run.');
  process.exit(2);
}

const browser = await chromium.launch({ channel: 'msedge', headless: true });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, acceptDownloads: true });
const errors = [];
const writes = [];
let breaking = false;
page.on('pageerror', (e) => errors.push(e.message));
page.on('console', (m) => { if (!breaking && m.type() === 'error' && !/status of 4\d\d/.test(m.text())) errors.push(m.text()); });
page.on('request', (r) => { if (r.method() !== 'GET' && r.url().includes('/api/')) writes.push(`${r.method()} ${new URL(r.url()).pathname}${new URL(r.url()).search}`); });
const shot = (name) => page.screenshot({ path: fileURLToPath(new URL(`${name}.png`, SHOTS)), fullPage: true });
const overflow = () => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
const write = (name, text) => { const p = fileURLToPath(new URL(name, SHOTS)); writeFileSync(p, text); return p; };
const choose = async (path) => {
  const [chooser] = await Promise.all([page.waitForEvent('filechooser'), page.getByRole('button', { name: 'Choose file', exact: true }).click()]);
  await chooser.setFiles(path);
  await page.getByRole('heading', { name: 'Match your columns' }).waitFor();
};

await page.goto(APP);
await page.waitForFunction(() => document.querySelector('[data-card]') && !document.querySelector('[data-state="loading"]'), null, { timeout: 120000 });
await page.locator('nav[aria-label="Main"]').getByRole('button', { name: 'Upload CSV' }).click();
await page.waitForTimeout(600);
await shot('upload-1-desktop');
const [download] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'Download example file' }).click()]);
check(readFileSync(await download.path(), 'utf-8').startsWith('MACHINE_ID,TAG,TS,VALUE,QUALITY,PRODUCT_ID\r\n'), 'the example file downloads with the backend columns', download.suggestedFilename());

// a file with a wrong row: the real parser refuses it
await choose(write('upload-bad.csv', 'MACHINE_ID,TAG,TS,VALUE,QUALITY\nM1,T,2026-01-01 00:00:00,abc,192\n'));
await shot('upload-2-desktop');
await page.getByRole('button', { name: 'Check my file' }).click();
await page.waitForTimeout(300);
check(writes.length === 0, 'choosing, matching and checking send nothing');
await shot('upload-3-desktop');
await page.getByRole('button', { name: 'Upload and save' }).click();
await page.getByRole('alert').waitFor();
const refused = await page.getByRole('alert').innerText();
check(/Nothing was saved/.test(refused) && /VALUE is not a number on row\(s\) \[2\]/.test(refused), 'a wrong row: the backend reason is shown and nothing is claimed saved');
await shot('upload-refused-desktop');

// a good file: the real route and parser accept it
await page.getByRole('button', { name: 'Fix and choose again' }).click();
await choose(write('upload-good.csv', 'MACHINE_ID,TAG,TS,VALUE,QUALITY,PRODUCT_ID\nM9,TEMP,2026-01-01 08:00:00,50.2,192,P1\nM9,TEMP,2026-01-01 08:01:00,50.4,192,P1\n'));
await page.getByRole('button', { name: 'Check my file' }).click();
await page.getByRole('button', { name: 'Upload and save' }).click();
await page.getByRole('heading', { name: 'Your file is uploaded' }).waitFor({ timeout: 30000 });
check((await page.locator('main').innerText()).includes('2026-01-01 08:00:00 UTC to 2026-01-01 08:01:00 UTC'), 'a good file: the saved rows and times come from the backend');
await shot('upload-4-desktop');
check(JSON.stringify(writes) === JSON.stringify(['POST /api/v1/readings/csv', 'POST /api/v1/readings/csv']), 'exactly one request per press of the upload button', writes.join(' ; '));

// a lost connection: nothing is claimed
await page.getByRole('button', { name: 'Upload another file' }).click();
await choose(write('upload-good2.csv', 'MACHINE_ID,TAG,TS,VALUE,QUALITY,PRODUCT_ID\nM9,TEMP,2026-01-01 09:00:00,1,192,P1\n'));
await page.getByRole('button', { name: 'Check my file' }).click();
breaking = true;
await page.route('**/api/v1/readings/csv*', (r) => r.abort());
await page.getByRole('button', { name: 'Upload and save' }).click();
await page.getByRole('alert').waitFor();
check(/We do not know whether the file was saved/.test(await page.getByRole('alert').innerText()), 'a lost connection: the page says it does not know');
await page.unroute('**/api/v1/readings/csv*');
breaking = false;

for (const [label, viewport] of Object.entries({ desktop: { width: 1440, height: 900 }, tablet: { width: 900, height: 1000 }, phone: { width: 390, height: 844 }, small: { width: 320, height: 640 } })) {
  await page.setViewportSize(viewport);
  for (let n = 1; n <= 3; n += 1) {
    await page.locator('ol[aria-label="Upload steps"] button').nth(n - 1).click();
    await page.waitForTimeout(250);
    check(await overflow() <= 0, `no sideways scroll: step ${n} at ${viewport.width}px`, `${await overflow()}px`);
    if (label === 'phone') await shot(`upload-${n}-phone`);
  }
}
await page.setViewportSize({ width: 1440, height: 900 });
for (const theme of ['Control room', 'High contrast']) {
  await page.getByRole('button', { name: theme }).click(); await page.waitForTimeout(500); await shot(`upload-theme-${theme.split(' ')[0].toLowerCase()}`);
}
await page.getByRole('button', { name: 'Light' }).click();
check(errors.length === 0, 'no unexpected console errors', errors.slice(0, 3).join(' | '));
await browser.close();
console.log(failures ? `\n${failures} check(s) failed` : '\nAll upload page checks passed');
process.exit(failures ? 1 : 0);
