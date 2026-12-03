// Save specification limits through the page, then check that the results use them after a reload. ONLY for the in-memory backend (it writes).
//   APP=http://localhost:5175 node e2e/save-limits.e2e.mjs
import { mkdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const APP = process.env.APP || 'http://localhost:5175';
mkdirSync(new URL('./shots/', import.meta.url), { recursive: true });
let failures = 0;
const check = (ok, label, extra = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${extra ? `  (${extra})` : ''}`); if (!ok) failures += 1; };
const get = async (path) => (await (await fetch(`${APP}${path}`)).json()).data;
const list = await get('/api/v1/parameters');
if (list.some((p) => p.machine_id !== 'ORDYN_TEST')) throw new Error('this test only runs against the in-memory test backend holding the test upload');
const id = list[0].param_id;

const browser = await chromium.launch({ channel: 'msedge', headless: true });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
const writes = []; const errors = [];
page.on('pageerror', (e) => errors.push(e.message));
page.on('request', (r) => { if (r.url().includes('/api/') && !['GET'].includes(r.method()) && !/fit$/.test(new URL(r.url()).pathname)) writes.push(`${r.method()} ${new URL(r.url()).pathname}`); });
const done = () => page.waitForFunction(() => document.querySelector('[data-card]') && !document.querySelector('[data-state="loading"]') && !/Calculating \d/.test(document.body.innerText), null, { timeout: 400000 });
const open = async () => { await page.goto(APP); await page.waitForSelector('#f-param', { timeout: 300000 }); await page.getByRole('button', { name: /All statistics/ }).first().click(); await done(); };
const cp = () => page.locator('[data-card="Cp"]').innerText();

await open();
check((await page.locator('[data-card="Cp"]').getAttribute('data-state')) !== 'value', 'before saving, Cp has no value (no limits stored)');
await page.fill('#f-lsl', '45'); await page.fill('#f-usl', '55'); await page.fill('#f-target', '50');
await page.getByRole('button', { name: 'Save limits…' }).click();
const dialog = page.getByRole('dialog', { name: 'Save specification limits' });
await dialog.locator('tbody tr').first().waitFor();
const rows = await dialog.locator('tbody tr').allInnerTexts();
check(rows.every((r) => r.includes('not set')) && /45/.test(rows[0]) && /55/.test(rows[1]) && /50/.test(rows[2]), 'the window shows the stored values and what will be stored', rows.join(' / ').replace(/\s+/g, ' '));
check(writes.length === 0, 'opening the window writes nothing');
await page.screenshot({ path: fileURLToPath(new URL('./shots/save-limits.png', import.meta.url)) });
await dialog.getByRole('button', { name: 'Cancel' }).click();
check(writes.length === 0 && (await get(`/api/v1/parameters/${id}`)).lsl === null, 'Cancel writes nothing');

await page.getByRole('button', { name: 'Save limits…' }).click();
await dialog.locator('tbody tr').first().waitFor();
await dialog.getByRole('button', { name: 'Save to database' }).click();
check(writes.length === 0, 'without name, reason and declaration nothing is sent', await dialog.getByRole('alert').innerText());
await dialog.getByLabel('Your name').fill('test engineer');
await dialog.getByLabel(/^Reason/).fill('test limits for the in-memory check');
await dialog.getByRole('checkbox').check();
await dialog.getByRole('button', { name: 'Save to database' }).click();
await dialog.waitFor({ state: 'detached', timeout: 60000 });
await page.waitForTimeout(500); await done();
const stored = await get(`/api/v1/parameters/${id}`);
check(stored.lsl === 45 && stored.usl === 55 && stored.target === 50, 'the three limits are stored', JSON.stringify([stored.lsl, stored.usl, stored.target]));
check((await page.locator('[role="status"]').allInnerTexts()).some((t) => t.startsWith('Saved. Stored now:')), 'the page says what was saved');
check(await page.inputValue('#f-lsl') === '' && (await page.locator('[data-card="Cp"]').getAttribute('data-state')) === 'value' && !(await cp()).includes('limits you typed'), 'Cp now comes from the stored limits, nothing typed', (await cp()).replace(/\n+/g, ' ').slice(0, 60));
check(JSON.stringify(writes) === JSON.stringify([`PATCH /api/v1/parameters/${id}/specification`]), 'exactly one write was sent', writes.join(' ; '));

await open();
check((await page.locator('[data-card="Cp"]').getAttribute('data-state')) === 'value', 'after reloading the page Cp is still there without typing anything');
check(errors.length === 0, 'no page errors', errors.slice(0, 2).join(' | '));
await browser.close();
console.log(failures ? `\n${failures} check(s) failed` : '\nAll save-limits checks passed');
process.exit(failures ? 1 : 0);
