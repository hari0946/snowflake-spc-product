// ONE approved upload of the made-up large readings file through the Upload page. Press once, retry nothing, stop at once on anything blocked.
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const APP = process.env.APP || 'http://localhost:5174';
const GUARD_LOG = process.env.GUARD_LOG;
if (!GUARD_LOG) throw new Error('GUARD_LOG is required');
const FILE = fileURLToPath(new URL('../../test_data/TEST_ONLY_readings_large.csv', import.meta.url));
const log = () => (existsSync(GUARD_LOG) ? readFileSync(GUARD_LOG, 'utf-8').split('\n').filter(Boolean).map((l) => JSON.parse(l)) : []);
const stop = (why) => { console.log(`STOPPED: ${why}`); process.exit(3); };
const before = log().length;
const known = (await (await fetch(`${APP}/api/v1/parameters`)).json()).data;
if (known.some((p) => p.machine_id === 'ORDYN_BIG')) stop('ORDYN_BIG already exists: nothing is uploaded');
const browser = await chromium.launch({ channel: 'msedge', headless: true });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
const posts = [];
page.on('request', (r) => { if (r.method() === 'POST' && r.url().includes('/api/v1/readings')) posts.push(r.url()); });
await page.goto(APP);
const nav = page.locator('nav[aria-label="Main"]');
await nav.waitFor({ timeout: 120000 });
await nav.getByRole('button', { name: 'Upload CSV' }).first().click();
await page.getByLabel('CSV file').setInputFiles(FILE);
await page.getByRole('heading', { name: 'Match your columns' }).waitFor({ timeout: 60000 });
await page.getByRole('button', { name: 'Check my file' }).click();
if (log().length !== before) stop('something was written before the upload button');
await page.getByRole('button', { name: 'Upload and save' }).click();                  // pressed once
await Promise.race([page.getByRole('heading', { name: 'Your file is uploaded' }).waitFor({ timeout: 600000 }), page.getByRole('alert').waitFor({ timeout: 600000 })]);
if (await page.getByRole('alert').count()) stop(`the page shows: ${await page.getByRole('alert').innerText()}`);
const blocked = log().filter((r) => r.blocked);
if (blocked.length) stop(`a statement was blocked: ${JSON.stringify(blocked.slice(0, 3))}`);
console.log('page says:', (await page.locator('main').innerText()).replace(/\s+/g, ' ').replace(/^.*Upload done /, '').slice(0, 330));
console.log('upload requests sent:', posts.length, '| writes logged:', log().slice(before).map((r) => r.kind).join(', '));
await browser.close();
