// ONE approved upload of the made-up test inspection file through the Upload page, to SPC_APP.DEV on the new account. The backend MUST be the one that
// lets only the approved changes through (and logs to GUARD_LOG). The upload button is pressed once; nothing is retried. Stops at once if anything is blocked.
//   APP=http://localhost:5174 GUARD_LOG=<statements.jsonl> node e2e/inspection-upload.e2e.mjs
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const APP = process.env.APP || 'http://localhost:5174';
const GUARD_LOG = process.env.GUARD_LOG;
if (!GUARD_LOG) throw new Error('GUARD_LOG is required');
const FILE = fileURLToPath(new URL('../../test_data/TEST_ONLY_inspection_counts.csv', import.meta.url));
const log = () => (existsSync(GUARD_LOG) ? readFileSync(GUARD_LOG, 'utf-8').split('\n').filter(Boolean).map((l) => JSON.parse(l)) : []);
const stop = (why) => { console.log(`STOPPED: ${why}`); process.exit(3); };
const before = log().length;

const browser = await chromium.launch({ channel: 'msedge', headless: true });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
const posts = [];
page.on('request', (r) => { if (r.method() === 'POST' && r.url().includes('/api/v1/inspections')) posts.push(r.url()); });
await page.goto(APP);
const nav = page.locator('nav[aria-label="Main"]');
await nav.waitFor({ timeout: 120000 });
await nav.getByRole('button', { name: 'Upload CSV' }).first().click();
await page.getByRole('radio', { name: /Inspection counts/ }).check();
await page.getByLabel('CSV file').setInputFiles(FILE);
await page.getByRole('heading', { name: 'Match your columns' }).waitFor({ timeout: 60000 });
await page.getByRole('button', { name: 'Check my file' }).click();
if (log().length !== before) stop('something was written before the upload button');
await page.getByRole('button', { name: 'Upload and save' }).click();                  // pressed once
await Promise.race([page.getByRole('heading', { name: 'Your file is uploaded' }).waitFor({ timeout: 600000 }), page.getByRole('alert').waitFor({ timeout: 600000 })]);
if (await page.getByRole('alert').count()) stop(`the page shows: ${await page.getByRole('alert').innerText()}`);
const blocked = log().filter((r) => r.blocked);
if (blocked.length) stop(`a statement was blocked: ${JSON.stringify(blocked.slice(0, 3))}`);
console.log('page says:', (await page.locator('main').innerText()).replace(/\s+/g, ' ').slice(0, 300));
console.log('upload requests sent:', posts.length);
console.log('writes logged by the blocker:', log().slice(before).map((r) => r.kind).join(', '));
await browser.close();
