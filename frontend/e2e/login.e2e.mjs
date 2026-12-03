// The whole login flow in a real browser: a visitor sees only the log in screen and the backend refuses data; create account; use the app; log out; log in again.
// It creates ONE test account (TEST ONLY email). On Snowflake: GUARD_LOG = the write blocker's log, and any blocked statement stops the run.
//   APP=http://localhost:5174 GUARD_LOG=<statements.jsonl> node e2e/login.e2e.mjs
import { existsSync, readFileSync } from 'node:fs';
import { chromium } from 'playwright-core';

const APP = process.env.APP || 'http://localhost:5174';
const GUARD_LOG = process.env.GUARD_LOG;
const EMAIL = `test.only.${Date.now()}@example.com`;
const PASSWORD = 'test only password 12345';
let failures = 0;
const check = (ok, label, extra = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${extra ? `  (${extra})` : ''}`); if (!ok) failures += 1; };
const log = () => (GUARD_LOG && existsSync(GUARD_LOG) ? readFileSync(GUARD_LOG, 'utf-8').split(/\r?\n/).filter(Boolean).map((l) => JSON.parse(l)) : []);
const before = log().length;

const browser = await chromium.launch({ channel: 'msedge', headless: true });
const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
const page = await context.newPage();
const errors = [];
page.on('pageerror', (e) => errors.push(e.message));
const status = (path) => page.evaluate(async (p) => (await fetch(p)).status, path);
const waitApp = () => page.locator('nav[aria-label="Main"]').waitFor({ timeout: 300000 });

// 1. a visitor
await page.goto(APP);
await page.getByRole('heading', { name: 'Welcome back' }).waitFor({ timeout: 300000 });
check(await page.locator('nav[aria-label="Main"]').count() === 0, 'a visitor sees no menu and no page');
check(await status('/api/v1/parameters') === 401 && await status('/api/v1/charts') === 401 && await status('/api/v1/signals?line_id=M1') === 401, 'the backend refuses data to a visitor (401)');
const tabs = (await page.getByRole('button').allInnerTexts()).map((t) => t.trim());
check(tabs.includes('Log in') && tabs.includes('Create account'), 'the visitor can choose Log in or Create account', tabs.join(' | '));

// 2. create account
await page.getByRole('button', { name: 'Create account' }).first().click();
await page.getByLabel('Full name').fill('Test Only Person');
await page.getByLabel('Work email').fill(EMAIL);
await page.getByLabel('Password', { exact: true }).fill(PASSWORD);
await page.getByLabel('Type the password again').fill(PASSWORD);
await page.getByRole('button', { name: 'Create account' }).last().click();
await waitApp();
check(true, 'create account opens the app');
check((await page.locator('[data-account]').innerText()).includes('Test Only Person') && (await page.locator('[data-account]').innerText()).includes(EMAIL), 'the sidebar names the account');
check(await status('/api/v1/parameters') === 200, 'the backend now gives data (200)');
const accountMenu = await page.locator('nav[aria-label="Main"]').getByRole('button', { name: /^(Log in|Create account)$/ }).count();
check(accountMenu === 0, 'the menu has no Log in and no Create account while signed in');
await page.waitForSelector('#f-param', { timeout: 300000 });
check(true, 'Statistics loads for the signed-in person');

// 3. a reload keeps the login, a new browser context does not
await page.reload();
await waitApp();
check(true, 'a reload keeps the login');
const other = await (await browser.newContext()).newPage();
await other.goto(APP);
await other.getByRole('heading', { name: 'Welcome back' }).waitFor({ timeout: 300000 });
check(true, 'another browser (no cookie) is a visitor again');
await other.context().close();

// 4. log out
await page.locator('[data-account]').getByRole('button', { name: 'Log out' }).click();
await page.getByRole('dialog', { name: 'Log out of ordyn?' }).waitFor();
await page.getByRole('dialog').getByRole('button', { name: 'Log out' }).click();
await page.getByRole('heading', { name: 'You are logged out' }).waitFor({ timeout: 60000 });
check(await status('/api/v1/parameters') === 401, 'after log out the backend refuses data again (401)');
check(await page.locator('nav[aria-label="Main"]').count() === 0, 'after log out the app is gone');

// 5. log in again, wrong password first
await page.getByRole('button', { name: 'Log in again' }).click();
await page.getByLabel('Work email').fill(EMAIL);
await page.getByLabel('Password', { exact: true }).fill('not the password at all');
await page.getByRole('button', { name: 'Log in' }).last().click();
await page.getByRole('alert').waitFor({ timeout: 60000 });
check((await page.getByRole('alert').innerText()).includes('not right'), 'a wrong password is refused with a plain message');
await page.getByLabel('Password', { exact: true }).fill(PASSWORD);
await page.getByRole('button', { name: 'Log in' }).last().click();
await waitApp();
check(await status('/api/v1/parameters') === 200, 'the right password logs in again');
await page.locator('[data-account]').getByRole('button', { name: 'Log out' }).click();
await page.getByRole('dialog').getByRole('button', { name: 'Log out' }).click();
await page.getByRole('heading', { name: 'You are logged out' }).waitFor({ timeout: 60000 });

const writes = log().slice(before);
const blocked = writes.filter((r) => r.blocked);
check(blocked.length === 0, 'the write blocker stopped nothing', JSON.stringify(blocked.slice(0, 2)));
console.log('   writes logged:', writes.filter((r) => !r.blocked).map((r) => r.kind).join(', '));
check(errors.length === 0, 'no page errors', errors.slice(0, 2).join(' | '));
await browser.close();
console.log(failures ? `\n${failures} check(s) failed` : `\nAll login checks passed (test account ${EMAIL})`);
process.exit(failures ? 1 : 0);
