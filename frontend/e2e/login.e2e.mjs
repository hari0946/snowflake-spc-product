// The whole login flow in a real browser: a visitor sees only the log in screen and the backend refuses data; create account; use the app; log out; log in again.
// It creates ONE test account (TEST ONLY email). On Snowflake: GUARD_LOG = the write blocker's log, and any blocked statement stops the run.
//   APP=http://localhost:5174 GUARD_LOG=<statements.jsonl> node e2e/login.e2e.mjs
// Import tools to check a file and to read a file.
import { existsSync, readFileSync } from 'node:fs';
// Import Playwright's Chromium, which drives a real browser for the test.
import { chromium } from 'playwright-core';

// Read the app address from the settings, with a default for local work.
const APP = process.env.APP || 'http://localhost:5174';
// Read the path of the log file written by the write blocker.
const GUARD_LOG = process.env.GUARD_LOG;
// Make a test email address that is different every time.
const EMAIL = `test.only.${Date.now()}@example.com`;
// Set the test password.
const PASSWORD = 'test only password 12345';
// Start a count of failed checks.
let failures = 0;
// Define a check function that prints PASS or FAIL for each check and counts failures.
const check = (ok, label, extra = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${extra ? `  (${extra})` : ''}`); if (!ok) failures += 1; };
// Define a function that reads the log and returns its rows, or an empty list if there is no log.
const log = () => (GUARD_LOG && existsSync(GUARD_LOG) ? readFileSync(GUARD_LOG, 'utf-8').split(/\r?\n/).filter(Boolean).map((l) => JSON.parse(l)) : []);
// Remember how many log rows there were before the test.
const before = log().length;

// Start the Edge browser without a visible window.
const browser = await chromium.launch({ channel: 'msedge', headless: true });
// Create a browser context with a desktop sized window.
const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
// Open a new page in it.
const page = await context.newPage();
// Start an empty list of page errors.
const errors = [];
// Remember every error that the page raises.
page.on('pageerror', (e) => errors.push(e.message));
// Define a function that fetches an address and returns its status code.
const status = (path) => page.evaluate(async (p) => (await fetch(p)).status, path);
// Define a function that waits for the app menu to appear.
const waitApp = () => page.locator('nav[aria-label="Main"]').waitFor({ timeout: 300000 });

// 1. a visitor
// Open the app as a visitor.
await page.goto(APP);
// Wait for the "Welcome back" heading.
await page.getByRole('heading', { name: 'Welcome back' }).waitFor({ timeout: 300000 });
// Check that a visitor sees no menu and no page.
check(await page.locator('nav[aria-label="Main"]').count() === 0, 'a visitor sees no menu and no page');
// Check that the backend refuses data to a visitor.
check(await status('/api/v1/parameters') === 401 && await status('/api/v1/charts') === 401 && await status('/api/v1/signals?line_id=M1') === 401, 'the backend refuses data to a visitor (401)');
// Read the texts of all buttons.
const tabs = (await page.getByRole('button').allInnerTexts()).map((t) => t.trim());
// Check that the visitor can choose Log in or Create account.
check(tabs.includes('Log in') && tabs.includes('Create account'), 'the visitor can choose Log in or Create account', tabs.join(' | '));

// 2. create account
// Click Create account.
await page.getByRole('button', { name: 'Create account' }).first().click();
// Fill in the full name.
await page.getByLabel('Full name').fill('Test Only Person');
// Fill in the email.
await page.getByLabel('Work email').fill(EMAIL);
// Fill in the password.
await page.getByLabel('Password', { exact: true }).fill(PASSWORD);
// Fill in the password again.
await page.getByLabel('Type the password again').fill(PASSWORD);
// Click the Create account button.
await page.getByRole('button', { name: 'Create account' }).last().click();
// Wait for the app menu.
await waitApp();
// Record that creating the account opens the app.
check(true, 'create account opens the app');
// Check that the sidebar shows the name and email of the account.
check((await page.locator('[data-account]').innerText()).includes('Test Only Person') && (await page.locator('[data-account]').innerText()).includes(EMAIL), 'the sidebar names the account');
// Check that the backend now gives data.
check(await status('/api/v1/parameters') === 200, 'the backend now gives data (200)');
// Count the Log in and Create account buttons in the menu.
const accountMenu = await page.locator('nav[aria-label="Main"]').getByRole('button', { name: /^(Log in|Create account)$/ }).count();
// Check that there are none while signed in.
check(accountMenu === 0, 'the menu has no Log in and no Create account while signed in');
// Wait for the Statistics page.
await page.waitForSelector('#f-param', { timeout: 300000 });
// Record that Statistics loads for the signed-in person.
check(true, 'Statistics loads for the signed-in person');

// 3. a reload keeps the login, a new browser context does not
// Reload the page.
await page.reload();
// Wait for the app menu.
await waitApp();
// Record that a reload keeps the login.
check(true, 'a reload keeps the login');
// Open a page in a new browser context without the login cookie.
const other = await (await browser.newContext()).newPage();
// Open the app there.
await other.goto(APP);
// Wait for the "Welcome back" heading.
await other.getByRole('heading', { name: 'Welcome back' }).waitFor({ timeout: 300000 });
// Record that this other browser is a visitor again.
check(true, 'another browser (no cookie) is a visitor again');
// Close that context.
await other.context().close();

// 4. log out
// Click Log out in the sidebar.
await page.locator('[data-account]').getByRole('button', { name: 'Log out' }).click();
// Wait for the question box.
await page.getByRole('dialog', { name: 'Log out of ordyn?' }).waitFor();
// Confirm Log out in the question box.
await page.getByRole('dialog').getByRole('button', { name: 'Log out' }).click();
// Wait for the "You are logged out" heading.
await page.getByRole('heading', { name: 'You are logged out' }).waitFor({ timeout: 60000 });
// Check that the backend refuses data again.
check(await status('/api/v1/parameters') === 401, 'after log out the backend refuses data again (401)');
// Check that the app is gone.
check(await page.locator('nav[aria-label="Main"]').count() === 0, 'after log out the app is gone');

// 5. log in again, wrong password first
// Click "Log in again".
await page.getByRole('button', { name: 'Log in again' }).click();
// Fill in the email.
await page.getByLabel('Work email').fill(EMAIL);
// Fill in a wrong password.
await page.getByLabel('Password', { exact: true }).fill('not the password at all');
// Click Log in.
await page.getByRole('button', { name: 'Log in' }).last().click();
// Wait for the error message.
await page.getByRole('alert').waitFor({ timeout: 60000 });
// Check that the message is plain and says the password is not right.
check((await page.getByRole('alert').innerText()).includes('not right'), 'a wrong password is refused with a plain message');
// Fill in the right password.
await page.getByLabel('Password', { exact: true }).fill(PASSWORD);
// Click Log in.
await page.getByRole('button', { name: 'Log in' }).last().click();
// Wait for the app menu.
await waitApp();
// Check that the backend gives data again.
check(await status('/api/v1/parameters') === 200, 'the right password logs in again');
// Click Log out in the sidebar.
await page.locator('[data-account]').getByRole('button', { name: 'Log out' }).click();
// Confirm Log out in the question box.
await page.getByRole('dialog').getByRole('button', { name: 'Log out' }).click();
// Wait for the "You are logged out" heading.
await page.getByRole('heading', { name: 'You are logged out' }).waitFor({ timeout: 60000 });

// Collect the rows that the test wrote to the log.
const writes = log().slice(before);
// Find the rows that were blocked.
const blocked = writes.filter((r) => r.blocked);
// Check that the write blocker stopped nothing.
check(blocked.length === 0, 'the write blocker stopped nothing', JSON.stringify(blocked.slice(0, 2)));
// Print the writes that were logged.
console.log('   writes logged:', writes.filter((r) => !r.blocked).map((r) => r.kind).join(', '));
// Check that the page had no errors.
check(errors.length === 0, 'no page errors', errors.slice(0, 2).join(' | '));
// Close the browser.
await browser.close();
// Print how many checks failed, or that all passed.
console.log(failures ? `\n${failures} check(s) failed` : `\nAll login checks passed (test account ${EMAIL})`);
// Exit with 1 if any check failed, otherwise 0.
process.exit(failures ? 1 : 0);
