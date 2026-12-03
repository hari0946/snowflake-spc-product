// Browser test of the sign-in screens (not connected). Needs the dev server (npm run dev) with any backend; these screens must send nothing.
import { mkdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const APP = process.env.APP || 'http://localhost:5173';
const SHOTS = new URL('./shots/', import.meta.url);
mkdirSync(SHOTS, { recursive: true });
let failures = 0;
const check = (ok, label, extra = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${extra ? `  (${extra})` : ''}`); if (!ok) failures += 1; };

const browser = await chromium.launch({ channel: 'msedge', headless: true });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
const errors = [];
const sent = [];
page.on('pageerror', (e) => errors.push(e.message));
page.on('console', (m) => { if (m.type() === 'error' && !/status of 4\d\d/.test(m.text())) errors.push(m.text()); });
const shot = (name) => page.screenshot({ path: fileURLToPath(new URL(`${name}.png`, SHOTS)) });
const heading = () => page.locator('main h1:visible').last().innerText();
const overflow = () => page.evaluate(() => { const o = [document.documentElement, ...document.querySelectorAll('.fixed')]; return Math.max(...o.map((e) => e.scrollWidth - e.clientWidth)); });

await page.goto(APP);
await page.waitForFunction(() => document.querySelector('[data-card]') && !document.querySelector('[data-state="loading"]'), null, { timeout: 120000 });
page.on('request', (r) => sent.push(`${r.method()} ${r.url()}`));
const open = (name) => page.locator('nav[aria-label="Main"]').getByRole('button', { name, exact: true }).first().click();

await open('Log in');
await page.waitForTimeout(500);
check(await heading() === 'Welcome back', 'the log-in screen opens from the menu');
check(await page.getByRole('note').isVisible(), 'it says it is not connected');
await shot('auth-login-desktop');
await page.getByRole('button', { name: 'Log in', exact: true }).last().click();
check(await page.locator('#email-error').isVisible(), 'an empty form shows what is missing');
check(await page.evaluate(() => document.activeElement.id) === 'email', 'focus goes to the first problem');
await shot('auth-login-errors');
await page.fill('#email', 'test@example.com'); await page.fill('#password', 'a password');
await page.keyboard.press('Enter');
await page.getByText('Preview only: you are not signed in. Nothing was sent.').waitFor({ timeout: 5000 });
check(true, 'logging in with the keyboard says nobody is signed in');

await open('Create account');
await page.waitForTimeout(400);
await shot('auth-create-desktop');
await page.fill('#name', 'Test Person'); await page.fill('#email', 'test@example.com'); await page.fill('#password', 'correct horse battery'); await page.fill('#again', 'correct horse battery');
await page.getByRole('button', { name: 'Create account', exact: true }).last().click();
check(await heading() === 'No account was created', 'a complete sign-up form says no account was created');
await shot('auth-made-desktop');

await page.getByRole('button', { name: 'Back to Statistics' }).click();
await open('Log out');
await page.waitForTimeout(400);
await shot('auth-ask-desktop');
check(await page.getByRole('dialog').isVisible(), 'log out asks first');
for (let i = 0; i < 4; i += 1) await page.keyboard.press('Tab');
check(await page.evaluate(() => Boolean(document.activeElement.closest('[role="dialog"]'))), 'Tab stays inside the question');
await page.keyboard.press('Escape');
check(await page.getByRole('dialog').count() === 0, 'Escape closes it');
await open('Log out');
await page.getByRole('dialog').getByRole('button', { name: 'Log out' }).click();
await page.waitForTimeout(400);
check(await heading() === 'Nobody was signed in', 'logging out says nobody was signed in');
await shot('auth-out-desktop');
check(sent.filter((x) => !/\.(png|woff2?|css|js)(\?|$)|fonts\.g/.test(x)).length === 0, 'the sign-in screens sent no request', sent.slice(0, 3).join(' ; '));

await page.getByRole('button', { name: 'Log in again' }).click();
for (const [label, viewport] of Object.entries({ desktop: { width: 1440, height: 900 }, tablet: { width: 900, height: 1000 }, phone: { width: 390, height: 844 }, small: { width: 320, height: 640 } })) {
  await page.setViewportSize(viewport);
  for (const pane of ['Log in', 'Create account']) {
    await page.getByRole('button', { name: pane, exact: true }).first().click();
    await page.waitForTimeout(300);
    check(await overflow() <= 0, `no sideways scroll: ${pane} at ${viewport.width}px`, `${await overflow()}px`);
    if (label === 'phone') await shot(`auth-${pane === 'Log in' ? 'login' : 'create'}-phone`);
  }
}
await page.setViewportSize({ width: 1440, height: 900 });
await page.getByRole('button', { name: 'Back to Statistics' }).click();
for (const theme of ['Control room', 'High contrast']) {
  await page.getByRole('button', { name: theme }).click();
  await open('Create account');
  await page.waitForTimeout(500);
  await shot(`auth-theme-${theme.split(' ')[0].toLowerCase()}`);
  await page.getByRole('button', { name: 'Back to Statistics' }).click();
}
await page.getByRole('button', { name: 'Light' }).click();
check(errors.length === 0, 'no console errors', errors.slice(0, 3).join(' | '));
await browser.close();
console.log(failures ? `\n${failures} check(s) failed` : '\nAll sign-in screen checks passed');
process.exit(failures ? 1 : 0);
