// Browser test of the sign-in screens (not connected). Needs the dev server (npm run dev) with any backend; these screens must send nothing.
// Import a tool to create a folder.
import { mkdirSync } from 'node:fs';
// Import a tool that turns a file address into a normal path.
import { fileURLToPath } from 'node:url';
// Import Playwright's Chromium, which drives a real browser for the test.
import { chromium } from 'playwright-core';

// Read the app address from the settings, with a default for local work.
const APP = process.env.APP || 'http://localhost:5173';
// Set the folder for the screenshots.
const SHOTS = new URL('./shots/', import.meta.url);
// Create that folder if it does not exist.
mkdirSync(SHOTS, { recursive: true });
// Start a count of failed checks.
let failures = 0;
// Define a check function that prints PASS or FAIL for each check and counts failures.
const check = (ok, label, extra = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${extra ? `  (${extra})` : ''}`); if (!ok) failures += 1; };

// Start the Edge browser without a visible window.
const browser = await chromium.launch({ channel: 'msedge', headless: true });
// Open a new page with a desktop sized window.
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
// Start an empty list to collect errors.
const errors = [];
// Start an empty list to collect the requests that the page sends.
const sent = [];
// Remember every error that the page raises.
page.on('pageerror', (e) => errors.push(e.message));
// Remember every console error except 4xx status messages.
page.on('console', (m) => { if (m.type() === 'error' && !/status of 4\d\d/.test(m.text())) errors.push(m.text()); });
// Define a function that saves a screenshot with a given name.
const shot = (name) => page.screenshot({ path: fileURLToPath(new URL(`${name}.png`, SHOTS)) });
// Define a function that reads the heading of the page.
const heading = () => page.locator('main h1:visible').last().innerText();
// Define a function that measures how far the page scrolls sideways.
const overflow = () => page.evaluate(() => { const o = [document.documentElement, ...document.querySelectorAll('.fixed')]; return Math.max(...o.map((e) => e.scrollWidth - e.clientWidth)); });

// Open the app in the browser.
await page.goto(APP);
// Wait until the cards have appeared and nothing is loading.
await page.waitForFunction(() => document.querySelector('[data-card]') && !document.querySelector('[data-state="loading"]'), null, { timeout: 120000 });
// From now on, remember every request that the page sends.
page.on('request', (r) => sent.push(`${r.method()} ${r.url()}`));
// Define a function that clicks a menu button by name.
const open = (name) => page.locator('nav[aria-label="Main"]').getByRole('button', { name, exact: true }).first().click();

// Open the log-in screen from the menu.
await open('Log in');
// Wait half a second.
await page.waitForTimeout(500);
// Check that the log-in screen opened.
check(await heading() === 'Welcome back', 'the log-in screen opens from the menu');
// Check that it says it is not connected.
check(await page.getByRole('note').isVisible(), 'it says it is not connected');
// Save a screenshot of the log-in screen.
await shot('auth-login-desktop');
// Click the Log in button with an empty form.
await page.getByRole('button', { name: 'Log in', exact: true }).last().click();
// Check that the page shows what is missing.
check(await page.locator('#email-error').isVisible(), 'an empty form shows what is missing');
// Check that the focus moves to the first problem.
check(await page.evaluate(() => document.activeElement.id) === 'email', 'focus goes to the first problem');
// Save a screenshot of the errors.
await shot('auth-login-errors');
// Type an email and a password.
await page.fill('#email', 'test@example.com'); await page.fill('#password', 'a password');
// Press Enter to log in.
await page.keyboard.press('Enter');
// Wait for the message that nobody was signed in.
await page.getByText('Preview only: you are not signed in. Nothing was sent.').waitFor({ timeout: 5000 });
// Record that the keyboard log-in worked.
check(true, 'logging in with the keyboard says nobody is signed in');

// Open the create account screen from the menu.
await open('Create account');
// Wait a little.
await page.waitForTimeout(400);
// Save a screenshot of the create account screen.
await shot('auth-create-desktop');
// Fill in the name, email, password and the password again.
await page.fill('#name', 'Test Person'); await page.fill('#email', 'test@example.com'); await page.fill('#password', 'correct horse battery'); await page.fill('#again', 'correct horse battery');
// Click the Create account button.
await page.getByRole('button', { name: 'Create account', exact: true }).last().click();
// Check that the page says that no account was created.
check(await heading() === 'No account was created', 'a complete sign-up form says no account was created');
// Save a screenshot of that result.
await shot('auth-made-desktop');

// Go back to the Statistics page.
await page.getByRole('button', { name: 'Back to Statistics' }).click();
// Open the log out question.
await open('Log out');
// Wait a little.
await page.waitForTimeout(400);
// Save a screenshot of the question.
await shot('auth-ask-desktop');
// Check that the question box is visible.
check(await page.getByRole('dialog').isVisible(), 'log out asks first');
// Press Tab four times.
for (let i = 0; i < 4; i += 1) await page.keyboard.press('Tab');
// Check that the focus stays inside the question box.
check(await page.evaluate(() => Boolean(document.activeElement.closest('[role="dialog"]'))), 'Tab stays inside the question');
// Press Escape.
await page.keyboard.press('Escape');
// Check that the question box closes.
check(await page.getByRole('dialog').count() === 0, 'Escape closes it');
// Open the log out question again.
await open('Log out');
// Click Log out in the question box.
await page.getByRole('dialog').getByRole('button', { name: 'Log out' }).click();
// Wait a little.
await page.waitForTimeout(400);
// Check that the page says nobody was signed in.
check(await heading() === 'Nobody was signed in', 'logging out says nobody was signed in');
// Save a screenshot of that result.
await shot('auth-out-desktop');
// Check that the sign-in screens sent no request other than pictures, fonts and scripts.
check(sent.filter((x) => !/\.(png|woff2?|css|js)(\?|$)|fonts\.g/.test(x)).length === 0, 'the sign-in screens sent no request', sent.slice(0, 3).join(' ; '));

// Click "Log in again".
await page.getByRole('button', { name: 'Log in again' }).click();
// Loop over four screen sizes: desktop, tablet, phone and small.
for (const [label, viewport] of Object.entries({ desktop: { width: 1440, height: 900 }, tablet: { width: 900, height: 1000 }, phone: { width: 390, height: 844 }, small: { width: 320, height: 640 } })) {
  // Resize the window to the size.
  await page.setViewportSize(viewport);
  // Loop over the two screens: Log in and Create account.
  for (const pane of ['Log in', 'Create account']) {
    // Open the screen.
    await page.getByRole('button', { name: pane, exact: true }).first().click();
    // Wait a little.
    await page.waitForTimeout(300);
    // Check that the page does not scroll sideways.
    check(await overflow() <= 0, `no sideways scroll: ${pane} at ${viewport.width}px`, `${await overflow()}px`);
    // For the phone size, save a screenshot.
    if (label === 'phone') await shot(`auth-${pane === 'Log in' ? 'login' : 'create'}-phone`);
  }
}
// Resize the window back to desktop size.
await page.setViewportSize({ width: 1440, height: 900 });
// Go back to the Statistics page.
await page.getByRole('button', { name: 'Back to Statistics' }).click();
// Loop over two colour themes.
for (const theme of ['Control room', 'High contrast']) {
  // Switch to the theme.
  await page.getByRole('button', { name: theme }).click();
  // Open the create account screen.
  await open('Create account');
  // Wait half a second.
  await page.waitForTimeout(500);
  // Save a screenshot for the theme.
  await shot(`auth-theme-${theme.split(' ')[0].toLowerCase()}`);
  // Go back to the Statistics page.
  await page.getByRole('button', { name: 'Back to Statistics' }).click();
}
// Switch back to the Light theme.
await page.getByRole('button', { name: 'Light' }).click();
// Check that no console errors happened.
check(errors.length === 0, 'no console errors', errors.slice(0, 3).join(' | '));
// Close the browser.
await browser.close();
// Print how many checks failed, or that all passed.
console.log(failures ? `\n${failures} check(s) failed` : '\nAll sign-in screen checks passed');
// Exit with 1 if any check failed, otherwise 0.
process.exit(failures ? 1 : 0);
