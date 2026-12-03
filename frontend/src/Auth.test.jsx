// Log in, create account and log out, with a mocked backend: what the screens send, when, and what they say about each answer. This does not verify the backend.
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import App from './App.jsx';
import AuthGate from './auth/AuthGate.jsx';
import { checkCreate, checkLogin } from './auth/validate.js';

const sources = import.meta.glob(['./pages/Auth.jsx', './auth/AuthGate.jsx', './auth/validate.js', './components/LogoutDialog.jsx'], { query: '?raw', import: 'default', eager: true });
const reply = (body, status = 200) => new Response(JSON.stringify(body), { status });
const PERSON = { email: 'test.person@example.com', name: 'Test Person' };

/** A backend with or without a login. `rules` may answer the account requests. */
function setup({ signedIn = false, rules = {} } = {}) {
  const calls = [];
  vi.stubGlobal('fetch', vi.fn(async (url, options = {}) => {
    const call = { url: String(url), method: options.method || 'GET', body: options.body ? JSON.parse(options.body) : null };
    calls.push(call);
    const own = rules[`${call.method} ${call.url}`];
    if (own) return own(call);
    if (call.url === '/api/v1/auth/me') return signedIn ? reply({ data: PERSON, meta: {} }) : reply({ code: 'UNAUTHENTICATED', detail: 'Log in first.' }, 401);
    if (call.url === '/api/v1/auth/logout') return reply({ data: { logged_out: true }, meta: {} });
    return reply({ data: [], meta: {} });
  }));
  render(<AuthGate>{({ user, onLogOut }) => <App user={user} onLogOut={onLogOut} />}</AuthGate>);
  return calls;
}
const type = (label, value) => fireEvent.change(screen.getByLabelText(label, { selector: 'input' }), { target: { value } });
const press = (name) => fireEvent.click(screen.getAllByRole('button', { name }).at(-1));
const title = () => screen.getByRole('heading', { level: 1 }).textContent;
const menu = () => screen.getByRole('navigation', { name: 'Main' });
const fillCreate = (password = 'correct horse battery') => {
  type('Full name', 'Test Person'); type('Work email', 'test.person@example.com'); type('Password', password); type('Type the password again', password);
};

afterEach(() => vi.unstubAllGlobals());

describe('form checks', () => {
  it('ask for an email and a password to log in', () => {
    expect(Object.keys(checkLogin({ email: '', password: '' }))).toEqual(['email', 'password']);
    expect(checkLogin({ email: 'name@company', password: 'x' }).email).toMatch(/like name@company\.com/);
    expect(checkLogin({ email: ' name@company.com ', password: 'x' })).toEqual({});
  });
  it('need a name, an email, 12 characters and the same password twice', () => {
    const good = { name: 'A B', email: 'a@b.co', password: '123456789012', again: '123456789012' };
    expect(checkCreate(good)).toEqual({});
    expect(checkCreate({ ...good, password: '12345678901', again: '12345678901' })).toEqual({ password: 'Use at least 12 characters.' });
    expect(checkCreate({ ...good, again: '123456789013' })).toEqual({ again: 'The two passwords are not the same.' });
    expect(Object.keys(checkCreate({ name: ' ', email: '', password: '', again: '' }))).toEqual(['name', 'email', 'password', 'again']);
  });
});

describe('a visitor', () => {
  it('sees only the log in screen: no menu, no page, and no request for data', async () => {
    const calls = setup();
    expect(await screen.findByRole('heading', { name: 'Welcome back' })).toBeInTheDocument();
    expect(screen.queryByRole('navigation', { name: 'Main' })).toBeNull();
    expect(calls.map((c) => c.url)).toEqual(['/api/v1/auth/me']);
  });

  it('can switch between Log in and Create account, and nothing else', async () => {
    setup();
    await screen.findByRole('heading', { name: 'Welcome back' });
    press('Create account');
    expect(title()).toBe('Create your account');
    press('Log in');
    expect(title()).toBe('Welcome back');
  });

  it('is told about each problem beside its field, and nothing is sent', async () => {
    const calls = setup();
    await screen.findByRole('heading', { name: 'Welcome back' });
    press('Create account');
    const before = calls.length;
    press('Create account');
    expect(screen.getByText('Enter your full name.')).toBeInTheDocument();
    expect(screen.getByLabelText('Full name')).toHaveAttribute('aria-invalid', 'true');
    expect(document.activeElement).toBe(screen.getByLabelText('Full name'));
    expect(calls.length).toBe(before);
  });

  it('shows and hides the password, and says that a reset is not built yet', async () => {
    setup();
    await screen.findByRole('heading', { name: 'Welcome back' });
    const field = () => screen.getByLabelText('Password', { selector: 'input' });
    expect(field()).toHaveAttribute('type', 'password');
    press('Show password');
    expect(field()).toHaveAttribute('type', 'text');
    press('Hide password');
    press('Forgot password?');
    expect(screen.getByText(/Password reset is not built yet/)).toBeInTheDocument();
  });
});

describe('create account', () => {
  it('sends the form once, then shows the app with the new account named', async () => {
    const calls = setup({ rules: { 'POST /api/v1/auth/register': () => reply({ data: PERSON, meta: {} }, 201) } });
    await screen.findByRole('heading', { name: 'Welcome back' });
    press('Create account');
    fillCreate();
    const store = vi.spyOn(Storage.prototype, 'setItem');
    press('Create account');
    expect(await screen.findByRole('navigation', { name: 'Main' })).toBeInTheDocument();
    const sent = calls.filter((c) => c.method === 'POST');
    expect(sent).toHaveLength(1);
    expect(sent[0]).toMatchObject({ url: '/api/v1/auth/register', body: { name: 'Test Person', email: 'test.person@example.com', password: 'correct horse battery', remember: false } });
    expect(within(menu()).getByText('Test Person')).toBeInTheDocument();
    expect(within(menu()).getByText('test.person@example.com')).toBeInTheDocument();
    for (const [, value] of store.mock.calls) expect(String(value)).not.toMatch(/correct horse|test\.person@/);                     // the password and the email are not stored by the page
    expect(calls.filter((c) => c.method !== 'GET' && c.url !== '/api/v1/auth/register' && JSON.stringify(c.body ?? '').includes('correct horse'))).toEqual([]);
    store.mockRestore();
  });

  it('says what the backend refused, keeps the person on the screen and clears the passwords', async () => {
    setup({ rules: { 'POST /api/v1/auth/register': () => reply({ code: 'ACCOUNT_EXISTS', detail: 'An account with this email exists already. Log in instead.' }, 409) } });
    await screen.findByRole('heading', { name: 'Welcome back' });
    press('Create account');
    fillCreate();
    press('Create account');
    expect(await screen.findByRole('alert')).toHaveTextContent('An account with this email exists already. Log in instead.');
    expect(screen.queryByRole('navigation', { name: 'Main' })).toBeNull();
    expect(screen.getByLabelText('Password', { selector: 'input' })).toHaveValue('');
    expect(screen.getByLabelText('Work email')).toHaveValue('test.person@example.com');
  });

  it('never claims an account was created when the server cannot be reached', async () => {
    setup({ rules: { 'POST /api/v1/auth/register': () => Promise.reject(new TypeError('network')) } });
    await screen.findByRole('heading', { name: 'Welcome back' });
    press('Create account');
    fillCreate();
    press('Create account');
    expect(await screen.findByRole('alert')).toHaveTextContent('cannot be reached');
    expect(document.body).not.toHaveTextContent(/account (was )?created/i);
  });
});

describe('log in', () => {
  it('asks the backend, asks to be remembered only when the box is ticked, and then shows the app', async () => {
    const calls = setup({ rules: { 'POST /api/v1/auth/login': () => reply({ data: PERSON, meta: {} }) } });
    await screen.findByRole('heading', { name: 'Welcome back' });
    type('Work email', 'test.person@example.com'); type('Password', 'correct horse battery');
    fireEvent.click(screen.getByLabelText(/Keep me logged in/));
    press('Log in');
    expect(await screen.findByRole('navigation', { name: 'Main' })).toBeInTheDocument();
    expect(calls.find((c) => c.url === '/api/v1/auth/login').body).toEqual({ email: 'test.person@example.com', password: 'correct horse battery', remember: true });
  });

  it('shows the refusal of a wrong password and does not let anyone in', async () => {
    setup({ rules: { 'POST /api/v1/auth/login': () => reply({ code: 'UNAUTHENTICATED', detail: 'The email or the password is not right.' }, 401) } });
    await screen.findByRole('heading', { name: 'Welcome back' });
    type('Work email', 'test.person@example.com'); type('Password', 'wrong password!');
    press('Log in');
    expect(await screen.findByRole('alert')).toHaveTextContent('The email or the password is not right.');
    expect(screen.queryByRole('navigation', { name: 'Main' })).toBeNull();
    expect(screen.getByLabelText('Password', { selector: 'input' })).toHaveValue('');
  });

  it('goes straight to the app for a login that is still open', async () => {
    const calls = setup({ signedIn: true });
    expect(await screen.findByRole('navigation', { name: 'Main' })).toBeInTheDocument();
    expect(within(menu()).getByText('Test Person')).toBeInTheDocument();
    expect(calls[0].url).toBe('/api/v1/auth/me');
  });

  it('says so, and offers to try again, when the login cannot be checked', async () => {
    let broken = true;
    setup({ rules: { 'GET /api/v1/auth/me': () => (broken ? reply({ code: 'INTERNAL_ERROR', detail: 'Internal server error' }, 500) : reply({ data: PERSON, meta: {} })) } });
    expect(await screen.findByRole('alert')).toHaveTextContent('The login could not be checked');
    expect(screen.queryByRole('navigation', { name: 'Main' })).toBeNull();
    broken = false;
    press('Try again');
    expect(await screen.findByRole('navigation', { name: 'Main' })).toBeInTheDocument();
  });

  it('returns to the log in screen, with a message, when a request finds that the login has ended', async () => {
    setup({ signedIn: true, rules: { 'GET /api/v1/parameters': () => reply({ code: 'UNAUTHENTICATED', detail: 'Log in first.' }, 401) } });
    expect(await screen.findByRole('heading', { name: 'Welcome back' }, { timeout: 5000 })).toBeInTheDocument();
    expect(document.querySelector('[data-message]')).toHaveTextContent('Your login has ended. Log in again.');
    expect(screen.queryByRole('navigation', { name: 'Main' })).toBeNull();
  });
});

describe('log out', () => {
  it('has only Log out in the Account menu', async () => {
    setup({ signedIn: true });
    await screen.findByRole('navigation', { name: 'Main' });
    expect(within(menu()).queryByRole('button', { name: 'Log in' })).toBeNull();
    expect(within(menu()).queryByRole('button', { name: 'Create account' })).toBeNull();
    expect(within(menu()).getAllByRole('button', { name: 'Log out' }).length).toBeGreaterThan(0);
  });

  it('asks first, keeps focus in the question, and does nothing when the person stays', async () => {
    const calls = setup({ signedIn: true });
    await screen.findByRole('navigation', { name: 'Main' });
    const opener = within(menu()).getAllByRole('button', { name: 'Log out' })[0];
    opener.focus();
    fireEvent.click(opener);
    const box = screen.getByRole('dialog', { name: 'Log out of ordyn?' });
    expect(document.activeElement).toBe(within(box).getByRole('button', { name: 'Stay logged in' }));
    fireEvent.keyDown(document.activeElement, { key: 'Tab', shiftKey: true });
    expect(document.activeElement).toBe(within(box).getByRole('button', { name: 'Log out' }));
    fireEvent.keyDown(document.activeElement, { key: 'Escape' });
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(calls.some((c) => c.url === '/api/v1/auth/logout')).toBe(false);
  });

  it('ends the login on the backend, then shows only the log in screens', async () => {
    const calls = setup({ signedIn: true });
    await screen.findByRole('navigation', { name: 'Main' });
    fireEvent.click(within(menu()).getAllByRole('button', { name: 'Log out' })[0]);
    fireEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Log out' }));
    expect(await screen.findByRole('heading', { name: 'You are logged out' })).toBeInTheDocument();
    expect(calls.filter((c) => c.url === '/api/v1/auth/logout')).toHaveLength(1);
    expect(screen.queryByRole('navigation', { name: 'Main' })).toBeNull();
    press('Log in again');
    expect(title()).toBe('Welcome back');
  });

  it('does not take a login that ended by itself for something the page is not allowed to show a message about', async () => {
    setup({ signedIn: true, rules: { 'POST /api/v1/auth/logout': () => reply({ code: 'INTERNAL_ERROR', detail: 'Internal server error' }, 500) } });
    await screen.findByRole('navigation', { name: 'Main' });
    fireEvent.click(within(menu()).getAllByRole('button', { name: 'Log out' })[0]);
    fireEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Log out' }));
    await waitFor(() => expect(screen.queryByRole('navigation', { name: 'Main' })).toBeNull());       // the person is shown the log in screen either way
    expect(screen.getByRole('heading', { name: 'You are logged out' })).toBeInTheDocument();
  });
});

describe('login code', () => {
  it('keeps nothing in browser storage or cookies', () => {
    expect(Object.keys(sources)).toHaveLength(4);
    for (const [file, text] of Object.entries(sources)) expect([file, /localStorage|sessionStorage|document\.cookie|indexedDB/.exec(text)?.[0] ?? null]).toEqual([file, null]);
  });
});
