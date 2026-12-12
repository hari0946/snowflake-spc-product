// Log in / create account / logged out: the screens of the design reference, CONNECTED to the backend (POST /api/v1/auth/login and /register). They are the only
// thing a visitor sees: the rest of the app is behind them. A screen says that an account was created or that someone is signed in only after the backend said so.
// The password is sent once, over this request, and is never kept in the page, in the browser's storage or in a request about anything else.
import { useEffect, useRef, useState } from 'react';
import AuthStage from '../auth/AuthStage.jsx';
import { request } from '../lib/api.js';
import { MIN_PASSWORD, checkCreate, checkLogin } from '../auth/validate.js';

const FIELD = 'min-h-12 w-full rounded-[13px] border-[1.5px] border-line bg-soft px-3.5 text-sm text-fg placeholder:text-mut/70 focus:border-orange focus:shadow-[0_0_0_4px_rgba(245,130,32,.16)] focus:outline-none';
const GO = 'block min-h-[50px] w-full rounded-full border-0 text-[14.5px] text-white';
const RED = `${GO} bg-[#c9302a] shadow-[0_14px_24px_-14px_rgba(201,48,42,.9)] hover:bg-[#b02823]`;
const LINK = 'border-0 bg-transparent p-0 text-[13px] text-[#ff6b5f]';

function Field({ id, label, error, extra, children }) {
  return (
    <div className="mb-3.5">
      <div className="mb-1.5 flex justify-between gap-2 text-xs font-bold">
        <label htmlFor={id}>{label}</label>
        {extra}
      </div>
      {children}
      {error && <p id={`${id}-error`} className="m-0 mt-1.5 text-[12px] font-semibold text-bad">{error}</p>}
    </div>
  );
}

const input = (id, errors, values, set, more) => (
  <input id={id} name={id} className={`${FIELD} ${errors[id] ? '!border-bad' : ''}`} value={values[id]} aria-invalid={errors[id] ? true : undefined}
    aria-describedby={errors[id] ? `${id}-error` : undefined} onChange={(e) => set(id, e.target.value)} {...more} />
);

function Password({ id, errors, values, set, shown, onShow, ...more }) {
  return (
    <div className="relative">
      {input(id, errors, values, set, { type: shown ? 'text' : 'password', ...more })}
      {onShow && (
        <button type="button" onClick={onShow} aria-pressed={shown} aria-label={shown ? 'Hide password' : 'Show password'}
          className="absolute top-1/2 right-2 -translate-y-1/2 rounded-lg border-0 bg-transparent px-2 py-1 text-[11.5px] text-mut">
          {shown ? 'Hide' : 'Show'}
        </button>
      )}
    </div>
  );
}

/** Four bars that fill as the password gets closer to the minimum length. It measures length only, nothing else. */
function LengthMeter({ length }) {
  const on = Math.min(4, Math.floor((length / MIN_PASSWORD) * 4));
  return (
    <div className="mb-3.5 grid grid-cols-4 gap-[5px]" aria-hidden="true" data-filled={on}>
      {[0, 1, 2, 3].map((i) => <i key={i} className={`h-[5px] rounded-full ${i < on ? 'bg-[#2e7d4f]' : 'bg-line'}`} />)}
    </div>
  );
}

const EMPTY = { name: '', email: '', password: '', again: '' };

export default function Auth({ pane, onPane, onDone, message }) {
  const [values, setValues] = useState(EMPTY);
  const [errors, setErrors] = useState({});
  const [shown, setShown] = useState(false);
  const [notice, setNotice] = useState(null);
  const [remember, setRemember] = useState(false);
  const [sending, setSending] = useState(false);
  const [refused, setRefused] = useState(null);                // what the backend said when it did not let the person in
  const heading = useRef(null);
  const busy = useRef(false);

  // A different screen starts clean: passwords are never carried from one screen to another.
  useEffect(() => {
    setValues((v) => ({ ...EMPTY, email: v.email }));
    setErrors({}); setShown(false); setNotice(null); setRefused(null);
    heading.current?.focus({ preventScroll: true });        // on a narrow screen the introduction above the card stays in view
  }, [pane]);

  const set = (key, value) => { setValues((v) => ({ ...v, [key]: value })); setErrors((e) => ({ ...e, [key]: undefined })); setNotice(null); setRefused(null); };

  /** Checks the form here (for the person's convenience), then asks the backend, which checks again: it alone decides. */
  const submit = (check, path, body) => async (event) => {
    event.preventDefault();
    const problems = check(values);
    setErrors(problems);
    const first = Object.keys(problems)[0];
    if (first) { event.currentTarget.querySelector(`#${first}`)?.focus(); return; }
    if (busy.current) return;                                // never two requests at once
    busy.current = true; setSending(true); setRefused(null);
    try {
      const answer = await request(path, { body: body(values) });
      setValues(EMPTY);
      onDone(answer.data);
    } catch (error) {
      setRefused(error.detail);
      setValues((v) => ({ ...v, password: '', again: '' }));
    } finally {
      busy.current = false; setSending(false);
    }
  };
  const refusal = refused && <p role="alert" data-refused className="m-0 mt-2 text-center text-[13px] font-semibold text-bad">{refused}</p>;

  const common = { errors, values, set };
  const title = (text) => <h1 ref={heading} tabIndex={-1} className="m-0 mb-1.5 text-[27px] font-bold leading-tight outline-none">{text}</h1>;
  const lead = (text) => <p className="m-0 mb-5 text-[13.5px] leading-relaxed text-mut">{text}</p>;
  const tabs = (
    <div className="mb-[22px] flex gap-1 rounded-full border border-transparent bg-soft p-1">
      {[['login', 'Log in'], ['create', 'Create account']].map(([key, label]) => (
        <button key={key} type="button" onClick={() => onPane(key)} aria-current={pane === key ? 'page' : undefined}
          className={`flex-1 rounded-full border-0 px-2 py-[9px] text-[12.5px] ${pane === key ? 'bg-solid text-white' : 'bg-transparent text-mut'}`}>
          {label}
        </button>
      ))}
    </div>
  );
  const tick = <div aria-hidden="true" className="mx-auto mb-4 grid size-[66px] place-items-center rounded-full bg-solid text-3xl text-white">i</div>;

  return (
    <div className="front">
      <div className="front-grid">
        <AuthStage />

        <main className="front-side">
          <div className="flex w-full max-w-[430px] flex-col gap-3.5">
            {message && <p role="status" data-message className="m-0 rounded-[12px] border border-line bg-card px-3.5 py-2.5 text-[13px] font-semibold text-orange-ink">{message}</p>}
            <div className="front-card">
              {pane === 'login' && (
                <form noValidate onSubmit={submit(checkLogin, '/api/v1/auth/login', (v) => ({ email: v.email, password: v.password, remember }))}>
                  {tabs}{title('Welcome back')}{lead('Log in to see how your process is running.')}
                  <Field id="email" label="Work email" error={errors.email}>
                    {input('email', errors, values, set, { type: 'email', autoComplete: 'username', placeholder: 'name@company.com' })}
                  </Field>
                  <Field id="password" label="Password" error={errors.password}
                    extra={<button type="button" className="border-0 bg-transparent p-0 text-xs !font-semibold text-orange-ink" onClick={() => setNotice('Password reset is not built yet. Create a new account with another email, or ask a colleague who has one.')}>Forgot password?</button>}>
                    <Password id="password" {...common} shown={shown} onShow={() => setShown((s) => !s)} autoComplete="current-password" />
                  </Field>
                  <label className="mt-0.5 mb-[18px] flex items-center gap-[9px] text-[13px] text-mut">
                    <input type="checkbox" className="size-[17px] accent-[#f58220]" checked={remember} onChange={(e) => setRemember(e.target.checked)} />Keep me logged in on this computer (30 days)
                  </label>
                  <button type="submit" disabled={sending} className={`${RED} disabled:opacity-60`}>{sending ? 'Logging in…' : 'Log in'}</button>
                  {refusal}
                  <p role="status" className="m-0 mt-2 min-h-0 text-center text-[12.5px] font-semibold text-orange-ink">{notice}</p>
                  <p className="m-0 mt-3 text-center text-[13px] text-mut">New to ordyn? <button type="button" className={LINK} onClick={() => onPane('create')}>Create an account</button></p>
                </form>
              )}
              {pane === 'create' && (
                <form noValidate onSubmit={submit(checkCreate, '/api/v1/auth/register', (v) => ({ name: v.name, email: v.email, password: v.password, remember: false }))}>
                  {tabs}{title('Create your account')}{lead('It takes about a minute. Use your work email.')}
                  <Field id="name" label="Full name" error={errors.name}>{input('name', errors, values, set, { autoComplete: 'name', placeholder: 'Your name' })}</Field>
                  <Field id="email" label="Work email" error={errors.email}>
                    {input('email', errors, values, set, { type: 'email', autoComplete: 'email', placeholder: 'name@company.com' })}
                  </Field>
                  <Field id="password" label="Password" error={errors.password}>
                    <Password id="password" {...common} shown={shown} onShow={() => setShown((s) => !s)} autoComplete="new-password" />
                  </Field>
                  <p className="m-0 -mt-2 mb-2 text-xs text-mut">Use at least {MIN_PASSWORD} characters.</p>
                  <LengthMeter length={values.password.length} />
                  <Field id="again" label="Type the password again" error={errors.again}>
                    <Password id="again" {...common} shown={shown} autoComplete="new-password" />
                  </Field>
                  <p className="m-0 -mt-1 mb-4 text-xs text-mut">Everyone with an account can see and do everything in ordyn.</p>
                  <button type="submit" disabled={sending} className={`${RED} disabled:opacity-60`}>{sending ? 'Creating the account…' : 'Create account'}</button>
                  {refusal}
                  <p className="m-0 mt-[18px] text-center text-[13px] text-mut">Already have an account? <button type="button" className={LINK} onClick={() => onPane('login')}>Log in</button></p>
                </form>
              )}
              {pane === 'out' && (
                <div className="text-center">
                  {tick}{title('You are logged out')}{lead('Nobody is signed in on this computer now. Log in to see your plant again.')}
                  <button type="button" className={`${GO} bg-solid`} onClick={() => onPane('login')}>Log in again</button>
                </div>
              )}
            </div>
          </div>
        </main>
      </div>
    </div>
  );
}
