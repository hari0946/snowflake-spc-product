// Log in / create account / logged out: the screens of the design reference, CONNECTED to the backend (POST /api/v1/auth/login and /register). They are the only
// thing a visitor sees: the rest of the app is behind them. A screen says that an account was created or that someone is signed in only after the backend said so.
// The password is sent once, over this request, and is never kept in the page, in the browser's storage or in a request about anything else.
// Import the React tools for effects, references and state.
import { useEffect, useRef, useState } from 'react';
// Import AuthStage, the left side with the 3D picture and headline.
import AuthStage from '../auth/AuthStage.jsx';
// Import request, the helper that calls the backend.
import { request } from '../lib/api.js';
// Import the minimum password length and the two form-checking functions.
import { MIN_PASSWORD, checkCreate, checkLogin } from '../auth/validate.js';

// Define the CSS classes shared by all text boxes of the forms.
const FIELD = 'min-h-12 w-full rounded-[13px] border-[1.5px] border-line bg-soft px-3.5 text-sm text-fg placeholder:text-mut/70 focus:border-orange focus:shadow-[0_0_0_4px_rgba(245,130,32,.16)] focus:outline-none';
// Define the base CSS classes shared by the big buttons.
const GO = 'block min-h-[50px] w-full rounded-full border-0 text-[14.5px] text-white';
// Define the red button style (the base style plus red colour and shadow).
const RED = `${GO} bg-[#c9302a] shadow-[0_14px_24px_-14px_rgba(201,48,42,.9)] hover:bg-[#b02823]`;
// Define the style of the small text-like link buttons.
const LINK = 'border-0 bg-transparent p-0 text-[13px] text-[#ff6b5f]';

// Define Field, a label plus a box plus an error message; it receives the id, label, error, an extra element and the box itself.
function Field({ id, label, error, extra, children }) {
  // Return the field.
  return (
    // Draw the outer box of one field.
    <div className="mb-3.5">
      {/* Draw the row that holds the label and the extra element. */}
      <div className="mb-1.5 flex justify-between gap-2 text-xs font-bold">
        {/* Draw the label linked to its text box by the id. */}
        <label htmlFor={id}>{label}</label>
        {/* Show the extra element (for example the "Forgot password?" button). */}
        {extra}
      </div>
      {/* Show the box that was passed inside the field. */}
      {children}
      {/* If there is an error, show it in red below the box. */}
      {error && <p id={`${id}-error`} className="m-0 mt-1.5 text-[12px] font-semibold text-bad">{error}</p>}
    </div>
  );
}

// Define input(), a helper that draws a text box for a form value.
const input = (id, errors, values, set, more) => (
  // Draw the box with its id, style, current value and an "invalid" mark when it has an error.
  <input id={id} name={id} className={`${FIELD} ${errors[id] ? '!border-bad' : ''}`} value={values[id]} aria-invalid={errors[id] ? true : undefined}
    // Link the box to its error text and update the stored value when the person types; extra settings are added last.
    aria-describedby={errors[id] ? `${id}-error` : undefined} onChange={(e) => set(id, e.target.value)} {...more} />
);

// Define Password, a text box with a Show/Hide button.
function Password({ id, errors, values, set, shown, onShow, ...more }) {
  // Return the password field.
  return (
    // Draw a box that lets the button sit on top of the text box.
    <div className="relative">
      {/* Draw the text box; its type is "text" when the password is shown and "password" when hidden. */}
      {input(id, errors, values, set, { type: shown ? 'text' : 'password', ...more })}
      {/* Only when a show/hide action is given... */}
      {onShow && (
        // ...draw the Show/Hide button, marked as pressed when the password is visible.
        <button type="button" onClick={onShow} aria-pressed={shown} aria-label={shown ? 'Hide password' : 'Show password'}
          // Style the button so it sits at the right end of the text box.
          className="absolute top-1/2 right-2 -translate-y-1/2 rounded-lg border-0 bg-transparent px-2 py-1 text-[11.5px] text-mut">
          {/* Show "Hide" when the password is visible and "Show" when it is hidden. */}
          {shown ? 'Hide' : 'Show'}
        </button>
      )}
    </div>
  );
}

/** Four bars that fill as the password gets closer to the minimum length. It measures length only, nothing else. */
// Define LengthMeter, four bars that fill as the password gets longer.
function LengthMeter({ length }) {
  // Work out how many of the four bars to fill, from the length compared with the minimum.
  const on = Math.min(4, Math.floor((length / MIN_PASSWORD) * 4));
  // Return the meter.
  return (
    // Draw the row of four bars and record how many are filled.
    <div className="mb-3.5 grid grid-cols-4 gap-[5px]" aria-hidden="true" data-filled={on}>
      {/* Draw each of the four bars, green when filled and grey when not. */}
      {[0, 1, 2, 3].map((i) => <i key={i} className={`h-[5px] rounded-full ${i < on ? 'bg-[#2e7d4f]' : 'bg-line'}`} />)}
    </div>
  );
}

// Define EMPTY, the empty values of all form fields.
const EMPTY = { name: '', email: '', password: '', again: '' };

// Define Auth, the log-in, create-account and logged-out screens.
export default function Auth({ pane, onPane, onDone, message }) {
  // Store what the person typed in the boxes.
  const [values, setValues] = useState(EMPTY);
  // Store the error messages of the boxes.
  const [errors, setErrors] = useState({});
  // Store whether the password is shown in plain text.
  const [shown, setShown] = useState(false);
  // Store a short notice such as the "password reset" message.
  const [notice, setNotice] = useState(null);
  // Store whether "Keep me logged in" is ticked.
  const [remember, setRemember] = useState(false);
  // Store whether a request is being sent.
  const [sending, setSending] = useState(false);
  // Store what the backend said when it refused the person.
  const [refused, setRefused] = useState(null);                // what the backend said when it did not let the person in
  // Create a reference to the heading so it can receive the focus.
  const heading = useRef(null);
  // Create a flag that stops two requests from being sent at the same time.
  const busy = useRef(false);

  // A different screen starts clean: passwords are never carried from one screen to another.
  // Run the code inside whenever the screen (pane) changes.
  useEffect(() => {
    // Clear all typed values but keep the email, so passwords never carry over to another screen.
    setValues((v) => ({ ...EMPTY, email: v.email }));
    // Clear errors, hide the password, and clear the notice and refusal.
    setErrors({}); setShown(false); setNotice(null); setRefused(null);
    // Move the focus to the heading without scrolling the page.
    heading.current?.focus({ preventScroll: true });        // on a narrow screen the introduction above the card stays in view
  // Close the effect and run it only when the pane changes.
  }, [pane]);

  // Define set(), which stores a typed value and clears the error, notice and refusal for that box.
  const set = (key, value) => { setValues((v) => ({ ...v, [key]: value })); setErrors((e) => ({ ...e, [key]: undefined })); setNotice(null); setRefused(null); };

  /** Checks the form here (for the person's convenience), then asks the backend, which checks again: it alone decides. */
  // Define submit(), which builds the function that handles a form being sent.
  const submit = (check, path, body) => async (event) => {
    // Stop the browser from reloading the page.
    event.preventDefault();
    // Check the typed values with the checking function.
    const problems = check(values);
    // Store the problems so the messages are shown.
    setErrors(problems);
    // Find the first box that has a problem.
    const first = Object.keys(problems)[0];
    // If there is a problem, move the focus to that box and stop without sending anything.
    if (first) { event.currentTarget.querySelector(`#${first}`)?.focus(); return; }
    // If a request is already running, stop so nothing is sent twice.
    if (busy.current) return;                                // never two requests at once
    // Mark the form busy, show the "sending" state and clear any earlier refusal.
    busy.current = true; setSending(true); setRefused(null);
    // Start a block that catches failures.
    try {
      // Send the values to the backend and wait for the answer.
      const answer = await request(path, { body: body(values) });
      // Clear the form so the password is not kept in the page.
      setValues(EMPTY);
      // Tell the parent that the person is in, passing the user the backend returned.
      onDone(answer.data);
    // If the backend refused or failed...
    } catch (error) {
      // ...show the message the backend gave.
      setRefused(error.detail);
      // ...and clear the password boxes.
      setValues((v) => ({ ...v, password: '', again: '' }));
    // Whatever happened, finish by...
    } finally {
      // ...marking the form free again and ending the "sending" state.
      busy.current = false; setSending(false);
    }
  };
  // Prepare the refusal message, shown only when there is one.
  const refusal = refused && <p role="alert" data-refused className="m-0 mt-2 text-center text-[13px] font-semibold text-bad">{refused}</p>;

  // Collect the values every box needs into one object.
  const common = { errors, values, set };
  // Define title(), which draws the big heading and makes it focusable by code.
  const title = (text) => <h1 ref={heading} tabIndex={-1} className="m-0 mb-1.5 text-[27px] font-bold leading-tight outline-none">{text}</h1>;
  // Define lead(), which draws the short line under the heading.
  const lead = (text) => <p className="m-0 mb-5 text-[13.5px] leading-relaxed text-mut">{text}</p>;
  // Build the two tabs (Log in and Create account) as one piece of markup.
  const tabs = (
    // Draw the tab bar.
    <div className="mb-[22px] flex gap-1 rounded-full border border-transparent bg-soft p-1">
      {/* Go through the two tabs and draw a button for each. */}
      {[['login', 'Log in'], ['create', 'Create account']].map(([key, label]) => (
        // Draw one tab button; clicking it switches the screen, and the current tab is marked.
        <button key={key} type="button" onClick={() => onPane(key)} aria-current={pane === key ? 'page' : undefined}
          // Style the tab; the current one is dark and the other is transparent.
          className={`flex-1 rounded-full border-0 px-2 py-[9px] text-[12.5px] ${pane === key ? 'bg-solid text-white' : 'bg-transparent text-mut'}`}>
          {/* Show the tab label. */}
          {label}
        </button>
      ))}
    </div>
  );
  // Build the round icon shown on the logged-out screen.
  const tick = <div aria-hidden="true" className="mx-auto mb-4 grid size-[66px] place-items-center rounded-full bg-solid text-3xl text-white">i</div>;

  // Return the whole front page.
  return (
    // Draw the full-screen dark page.
    <div className="front">
      {/* Draw the two-column grid. */}
      <div className="front-grid">
        {/* Draw the left side with the 3D picture. */}
        <AuthStage />

        {/* Draw the right side that holds the card. */}
        <main className="front-side">
          {/* Draw a column of at most 430px wide. */}
          <div className="flex w-full max-w-[430px] flex-col gap-3.5">
            {/* If there is a message (for example "Your login has ended"), show it above the card. */}
            {message && <p role="status" data-message className="m-0 rounded-[12px] border border-line bg-card px-3.5 py-2.5 text-[13px] font-semibold text-orange-ink">{message}</p>}
            {/* Draw the card. */}
            <div className="front-card">
              {/* When the log-in screen is shown... */}
              {pane === 'login' && (
                // ...draw the log-in form; when sent it checks the values and calls the login endpoint with email, password and remember choice.
                <form noValidate onSubmit={submit(checkLogin, '/api/v1/auth/login', (v) => ({ email: v.email, password: v.password, remember }))}>
                  {/* Show the tabs, the heading "Welcome back" and a short line. */}
                  {tabs}{title('Welcome back')}{lead('Log in to see how your process is running.')}
                  {/* Draw the email field. */}
                  <Field id="email" label="Work email" error={errors.email}>
                    {/* Draw the email box. */}
                    {input('email', errors, values, set, { type: 'email', autoComplete: 'username', placeholder: 'name@company.com' })}
                  </Field>
                  {/* Draw the password field. */}
                  <Field id="password" label="Password" error={errors.password}
                    // Give it a "Forgot password?" button that shows a notice that password reset is not built yet.
                    extra={<button type="button" className="border-0 bg-transparent p-0 text-xs !font-semibold text-orange-ink" onClick={() => setNotice('Password reset is not built yet. Create a new account with another email, or ask a colleague who has one.')}>Forgot password?</button>}>
                    {/* Draw the password box with its Show/Hide button. */}
                    <Password id="password" {...common} shown={shown} onShow={() => setShown((s) => !s)} autoComplete="current-password" />
                  </Field>
                  {/* Draw the "Keep me logged in" row. */}
                  <label className="mt-0.5 mb-[18px] flex items-center gap-[9px] text-[13px] text-mut">
                    {/* Draw the checkbox and its text. */}
                    <input type="checkbox" className="size-[17px] accent-[#f58220]" checked={remember} onChange={(e) => setRemember(e.target.checked)} />Keep me logged in on this computer (30 days)
                  </label>
                  {/* Draw the Log in button; it says "Logging in…" and is disabled while sending. */}
                  <button type="submit" disabled={sending} className={`${RED} disabled:opacity-60`}>{sending ? 'Logging in…' : 'Log in'}</button>
                  {/* Show the refusal message, if any. */}
                  {refusal}
                  {/* Show the notice, if any. */}
                  <p role="status" className="m-0 mt-2 min-h-0 text-center text-[12.5px] font-semibold text-orange-ink">{notice}</p>
                  {/* Show the line "New to ordyn?" with a button that switches to Create account. */}
                  <p className="m-0 mt-3 text-center text-[13px] text-mut">New to ordyn? <button type="button" className={LINK} onClick={() => onPane('create')}>Create an account</button></p>
                </form>
              )}
              {/* When the create-account screen is shown... */}
              {pane === 'create' && (
                // ...draw the create form; when sent it checks the values and calls the register endpoint with name, email and password.
                <form noValidate onSubmit={submit(checkCreate, '/api/v1/auth/register', (v) => ({ name: v.name, email: v.email, password: v.password, remember: false }))}>
                  {/* Show the tabs, the heading "Create your account" and a short line. */}
                  {tabs}{title('Create your account')}{lead('It takes about a minute. Use your work email.')}
                  {/* Draw the full name field and its box. */}
                  <Field id="name" label="Full name" error={errors.name}>{input('name', errors, values, set, { autoComplete: 'name', placeholder: 'Your name' })}</Field>
                  {/* Draw the email field. */}
                  <Field id="email" label="Work email" error={errors.email}>
                    {/* Draw the email box. */}
                    {input('email', errors, values, set, { type: 'email', autoComplete: 'email', placeholder: 'name@company.com' })}
                  </Field>
                  {/* Draw the password field. */}
                  <Field id="password" label="Password" error={errors.password}>
                    {/* Draw the password box with its Show/Hide button. */}
                    <Password id="password" {...common} shown={shown} onShow={() => setShown((s) => !s)} autoComplete="new-password" />
                  </Field>
                  {/* Show the hint about the minimum password length. */}
                  <p className="m-0 -mt-2 mb-2 text-xs text-mut">Use at least {MIN_PASSWORD} characters.</p>
                  {/* Draw the password length meter. */}
                  <LengthMeter length={values.password.length} />
                  {/* Draw the "type it again" field. */}
                  <Field id="again" label="Type the password again" error={errors.again}>
                    {/* Draw the second password box. */}
                    <Password id="again" {...common} shown={shown} autoComplete="new-password" />
                  </Field>
                  {/* Explain that everyone with an account can see and do everything. */}
                  <p className="m-0 -mt-1 mb-4 text-xs text-mut">Everyone with an account can see and do everything in ordyn.</p>
                  {/* Draw the Create account button; it says "Creating the account…" while sending. */}
                  <button type="submit" disabled={sending} className={`${RED} disabled:opacity-60`}>{sending ? 'Creating the account…' : 'Create account'}</button>
                  {/* Show the refusal message, if any. */}
                  {refusal}
                  {/* Show the line "Already have an account?" with a button that switches to Log in. */}
                  <p className="m-0 mt-[18px] text-center text-[13px] text-mut">Already have an account? <button type="button" className={LINK} onClick={() => onPane('login')}>Log in</button></p>
                </form>
              )}
              {/* When the logged-out screen is shown... */}
              {pane === 'out' && (
                // ...draw its centred box.
                <div className="text-center">
                  {/* Show the icon, the heading "You are logged out" and a short line. */}
                  {tick}{title('You are logged out')}{lead('Nobody is signed in on this computer now. Log in to see your plant again.')}
                  {/* Draw the "Log in again" button. */}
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
