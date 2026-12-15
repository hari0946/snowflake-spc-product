// What a visitor sees: the log in / create account screens, until the backend says who they are (GET /api/v1/auth/me). Only then is the app shown.
// The backend refuses every data request without a login, so this gate is for the person's convenience; it is not what keeps the data safe.
// Import the React tools used here: callbacks, effects, refs and state.
import { useCallback, useEffect, useRef, useState } from 'react';
// Import the Auth page, which holds the log in and create account screens.
import Auth from '../pages/Auth.jsx';
// Import request, the helper that talks to the backend.
import { request } from '../lib/api.js';

// Export the name of the browser event that means "the login has ended"; the API helper sends it when the backend answers 401.
export const SIGNED_OUT_EVENT = 'ordyn:unauthenticated';           // sent by lib/api.js when the backend answers 401 to any other request (the login ran out)

// Define AuthGate; its children are shown only after the person is known to be logged in.
export default function AuthGate({ children }) {
  // Store what the gate knows: checking, error, out (logged out) or in (logged in).
  const [state, setState] = useState({ status: 'checking' });        // checking | error | out | in
  // Store a counter that goes up when "Try again" is pressed so the check runs again.
  const [attempt, setAttempt] = useState(0);
  // Keep a flag that is true while a log-out is in progress, so the "login ended" message is not shown by mistake.
  const loggingOut = useRef(false);

  // Run the code inside when the page first loads and whenever the attempt counter changes.
  useEffect(() => {
    // Create a controller that can cancel the request if the page leaves before it finishes.
    const ctrl = new AbortController();
    // Show the "checking" state while we wait for the backend.
    setState({ status: 'checking' });
    // Ask the backend who is logged in (GET /api/v1/auth/me).
    request('/api/v1/auth/me', { signal: ctrl.signal })
      // If the backend answers, store the user and switch to the logged-in state.
      .then((answer) => setState({ status: 'in', user: answer.data }))
      // If the request fails, handle the error here.
      .catch((error) => {
        // If the failure is just our own cancel, do nothing.
        if (error.name === 'AbortError') return;
        // A 401 answer means nobody is logged in, so show the log-in screen; any other failure shows an error message.
        setState(error.status === 401 ? { status: 'out', pane: 'login' } : { status: 'error', error });
      });
    // When the effect is cleaned up, cancel the request that may still be running.
    return () => ctrl.abort();
  // Close the effect and run it again only when the attempt counter changes.
  }, [attempt]);

  // Run the code inside once, when the page first loads.
  useEffect(() => {
    // Define what to do when the "login ended" event arrives: if someone was logged in, go to the log-in screen with a message.
    const ended = () => setState((s) => (s.status === 'in' && !loggingOut.current ? { status: 'out', pane: 'login', message: 'Your login has ended. Log in again.' } : s));
    // Start listening for the "login ended" event.
    window.addEventListener(SIGNED_OUT_EVENT, ended);
    // When the effect is cleaned up, stop listening for that event.
    return () => window.removeEventListener(SIGNED_OUT_EVENT, ended);
  // Close the effect; the empty list means it runs only once.
  }, []);

  // Define logOut(), which ends the login.
  const logOut = useCallback(async () => {
    // Mark that a log-out is in progress.
    loggingOut.current = true;
    // Tell the backend to end the login (POST /api/v1/auth/logout); if that fails, carry on anyway.
    try { await request('/api/v1/auth/logout', { method: 'POST', body: {} }); } catch { /* the page leaves anyway: a login that could not be ended on the server is only shown as ended here */ }
    // Clear the log-out flag now that the request is finished.
    loggingOut.current = false;
    // Switch to the logged-out screen.
    setState({ status: 'out', pane: 'out' });
  // Close the function and keep the same function instance for the life of the gate.
  }, []);

  // While checking, show a short "Checking your login" message.
  if (state.status === 'checking') return <p role="status" className="m-0 p-6 text-mut">Checking your login…</p>;
  // If the check failed, show the error box instead.
  if (state.status === 'error') {
    // Return the error box.
    return (
      // Draw the red-bordered box that announces the problem.
      <div role="alert" className="m-6 max-w-[520px] rounded-[18px_8px] border border-[#c9302a] bg-card px-5 py-4 text-[13.5px]">
        {/* Show the title of the problem and the detail the backend gave. */}
        <b className="block text-bad">The login could not be checked</b>{state.error.detail}
        {/* Show a "Try again" button that raises the attempt counter and so repeats the check. */}
        <div className="mt-3"><button type="button" onClick={() => setAttempt((n) => n + 1)} className="rounded-full border border-solid bg-solid px-4 py-2 text-[12.5px] text-white">Try again</button></div>
      </div>
    );
  }
  // If nobody is logged in, show the log-in screens.
  if (state.status === 'out') {
    // Draw the Auth page with its current pane, any message, a way to switch panes and what to do when log-in succeeds.
    return <Auth pane={state.pane} message={state.message} onPane={(pane) => setState({ status: 'out', pane })} onDone={(user) => setState({ status: 'in', user })} />;
  }
  // If logged in, draw the children: call them as a function with the user and log-out action, or draw them as they are.
  return typeof children === 'function' ? children({ user: state.user, onLogOut: logOut }) : children;
}
