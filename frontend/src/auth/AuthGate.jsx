// What a visitor sees: the log in / create account screens, until the backend says who they are (GET /api/v1/auth/me). Only then is the app shown.
// The backend refuses every data request without a login, so this gate is for the person's convenience; it is not what keeps the data safe.
import { useCallback, useEffect, useRef, useState } from 'react';
import Auth from '../pages/Auth.jsx';
import { request } from '../lib/api.js';

export const SIGNED_OUT_EVENT = 'ordyn:unauthenticated';           // sent by lib/api.js when the backend answers 401 to any other request (the login ran out)

export default function AuthGate({ children }) {
  const [state, setState] = useState({ status: 'checking' });        // checking | error | out | in
  const [attempt, setAttempt] = useState(0);
  const loggingOut = useRef(false);

  useEffect(() => {
    const ctrl = new AbortController();
    setState({ status: 'checking' });
    request('/api/v1/auth/me', { signal: ctrl.signal })
      .then((answer) => setState({ status: 'in', user: answer.data }))
      .catch((error) => {
        if (error.name === 'AbortError') return;
        setState(error.status === 401 ? { status: 'out', pane: 'login' } : { status: 'error', error });
      });
    return () => ctrl.abort();
  }, [attempt]);

  useEffect(() => {
    const ended = () => setState((s) => (s.status === 'in' && !loggingOut.current ? { status: 'out', pane: 'login', message: 'Your login has ended. Log in again.' } : s));
    window.addEventListener(SIGNED_OUT_EVENT, ended);
    return () => window.removeEventListener(SIGNED_OUT_EVENT, ended);
  }, []);

  const logOut = useCallback(async () => {
    loggingOut.current = true;
    try { await request('/api/v1/auth/logout', { method: 'POST', body: {} }); } catch { /* the page leaves anyway: a login that could not be ended on the server is only shown as ended here */ }
    loggingOut.current = false;
    setState({ status: 'out', pane: 'out' });
  }, []);

  if (state.status === 'checking') return <p role="status" className="m-0 p-6 text-mut">Checking your login…</p>;
  if (state.status === 'error') {
    return (
      <div role="alert" className="m-6 max-w-[520px] rounded-[18px_8px] border border-[#c9302a] bg-card px-5 py-4 text-[13.5px]">
        <b className="block text-bad">The login could not be checked</b>{state.error.detail}
        <div className="mt-3"><button type="button" onClick={() => setAttempt((n) => n + 1)} className="rounded-full border border-solid bg-solid px-4 py-2 text-[12.5px] text-white">Try again</button></div>
      </div>
    );
  }
  if (state.status === 'out') {
    return <Auth pane={state.pane} message={state.message} onPane={(pane) => setState({ status: 'out', pane })} onDone={(user) => setState({ status: 'in', user })} />;
  }
  return typeof children === 'function' ? children({ user: state.user, onLogOut: logOut }) : children;
}
