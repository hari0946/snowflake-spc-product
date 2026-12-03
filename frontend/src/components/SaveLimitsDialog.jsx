// Saves a parameter's specification limits to the database. This WRITES, for everyone who uses the parameter, so nothing is sent until the person has
// seen the old and new values, given a name and a reason, ticked the declaration and pressed Save. The backend stores all three values at once: a box left
// empty is sent with the STORED value, so saving here never erases a limit. Nothing is retried.
import { useCallback, useEffect, useRef, useState } from 'react';
import { request } from '../lib/api.js';

const CONTROL = 'mt-1 w-full min-w-0 rounded-[10px] border border-line bg-card px-3 py-2 text-[13px] text-fg';
export const LIMIT_NAMES = [['lsl', 'Lower limit (LSL)'], ['usl', 'Upper limit (USL)'], ['target', 'Target']];
export const shown = (v) => (v === null || v === undefined ? 'not set' : String(v));
const limitsOf = (p) => ({ lsl: p.lsl ?? null, usl: p.usl ?? null, target: p.target ?? null });
const same = (a, b) => LIMIT_NAMES.every(([k]) => a[k] === b[k]);

/** The values that would be stored, or what is wrong with what was typed. */
export function newLimits(stored, typed) {
  const next = { ...stored };
  for (const [key, name] of LIMIT_NAMES) {
    const text = String(typed[key] ?? '').trim();
    if (!text) continue;
    const v = Number(text);
    if (!Number.isFinite(v)) return { problem: `${name} must be a number.` };
    next[key] = v;
  }
  if (next.lsl !== null && next.usl !== null && !(next.lsl < next.usl)) return { problem: 'The lower limit must be below the upper limit.' };
  if (next.target !== null && ((next.lsl !== null && next.target < next.lsl) || (next.usl !== null && next.target > next.usl))) return { problem: 'The target must lie inside the limits.' };
  return { next };
}

export default function SaveLimitsDialog({ parameter, typed: start, onClose, onSaved }) {
  const path = `/api/v1/parameters/${parameter.param_id}`;
  const [stored, setStored] = useState({ status: 'loading' });
  const [typed, setTyped] = useState({ lsl: start.lsl ?? '', usl: start.usl ?? '', target: start.target ?? '' });
  const [who, setWho] = useState('');
  const [reason, setReason] = useState('');
  const [declared, setDeclared] = useState(false);
  const [state, setState] = useState({ status: 'idle' });
  const sending = useRef(false);

  const read = useCallback(async () => limitsOf((await request(path)).data), [path]);
  useEffect(() => {
    let live = true;
    read().then((values) => { if (live) setStored({ status: 'ok', values }); }).catch((error) => { if (live) setStored({ status: 'error', text: error.detail }); });
    return () => { live = false; };
  }, [read]);
  useEffect(() => {
    const keys = (e) => { if (e.key === 'Escape' && !sending.current) onClose(); };
    document.addEventListener('keydown', keys);
    return () => document.removeEventListener('keydown', keys);
  }, [onClose]);

  const result = stored.status === 'ok' ? newLimits(stored.values, typed) : {};
  const changed = Boolean(result.next && !same(result.next, stored.values));

  const submit = async (event) => {
    event.preventDefault();
    if (sending.current || !changed) return;
    const refuse = (text) => setState({ status: 'error', text });
    if (!who.trim()) return refuse('Enter your name.');
    if (!/^[\x20-\x7e]+$/.test(who.trim())) return refuse('Write your name with plain English letters and numbers.');
    if (reason.trim().length < 10) return refuse('Give a reason of at least 10 characters.');
    if (!declared) return refuse('Tick the box to declare your role.');
    sending.current = true;
    setState({ status: 'sending' });
    try {
      const now = await read();
      if (!same(now, stored.values)) {                          // someone changed them meanwhile: show the new ones and ask again
        setStored({ status: 'ok', values: now });
        setDeclared(false);
        refuse('The stored limits changed while this window was open. Check the table again before saving.');
        return undefined;
      }
    } catch (error) {
      refuse(`Nothing was saved: the stored limits could not be read. ${error.detail}`);
      return undefined;
    } finally {
      sending.current = false;
    }
    sending.current = true;
    try {
      await request(`${path}/specification`, { method: 'PATCH', body: { ...result.next, reason: reason.trim() }, headers: { 'X-User': who.trim(), 'X-Role': 'quality_engineer' } });
      onSaved(result.next);
    } catch (error) {
      refuse(error.status === 0 || error.status >= 500
        ? 'We do not know whether the limits were saved. Close this window, open it again and check the stored values before trying again.'
        : `Nothing was saved. ${error.detail}`);
    } finally {
      sending.current = false;
    }
    return undefined;
  };

  const edit = (setter) => (e) => { setter(e.target.value); setState({ status: 'idle' }); };
  return (
    <div className="fixed inset-0 z-50 grid place-items-center overflow-y-auto bg-black/50 p-4">
      <form onSubmit={submit} noValidate role="dialog" aria-modal="true" aria-label="Save specification limits" className="my-auto w-full max-w-[520px] rounded-[18px_8px] border border-line bg-card px-5 py-4">
        <h2 className="m-0 text-[17px] font-bold">Save specification limits</h2>
        <p className="m-0 mt-1 text-[12.5px] leading-snug">{parameter.tag ?? 'Parameter'} (ID {parameter.param_id}) · machine {parameter.machine_id ?? 'not set'}</p>
        <p className="m-0 mt-2 rounded-[10px] border border-orange px-3 py-2 text-[12px] leading-snug">This changes the database. Everyone’s capability results for this parameter, for all its products, will use these limits. Control limits are not changed.</p>
        {stored.status === 'loading' && <p role="status" className="m-0 mt-3 text-[13px] text-mut">Reading the stored limits…</p>}
        {stored.status === 'error' && <p role="alert" className="m-0 mt-3 text-[13px] font-semibold text-bad">The stored limits could not be read, so nothing can be saved. {stored.text}</p>}
        {stored.status === 'ok' && (
          <table className="mt-3 w-full border-collapse text-[13px]">
            <thead><tr className="text-left text-[11.5px] text-mut"><th className="py-1">Value</th><th>Stored now</th><th>Type a new one</th><th>Will be stored</th></tr></thead>
            <tbody>
              {LIMIT_NAMES.map(([key, name]) => (
                <tr key={key} data-limit={key} className="border-t border-line">
                  <th scope="row" className="py-1.5 pr-2 text-left text-xs">{name}</th>
                  <td className="pr-2 font-mono">{shown(stored.values[key])}</td>
                  <td className="pr-2"><input type="text" inputMode="decimal" aria-label={`New ${name}`} className={CONTROL} value={typed[key]} onChange={(e) => { setTyped((t) => ({ ...t, [key]: e.target.value })); setState({ status: 'idle' }); setDeclared(false); }} /></td>
                  <td className={`font-mono ${result.next && result.next[key] !== stored.values[key] ? 'font-bold text-orange-ink' : ''}`}>{result.next ? shown(result.next[key]) : '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        {result.problem && <p role="alert" className="m-0 mt-2 text-[13px] font-semibold text-bad">{result.problem}</p>}
        <p className="m-0 mt-1 text-[11.5px] text-mut">An empty box keeps the stored value. This window cannot remove a limit.</p>
        <label className="mt-3 block text-xs font-bold">Your name<input type="text" maxLength={100} className={CONTROL} value={who} onChange={edit(setWho)} /></label>
        <label className="mt-3 block text-xs font-bold">Reason (for example the drawing or customer document)<input type="text" maxLength={500} className={CONTROL} value={reason} onChange={edit(setReason)} /></label>
        <label className="mt-3 flex items-start gap-2 text-[12.5px]">
          <input type="checkbox" className="mt-0.5" checked={declared} onChange={(e) => { setDeclared(e.target.checked); setState({ status: 'idle' }); }} />
          <span>I am a quality engineer and these are the approved limits.</span>
        </label>
        <p className="m-0 mt-1 text-[11.5px] leading-snug text-mut">Sign-in is not connected: your name and role are recorded as you state them and cannot be checked.</p>
        {state.status === 'error' && <p role="alert" className="m-0 mt-3 text-[13px] font-semibold text-bad">{state.text}</p>}
        <div className="mt-4 flex justify-end gap-2">
          <button type="button" onClick={onClose} disabled={state.status === 'sending'} className="rounded-full border border-line bg-card px-4 py-2 text-[12.5px] text-fg disabled:opacity-50">Cancel</button>
          <button type="submit" disabled={!changed || state.status === 'sending'} className="rounded-full border border-[#c9302a] bg-[#c9302a] px-5 py-2 text-[12.5px] text-white disabled:opacity-50">{state.status === 'sending' ? 'Saving…' : 'Save to database'}</button>
        </div>
      </form>
    </div>
  );
}
