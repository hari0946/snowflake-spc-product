// Saves a parameter's specification limits to the database. This WRITES, for everyone who uses the parameter, so nothing is sent until the person has
// seen the old and new values, given a name and a reason, ticked the declaration and pressed Save. The backend stores all three values at once: a box left
// empty is sent with the STORED value, so saving here never erases a limit. Nothing is retried.
// Import the React tools for callbacks, effects, references and state.
import { useCallback, useEffect, useRef, useState } from 'react';
// Import request, the helper that calls the backend.
import { request } from '../lib/api.js';

// Define the CSS classes shared by the text boxes in this dialog.
const CONTROL = 'mt-1 w-full min-w-0 rounded-[10px] border border-line bg-card px-3 py-2 text-[13px] text-fg';
// Export LIMIT_NAMES, the three limits as [key, label] pairs: lower limit, upper limit and target.
export const LIMIT_NAMES = [['lsl', 'Lower limit (LSL)'], ['usl', 'Upper limit (USL)'], ['target', 'Target']];
// Export shown(), which writes a limit as text, or "not set" when it is empty.
export const shown = (v) => (v === null || v === undefined ? 'not set' : String(v));
// Define limitsOf(), which picks the three limits out of a parameter and uses null for missing ones.
const limitsOf = (p) => ({ lsl: p.lsl ?? null, usl: p.usl ?? null, target: p.target ?? null });
// Define same(), which says whether two sets of limits are equal in all three values.
const same = (a, b) => LIMIT_NAMES.every(([k]) => a[k] === b[k]);

/** The values that would be stored, or what is wrong with what was typed. */
// Export newLimits(), which works out the values that would be stored from the stored ones and what was typed.
export function newLimits(stored, typed) {
  // Start with a copy of the stored limits.
  const next = { ...stored };
  // Go through the three limits.
  for (const [key, name] of LIMIT_NAMES) {
    // Read what was typed for this limit and remove spaces around it.
    const text = String(typed[key] ?? '').trim();
    // If the box is empty, keep the stored value and move on.
    if (!text) continue;
    // Turn the typed text into a number.
    const v = Number(text);
    // If it is not a real number, stop and return a message that says so.
    if (!Number.isFinite(v)) return { problem: `${name} must be a number.` };
    // Otherwise use the typed number as the new value.
    next[key] = v;
  }
  // If both lower and upper limits exist, the lower must be below the upper; otherwise return a message.
  if (next.lsl !== null && next.usl !== null && !(next.lsl < next.usl)) return { problem: 'The lower limit must be below the upper limit.' };
  // If the target exists, it must lie between the limits; otherwise return a message.
  if (next.target !== null && ((next.lsl !== null && next.target < next.lsl) || (next.usl !== null && next.target > next.usl))) return { problem: 'The target must lie inside the limits.' };
  // If everything is fine, return the new limits.
  return { next };
}

// Define SaveLimitsDialog; it receives the parameter, the typed values to start with, and what to do on close and on saved.
export default function SaveLimitsDialog({ parameter, typed: start, onClose, onSaved }) {
  // Build the backend address of this parameter.
  const path = `/api/v1/parameters/${parameter.param_id}`;
  // Store the state of the stored limits (loading, ok or error).
  const [stored, setStored] = useState({ status: 'loading' });
  // Store the typed values, starting from the ones passed in.
  const [typed, setTyped] = useState({ lsl: start.lsl ?? '', usl: start.usl ?? '', target: start.target ?? '' });
  // Store the name of the person who is saving.
  const [who, setWho] = useState('');
  // Store the reason for the change.
  const [reason, setReason] = useState('');
  // Store whether the declaration box is ticked.
  const [declared, setDeclared] = useState(false);
  // Store the state of the save (idle, sending or error).
  const [state, setState] = useState({ status: 'idle' });
  // Create a flag that stops two saves from running at the same time.
  const sending = useRef(false);

  // Define read(), which fetches the limits that are stored now in the database.
  const read = useCallback(async () => limitsOf((await request(path)).data), [path]);
  // Run the code inside when the dialog opens.
  useEffect(() => {
    // Set a flag that says the dialog is still open.
    let live = true;
    // Read the stored limits and store them, or store the error text; do nothing if the dialog is already closed.
    read().then((values) => { if (live) setStored({ status: 'ok', values }); }).catch((error) => { if (live) setStored({ status: 'error', text: error.detail }); });
    // When the dialog closes, clear the flag so late answers are ignored.
    return () => { live = false; };
  // Close the effect and run it again only if read changes.
  }, [read]);
  // Run another effect for the keyboard.
  useEffect(() => {
    // Define what to do on a key press: Escape closes the dialog unless a save is running.
    const keys = (e) => { if (e.key === 'Escape' && !sending.current) onClose(); };
    // Start listening to key presses on the page.
    document.addEventListener('keydown', keys);
    // When the dialog closes, stop listening.
    return () => document.removeEventListener('keydown', keys);
  // Close the effect and run it again only if onClose changes.
  }, [onClose]);

  // Work out the values that would be stored, once the stored limits are known.
  const result = stored.status === 'ok' ? newLimits(stored.values, typed) : {};
  // Work out whether those values are different from what is stored now.
  const changed = Boolean(result.next && !same(result.next, stored.values));

  // Define submit(), which runs when "Save to database" is pressed.
  const submit = async (event) => {
    // Stop the browser from reloading the page.
    event.preventDefault();
    // Do nothing if a save is running or nothing changed.
    if (sending.current || !changed) return;
    // Define refuse(), which shows an error message.
    const refuse = (text) => setState({ status: 'error', text });
    // Refuse when the name is empty.
    if (!who.trim()) return refuse('Enter your name.');
    // Refuse when the name has characters other than plain letters, numbers and symbols.
    if (!/^[\x20-\x7e]+$/.test(who.trim())) return refuse('Write your name with plain English letters and numbers.');
    // Refuse when the reason is shorter than 10 characters.
    if (reason.trim().length < 10) return refuse('Give a reason of at least 10 characters.');
    // Refuse when the declaration box is not ticked.
    if (!declared) return refuse('Tick the box to declare your role.');
    // Mark that a save is running.
    sending.current = true;
    // Show the "sending" state.
    setState({ status: 'sending' });
    // Start a block that catches failures.
    try {
      // Read the stored limits again, to see whether someone else changed them.
      const now = await read();
      // If the stored limits changed in the meantime...
      if (!same(now, stored.values)) {                          // someone changed them meanwhile: show the new ones and ask again
        // ...show the new stored limits.
        setStored({ status: 'ok', values: now });
        // ...untick the declaration so the person must confirm again.
        setDeclared(false);
        // ...tell the person to check the table again before saving.
        refuse('The stored limits changed while this window was open. Check the table again before saving.');
        // ...stop here without saving.
        return undefined;
      }
    // If reading the limits failed...
    } catch (error) {
      // ...tell the person that nothing was saved and why.
      refuse(`Nothing was saved: the stored limits could not be read. ${error.detail}`);
      // ...and stop here.
      return undefined;
    // Whatever happened, finish by...
    } finally {
      // ...marking the save as not running.
      sending.current = false;
    }
    // Mark that the real save is running.
    sending.current = true;
    // Start another block that catches failures.
    try {
      // Send the new limits, the reason, the name and the role to the backend with PATCH; this writes to the database.
      await request(`${path}/specification`, { method: 'PATCH', body: { ...result.next, reason: reason.trim() }, headers: { 'X-User': who.trim(), 'X-Role': 'quality_engineer' } });
      // Tell the parent that the limits were saved.
      onSaved(result.next);
    // If saving failed...
    } catch (error) {
      // ...if the answer is missing or the server failed, we cannot know if it was saved...
      refuse(error.status === 0 || error.status >= 500
        // ...so tell the person to close the window and check the stored values before trying again.
        ? 'We do not know whether the limits were saved. Close this window, open it again and check the stored values before trying again.'
        // ...otherwise tell the person that nothing was saved and why.
        : `Nothing was saved. ${error.detail}`);
    // Whatever happened, finish by...
    } finally {
      // ...marking the save as not running.
      sending.current = false;
    }
    // End the function without a result.
    return undefined;
  };

  // Define edit(), which makes a change handler for a text box that also clears any earlier error.
  const edit = (setter) => (e) => { setter(e.target.value); setState({ status: 'idle' }); };
  // Return the dialog.
  return (
    // Draw a full-screen dark background that centres the dialog.
    <div className="fixed inset-0 z-50 grid place-items-center overflow-y-auto bg-black/50 p-4">
      {/* Draw the dialog as a form, marked as a modal dialog for screen readers. */}
      <form onSubmit={submit} noValidate role="dialog" aria-modal="true" aria-label="Save specification limits" className="my-auto w-full max-w-[520px] rounded-[18px_8px] border border-line bg-card px-5 py-4">
        {/* Show the title "Save specification limits". */}
        <h2 className="m-0 text-[17px] font-bold">Save specification limits</h2>
        {/* Show which parameter and machine these limits belong to. */}
        <p className="m-0 mt-1 text-[12.5px] leading-snug">{parameter.tag ?? 'Parameter'} (ID {parameter.param_id}) · machine {parameter.machine_id ?? 'not set'}</p>
        {/* Warn that this changes the database for everyone, and that control limits are not changed. */}
        <p className="m-0 mt-2 rounded-[10px] border border-orange px-3 py-2 text-[12px] leading-snug">This changes the database. Everyone’s capability results for this parameter, for all its products, will use these limits. Control limits are not changed.</p>
        {/* While the stored limits are being read, show a status message. */}
        {stored.status === 'loading' && <p role="status" className="m-0 mt-3 text-[13px] text-mut">Reading the stored limits…</p>}
        {/* If they could not be read, show an error and say nothing can be saved. */}
        {stored.status === 'error' && <p role="alert" className="m-0 mt-3 text-[13px] font-semibold text-bad">The stored limits could not be read, so nothing can be saved. {stored.text}</p>}
        {/* When the stored limits are known... */}
        {stored.status === 'ok' && (
          // ...draw a table.
          <table className="mt-3 w-full border-collapse text-[13px]">
            {/* Draw the table header: value, stored now, type a new one and will be stored. */}
            <thead><tr className="text-left text-[11.5px] text-mut"><th className="py-1">Value</th><th>Stored now</th><th>Type a new one</th><th>Will be stored</th></tr></thead>
            {/* Start the table body, which holds one row for each limit. */}
            <tbody>
              {/* Go through the three limits. */}
              {LIMIT_NAMES.map(([key, name]) => (
                // Draw one table row for a limit.
                <tr key={key} data-limit={key} className="border-t border-line">
                  {/* Show the name of the limit. */}
                  <th scope="row" className="py-1.5 pr-2 text-left text-xs">{name}</th>
                  {/* Show the value that is stored now. */}
                  <td className="pr-2 font-mono">{shown(stored.values[key])}</td>
                  {/* Draw the box where a new value is typed; typing also clears the error and the declaration tick. */}
                  <td className="pr-2"><input type="text" inputMode="decimal" aria-label={`New ${name}`} className={CONTROL} value={typed[key]} onChange={(e) => { setTyped((t) => ({ ...t, [key]: e.target.value })); setState({ status: 'idle' }); setDeclared(false); }} /></td>
                  {/* Show the value that will be stored, in bold when it differs from what is stored now. */}
                  <td className={`font-mono ${result.next && result.next[key] !== stored.values[key] ? 'font-bold text-orange-ink' : ''}`}>{result.next ? shown(result.next[key]) : '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        {/* If the typed values have a problem, show it as an alert. */}
        {result.problem && <p role="alert" className="m-0 mt-2 text-[13px] font-semibold text-bad">{result.problem}</p>}
        {/* Explain that an empty box keeps the stored value and that a limit cannot be removed here. */}
        <p className="m-0 mt-1 text-[11.5px] text-mut">An empty box keeps the stored value. This window cannot remove a limit.</p>
        {/* Draw the "Your name" box. */}
        <label className="mt-3 block text-xs font-bold">Your name<input type="text" maxLength={100} className={CONTROL} value={who} onChange={edit(setWho)} /></label>
        {/* Draw the "Reason" box. */}
        <label className="mt-3 block text-xs font-bold">Reason (for example the drawing or customer document)<input type="text" maxLength={500} className={CONTROL} value={reason} onChange={edit(setReason)} /></label>
        {/* Draw the declaration row. */}
        <label className="mt-3 flex items-start gap-2 text-[12.5px]">
          {/* Draw the checkbox for the declaration. */}
          <input type="checkbox" className="mt-0.5" checked={declared} onChange={(e) => { setDeclared(e.target.checked); setState({ status: 'idle' }); }} />
          {/* Show the declaration text: the person is a quality engineer and the limits are approved. */}
          <span>I am a quality engineer and these are the approved limits.</span>
        </label>
        {/* Explain that sign-in is not connected, so the name and role cannot be checked. */}
        <p className="m-0 mt-1 text-[11.5px] leading-snug text-mut">Sign-in is not connected: your name and role are recorded as you state them and cannot be checked.</p>
        {/* If saving failed, show the error message. */}
        {state.status === 'error' && <p role="alert" className="m-0 mt-3 text-[13px] font-semibold text-bad">{state.text}</p>}
        {/* Draw the row of buttons. */}
        <div className="mt-4 flex justify-end gap-2">
          {/* Draw the Cancel button, disabled while saving. */}
          <button type="button" onClick={onClose} disabled={state.status === 'sending'} className="rounded-full border border-line bg-card px-4 py-2 text-[12.5px] text-fg disabled:opacity-50">Cancel</button>
          {/* Draw the Save button; it is disabled until something changed, and says "Saving…" while it works. */}
          <button type="submit" disabled={!changed || state.status === 'sending'} className="rounded-full border border-[#c9302a] bg-[#c9302a] px-5 py-2 text-[12.5px] text-white disabled:opacity-50">{state.status === 'sending' ? 'Saving…' : 'Save to database'}</button>
        </div>
      </form>
    </div>
  );
}
