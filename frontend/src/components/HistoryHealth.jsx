// Plant health from the STORED HISTORY (an uploaded file, say): the readings of a NEW period compared with those of a BASE period, both chosen on a calendar.
// READ ONLY: GET /api/v1/lines/{id}/history-check. The rule and every number are the backend's. It is kept apart from the live check below.
// Import the React tools for effects and state.
import { useEffect, useState } from 'react';
// Import request, the helper that calls the backend.
import { request } from '../lib/api.js';
// Import two time helpers for converting between text and milliseconds.
import { inputToMs, toInput } from '../lib/time.js';

// Define the CSS classes of a card.
const CARD = 'plant-card min-w-0 rounded-[22px_8px] border border-side-edge bg-card shadow-[0_18px_34px_-28px_rgba(44,46,45,.55)]';
// Define the CSS classes of a date and time box.
const CONTROL = 'mt-1 block min-h-[40px] w-full min-w-0 rounded-[10px] border border-line bg-card px-3 text-[13px] text-fg';
// Define the display names of the two health states.
const NAMES = { healthy: 'Healthy', unhealthy: 'Unhealthy' };
// List the four date boxes as [name, label] pairs.
const BOXES = [['base_from', 'Base readings: from'], ['base_to', 'Base readings: to'], ['new_from', 'New readings: from'], ['new_to', 'New readings: to']];
// Define utc(), which writes an ISO time as "YYYY-MM-DD HH:MM:SS UTC", or "time not recorded" when empty.
const utc = (iso) => (iso ? String(iso).replace('T', ' ').replace(/(\.\d+)?Z$/, ' UTC') : 'time not recorded');

// Define HistoryHealth; it receives the machine ids and a callback that tells the page whether anything was shown.
export default function HistoryHealth({ ids, onShown }) {
  // Store what is typed in the four date boxes.
  const [draft, setDraft] = useState({ base_from: '', base_to: '', new_from: '', new_to: '' });
  // Store the periods that were sent to the backend (empty at first so the backend chooses starting periods).
  const [applied, setApplied] = useState({});                    // empty: the backend's starting periods, which then fill the boxes
  // Store the loading state of the request.
  const [state, setState] = useState({ status: 'loading' });
  // Store a problem message for the date boxes.
  const [problem, setProblem] = useState(null);
  // Join the ids into one text so the effect can notice when they change.
  const key = ids.join('\n');

  // Run the code inside when the ids or the applied periods change.
  useEffect(() => {
    // Create a controller that can cancel the requests.
    const ctrl = new AbortController();
    // Show the loading state.
    setState({ status: 'loading' });
    // Ask the backend for the history check of every machine at the same time and keep only the data part of each answer.
    Promise.all(ids.map((id) => request(`/api/v1/lines/${encodeURIComponent(id)}/history-check`, { query: applied, signal: ctrl.signal }).then((json) => json.data)))
      // When all answers arrive...
      .then((answers) => {
        // ...keep the machines that have measurements.
        const machines = answers.filter((m) => m?.measurements?.length);
        // Store the machines and the "ok" state.
        setState({ status: 'ok', machines });
        // Tell the page whether any machine was shown.
        onShown?.(machines.length > 0);
        // If there are machines, fill empty date boxes with the periods the backend used.
        if (machines.length) setDraft((d) => Object.fromEntries(BOXES.map(([name]) => [name, d[name] || toInput(machines[0][name])])));
      })
      // If the request fails (and it was not our own cancel), store the error.
      .catch((error) => { if (error.name !== 'AbortError') setState({ status: 'error', error }); });
    // When the effect is cleaned up, cancel the requests.
    return () => ctrl.abort();
  // Close the effect and run it again when the ids or periods change.
  }, [key, applied]);       // eslint-disable-line react-hooks/exhaustive-deps  (key holds the machines)

  // Define submit(), which runs when "Check history" is pressed.
  const submit = (event) => {
    // Stop the browser from reloading the page.
    event.preventDefault();
    // Convert the four boxes to milliseconds.
    const at = Object.fromEntries(BOXES.map(([name]) => [name, inputToMs(draft[name])]));
    // If any box is empty or invalid, ask for all four dates.
    const wrong = Object.values(at).some(Number.isNaN) ? 'Enter all four dates and times.'
      // Otherwise, if a period does not start before it ends, say so.
      : at.base_from >= at.base_to || at.new_from > at.new_to ? 'Each period must start before it ends.'
        // Otherwise, if the new period is longer than 31 days, say so; if everything is fine the result is null.
        : at.new_to - at.new_from > 31 * 86400000 ? 'The new period may be at most 31 days.' : null;
    // Store the problem message (or clear it).
    setProblem(wrong);
    // If there is no problem, send the four times to the backend as ISO times by storing them as the applied periods.
    if (!wrong) setApplied(Object.fromEntries(BOXES.map(([name]) => [name, new Date(at[name]).toISOString()])));
  };

  // Take the machines out of the state when it is ready, or use an empty list.
  const machines = state.status === 'ok' ? state.machines : [];
  // If the data is ready but no machine has measurements, show nothing at all.
  if (state.status === 'ok' && !machines.length) return null;
  // Define count(), which counts the measurements of all machines that have a given health.
  const count = (health) => machines.reduce((sum, m) => sum + m.measurements.filter((x) => x.health === health).length, 0);

  // Return the section.
  return (
    // Draw the section for the history check.
    <section aria-label="Health from your uploaded history" data-history className="flex flex-col gap-3.5">
      {/* Show the heading and a note that these are stored readings, not today's plant. */}
      <h2 className="m-0 text-xl font-bold">From your uploaded history <span className="text-xs font-normal text-mut">your stored readings, not today’s plant</span></h2>
      {/* Draw the form of date boxes. */}
      <form onSubmit={submit} noValidate className={`${CARD} grid grid-cols-[repeat(auto-fit,minmax(min(210px,100%),1fr))] items-end gap-3 px-[18px] py-3.5`}>
        {/* Go through the four date boxes. */}
        {BOXES.map(([name, label]) => (
          // Draw each label with its box.
          <label key={name} className="text-xs font-bold">{label} (UTC)
            {/* Draw the date and time box and store what is typed. */}
            <input type="datetime-local" step="1" className={CONTROL} value={draft[name]} onChange={(e) => setDraft({ ...draft, [name]: e.target.value })} />
          </label>
        ))}
        {/* Draw the "Check history" button. */}
        <button type="submit" className="min-h-[40px] justify-self-start rounded-full border border-solid bg-solid px-5 text-[13px] text-white">Check history</button>
        {/* Start the explanation paragraph. */}
        <p className="col-span-full m-0 text-[12px] leading-snug text-mut">
          A measurement is unhealthy when a new reading is outside the average ± 3 standard deviations of the base readings, when a value that never varied in the base period changes,
          or when one of the two periods has no readings. These are not approved control limits. The starting periods (the last 2 hours, and the 7 days before them) were chosen by the
          developer: change them to your own. Nothing is saved.
        </p>
        {/* If there is a problem, show it as an alert. */}
        {problem && <p role="alert" className="col-span-full m-0 text-[13px] font-semibold text-bad">{problem}</p>}
      </form>
      {/* While loading, show "Checking your history…". */}
      {state.status === 'loading' && <p role="status" className="m-0 text-mut">Checking your history…</p>}
      {/* If the request failed, show an error box with the message. */}
      {state.status === 'error' && <div role="alert" className={`${CARD} px-[18px] py-3.5`}><b className="block text-bad">The history could not be checked</b>{state.error.detail}</div>}
      {/* When the data is ready... */}
      {state.status === 'ok' && (
        // ...open an empty wrapper.
        <>
          {/* Draw the list of two counts. */}
          <dl aria-label="History health counts" className="m-0 grid grid-cols-[repeat(auto-fit,minmax(min(200px,100%),1fr))] gap-3.5">
            {/* Go through "healthy" and "unhealthy". */}
            {['healthy', 'unhealthy'].map((health) => (
              // Draw the box of one count.
              <div key={health} data-history-count={health} className={`${CARD} px-[18px] py-3.5`}>
                {/* Show the name of the health state. */}
                <dt className="text-[13px] font-bold">{NAMES[health]} (history)</dt>
                {/* Show the number of measurements in that state. */}
                <dd className="m-0 font-mono text-[32px] font-bold leading-tight">{count(health)}</dd>
                {/* Show the word "measurement" or "measurements". */}
                <dd className="m-0 text-[12px] text-mut">{count(health) === 1 ? 'measurement' : 'measurements'}</dd>
              </div>
            ))}
          </dl>
          {/* Go through the machines and draw one card for each. */}
          {machines.map((m) => {
            // Define of(), which lists a machine's measurements that have a given health.
            const of = (health) => m.measurements.filter((x) => x.health === health);
            // Return the machine card.
            return (
              // Draw the card with the machine id.
              <article key={m.line_id} data-history-machine={m.line_id} className={`${CARD} px-[18px] py-3.5`}>
                {/* Show the machine id and its health. */}
                <h3 className="m-0 text-[15px] font-bold">{m.line_id} · {NAMES[m.health]} (history)</h3>
                {/* Draw the line that explains the periods. */}
                <p className="m-0 mt-1 text-[12.5px] text-mut">
                  New readings {utc(m.new_from)} to {utc(m.new_to)}, compared with {utc(m.base_from)} to {utc(m.base_to)}.
                </p>
                {/* Draw the list of unhealthy measurements. */}
                <ul className="m-0 mt-2 list-none p-0 text-[12.5px] leading-normal">
                  {/* Show each unhealthy measurement with its tag name and the reason. */}
                  {of('unhealthy').map((x) => <li key={`${x.param_id} ${x.product_id}`} className="border-b border-line py-1.5 last:border-b-0"><b>{x.tag}</b> — {x.reason}</li>)}
                </ul>
              </article>
            );
          })}
        </>
      )}
    </section>
  );
}
