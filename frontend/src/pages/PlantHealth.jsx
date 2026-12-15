// Plant health. For each machine: the backend's READ-ONLY health check (GET /api/v1/lines/{id}/health-check: healthy / unhealthy / not checked, from the
// machine's saved charts) and the warnings the backend has SAVED (GET /api/v1/signals?line_id=). It does NOT ask for a machine's status (that request saves
// signals). The rule is the backend's; here results are only counted. "Healthy" is about the chart checks only, and there is no health colour.
// Bring in the React tools for callbacks, effects and state.
import { useCallback, useEffect, useState } from 'react';
// Bring in the helper that sends requests to the backend.
import { request } from '../lib/api.js';
// Bring in the helper that turns code words into readable words.
import { words } from '../lib/format.js';
// Bring in the box that shows the health of the past readings.
import HistoryHealth from '../components/HistoryHealth.jsx';

// The look of the white cards on this page.
const CARD = 'plant-card min-w-0 rounded-[22px_8px] border border-side-edge bg-card shadow-[0_18px_34px_-28px_rgba(44,46,45,.55)]';
// The look of the round buttons.
const PILL = 'whitespace-nowrap rounded-full border border-solid bg-card px-3.5 py-2 text-xs text-fg hover:bg-solid hover:text-white';
// The warning states that count as closed.
const CLOSED = new Set(['closed', 'closed_no_cause']);
// The readable name of each warning state that is not closed.
const STATUS = { open: 'Open', acknowledged: 'Acknowledged', in_action: 'In action' };
// Helper that writes a time in plain text, or says the time was not recorded.
const utc = (iso) => (iso ? String(iso).replace('T', ' ').replace(/(\.\d+)?Z$/, ' UTC') : 'time not recorded');

// The readable name of each health state.
const HEALTH = { healthy: 'Healthy', unhealthy: 'Unhealthy', not_checked: 'Not checked' };
/** Only the backend's own answer can make a machine healthy or unhealthy; without one it is not checked. */
// Export a helper that gives the readable health of a machine.
export const healthOf = (machine) => HEALTH[machine.check?.health] ?? 'Not checked';

/** Why the machine got its result, in the backend's words. */
// Export reasonsOf, which lists the reasons behind a machine's health.
export function reasonsOf(machine) {
  // If the health check could not be run, say so with the error.
  if (!machine.check) return [`The health check could not be run: ${machine.checkError?.detail ?? 'no answer'}`];
  // If the machine has no saved chart, say there is nothing to check.
  if (!machine.check.charts.length) return ['No saved chart, so there is nothing to check.'];
  // Otherwise return one reason for each saved chart.
  return machine.check.charts.map((c) => `Chart ${c.chart_id}: ${c.reason}`);
}

/** The saved warning cases of one machine that are not closed, oldest first. */
// Export notClosed, which keeps only warnings that are not closed and sorts them oldest first.
export const notClosed = (cases) => cases.filter((c) => !CLOSED.has(c.status)).sort((a, b) => String(a.detected_at).localeCompare(String(b.detected_at)) || a.signal_id - b.signal_id);

// Start the function that loads the machines and their warnings and health.
function useMachines() {
  // Remember the loading state.
  const [state, setState] = useState({ status: 'loading' });
  // Remember how many times "Try again" was pressed.
  const [attempt, setAttempt] = useState(0);
  // Run this when the page opens or "Try again" is pressed.
  useEffect(() => {
    // Make a switch that can cancel the requests.
    const ctrl = new AbortController();
    // Show that the data is loading.
    setState({ status: 'loading' });
    // Start an async function (it can wait for the backend) and run it at once.
    (async () => {
      // A place for the machine names.
      let ids;
      // A place for the list of parameters.
      let catalogue;
      // Try to read the parameters.
      try {
        // Ask the backend for the parameters.
        const catalog = await request('/api/v1/parameters', { signal: ctrl.signal });
        // Keep the parameters.
        catalogue = catalog.data;
        // Collect the unique machine names and sort them.
        ids = [...new Set(catalogue.map((p) => p.machine_id).filter(Boolean))].sort();
      // If that failed, handle the error.
      } catch (error) {
        // Unless the request was cancelled on purpose, keep the error.
        if (error.name !== 'AbortError') setState({ status: 'error', error });
        // Stop here.
        return;
      }
      // Ask for the data of all machines at the same time.
      const machines = await Promise.all(ids.map(async (id) => {
        // For each machine, ask for its saved warnings and its health check, even if one of them fails.
        const [saved, checked] = await Promise.allSettled([
          // Ask the backend for the saved warnings of this machine.
          request('/api/v1/signals', { query: { line_id: id, status: 'any' }, signal: ctrl.signal }),
          // Ask the backend for the health check of this machine.
          request(`/api/v1/lines/${encodeURIComponent(id)}/health-check`, { signal: ctrl.signal }),
        ]);
        // Helper that counts the parameters of the machine that have no chart.
        const unchartedFrom = (check) => {
          // Collect the ids of the parameters that have a chart.
          const charted = new Set(check.charts.map((c) => c.param_id));
          // Count the machine's parameters that are not in that list.
          return catalogue.filter((p) => p.machine_id === id && !charted.has(p.param_id)).length;
        };
        // Return the data of this machine.
        return {
          // The machine name.
          id,
          // The saved warnings that are not closed, or the error if they could not be read.
          ...(saved.status === 'fulfilled' ? { cases: notClosed(saved.value.data) } : { cases: null, error: saved.reason }),
          // If the health check worked and has charts, keep it with the number of parameters without a chart.
          ...(checked.status === 'fulfilled' && checked.value.data?.charts
            // Keep the health check and the count of parameters without a chart.
            ? { check: checked.value.data, uncharted: unchartedFrom(checked.value.data) }
            // Otherwise keep the error of the health check.
            : { check: null, checkError: checked.reason }),
        };
      }));
      // If the request was not cancelled, keep the machines.
      if (!ctrl.signal.aborted) setState({ status: 'ok', machines });
    // End the async function and run it.
    })();
    // When the page goes away, cancel the requests.
    return () => ctrl.abort();
  // Run again when "Try again" is pressed.
  }, [attempt]);
  // Return the state and a function that presses "Try again".
  return [state, useCallback(() => setAttempt((n) => n + 1), [])];
}

// Start a small component that shows a section heading with some extra text.
const Heading = ({ title, extra }) => (
  // The row that holds the heading and the extra text.
  <div className="flex flex-wrap items-baseline gap-2.5 border-b-2 border-line pt-1 pb-[7px]">
    {/* Show the title and the extra text. */}
    <h2 className="m-0 text-[17px] font-bold">{title}</h2><span className="text-xs text-mut">{extra}</span>
  </div>
);
// Helper that writes a count with a word and adds "s" when the count is not one.
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

// Export PlantHealth, the page that shows the health of every machine.
export default function PlantHealth({ onOpen }) {
  // Load the machines.
  const [state, reload] = useMachines();
  // Remember whether the history section has anything to show.
  const [history, setHistory] = useState(false);             // the history section has something to show
  // Take the machines once loaded.
  const machines = state.status === 'ok' ? state.machines : [];
  // List the machines whose warnings were read.
  const loaded = machines.filter((m) => m.cases);
  // List the machines whose warnings could not be read.
  const failed = machines.filter((m) => !m.cases);
  // Join all warnings of all machines into one list, oldest first.
  const all = loaded.flatMap((m) => m.cases.map((c) => ({ ...c, machine: m.id }))).sort((a, b) => String(a.detected_at).localeCompare(String(b.detected_at)) || a.signal_id - b.signal_id);
  // Count the machines that have warnings.
  const withWarnings = loaded.filter((m) => m.cases.length).length;
  // Helper that counts the machines with a given health.
  const number = (name) => machines.filter((m) => healthOf(m) === name).length;
  // Start the list of counts shown at the top.
  const counts = [
    // The "Healthy" count with its meaning.
    ['Healthy', number('Healthy'), 'Every saved chart has fixed limits, a reading from the last 24 hours and no unacknowledged warning in its latest 25 points.'],
    // The "Unhealthy" count with its meaning.
    ['Unhealthy', number('Unhealthy'), 'A chart has an unacknowledged warning in its latest 25 points.'],
  ];

  // Check whether at least one machine could be judged on current readings.
  const live = number('Healthy') + number('Unhealthy') > 0;      // at least one machine could be judged on current readings

  // Return the page.
  return (
    // The outer box holding every part.
    <div className="flex flex-col gap-3.5">
      {/* While loading, show a message. */}
      {state.status === 'loading' && <p role="status" className="m-0 text-mut">Loading machines and saved warnings…</p>}
      {/* If loading failed, show an error box. */}
      {state.status === 'error' && (
        // The red error box.
        <div role="alert" className={`${CARD} px-[18px] py-3.5`}>
          {/* The error title and text. */}
          <b className="block text-bad">The machines could not be loaded</b>{state.error.detail}
          {/* The "Try again" button. */}
          <div className="mt-2"><button type="button" onClick={reload} className={PILL}>Try again</button></div>
        </div>
      )}
      {/* If there are no machines, show a message. */}
      {state.status === 'ok' && !machines.length && <div className={`${CARD} px-[18px] py-3.5`}>No parameter has a machine yet.</div>}

      {/* If there are machines, show the page content. */}
      {state.status === 'ok' && machines.length > 0 && (
        // Start a group without an extra wrapper.
        <>
          {/* Show the health of the history, which tells this page if it has anything to show. */}
          <HistoryHealth ids={machines.map((m) => m.id)} onShown={setHistory} />
          {/* If the history is shown, add a heading for the live check. */}
          {history && <h2 className="m-0 mt-2 text-xl font-bold">Live check <span className="text-xs font-normal text-mut">needs saved charts with fixed limits and a reading from the last 24 hours</span></h2>}
          {/* If no machine can be checked live, tell the person. */}
          {history && !live && <p className="m-0 text-[13.5px]">No machine can be checked live: your readings are not current. Use the history result above.</p>}
          {/* Show the list of counts when it applies. */}
          {(!history || live) && <dl aria-label="Machine health counts" className="m-0 grid grid-cols-[repeat(auto-fit,minmax(min(200px,100%),1fr))] gap-3.5">
            {/* Go through each count. */}
            {counts.map(([name, n, meaning]) => (
              // The card of one count.
              <div key={name} data-health-count={name} className={`${CARD} px-[18px] py-3.5`}>
                {/* The name of the count. */}
                <dt className="text-[13px] font-bold">{name}</dt>
                {/* The number. */}
                <dd className="m-0 font-mono text-[32px] font-bold leading-tight">{n}</dd>
                {/* The meaning of the count. */}
                <dd className="m-0 text-[12px] leading-snug text-mut">{meaning}</dd>
              </div>
            ))}
          {/* End the list of counts. */}
          </dl>}
          {/* A note that health comes only from chart checks and nothing is saved. */}
          <p className="m-0 text-[12.5px] leading-normal text-mut">Healthy and unhealthy come from the chart checks only. They say nothing about Cpk, OEE or faults of the equipment. Checking saves nothing.</p>
          {/* The big card about saved warnings. */}
          <div className={`${CARD} px-[22px] py-5`}>
            {/* The headline of the card. */}
            <h2 className="m-0 mb-1.5 text-2xl font-bold leading-tight" data-headline>
              {/* Say the warnings are incomplete, or give the number of warnings and machines. */}
              {failed.length ? 'The saved warnings are incomplete' : `${plural(all.length, 'saved warning')} not closed, on ${withWarnings} of ${plural(machines.length, 'machine')}`}
            </h2>
            {/* The paragraph under the headline. */}
            <p className="m-0 text-[13.5px] leading-relaxed text-mut">
              These are warnings the backend has saved. This list can be out of date and can differ from the health result above, which checks the readings now and
              saves nothing. A machine is not healthy only because it has no saved warning.
            </p>
            {/* If some machines could not be read, show an alert. */}
            {failed.length > 0 && (
              // The alert box.
              <div role="alert" className="mt-2 text-[13.5px] font-semibold text-bad">
                Warnings could not be read for {failed.map((m) => m.id).join(', ')}. <button type="button" onClick={reload} className={PILL}>Try again</button>
              </div>
            )}
            {/* The button that reads everything again. */}
            <button type="button" onClick={reload} className={`${PILL} mt-3`}>Read again</button>
          </div>

          {/* The heading of the list of saved warnings. */}
          <Heading title="Saved warnings not closed" extra="Oldest first. This is not an order of urgency." />
          {/* The card holding the list. */}
          <div className={CARD}>
            {/* If there are no warnings, say so. */}
            {!all.length && <p className="m-0 px-[18px] py-3.5 text-[13.5px]">{failed.length ? 'None among the machines that could be read.' : 'No saved warning is waiting.'} This does not show that the plant is healthy.</p>}
            {/* The numbered list of warnings. */}
            <ol className="m-0 list-none px-[18px] py-1.5 empty:hidden">
              {/* Go through each warning. */}
              {all.map((c, i) => (
                // One row for the warning.
                <li key={c.signal_id} className="grid grid-cols-[30px_minmax(0,1fr)] items-center gap-3.5 border-b border-line py-[13px] last:border-b-0 min-[901px]:grid-cols-[30px_minmax(0,1fr)_auto]">
                  {/* The number of the warning. */}
                  <span className="grid size-7 place-items-center rounded-full bg-solid font-mono text-xs font-bold text-white">{i + 1}</span>
                  {/* The box with the warning text. */}
                  <div>
                    {/* The machine and chart number. */}
                    <b className="block text-sm">{c.machine} · chart {c.chart_id}</b>
                    {/* The small line under it. */}
                    <small className="mt-[3px] block text-xs text-mut">
                      {/* Show the rule, its status and its severity. */}
                      {c.rule_name || words(c.rule_code)}{c.rule_codes?.length > 1 ? ` (and ${c.rule_codes.length - 1} more on this point)` : ''} · {STATUS[c.status] ?? c.status}{c.severity ? ` · severity ${c.severity}` : ''} · first saved {utc(c.detected_at)}
                    </small>
                  </div>
                  {/* The button that opens the Warnings page. */}
                  <button type="button" className={`${PILL} col-start-2 justify-self-start min-[901px]:col-start-auto`} onClick={() => onOpen('rules')} aria-label={`Open Warnings: ${c.machine} chart ${c.chart_id}`}>Open Warnings</button>
                </li>
              ))}
            </ol>
          </div>

          {/* Show the heading of the machine list when it applies. */}
          {(!history || live) && <Heading title="All machines" extra={plural(machines.filter((m) => healthOf(m) !== 'Not checked').length, 'machine')} />}
          {/* The grid of machine cards. */}
          <div className="grid grid-cols-[repeat(auto-fill,minmax(min(240px,100%),1fr))] gap-3.5">
            {/* Go through the machines that were checked. */}
            {machines.filter((m) => healthOf(m) !== 'Not checked').map((m) => (
              // The card of one machine.
              <article key={m.id} data-machine={m.id} className={`${CARD} flex flex-col gap-2.5 px-4 py-3.5`}>
                {/* The name of the machine. */}
                <h3 className="m-0 text-[15px] font-bold">{m.id}</h3>
                {/* The health of the machine. */}
                <p data-health className="m-0 self-start rounded-full border border-line bg-soft px-2.5 py-1 text-[12px] font-bold">{healthOf(m)}</p>
                {/* The paragraph about its warnings. */}
                <p className="m-0 min-h-[38px] text-[12.5px] leading-normal text-mut">
                  {/* Say if the warnings could not be read, how many are not closed, or that none are waiting. */}
                  {!m.cases ? `Warnings could not be read: ${m.error.detail}` : m.cases.length ? `${plural(m.cases.length, 'saved warning')} not closed.` : 'No saved warning is waiting.'}
                </p>
                {/* The list of reasons for the health. */}
                <ul data-reasons className="m-0 list-none p-0 text-[12.5px] leading-normal">
                  {/* Show each reason. */}
                  {reasonsOf(m).map((line) => <li key={line}>{line}</li>)}
                  {/* If some parameters have no chart, say they are not judged. */}
                  {m.uncharted > 0 && <li className="text-mut">{plural(m.uncharted, 'measurement')} without a chart: not judged.</li>}
                </ul>
                {/* The list of Cpk, OEE and warnings. */}
                <dl className="m-0 grid grid-cols-3 gap-1.5">
                  {/* Build the three values: Cpk, OEE estimate and warnings. */}
                  {[['Cpk', Number.isFinite(m.check?.cpk) ? m.check.cpk.toFixed(2) : '—'], ['OEE (estimate)', Number.isFinite(m.check?.oee) ? `${(m.check.oee * 100).toFixed(0)} %` : '—'], ['Warnings', m.check ? String(m.check.charts.reduce((sum, c) => sum + c.open_warnings, 0)) : '—']].map(([name, value]) => (
                    // Show the name and value of each.
                    <div key={name} className="rounded-[10px] bg-soft px-2 py-1.5"><dt className="text-[10.5px] text-mut">{name}</dt><dd className="m-0 font-mono text-sm font-bold">{value}</dd></div>
                  ))}
                </dl>
                {/* A note explaining how Cpk and OEE are worked out. */}
                <p className="m-0 text-[11.5px] leading-snug text-mut">Cpk is the lowest among this machine's charts whose measurement has a lower and upper limit, from its latest {100} readings. OEE is an estimate from the readings (time between readings, good quality and inside the limits), not from production counts.</p>
                {/* The button that opens the Charts page. */}
                <button type="button" className={`${PILL} self-start`} onClick={() => onOpen('charts')} aria-label={`See charts (all machines), from ${m.id}`}>See charts</button>
              </article>
            ))}
          </div>
        </>
      )}
    </div>
  );
}
