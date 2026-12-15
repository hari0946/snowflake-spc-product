// "Watch this chart": SAVES a control chart (individuals chart, Western Electric rules) for the chosen measurement and FIXES its limits from the baseline you chose,
// so that Plant health and Warnings check the machine from now on. It sends nothing until the button is pressed.
// Bring in the React tool for state.
import { useState } from 'react';
// Bring in the helper that sends requests to the backend.
import { request } from '../lib/api.js';

// Export WatchChart, the box with the "Watch this chart" button.
export default function WatchChart({ applied, parameter, onSaved }) {
  // Remember the state of saving: idle, saving, done or error.
  const [state, setState] = useState({ status: 'idle' });
  // If nothing is chosen, show nothing.
  if (!applied || !parameter) return null;
  // Check whether a baseline end was chosen.
  const ready = Boolean(applied.baselineTo);
  // Start the function that runs when the button is pressed.
  const save = async () => {
    // Show that saving has started.
    setState({ status: 'saving' });
    // Make a place for the new chart number.
    let chartId = null;
    // Try to save.
    try {
      // Ask the backend to create the chart (type I-MR, Western Electric rules) for the chosen parameter, machine and product.
      const made = await request('/api/v1/charts', { body: { param_id: applied.paramId, chart_type: 'I_MR', subgroup_mode: 'column', rule_set: 'WE', machine_id: applied.machineId,
        // Send the product and the baseline dates (the start date is used if no baseline start was given).
        product_id: applied.productId, baseline_from: applied.baselineFrom || applied.from, baseline_to: applied.baselineTo } });
      // Keep the new chart number.
      chartId = made.data.chart_id;
      // Ask the backend to fix (freeze) the limits of the new chart.
      await request(`/api/v1/charts/${chartId}/limits/freeze`, { method: 'POST', body: {} });
      // Show that it is done.
      setState({ status: 'done', chartId });
      // Tell the page that a chart was saved.
      onSaved?.();
    // If something failed, handle the error.
    } catch (error) {
      // Show the error and the chart number if the chart was already created.
      setState({ status: 'error', text: error.detail, chartId });
    }
  };
  // Return the box.
  return (
    // The outer box.
    <div data-watch className="chart-box rounded-[18px_8px] border border-line bg-card px-[18px] py-3.5 text-[13px]">
      {/* The title. */}
      <b className="block text-sm">Watch this measurement</b>
      {/* The explanation text. */}
      <p className="m-0 mt-1 leading-normal text-mut">
        Saves an individuals chart for machine {applied.machineId} and fixes its limits from the readings of the baseline period above. Plant health and Warnings then check this machine for warnings.
        The charts on this page are only pictures: they save nothing and raise no warnings.
      </p>
      {/* The button, switched off until a baseline end exists, and while saving or after saving. */}
      <button type="button" disabled={!ready || state.status === 'saving' || state.status === 'done'} onClick={save}
        // The look of the button.
        className="mt-2.5 rounded-full border border-solid bg-solid px-5 py-2.5 text-[13px] text-white disabled:opacity-50">
        {/* The button text depends on the state. */}
        {state.status === 'saving' ? 'Saving…' : state.status === 'done' ? 'Watching' : 'Watch this chart'}
      </button>
      {/* If no baseline end was chosen, say so. */}
      {!ready && <p className="m-0 mt-2 text-mut">Choose a baseline end first.</p>}
      {/* If saved, say which chart number and that Plant health now checks it. */}
      {state.status === 'done' && <p role="status" className="m-0 mt-2 font-semibold">Saved as chart {state.chartId}. It is listed under “Your charts”, and Plant health now checks it.</p>}
      {/* If saving failed, show why. */}
      {state.status === 'error' && <p role="alert" className="m-0 mt-2 font-semibold text-bad">Not saved: {state.text}{state.chartId ? ` (chart ${state.chartId} was saved but its limits were not fixed)` : ''}</p>}
    </div>
  );
}
