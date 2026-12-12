// "Watch this chart": SAVES a control chart (individuals chart, Western Electric rules) for the chosen measurement and FIXES its limits from the baseline you chose,
// so that Plant health and Warnings check the machine from now on. It sends nothing until the button is pressed.
import { useState } from 'react';
import { request } from '../lib/api.js';

export default function WatchChart({ applied, parameter, onSaved }) {
  const [state, setState] = useState({ status: 'idle' });
  if (!applied || !parameter) return null;
  const ready = Boolean(applied.baselineTo);
  const save = async () => {
    setState({ status: 'saving' });
    let chartId = null;
    try {
      const made = await request('/api/v1/charts', { body: { param_id: applied.paramId, chart_type: 'I_MR', subgroup_mode: 'column', rule_set: 'WE', machine_id: applied.machineId,
        product_id: applied.productId, baseline_from: applied.baselineFrom || applied.from, baseline_to: applied.baselineTo } });
      chartId = made.data.chart_id;
      await request(`/api/v1/charts/${chartId}/limits/freeze`, { method: 'POST', body: {} });
      setState({ status: 'done', chartId });
      onSaved?.();
    } catch (error) {
      setState({ status: 'error', text: error.detail, chartId });
    }
  };
  return (
    <div data-watch className="chart-box rounded-[18px_8px] border border-line bg-card px-[18px] py-3.5 text-[13px]">
      <b className="block text-sm">Watch this measurement</b>
      <p className="m-0 mt-1 leading-normal text-mut">
        Saves an individuals chart for machine {applied.machineId} and fixes its limits from the readings of the baseline period above. Plant health and Warnings then check this machine for warnings.
        The charts on this page are only pictures: they save nothing and raise no warnings.
      </p>
      <button type="button" disabled={!ready || state.status === 'saving' || state.status === 'done'} onClick={save}
        className="mt-2.5 rounded-full border border-solid bg-solid px-5 py-2.5 text-[13px] text-white disabled:opacity-50">
        {state.status === 'saving' ? 'Saving…' : state.status === 'done' ? 'Watching' : 'Watch this chart'}
      </button>
      {!ready && <p className="m-0 mt-2 text-mut">Choose a baseline end first.</p>}
      {state.status === 'done' && <p role="status" className="m-0 mt-2 font-semibold">Saved as chart {state.chartId}. It is listed under “Your charts”, and Plant health now checks it.</p>}
      {state.status === 'error' && <p role="alert" className="m-0 mt-2 font-semibold text-bad">Not saved: {state.text}{state.chartId ? ` (chart ${state.chartId} was saved but its limits were not fixed)` : ''}</p>}
    </div>
  );
}
