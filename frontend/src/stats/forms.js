// Cards that are worked out from values the USER TYPES (backend calculators), not from the readings. Every box starts empty: nothing is filled in or made up.
// An optional box left empty is not sent, so the backend uses its own standard value, which the hint states. Nothing is calculated here.
// Bring in the helpers that write numbers and words as readable text.
import { dot, num, words } from '../lib/format.js';
// Bring in the helpers that build form fields and results.
import { f, opt, choose, value } from './formParts.js';
// Bring in the forms that read stored data.
import { DATA_FORMS } from './dataForms.js';

// The optional field for the limit width L.
const LIMIT_WIDTH = opt('L', 'Limit width L', 'number', 'Empty: 3');
// The field for the shift to detect.
const SHIFT = f('shift_sigma', 'Shift to detect (in standard deviations)');
// The two risk fields of a sampling plan.
const RISKS = [f('alpha', 'Risk of rejecting a good lot (0 to 1)'), f('beta', 'Risk of accepting a bad lot (0 to 1)')];
// The fields of a variables sampling plan.
const SAMPLING = [f('p1', 'Good quality level: fraction defective (0 to 1)'), f('alpha', 'Risk of rejecting it (0 to 1)'), f('p2', 'Bad quality level: fraction defective (0 to 1)'), f('beta', 'Risk of accepting it (0 to 1)')];
// Start the fields shared by the run length forms.
const ARL_FIELDS = [
  // The choice of chart type.
  choose('chart_family', 'Chart type', [['shewhart', 'Individuals (Shewhart)'], ['xbar', 'X-bar'], ['ewma', 'EWMA'], ['cusum', 'CUSUM']]),
  // The optional fields for group size, limit width, lambda, k and h.
  opt('n', 'Group size', 'int', 'Empty: 1'), LIMIT_WIDTH, opt('lambda', 'EWMA λ', 'number', 'Needed for EWMA'), opt('k', 'CUSUM k', 'number', 'Needed for CUSUM'), opt('h', 'CUSUM h', 'number', 'Needed for CUSUM'),
];

// Helper that picks the average run length from an answer.
const arlPick = (d) => value(num(d.arl), dot('Points until a signal, on average', d.sdrl === null || d.sdrl === undefined ? null : `spread ${num(d.sdrl)}`));
// Helper that builds a request with a path and a body.
const post = (path, body) => ({ path, body });
// Helper that builds a request for a calculator.
const calc = (name, v) => post(`/api/v1/calculators/${name}`, v);

// Start the table of calculator forms.
const CALCULATORS = {
  // Form for the average run length in control.
  'Average run length in control': { fields: ARL_FIELDS, request: (v) => calc('arl', v), pick: arlPick },
  // Form for the average run length after a shift.
  'Average run length after a shift': { fields: [...ARL_FIELDS, f('shift', 'Shift (in standard deviations)')], request: (v) => calc('arl', v), pick: arlPick },
  // Form for the chance that an X-bar chart detects a shift.
  'Chance an X-bar chart detects a shift': { fields: [f('n', 'Group size', 'int'), SHIFT, LIMIT_WIDTH], request: (v) => calc('xbar-power', v),
    // Pick the chance and the average number of groups.
    pick: (d) => value(num(d.power), dot('Chance (0 to 1) on each group', d.arl1 === null ? null : `${num(d.arl1)} groups on average`)) },
  // Form for the average time to signal.
  'Average time to signal': { fields: [f('arl', 'Average run length'), f('interval', 'Seconds between groups')], request: (v) => calc('ats', v),
    // Pick the time.
    pick: (d) => value(d.ats_human, d.ats_seconds === null ? undefined : `${num(d.ats_seconds)} seconds · clock time`) },
  // Form for the sample size needed to detect a shift.
  'Sample size to detect a shift': { fields: [SHIFT, opt('power', 'Wanted chance of detection (0 to 1)', 'number', 'Empty: 0.5'), LIMIT_WIDTH], request: (v) => calc('subgroup-size', v),
    // Pick the group size needed.
    pick: (d) => value(num(d.n_required), dot('Group size needed', d.achieved_power === null ? null : `chance ${num(d.achieved_power)}`, d.recommendation)) },
  // Form for the combined false-alarm rate of several rules.
  'Combined false-alarm rate of several rules': {
    // Its fields.
    fields: [f('rules', 'Rules, separated by commas', 'text', { hint: 'A7, N1, N2, N5, N6, WE1, WE2, WE3, WE4, WG10, WG22, WG41' }), opt('shift', 'Shift (in standard deviations)', 'number', 'Empty: 0 (in control)')],
    // Build its request.
    request: (v) => ({ path: '/api/v1/rule-sets/arl', query: v }),
    // Pick the result.
    pick: (d) => value(num(d.false_alarms_per_1000_points), dot(d.shift ? 'Signals per 1000 points' : 'False alarms per 1000 points', `run length ${num(d.arl)}`, 'assumes independent normal data')) },
  // Form for AOQ, AOQL and ATI.
  'AOQ, AOQL, ATI': {
    // Its fields.
    fields: [f('lot_size', 'Lot size', 'int'), f('n', 'Sample size', 'int'), f('c', 'Accept with at most this many defectives', 'int'), opt('p', 'Incoming fraction defective (0 to 1)', 'number', 'Empty: only AOQL')],
    // Build its request.
    request: (v) => post('/api/v1/sampling/aoq', v),
    // Pick the result.
    pick: (d) => value(num(d.aoql), dot('AOQL', num(d.aoq) === null ? null : `AOQ ${num(d.aoq)}`, num(d.ati) === null ? null : `ATI ${num(d.ati)}`, d.note)) },
  // Form for the variables sampling plan.
  'Variables sampling plan': { fields: SAMPLING, request: (v) => post('/api/v1/sampling/variables/design', v),
    // Pick the sample size and the constant k.
    pick: (d) => value(num(d.n) === null ? null : `n = ${num(d.n)}`, `k = ${num(d.k)}`) },
  // Form for sequential sampling.
  'Sequential sampling (SPRT)': { fields: [f('p0', 'Good quality level: fraction defective (0 to 1)'), f('p1', 'Bad quality level: fraction defective (0 to 1)'), ...RISKS],
    // Build its request.
    request: (v) => post('/api/v1/sampling/sprt/design', v),
    // Pick the result.
    pick: (d) => value(num(d.min_items_to_accept), dot('Fewest items to accept', `fewest defectives to reject ${num(d.min_defectives_to_reject)}`)) },
  // Form for Weibull reliability.
  'Weibull reliability': { fields: [f('failures', 'Times to failure, separated by commas', 'numbers'), opt('suspensions', 'Times of units that had not failed', 'numbers', 'Empty: none')],
    // Build its request.
    request: (v) => post('/api/v1/reliability/weibull/fit', v),
    // Pick the result.
    pick: (d) => value(num(d.beta) === null ? null : `β ${num(d.beta)}`, dot(`η ${num(d.eta)}`, `mean life ${num(d.mttf)}`, `B10 ${num(d.b10)}`)) },
  // Form for OEE.
  OEE: { fields: [f('planned_min', 'Planned minutes'), f('run_min', 'Running minutes'), f('total_count', 'Parts made'), f('good_count', 'Good parts'), f('ideal_cycle_min', 'Ideal minutes per part')],
    // Build its request.
    request: (v) => calc('oee', { rows: [{ key: 'typed', ...v }] }),
    // Pick the result.
    pick: (d) => value(num(d.totals?.oee), dot('Share of 1', `availability ${num(d.totals?.availability)}`, `performance ${num(d.totals?.performance)}`, `quality ${num(d.totals?.quality)}`)) },
  // Form for the cost of poor quality.
  'Cost of poor quality': {
    // Its fields.
    fields: [f('period', 'Period (for example a month)', 'text'), opt('prevention', 'Prevention cost'), opt('appraisal', 'Appraisal cost'), opt('internal_failure', 'Internal failure cost'), opt('external_failure', 'External failure cost'), opt('currency', 'Currency', 'text', 'Empty: USD')],
    // Build its request.
    request: ({ period, currency, ...costs }) => calc('copq', { entries: Object.entries(costs).map(([category, amount]) => ({ period, category, amount, ...(currency ? { currency } : {}) })) }),
    // Pick the result.
    pick: (d) => { const r = d.rows?.[0]; return r ? value(num(r.copq), dot(`Failure costs, ${d.currency}`, `all quality costs ${num(r.coq)}`)) : null; } },
  // Form for the response surface model.
  'Response surface model': { fields: [f('x', 'Factor settings in coded units: one run per line, values separated by commas', 'matrix'), f('y', 'Result of each run, separated by commas', 'numbers')],
    // Build its request.
    request: (v) => post('/api/v1/doe/rsm', v),
    // Pick the result.
    pick: (d) => value(num(d.predicted_at_stationary), dot('Predicted at the turning point', d.nature ? words(d.nature) : null, `R² ${num(d.r_squared)}`, d.note)) },
  // Form for the Taguchi signal-to-noise ratio.
  'Taguchi signal-to-noise ratio': {
    // Its fields, with the choice of goal.
    fields: [choose('type', 'Goal', [['larger', 'Larger is better'], ['smaller', 'Smaller is better'], ['nominal', 'Nominal is best'], ['nominal_target', 'Nominal, with a target']]),
      // More fields.
      f('levels', 'Factor levels: one run per line', 'matrix'), f('responses', 'Results: one run per line', 'matrix'), opt('target', 'Target', 'number', 'Needed for “with a target”')],
    // Build its request.
    request: (v) => post('/api/v1/doe/signal-to-noise', v),
    // Pick the result.
    pick: (d) => value((d.runs || []).map((r) => num(r.sn_db) ?? '—').join(' · ') || null, dot('S/N in dB, run by run', d.best_levels ? `best levels: ${Object.entries(d.best_levels).map(([k, x]) => `${k} = ${x}`).join(', ')}` : null)) },
  // Form for the Taguchi loss function.
  'Taguchi loss function': { fields: [f('y', 'Measured value'), f('target', 'Target'), f('limit', 'Specification limit'), f('cost_at_limit', 'Cost of a unit at that limit')],
    // Build its request and pick the result.
    request: (v) => calc('taguchi-loss', v), pick: (d) => value(num(d.loss), dot('Loss for one unit', `k = ${num(d.k)}`)) },
  // Form for measurement uncertainty.
  'Measurement uncertainty': {
    // Its fields.
    fields: [f('sources', 'One source per line: name, A or B, value, distribution (standard, rectangular, triangular or normal)', 'sources'), opt('tolerance', 'Tolerance'), opt('coverage_factor', 'Coverage factor', 'number', 'Empty: the backend’s own')],
    // Build its request.
    request: (v) => calc('uncertainty', v),
    // Pick the result.
    pick: (d) => value(num(d.u_expanded), dot('Expanded uncertainty', `combined ${num(d.u_combined)}`, `k = ${num(d.k)}`, ...(d.warnings || []).map(words))) },
  // Form for power and sample size.
  'Power and sample size': {
    // Its fields.
    fields: [f('sigma', 'Standard deviation'), f('delta', 'Difference to detect'), choose('design', 'Design', [['two_sample', 'Two groups'], ['one_sample', 'One group'], ['paired', 'Paired']], false, 'Empty: two groups'),
      // More fields.
      opt('alpha', 'Significance level', 'number', 'Empty: 0.05'), opt('power', 'Wanted power', 'number', 'Empty: 0.8')],
    // Build its request.
    request: (v) => calc('sample-size', v),
    // Pick the result.
    pick: (d) => value(num(d.n_per_group_exact ?? d.n_per_group_normal), dot('Readings needed per group', `total ${num(d.total_n)}`, d.note)) },
};

// Export FORMS, which joins calculators and data forms.
export const FORMS = { ...CALCULATORS, ...DATA_FORMS };
// Export the text that says a value was typed by the person.
export const SOURCE_TYPED = 'From the values you typed';

// Helper that turns a text into a number, or NaN if it is not a number.
const asNumber = (text) => { const t = String(text).trim(); const x = Number(t); return t !== '' && Number.isFinite(x) ? x : NaN; };
// Helper that turns a text of numbers into a list.
const list = (text) => String(text).split(/[,;\s]+/).filter(Boolean).map(asNumber);

/** What was typed, turned into the values of a request: {values} or {problem}. Empty optional boxes are left out. */
// Export readForm, which reads and checks the typed values of a form.
export function readForm(form, typed) {
  // Make a place for the values.
  const values = {};
  // Go through each field of the form.
  for (const field of form.fields) {
    // Take the typed text of the field.
    const text = String(typed[field.name] ?? '').trim();
    // If the field is empty, handle it.
    if (!text) {
      // If it is needed, return a message asking for it.
      if (field.required) return { problem: `Enter: ${field.label}.` };
      // Otherwise skip the field.
      continue;
    }
    // Start with the text as the value.
    let v = text;
    // If the field is a number, handle it.
    if (field.type === 'number' || field.type === 'int') {
      // Turn the text into a number.
      v = asNumber(text);
      // If it is not a number, return a message.
      if (Number.isNaN(v) || (field.type === 'int' && !Number.isInteger(v))) return { problem: `${field.label}: enter ${field.type === 'int' ? 'a whole number' : 'a number'}.` };
    // If the field is a list of numbers, handle it.
    } else if (field.type === 'numbers') {
      // Turn the text into a list.
      v = list(text);
      // If any is not a number, return a message.
      if (v.some(Number.isNaN)) return { problem: `${field.label}: numbers only.` };
    // If the field is a table of numbers, handle it.
    } else if (field.type === 'matrix') {
      // Turn each line into a list of numbers.
      v = text.split('\n').filter((line) => line.trim()).map(list);
      // If any is not a number, return a message.
      if (v.some((row) => row.some(Number.isNaN))) return { problem: `${field.label}: numbers only.` };
    // If the field is a list of parameters, handle it.
    } else if (field.type === 'params') {
      // Turn the text into numbers.
      v = text.split(',').map(Number);
      // If any is not a whole number, return a message.
      if (!v.length || v.some((x) => !Number.isInteger(x))) return { problem: `${field.label}: choose from the list.` };
    // If the field is gauge readings, handle it.
    } else if (field.type === 'readings') {
      // Start an empty list.
      v = [];
      // Go through each line.
      for (const line of text.split('\n').filter((l) => l.trim())) {
        // Cut the line into its cells.
        const cells = line.split(',').map((c) => c.trim());
        // Take the part, operator, trial, value and reference.
        const [part, operator, trial, amount, reference = ''] = cells;
        // Build the row with numbers.
        const row = [asNumber(part ?? ''), operator, asNumber(trial ?? ''), asNumber(amount ?? ''), reference === '' ? null : asNumber(reference)];
        // If the line is wrong, check it.
        if (cells.length < 4 || cells.length > 5 || !operator || !Number.isInteger(row[0]) || !Number.isInteger(row[2]) || Number.isNaN(row[3]) || Number.isNaN(row[4])) {
          // Return a message that shows the wrong line.
          return { problem: `Check this line: “${line}”. Write: part number, operator, trial number, value, reference (if any).` };
        }
        // Add the row to the list.
        v.push(row);
      }
    // If the field is inspection counts, handle it.
    } else if (field.type === 'counts') {
      // Start an empty list.
      v = [];
      // Go through each line.
      for (const line of text.split('\n').filter((l) => l.trim())) {
        // Cut the line into its cells.
        const cells = line.split(',').map((c) => c.trim());
        // Turn each cell into a number or null.
        const numbers = cells.map((c) => (c === '' ? null : asNumber(c)));
        // If the line is wrong, return a message.
        if (cells.length < 3 || cells.length > 4 || numbers.some((x) => Number.isNaN(x)) || numbers[0] === null) return { problem: `Check this line: “${line}”. Write: items checked, bad items, defects, chances per item.` };
        // Take the counts out of the line.
        const [sample_size, defectives, defects, opportunities = null] = numbers;
        // Add the record to the list.
        v.push({ sample_size, ...(defectives === null ? {} : { defectives }), ...(defects === null ? {} : { defects }), ...(opportunities === null ? {} : { opportunities }) });
      }
    // If the field is machine stops, handle it.
    } else if (field.type === 'events') {
      // Start an empty list.
      v = [];
      // Helper that turns a typed date into the format of the backend.
      const when = (t) => { const m = /^(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2})(:\d{2})?Z?$/.exec(t); return m ? `${m[1]}T${m[2]}${m[3] ?? ':00'}Z` : null; };
      // Go through each line.
      for (const line of text.split('\n').filter((l) => l.trim())) {
        // Take the type, start and end.
        const [kind, start, end = '', ...rest] = line.split(',').map((c) => c.trim());
        // If the line is wrong, return a message.
        if (!kind || !when(start ?? '') || (end && !when(end)) || rest.length) return { problem: `Check this line: “${line}”. Write: type, start, end as YYYY-MM-DD HH:MM.` };
        // Add the stop to the list.
        v.push({ event_type: kind, started_at: when(start), ...(end ? { ended_at: when(end) } : {}) });
      }
    // If the field is limits of parameters, handle it.
    } else if (field.type === 'paramlimits') {
      // Start an empty list.
      v = [];
      // Go through each line.
      for (const line of text.split('\n').filter((l) => l.trim())) {
        // Cut the line into its cells.
        const cells = line.split(',').map((c) => c.trim());
        // Take the parameter, lower and upper limits.
        const [id, lsl, usl] = [asNumber(cells[0] ?? ''), cells[1] ? asNumber(cells[1]) : null, cells[2] ? asNumber(cells[2]) : null];
        // If the line is wrong, return a message.
        if (cells.length !== 3 || !Number.isInteger(id) || Number.isNaN(lsl) || Number.isNaN(usl)) return { problem: `Check this line: “${line}”. Write: parameter, lower limit, upper limit.` };
        // Add the limits to the list.
        v.push({ param_id: id, ...(lsl === null ? {} : { lsl }), ...(usl === null ? {} : { usl }) });
      }
    // If the field is uncertainty sources, handle it.
    } else if (field.type === 'sources') {
      // Start an empty list.
      v = [];
      // Go through each line.
      for (const line of text.split('\n').filter((l) => l.trim())) {
        // Take the name, type, value and distribution.
        const [source, type, amount, distribution, ...rest] = line.split(',').map((s) => s.trim());
        // If the line is wrong, return a message.
        if (!source || !['A', 'B'].includes((type || '').toUpperCase()) || Number.isNaN(asNumber(amount ?? '')) || rest.length) return { problem: `Check this line: “${line}”. Write: name, A or B, value, distribution.` };
        // Add the source to the list.
        v.push({ source, type: type.toUpperCase(), value: asNumber(amount), ...(distribution ? { distribution: distribution.toLowerCase() } : {}) });
      }
    }
    // Keep the value of the field.
    values[field.name] = v;
  }
  // Check that each start date is not after its end date.
  for (const field of form.fields) {                                  // a time range must run forwards
    // Find the name of the end field.
    const end = field.name.replace(/from$/, 'to');
    // If a start is after its end, return a message.
    if (field.type === 'time' && field.name.endsWith('from') && values[field.name] && values[end] && values[field.name] > values[end]) return { problem: `${field.label} must not be after its end.` };
  }
  // Return the values.
  return { values };
}
