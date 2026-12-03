// Cards that are worked out from values the USER TYPES (backend calculators), not from the readings. Every box starts empty: nothing is filled in or made up.
// An optional box left empty is not sent, so the backend uses its own standard value, which the hint states. Nothing is calculated here.
import { dot, num, words } from '../lib/format.js';
import { f, opt, choose, value } from './formParts.js';
import { DATA_FORMS } from './dataForms.js';

const LIMIT_WIDTH = opt('L', 'Limit width L', 'number', 'Empty: 3');
const SHIFT = f('shift_sigma', 'Shift to detect (in standard deviations)');
const RISKS = [f('alpha', 'Risk of rejecting a good lot (0 to 1)'), f('beta', 'Risk of accepting a bad lot (0 to 1)')];
const SAMPLING = [f('p1', 'Good quality level: fraction defective (0 to 1)'), f('alpha', 'Risk of rejecting it (0 to 1)'), f('p2', 'Bad quality level: fraction defective (0 to 1)'), f('beta', 'Risk of accepting it (0 to 1)')];
const ARL_FIELDS = [
  choose('chart_family', 'Chart type', [['shewhart', 'Individuals (Shewhart)'], ['xbar', 'X-bar'], ['ewma', 'EWMA'], ['cusum', 'CUSUM']]),
  opt('n', 'Group size', 'int', 'Empty: 1'), LIMIT_WIDTH, opt('lambda', 'EWMA λ', 'number', 'Needed for EWMA'), opt('k', 'CUSUM k', 'number', 'Needed for CUSUM'), opt('h', 'CUSUM h', 'number', 'Needed for CUSUM'),
];

const arlPick = (d) => value(num(d.arl), dot('Points until a signal, on average', d.sdrl === null || d.sdrl === undefined ? null : `spread ${num(d.sdrl)}`));
const post = (path, body) => ({ path, body });
const calc = (name, v) => post(`/api/v1/calculators/${name}`, v);

const CALCULATORS = {
  'Average run length in control': { fields: ARL_FIELDS, request: (v) => calc('arl', v), pick: arlPick },
  'Average run length after a shift': { fields: [...ARL_FIELDS, f('shift', 'Shift (in standard deviations)')], request: (v) => calc('arl', v), pick: arlPick },
  'Chance an X-bar chart detects a shift': { fields: [f('n', 'Group size', 'int'), SHIFT, LIMIT_WIDTH], request: (v) => calc('xbar-power', v),
    pick: (d) => value(num(d.power), dot('Chance (0 to 1) on each group', d.arl1 === null ? null : `${num(d.arl1)} groups on average`)) },
  'Average time to signal': { fields: [f('arl', 'Average run length'), f('interval', 'Seconds between groups')], request: (v) => calc('ats', v),
    pick: (d) => value(d.ats_human, d.ats_seconds === null ? undefined : `${num(d.ats_seconds)} seconds · clock time`) },
  'Sample size to detect a shift': { fields: [SHIFT, opt('power', 'Wanted chance of detection (0 to 1)', 'number', 'Empty: 0.5'), LIMIT_WIDTH], request: (v) => calc('subgroup-size', v),
    pick: (d) => value(num(d.n_required), dot('Group size needed', d.achieved_power === null ? null : `chance ${num(d.achieved_power)}`, d.recommendation)) },
  'Combined false-alarm rate of several rules': {
    fields: [f('rules', 'Rules, separated by commas', 'text', { hint: 'A7, N1, N2, N5, N6, WE1, WE2, WE3, WE4, WG10, WG22, WG41' }), opt('shift', 'Shift (in standard deviations)', 'number', 'Empty: 0 (in control)')],
    request: (v) => ({ path: '/api/v1/rule-sets/arl', query: v }),
    pick: (d) => value(num(d.false_alarms_per_1000_points), dot(d.shift ? 'Signals per 1000 points' : 'False alarms per 1000 points', `run length ${num(d.arl)}`, 'assumes independent normal data')) },
  'AOQ, AOQL, ATI': {
    fields: [f('lot_size', 'Lot size', 'int'), f('n', 'Sample size', 'int'), f('c', 'Accept with at most this many defectives', 'int'), opt('p', 'Incoming fraction defective (0 to 1)', 'number', 'Empty: only AOQL')],
    request: (v) => post('/api/v1/sampling/aoq', v),
    pick: (d) => value(num(d.aoql), dot('AOQL', num(d.aoq) === null ? null : `AOQ ${num(d.aoq)}`, num(d.ati) === null ? null : `ATI ${num(d.ati)}`, d.note)) },
  'Variables sampling plan': { fields: SAMPLING, request: (v) => post('/api/v1/sampling/variables/design', v),
    pick: (d) => value(num(d.n) === null ? null : `n = ${num(d.n)}`, `k = ${num(d.k)}`) },
  'Sequential sampling (SPRT)': { fields: [f('p0', 'Good quality level: fraction defective (0 to 1)'), f('p1', 'Bad quality level: fraction defective (0 to 1)'), ...RISKS],
    request: (v) => post('/api/v1/sampling/sprt/design', v),
    pick: (d) => value(num(d.min_items_to_accept), dot('Fewest items to accept', `fewest defectives to reject ${num(d.min_defectives_to_reject)}`)) },
  'Weibull reliability': { fields: [f('failures', 'Times to failure, separated by commas', 'numbers'), opt('suspensions', 'Times of units that had not failed', 'numbers', 'Empty: none')],
    request: (v) => post('/api/v1/reliability/weibull/fit', v),
    pick: (d) => value(num(d.beta) === null ? null : `β ${num(d.beta)}`, dot(`η ${num(d.eta)}`, `mean life ${num(d.mttf)}`, `B10 ${num(d.b10)}`)) },
  OEE: { fields: [f('planned_min', 'Planned minutes'), f('run_min', 'Running minutes'), f('total_count', 'Parts made'), f('good_count', 'Good parts'), f('ideal_cycle_min', 'Ideal minutes per part')],
    request: (v) => calc('oee', { rows: [{ key: 'typed', ...v }] }),
    pick: (d) => value(num(d.totals?.oee), dot('Share of 1', `availability ${num(d.totals?.availability)}`, `performance ${num(d.totals?.performance)}`, `quality ${num(d.totals?.quality)}`)) },
  'Cost of poor quality': {
    fields: [f('period', 'Period (for example a month)', 'text'), opt('prevention', 'Prevention cost'), opt('appraisal', 'Appraisal cost'), opt('internal_failure', 'Internal failure cost'), opt('external_failure', 'External failure cost'), opt('currency', 'Currency', 'text', 'Empty: USD')],
    request: ({ period, currency, ...costs }) => calc('copq', { entries: Object.entries(costs).map(([category, amount]) => ({ period, category, amount, ...(currency ? { currency } : {}) })) }),
    pick: (d) => { const r = d.rows?.[0]; return r ? value(num(r.copq), dot(`Failure costs, ${d.currency}`, `all quality costs ${num(r.coq)}`)) : null; } },
  'Response surface model': { fields: [f('x', 'Factor settings in coded units: one run per line, values separated by commas', 'matrix'), f('y', 'Result of each run, separated by commas', 'numbers')],
    request: (v) => post('/api/v1/doe/rsm', v),
    pick: (d) => value(num(d.predicted_at_stationary), dot('Predicted at the turning point', d.nature ? words(d.nature) : null, `R² ${num(d.r_squared)}`, d.note)) },
  'Taguchi signal-to-noise ratio': {
    fields: [choose('type', 'Goal', [['larger', 'Larger is better'], ['smaller', 'Smaller is better'], ['nominal', 'Nominal is best'], ['nominal_target', 'Nominal, with a target']]),
      f('levels', 'Factor levels: one run per line', 'matrix'), f('responses', 'Results: one run per line', 'matrix'), opt('target', 'Target', 'number', 'Needed for “with a target”')],
    request: (v) => post('/api/v1/doe/signal-to-noise', v),
    pick: (d) => value((d.runs || []).map((r) => num(r.sn_db) ?? '—').join(' · ') || null, dot('S/N in dB, run by run', d.best_levels ? `best levels: ${Object.entries(d.best_levels).map(([k, x]) => `${k} = ${x}`).join(', ')}` : null)) },
  'Taguchi loss function': { fields: [f('y', 'Measured value'), f('target', 'Target'), f('limit', 'Specification limit'), f('cost_at_limit', 'Cost of a unit at that limit')],
    request: (v) => calc('taguchi-loss', v), pick: (d) => value(num(d.loss), dot('Loss for one unit', `k = ${num(d.k)}`)) },
  'Measurement uncertainty': {
    fields: [f('sources', 'One source per line: name, A or B, value, distribution (standard, rectangular, triangular or normal)', 'sources'), opt('tolerance', 'Tolerance'), opt('coverage_factor', 'Coverage factor', 'number', 'Empty: the backend’s own')],
    request: (v) => calc('uncertainty', v),
    pick: (d) => value(num(d.u_expanded), dot('Expanded uncertainty', `combined ${num(d.u_combined)}`, `k = ${num(d.k)}`, ...(d.warnings || []).map(words))) },
  'Power and sample size': {
    fields: [f('sigma', 'Standard deviation'), f('delta', 'Difference to detect'), choose('design', 'Design', [['two_sample', 'Two groups'], ['one_sample', 'One group'], ['paired', 'Paired']], false, 'Empty: two groups'),
      opt('alpha', 'Significance level', 'number', 'Empty: 0.05'), opt('power', 'Wanted power', 'number', 'Empty: 0.8')],
    request: (v) => calc('sample-size', v),
    pick: (d) => value(num(d.n_per_group_exact ?? d.n_per_group_normal), dot('Readings needed per group', `total ${num(d.total_n)}`, d.note)) },
};

export const FORMS = { ...CALCULATORS, ...DATA_FORMS };
export const SOURCE_TYPED = 'From the values you typed';

const asNumber = (text) => { const t = String(text).trim(); const x = Number(t); return t !== '' && Number.isFinite(x) ? x : NaN; };
const list = (text) => String(text).split(/[,;\s]+/).filter(Boolean).map(asNumber);

/** What was typed, turned into the values of a request: {values} or {problem}. Empty optional boxes are left out. */
export function readForm(form, typed) {
  const values = {};
  for (const field of form.fields) {
    const text = String(typed[field.name] ?? '').trim();
    if (!text) {
      if (field.required) return { problem: `Enter: ${field.label}.` };
      continue;
    }
    let v = text;
    if (field.type === 'number' || field.type === 'int') {
      v = asNumber(text);
      if (Number.isNaN(v) || (field.type === 'int' && !Number.isInteger(v))) return { problem: `${field.label}: enter ${field.type === 'int' ? 'a whole number' : 'a number'}.` };
    } else if (field.type === 'numbers') {
      v = list(text);
      if (v.some(Number.isNaN)) return { problem: `${field.label}: numbers only.` };
    } else if (field.type === 'matrix') {
      v = text.split('\n').filter((line) => line.trim()).map(list);
      if (v.some((row) => row.some(Number.isNaN))) return { problem: `${field.label}: numbers only.` };
    } else if (field.type === 'params') {
      v = text.split(',').map(Number);
      if (!v.length || v.some((x) => !Number.isInteger(x))) return { problem: `${field.label}: choose from the list.` };
    } else if (field.type === 'readings') {
      v = [];
      for (const line of text.split('\n').filter((l) => l.trim())) {
        const cells = line.split(',').map((c) => c.trim());
        const [part, operator, trial, amount, reference = ''] = cells;
        const row = [asNumber(part ?? ''), operator, asNumber(trial ?? ''), asNumber(amount ?? ''), reference === '' ? null : asNumber(reference)];
        if (cells.length < 4 || cells.length > 5 || !operator || !Number.isInteger(row[0]) || !Number.isInteger(row[2]) || Number.isNaN(row[3]) || Number.isNaN(row[4])) {
          return { problem: `Check this line: “${line}”. Write: part number, operator, trial number, value, reference (if any).` };
        }
        v.push(row);
      }
    } else if (field.type === 'counts') {
      v = [];
      for (const line of text.split('\n').filter((l) => l.trim())) {
        const cells = line.split(',').map((c) => c.trim());
        const numbers = cells.map((c) => (c === '' ? null : asNumber(c)));
        if (cells.length < 3 || cells.length > 4 || numbers.some((x) => Number.isNaN(x)) || numbers[0] === null) return { problem: `Check this line: “${line}”. Write: items checked, bad items, defects, chances per item.` };
        const [sample_size, defectives, defects, opportunities = null] = numbers;
        v.push({ sample_size, ...(defectives === null ? {} : { defectives }), ...(defects === null ? {} : { defects }), ...(opportunities === null ? {} : { opportunities }) });
      }
    } else if (field.type === 'events') {
      v = [];
      const when = (t) => { const m = /^(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2})(:\d{2})?Z?$/.exec(t); return m ? `${m[1]}T${m[2]}${m[3] ?? ':00'}Z` : null; };
      for (const line of text.split('\n').filter((l) => l.trim())) {
        const [kind, start, end = '', ...rest] = line.split(',').map((c) => c.trim());
        if (!kind || !when(start ?? '') || (end && !when(end)) || rest.length) return { problem: `Check this line: “${line}”. Write: type, start, end as YYYY-MM-DD HH:MM.` };
        v.push({ event_type: kind, started_at: when(start), ...(end ? { ended_at: when(end) } : {}) });
      }
    } else if (field.type === 'paramlimits') {
      v = [];
      for (const line of text.split('\n').filter((l) => l.trim())) {
        const cells = line.split(',').map((c) => c.trim());
        const [id, lsl, usl] = [asNumber(cells[0] ?? ''), cells[1] ? asNumber(cells[1]) : null, cells[2] ? asNumber(cells[2]) : null];
        if (cells.length !== 3 || !Number.isInteger(id) || Number.isNaN(lsl) || Number.isNaN(usl)) return { problem: `Check this line: “${line}”. Write: parameter, lower limit, upper limit.` };
        v.push({ param_id: id, ...(lsl === null ? {} : { lsl }), ...(usl === null ? {} : { usl }) });
      }
    } else if (field.type === 'sources') {
      v = [];
      for (const line of text.split('\n').filter((l) => l.trim())) {
        const [source, type, amount, distribution, ...rest] = line.split(',').map((s) => s.trim());
        if (!source || !['A', 'B'].includes((type || '').toUpperCase()) || Number.isNaN(asNumber(amount ?? '')) || rest.length) return { problem: `Check this line: “${line}”. Write: name, A or B, value, distribution.` };
        v.push({ source, type: type.toUpperCase(), value: asNumber(amount), ...(distribution ? { distribution: distribution.toLowerCase() } : {}) });
      }
    }
    values[field.name] = v;
  }
  for (const field of form.fields) {                                  // a time range must run forwards
    const end = field.name.replace(/from$/, 'to');
    if (field.type === 'time' && field.name.endsWith('from') && values[field.name] && values[end] && values[field.name] > values[end]) return { problem: `${field.label} must not be after its end.` };
  }
  return { values };
}
