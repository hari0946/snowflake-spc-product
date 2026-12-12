// Turns the backend's read-only answers about the readings into the drawings of the design. Nothing is calculated here: every number drawn is in the answer.
import { num } from './words.js';
import { dot, words } from '../lib/format.js';

const given = (v) => v !== null && v !== undefined;

function histogram(d, withCurve) {
  if (!d.bins?.length) return null;
  const edges = [...d.bins.map((b) => b.lo), d.bins[d.bins.length - 1].hi];
  const curve = withCurve && d.curve ? d.curve.x.map((x, i) => [x, d.curve.y_overall[i]]).filter(([x]) => x >= edges[0] && x <= edges[edges.length - 1]) : null;
  if (withCurve && !curve?.length) return null;
  return {
    kind: 'hist', t: '', edges, counts: d.bins.map((b) => b.count), ...(curve ? { curve } : {}),
    tiles: withCurve ? [['Average', num(d.mean)], ['Overall standard deviation', given(d.sigma_overall) ? num(d.sigma_overall) : '—']]
      : [['Readings', String(d.n)], ['Number of bars', String(d.bins.length)], ['Bar width', num(d.bin_width)]],
    table: { head: ['Bar', 'From and to', 'Readings'], rows: d.bins.map((b, i) => [String(i + 1), `${num(b.lo)} to ${num(b.hi)}`, String(b.count)]), bad: [] },
  };
}

function boxPlot(d) {
  const g = d.groups?.[0];
  if (!g || g.points_only) return null;
  const outs = g.outliers.map((o) => o.value);
  return {
    kind: 'box', t: '', q: [g.q1, g.median, g.q3], wh: [g.whisker_low, g.whisker_high], fence: [g.lower_fence, g.upper_fence].filter(given), outs,
    tiles: [['Q1', num(g.q1)], ['Median', num(g.median)], ['Q3', num(g.q3)], ['Outliers', String(g.n_outliers_total)]],
    table: { head: ['Outlier', 'Value'], rows: outs.map((v, i) => [String(i + 1), num(v)]), bad: outs.map((_, i) => i) },
  };
}

function probabilityPlot(d) {
  if (!d.points?.length) return null;
  return {
    kind: 'xy', t: '', xs: d.points.map((p) => p.q), ys: d.points.map((p) => p.value), line: [d.intercept, d.slope], xlab: 'Normal position', ylab: 'Reading',
    tips: d.points.map((p) => `Reading ${num(p.value)}, normal position ${num(p.q)}`),
    tiles: [['Readings', String(d.n)], ['Slope', num(d.slope)], ['Intercept', num(d.intercept)], ['r', num(d.r)]],
    table: { head: ['Order', 'Normal position', 'Reading'], rows: d.points.map((p, i) => [String(i + 1), num(p.q), num(p.value)]), bad: [] },
  };
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
function runChart(d) {
  if (!d.points?.length) return null;
  const two = (n) => String(n).padStart(2, '0');
  const when = d.points.map((p) => new Date(p.t));
  const n = d.points.length;
  return {
    t: '', y: d.points.map((p) => p.value), lines: [{ n: 'Median', k: 'cl', v: d.points.map(() => d.median) }], red: [], warn: [],
    at: when.map((t) => [`${two(t.getUTCDate())} ${MONTHS[t.getUTCMonth()]}`, `${two(t.getUTCHours())}:${two(t.getUTCMinutes())}`]),
    stamps: when.map((t) => `${two(t.getUTCDate())} ${MONTHS[t.getUTCMonth()]} ${t.getUTCFullYear()}, ${two(t.getUTCHours())}:${two(t.getUTCMinutes())} UTC`),
    state: d.points.map((p) => [p.side > 0 ? 'Above the median' : p.side < 0 ? 'Below the median' : 'On the median', false]),
    tileList: [['Median', num(d.median), false], ['Runs', String(d.runs), false], ['Expected runs', num(d.expected_runs), false]],
    verdict: dot(d.verdict ? `Backend verdict: ${words(d.verdict)}` : d.verdict_reason, 'A run chart has no control limits.'),
  };
}

const MONTHS_PC = MONTHS;
function stampsOf(points) {
  const when = points.map((p) => new Date(p.t));
  const two = (n) => String(n).padStart(2, '0');
  return {
    at: when.map((t) => [`${two(t.getUTCDate())} ${MONTHS_PC[t.getUTCMonth()]}`, `${two(t.getUTCHours())}:${two(t.getUTCMinutes())}`]),
    stamps: when.map((t) => `${two(t.getUTCDate())} ${MONTHS_PC[t.getUTCMonth()]} ${t.getUTCFullYear()}, ${two(t.getUTCHours())}:${two(t.getUTCMinutes())} UTC`),
  };
}

const COLOUR = { green: 'g', yellow: 'y', red: 'r' };
function preControl(d) {
  if (!d.points?.length) return null;
  const same = (v) => d.points.map(() => (given(v) ? v : null));
  const lines = [['LSL', 'spec', d.lsl], ['USL', 'spec', d.usl], ['Pre-control line', 'lim', d.pc_low], ['Pre-control line', 'lim', d.pc_high]].filter(([, , v]) => given(v)).map(([n, k, v]) => ({ n, k, v: same(v) }));
  const last = d.decisions?.[d.decisions.length - 1];
  return {
    t: '', y: d.points.map((p) => p.value), lines, cols: d.points.map((p) => COLOUR[p.colour]), red: d.points.flatMap((p, i) => (p.colour === 'red' ? [i] : [])), warn: [],
    ...stampsOf(d.points),
    state: d.points.map((p) => [`${words(p.colour)}${p.side ? ` (${p.side})` : ''}`, p.colour === 'red']),
    tileList: [['LSL', given(d.lsl) ? num(d.lsl) : '—', false], ['USL', given(d.usl) ? num(d.usl) : '—', false], ['Readings', String(d.points.length), false],
      ['Last decision', last ? words(last.decision) : 'none', false]],
    verdict: `${d.label ? `${words(d.label)}. ` : ''}Colours come from the specification limits, not from control limits.`,
  };
}

function ocCurve(d) {
  if (!d.curve?.length) return null;
  return {
    kind: 'xy', t: '', curveonly: true, ymax: 1, dp: 2, xs: d.curve.map((q) => q.p), ys: d.curve.map((q) => q.pa),       // pa is a share from 0 to 1: the axis runs 0 to 1 too xlab: 'Share defective in the lot', ylab: 'Chance of accepting the lot',
    tips: d.curve.map((q) => `Share defective ${num(q.p)}, chance of accepting ${num(q.pa)}`),
    tiles: [['Accepted 95 % of the time at', num(d.p_at_95)], ['Accepted 50 % of the time at', num(d.p_at_50)], ['Accepted 10 % of the time at', num(d.p_at_10)], ['Model', words(d.model)]],
    table: { head: ['Share defective', 'Chance of accepting'], rows: d.curve.map((q) => [num(q.p), num(q.pa)]), bad: [] },
    verdict: d.note ?? 'Drawn from the sampling plan numbers in the boxes above (n and c). Nothing is saved.',
  };
}

function pareto(d) {
  if (d.empty || !d.rows?.length) return null;
  return {
    kind: 'pareto', t: '', cats: d.rows.map((r) => [r.category, r.value]), vital: d.vital_few.length, cum: d.rows.map((r) => r.cum_pct),
    tips: d.rows.map((r) => `${r.category}: ${r.value} defects, ${num(r.pct)} % of all, running total ${num(r.cum_pct)} %`),
    tiles: [['All defects', num(d.total)], ['Few causes that give most of it', String(d.vital_few.length)], ['Biggest cause', d.rows[0].category], ['Its share', `${num(d.rows[0].pct)} %`]],
    table: { head: ['Defect class', 'Defects', 'Share (%)', 'Running total (%)'], rows: d.rows.map((r) => [r.category, String(r.value), num(r.pct), num(r.cum_pct)]), bad: d.rows.flatMap((r, i) => (i < d.vital_few.length ? [i] : [])) },
    verdict: d.message ?? 'Fix the tall bars on the left first. Counts are the defect counts saved for each inspection in the time range.',
  };
}

function gaugeStability(d) {
  if (!d.points?.length) return null;
  const same = (v) => d.points.map(() => (given(v) ? v : null));
  const state = d.points.map((p) => (p.signals.length ? [`Signal: ${p.signals.map(words).join(', ')}`, true] : [d.limits.is_trial ? 'Trial limits: no signal listed' : 'No signal', false]));
  const { at, stamps } = stampsOf(d.times.map((t) => ({ t })));
  return {
    t: '', y: d.points.map((p) => p.value), at, stamps, state, warn: [], red: state.flatMap(([, bad], i) => (bad ? [i] : [])),
    lines: [{ n: 'UCL', k: 'lim', v: same(d.limits.ucl) }, { n: 'CL', k: 'cl', v: same(d.limits.cl) }, { n: 'LCL', k: 'lim', v: same(d.limits.lcl) }],
    tileList: [['Status', d.wide ? 'Not judged' : words(d.status), !d.wide && d.status !== 'stable'], ['Reference value', given(d.reference) ? num(d.reference) : '—', false],
      ['Bias estimate', given(d.bias_estimate) ? num(d.bias_estimate) : '—', false], ['Drift test p-value', given(d.drift?.mann_kendall_p) ? num(d.drift.mann_kendall_p) : '—', false]],
    ...(d.wide ? { suffix: ' · wide limits (drifting data)' } : {}),
    verdict: d.wide ? 'WIDE LIMITS: the centre line ± 3 standard deviations of all these readings. This is NOT a gauge check: a gauge check needs repeated readings of one reference sample. No bias is shown.' : `The readings are treated as repeated readings of one master part. ${d.limits.is_trial ? 'Fewer than 20 readings: the limits are trial limits. ' : ''}${
      given(d.reference) ? 'The reference value is the target of the measurement.' : 'The measurement has no target, so no bias is shown.'}`,
  };
}

const BUILD = { pareto, gaugeStability, preControl, ocCurve, histogram: (d) => histogram(d, false), normalCurve: (d) => histogram(d, true), boxPlot, probabilityPlot, runChart };

/** {panel, note} or null when the answer holds nothing to draw. */
export function shapePanel(shape, data) {
  const panel = BUILD[shape](data);
  if (!panel) return null;
  return { panel, note: panel.verdict ?? 'Drawn from the selected readings. Nothing is saved.' };
}
