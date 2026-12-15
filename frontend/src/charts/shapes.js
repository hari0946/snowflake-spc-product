// Turns the backend's read-only answers about the readings into the drawings of the design. Nothing is calculated here: every number drawn is in the answer.
// Bring in the helper that turns a number into readable text.
import { num } from './words.js';
// Bring in the helpers that join text with dots and turn code words into readable words.
import { dot, words } from '../lib/format.js';

// Helper that says whether a value exists (is neither null nor undefined).
const given = (v) => v !== null && v !== undefined;

// Start the function that builds a histogram drawing from the backend answer.
function histogram(d, withCurve) {
  // If there are no bars, there is nothing to draw.
  if (!d.bins?.length) return null;
  // Work out the bar edges from the start of each bar and the end of the last bar.
  const edges = [...d.bins.map((b) => b.lo), d.bins[d.bins.length - 1].hi];
  // If a normal curve is wanted, take its points that fall inside the bars.
  const curve = withCurve && d.curve ? d.curve.x.map((x, i) => [x, d.curve.y_overall[i]]).filter(([x]) => x >= edges[0] && x <= edges[edges.length - 1]) : null;
  // If a curve was wanted but it is empty, there is nothing to draw.
  if (withCurve && !curve?.length) return null;
  // Return the drawing.
  return {
    // Set the kind, the bar edges, the counts per bar and the curve if there is one.
    kind: 'hist', t: '', edges, counts: d.bins.map((b) => b.count), ...(curve ? { curve } : {}),
    // Show the average and the overall standard deviation when the curve is drawn.
    tiles: withCurve ? [['Average', num(d.mean)], ['Overall standard deviation', given(d.sigma_overall) ? num(d.sigma_overall) : '—']]
      // Otherwise show the number of readings, the number of bars and the bar width.
      : [['Readings', String(d.n)], ['Number of bars', String(d.bins.length)], ['Bar width', num(d.bin_width)]],
    // Add a table listing each bar, its range and its count.
    table: { head: ['Bar', 'From and to', 'Readings'], rows: d.bins.map((b, i) => [String(i + 1), `${num(b.lo)} to ${num(b.hi)}`, String(b.count)]), bad: [] },
  };
}

// Start the function that builds a box plot drawing.
function boxPlot(d) {
  // Take the first group of the answer.
  const g = d.groups?.[0];
  // If there is no group or it holds only points, there is nothing to draw.
  if (!g || g.points_only) return null;
  // Collect the values of the outliers.
  const outs = g.outliers.map((o) => o.value);
  // Return the drawing.
  return {
    // Set the box, the whiskers, the fences and the outliers.
    kind: 'box', t: '', q: [g.q1, g.median, g.q3], wh: [g.whisker_low, g.whisker_high], fence: [g.lower_fence, g.upper_fence].filter(given), outs,
    // Show the quartiles, the median and the number of outliers.
    tiles: [['Q1', num(g.q1)], ['Median', num(g.median)], ['Q3', num(g.q3)], ['Outliers', String(g.n_outliers_total)]],
    // Add a table listing each outlier, with all of them marked.
    table: { head: ['Outlier', 'Value'], rows: outs.map((v, i) => [String(i + 1), num(v)]), bad: outs.map((_, i) => i) },
  };
}

// Start the function that builds a probability plot drawing.
function probabilityPlot(d) {
  // If there are no points, there is nothing to draw.
  if (!d.points?.length) return null;
  // Return the drawing.
  return {
    // Set the x and y values, the fitted line and the axis names.
    kind: 'xy', t: '', xs: d.points.map((p) => p.q), ys: d.points.map((p) => p.value), line: [d.intercept, d.slope], xlab: 'Normal position', ylab: 'Reading',
    // Set the hover text of each point.
    tips: d.points.map((p) => `Reading ${num(p.value)}, normal position ${num(p.q)}`),
    // Show the number of readings, the slope, the intercept and r.
    tiles: [['Readings', String(d.n)], ['Slope', num(d.slope)], ['Intercept', num(d.intercept)], ['r', num(d.r)]],
    // Add a table listing each point.
    table: { head: ['Order', 'Normal position', 'Reading'], rows: d.points.map((p, i) => [String(i + 1), num(p.q), num(p.value)]), bad: [] },
  };
}

// The short month names used when writing dates.
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
// Start the function that builds a run chart drawing.
function runChart(d) {
  // If there are no points, there is nothing to draw.
  if (!d.points?.length) return null;
  // Small helper that writes a number with two digits, adding a zero in front when needed.
  const two = (n) => String(n).padStart(2, '0');
  // Turn the time of each point into a date object.
  const when = d.points.map((p) => new Date(p.t));
  // Count the points.
  const n = d.points.length;
  // Return the drawing.
  return {
    // Set the readings and the median line, with no points marked red or warning.
    t: '', y: d.points.map((p) => p.value), lines: [{ n: 'Median', k: 'cl', v: d.points.map(() => d.median) }], red: [], warn: [],
    // Build the short date and time under each point.
    at: when.map((t) => [`${two(t.getUTCDate())} ${MONTHS[t.getUTCMonth()]}`, `${two(t.getUTCHours())}:${two(t.getUTCMinutes())}`]),
    // Build the full date and time for each point.
    stamps: when.map((t) => `${two(t.getUTCDate())} ${MONTHS[t.getUTCMonth()]} ${t.getUTCFullYear()}, ${two(t.getUTCHours())}:${two(t.getUTCMinutes())} UTC`),
    // Say for each point whether it is above, below or on the median.
    state: d.points.map((p) => [p.side > 0 ? 'Above the median' : p.side < 0 ? 'Below the median' : 'On the median', false]),
    // Show the median, the number of runs and the number of expected runs.
    tileList: [['Median', num(d.median), false], ['Runs', String(d.runs), false], ['Expected runs', num(d.expected_runs), false]],
    // Add the backend's verdict and say that a run chart has no control limits.
    verdict: dot(d.verdict ? `Backend verdict: ${words(d.verdict)}` : d.verdict_reason, 'A run chart has no control limits.'),
  };
}

// Reuse the month names for the pre-control drawing.
const MONTHS_PC = MONTHS;
// Start a helper that builds the date texts for a list of points.
function stampsOf(points) {
  // Turn the time of each point into a date object.
  const when = points.map((p) => new Date(p.t));
  // Small helper that writes a number with two digits.
  const two = (n) => String(n).padStart(2, '0');
  // Return the date texts.
  return {
    // The short date and time for each point.
    at: when.map((t) => [`${two(t.getUTCDate())} ${MONTHS_PC[t.getUTCMonth()]}`, `${two(t.getUTCHours())}:${two(t.getUTCMinutes())}`]),
    // The full date and time for each point.
    stamps: when.map((t) => `${two(t.getUTCDate())} ${MONTHS_PC[t.getUTCMonth()]} ${t.getUTCFullYear()}, ${two(t.getUTCHours())}:${two(t.getUTCMinutes())} UTC`),
  };
}

// Map the backend colour words to one-letter codes.
const COLOUR = { green: 'g', yellow: 'y', red: 'r' };
// Start the function that builds a pre-control drawing.
function preControl(d) {
  // If there are no points, there is nothing to draw.
  if (!d.points?.length) return null;
  // Helper that repeats one value for every point, or null when the value is missing.
  const same = (v) => d.points.map(() => (given(v) ? v : null));
  // Build the list of lines (specification limits and pre-control lines) that really have values.
  const lines = [['LSL', 'spec', d.lsl], ['USL', 'spec', d.usl], ['Pre-control line', 'lim', d.pc_low], ['Pre-control line', 'lim', d.pc_high]].filter(([, , v]) => given(v)).map(([n, k, v]) => ({ n, k, v: same(v) }));
  // Take the last decision made by the backend.
  const last = d.decisions?.[d.decisions.length - 1];
  // Return the drawing.
  return {
    // Set the readings, the lines, the colours, and the points to mark red.
    t: '', y: d.points.map((p) => p.value), lines, cols: d.points.map((p) => COLOUR[p.colour]), red: d.points.flatMap((p, i) => (p.colour === 'red' ? [i] : [])), warn: [],
    // Add the date texts.
    ...stampsOf(d.points),
    // Say for each point its colour and side, marking red ones.
    state: d.points.map((p) => [`${words(p.colour)}${p.side ? ` (${p.side})` : ''}`, p.colour === 'red']),
    // Show the specification limits and the number of readings.
    tileList: [['LSL', given(d.lsl) ? num(d.lsl) : '—', false], ['USL', given(d.usl) ? num(d.usl) : '—', false], ['Readings', String(d.points.length), false],
      // Show the last decision.
      ['Last decision', last ? words(last.decision) : 'none', false]],
    // Add a note that colours come from the specification limits, not control limits.
    verdict: `${d.label ? `${words(d.label)}. ` : ''}Colours come from the specification limits, not from control limits.`,
  };
}

// Start the function that builds an operating characteristic curve drawing.
function ocCurve(d) {
  // If there is no curve, there is nothing to draw.
  if (!d.curve?.length) return null;
  // Return the drawing.
  return {
    // Set the x values (share defective) and y values (chance of accepting), with the axis running from 0 to 1.
    kind: 'xy', t: '', curveonly: true, ymax: 1, dp: 2, xs: d.curve.map((q) => q.p), ys: d.curve.map((q) => q.pa),       // pa is a share from 0 to 1: the axis runs 0 to 1 too xlab: 'Share defective in the lot', ylab: 'Chance of accepting the lot',
    // Set the hover text of each point.
    tips: d.curve.map((q) => `Share defective ${num(q.p)}, chance of accepting ${num(q.pa)}`),
    // Show the shares at which the lot is accepted 95, 50 and 10 percent of the time, and the model.
    tiles: [['Accepted 95 % of the time at', num(d.p_at_95)], ['Accepted 50 % of the time at', num(d.p_at_50)], ['Accepted 10 % of the time at', num(d.p_at_10)], ['Model', words(d.model)]],
    // Add a table of share defective against chance of accepting.
    table: { head: ['Share defective', 'Chance of accepting'], rows: d.curve.map((q) => [num(q.p), num(q.pa)]), bad: [] },
    // Add a note saying the curve comes from the sampling plan boxes and nothing is saved.
    verdict: d.note ?? 'Drawn from the sampling plan numbers in the boxes above (n and c). Nothing is saved.',
  };
}

// Start the function that builds a Pareto chart drawing.
function pareto(d) {
  // If the answer is empty or has no rows, there is nothing to draw.
  if (d.empty || !d.rows?.length) return null;
  // Return the drawing.
  return {
    // Set the categories, how many are the "vital few", and the running totals.
    kind: 'pareto', t: '', cats: d.rows.map((r) => [r.category, r.value]), vital: d.vital_few.length, cum: d.rows.map((r) => r.cum_pct),
    // Set the hover text of each bar.
    tips: d.rows.map((r) => `${r.category}: ${r.value} defects, ${num(r.pct)} % of all, running total ${num(r.cum_pct)} %`),
    // Show the total, the number of vital causes, the biggest cause and its share.
    tiles: [['All defects', num(d.total)], ['Few causes that give most of it', String(d.vital_few.length)], ['Biggest cause', d.rows[0].category], ['Its share', `${num(d.rows[0].pct)} %`]],
    // Add a table with the defect classes, counts, shares and running totals, marking the vital few.
    table: { head: ['Defect class', 'Defects', 'Share (%)', 'Running total (%)'], rows: d.rows.map((r) => [r.category, String(r.value), num(r.pct), num(r.cum_pct)]), bad: d.rows.flatMap((r, i) => (i < d.vital_few.length ? [i] : [])) },
    // Add the advice to fix the tall bars first.
    verdict: d.message ?? 'Fix the tall bars on the left first. Counts are the defect counts saved for each inspection in the time range.',
  };
}

// Start the function that builds a gauge stability drawing.
function gaugeStability(d) {
  // If there are no points, there is nothing to draw.
  if (!d.points?.length) return null;
  // Helper that repeats one value for every point, or null when the value is missing.
  const same = (v) => d.points.map(() => (given(v) ? v : null));
  // Build the status of each point: signal (red) or trial or no signal.
  const state = d.points.map((p) => (p.signals.length ? [`Signal: ${p.signals.map(words).join(', ')}`, true] : [d.limits.is_trial ? 'Trial limits: no signal listed' : 'No signal', false]));
  // Build the date texts from the times in the answer.
  const { at, stamps } = stampsOf(d.times.map((t) => ({ t })));
  // Return the drawing.
  return {
    // Set the readings, the dates, the statuses, and the points to mark red.
    t: '', y: d.points.map((p) => p.value), at, stamps, state, warn: [], red: state.flatMap(([, bad], i) => (bad ? [i] : [])),
    // Add the upper, centre and lower limit lines.
    lines: [{ n: 'UCL', k: 'lim', v: same(d.limits.ucl) }, { n: 'CL', k: 'cl', v: same(d.limits.cl) }, { n: 'LCL', k: 'lim', v: same(d.limits.lcl) }],
    // Show the status of the gauge and the reference value.
    tileList: [['Status', d.wide ? 'Not judged' : words(d.status), !d.wide && d.status !== 'stable'], ['Reference value', given(d.reference) ? num(d.reference) : '—', false],
      // Show the bias estimate and the drift test result.
      ['Bias estimate', given(d.bias_estimate) ? num(d.bias_estimate) : '—', false], ['Drift test p-value', given(d.drift?.mann_kendall_p) ? num(d.drift.mann_kendall_p) : '—', false]],
    // If wide limits were used, add a suffix to the title saying so.
    ...(d.wide ? { suffix: ' · wide limits (drifting data)' } : {}),
    // Add a note explaining what the chart means, or that wide limits are not a real gauge check.
    verdict: d.wide ? 'WIDE LIMITS: the centre line ± 3 standard deviations of all these readings. This is NOT a gauge check: a gauge check needs repeated readings of one reference sample. No bias is shown.' : `The readings are treated as repeated readings of one master part. ${d.limits.is_trial ? 'Fewer than 20 readings: the limits are trial limits. ' : ''}${
      given(d.reference) ? 'The reference value is the target of the measurement.' : 'The measurement has no target, so no bias is shown.'}`,
  };
}

// Table that maps each drawing name to the function that builds it.
const BUILD = { pareto, gaugeStability, preControl, ocCurve, histogram: (d) => histogram(d, false), normalCurve: (d) => histogram(d, true), boxPlot, probabilityPlot, runChart };

/** {panel, note} or null when the answer holds nothing to draw. */
// Export shapePanel, which builds the drawing for the chosen shape from the answer.
export function shapePanel(shape, data) {
  // Call the right builder for this shape.
  const panel = BUILD[shape](data);
  // If nothing can be drawn, return nothing.
  if (!panel) return null;
  // Return the drawing with its note.
  return { panel, note: panel.verdict ?? 'Drawn from the selected readings. Nothing is saved.' };
}
