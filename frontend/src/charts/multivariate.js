// Turns the backend's answers about SEVERAL measurements together (POST /api/v1/analysis/multivariate/..., read only calculations on the stored readings)
// into panels. Nothing is calculated here: every plotted number, limit and signal is in the answer. The limits are trial limits worked out from the same readings.
// Import num, which writes numbers as text.
import { num } from './words.js';
// Import words, which turns a code like "NOT_RECORDED" into readable words.
import { words } from '../lib/format.js';

// List the short month names used to write dates.
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
// Define two(), which pads a number with a leading zero to two digits.
const two = (n) => String(n).padStart(2, '0');
// Define finite(), which returns a number only if it is a normal number, otherwise null.
const finite = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);

/** {path, body} of the request for one entry. `others` are the other parameter IDs chosen next to the selected one. */
// Export ROUTES, which links each chart kind to the end of its backend address.
export const ROUTES = {
  // Hotelling T² uses the route "t2".
  t2: { route: 't2' },
  // Hotelling T² of subgroup means uses its own route and needs a subgroup size.
  t2sub: { route: 't2-subgroups', size: true },
  // MEWMA uses the route "mewma".
  mewma: { route: 'mewma' },
  // MCUSUM uses the route "mcusum".
  mcusum: { route: 'mcusum' },
  // PCA charts use the route "pca".
  pca: { route: 'pca' },
  // The generalized variance chart uses its route and needs a subgroup size.
  gv: { route: 'generalized-variance', size: true },
};

// Define panel(), which turns backend points into one drawing panel.
function panel(title, points, y, lines, flag, signalText) {
  // Turn the point times into dates.
  const when = points.map((p) => new Date(p.t));
  // Build the wording of each point: a signal text if flagged, otherwise "trial limits: no signal listed".
  const state = points.map((p, i) => (flag(p, i) ? [`Signal: ${signalText(p, i)} (trial limits)`, true] : ['Trial limits: no signal listed', false]));
  // Collect the numbers of the points that are signals.
  const red = state.flatMap(([, bad], i) => (bad ? [i] : []));
  // Define same(), which writes a line's value if it is the same everywhere, or "changes by point".
  const same = (v) => { const set = v.filter((x) => x !== null); return set.length && set.every((x) => x === set[0]) ? num(set[0]) : 'changes by point'; };
  // Return the panel as an object.
  return {
    // Set the title, the plotted values and the lines that have at least one value.
    t: title, y, lines: lines.filter((l) => l.v.some((v) => v !== null)),
    // Build the short date and time labels (day month, hour:minute) of each point.
    at: when.map((d) => [`${two(d.getUTCDate())} ${MONTHS[d.getUTCMonth()]}`, `${two(d.getUTCHours())}:${two(d.getUTCMinutes())}`]),
    // Build the full date and time labels in UTC.
    stamps: when.map((d) => `${two(d.getUTCDate())} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}, ${two(d.getUTCHours())}:${two(d.getUTCMinutes())} UTC`),
    // Add the wording of each point, the signal list and an empty warning list.
    state, red, warn: [],
    // Build the summary tiles: each line, the number of points and the number of signals.
    tileList: [...lines.filter((l) => l.v.some((v) => v !== null)).map((l) => [l.n, same(l.v), false]), ['Points', String(points.length), false], ['Signals', String(red.length), red.length > 0]],
  };
}
// Define constant(), which makes a line with the same value at every point.
const constant = (n, k, v, count) => ({ n, k, v: Array.from({ length: count }, () => finite(v)) });
// Define upper(), which makes the upper limit line from a field of the points.
const upper = (points, field) => ({ n: 'UCL', k: 'lim', v: points.map((p) => finite(p[field])) });

// Define the note shown under these charts: the limits are trial limits from the same readings, so no signal does not prove stability.
const NOTE = 'The limits are trial limits worked out by the backend from the same readings that are drawn, so where no signal is listed that does not show the process is stable. All products in the time range are used.';

// Define BUILD, which holds one function per chart kind that turns an answer into panels.
const BUILD = {
  // Define the builder for Hotelling T².
  t2(d) {
    // Take the points of the answer.
    const pts = d.points;
    // Return one panel of T² with its upper limit, flagged by the backend signal.
    return { panels: [panel('Hotelling T²', pts, pts.map((p) => finite(p.t2)), [upper(pts, 'ucl')], (p) => p.signal, (p) => `T² above its limit (phase ${p.phase})`)],
      // Add the note with the baseline size and the readings left out.
      note: `${d.baseline.m} readings of ${d.baseline.p} measurements together; ${d.baseline.dropped_units} left out because a measurement was missing at that time. ${NOTE}` };
  },
  // Define the builder for T² of subgroup means.
  t2sub(d) {
    // Take the points of the answer.
    const pts = d.points;
    // Return one panel of T² of subgroup means with its upper limit.
    return { panels: [panel('Hotelling T² of subgroup means', pts, pts.map((p) => finite(p.t2)), [upper(pts, 'ucl')], (p) => p.signal, (p) => `T² above its limit (phase ${p.phase})`)],
      // Add the note with the subgroup information and a warning if the limit is an approximation.
      note: `${d.baseline.m} subgroups of about ${num(d.baseline.n)} readings; ${d.baseline.dropped_units} left out. ${d.baseline.approximate ? 'The limit is an approximation. ' : ''}${NOTE}` };
  },
  // Define the builder for MEWMA.
  mewma(d) {
    // Take the points of the answer.
    const pts = d.points;
    // Return one panel of the MEWMA statistic with its constant upper limit H.
    return { panels: [panel('MEWMA T²', pts, pts.map((p) => finite(p.t2)), [constant('UCL', 'lim', d.design.H, pts.length)], (p) => p.signal, () => 'above the MEWMA limit')],
      // Add the note with the backend's settings.
      note: `The backend's own settings: λ ${num(d.design.lambda)}, limit H ${num(d.design.H)}, in-control run length ${d.design.arl0}. ${d.dropped_units} left out. ${NOTE}` };
  },
  // Define the builder for MCUSUM.
  mcusum(d) {
    // Take the points of the answer.
    const pts = d.points;
    // Return one panel of the MCUSUM statistic with its constant upper limit h.
    return { panels: [panel('MCUSUM statistic', pts, pts.map((p) => finite(p.c)), [constant('UCL', 'lim', d.design.h, pts.length)], (p) => p.signal, () => 'above the MCUSUM limit')],
      // Add the note with the backend's settings.
      note: `The backend's own settings: k ${num(d.design.k)}, limit h ${num(d.design.h)}, in-control run length ${d.design.arl0}. ${d.dropped_units} left out. ${NOTE}` };
  },
  // Define the builder for PCA charts.
  pca(d) {
    // Take the points of the answer.
    const pts = d.points;
    // Build the panel of T² of the principal components with its limit.
    const panels = [panel('T² of the principal components', pts, pts.map((p) => finite(p.t2)), [constant('UCL', 'lim', d.t2_ucl, pts.length)], (p) => p.t2_signal, () => 'T² above its limit')];
    // If the backend gave a limit for the squared prediction error, add that panel too.
    if (finite(d.spe_ucl) !== null) panels.push(panel('Squared prediction error (SPE)', pts, pts.map((p) => finite(p.spe)), [constant('UCL', 'lim', d.spe_ucl, pts.length)], (p) => p.spe_signal, () => 'SPE above its limit'));
    // Return the panels and a note with the components kept, the variation they explain and any backend warnings.
    return { panels, note: `${d.a} components kept, with these shares of the variation: ${d.explained_variance.map((v) => num(v)).join(', ')} (${words(d.scaling)}). ${d.warnings.length ? `Backend warnings: ${d.warnings.map(words).join('; ')}. ` : ''}${NOTE}` };
  },
  // Define the builder for the generalized variance chart.
  gv(d) {
    // Take the points of the answer.
    const pts = d.points;
    // Take the limits of the answer.
    const lim = d.limits;
    // Return one panel of the determinant of the covariance matrix.
    return { panels: [panel('Determinant of the covariance matrix', pts, pts.map((p) => finite(p.det_s)),
      // Draw the upper, centre and lower limit lines, and flag the points that have signals.
      [constant('UCL', 'lim', lim.ucl, pts.length), constant('CL', 'cl', lim.cl, pts.length), constant('LCL', 'lim', lim.lcl, pts.length)], (p) => p.signals.length > 0, (p) => p.signals.map(words).join(', '))],
      // Add the note and say when the backend reports that the chart is not in control.
      note: `${NOTE}${d.in_control ? '' : ' The backend says this chart is not in control.'}` };
  },
};

/** {panels, note} or null when the answer holds no points to draw. */
// Export multivariatePanels, which builds the panels for one chart kind from an answer.
export function multivariatePanels(kind, data) {
  // If the answer has no points, return null.
  if (!data?.points?.length) return null;
  // Build the panels with the builder of this chart kind.
  const built = BUILD[kind](data);
  // If every plotted value is empty return null, otherwise return the built panels.
  return built.panels.every((p) => p.y.every((v) => v === null)) ? null : built;
}
