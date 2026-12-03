// Turns the backend's answers about SEVERAL measurements together (POST /api/v1/analysis/multivariate/..., read only calculations on the stored readings)
// into panels. Nothing is calculated here: every plotted number, limit and signal is in the answer. The limits are trial limits worked out from the same readings.
import { num } from './words.js';
import { words } from '../lib/format.js';

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const two = (n) => String(n).padStart(2, '0');
const finite = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);

/** {path, body} of the request for one entry. `others` are the other parameter IDs chosen next to the selected one. */
export const ROUTES = {
  t2: { route: 't2' },
  t2sub: { route: 't2-subgroups', size: true },
  mewma: { route: 'mewma' },
  mcusum: { route: 'mcusum' },
  pca: { route: 'pca' },
  gv: { route: 'generalized-variance', size: true },
};

function panel(title, points, y, lines, flag, signalText) {
  const when = points.map((p) => new Date(p.t));
  const state = points.map((p, i) => (flag(p, i) ? [`Signal: ${signalText(p, i)} (trial limits)`, true] : ['Trial limits: no signal listed', false]));
  const red = state.flatMap(([, bad], i) => (bad ? [i] : []));
  const same = (v) => { const set = v.filter((x) => x !== null); return set.length && set.every((x) => x === set[0]) ? num(set[0]) : 'changes by point'; };
  return {
    t: title, y, lines: lines.filter((l) => l.v.some((v) => v !== null)),
    at: when.map((d) => [`${two(d.getUTCDate())} ${MONTHS[d.getUTCMonth()]}`, `${two(d.getUTCHours())}:${two(d.getUTCMinutes())}`]),
    stamps: when.map((d) => `${two(d.getUTCDate())} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}, ${two(d.getUTCHours())}:${two(d.getUTCMinutes())} UTC`),
    state, red, warn: [],
    tileList: [...lines.filter((l) => l.v.some((v) => v !== null)).map((l) => [l.n, same(l.v), false]), ['Points', String(points.length), false], ['Signals', String(red.length), red.length > 0]],
  };
}
const constant = (n, k, v, count) => ({ n, k, v: Array.from({ length: count }, () => finite(v)) });
const upper = (points, field) => ({ n: 'UCL', k: 'lim', v: points.map((p) => finite(p[field])) });

const NOTE = 'The limits are trial limits worked out by the backend from the same readings that are drawn, so where no signal is listed that does not show the process is stable. All products in the time range are used.';

const BUILD = {
  t2(d) {
    const pts = d.points;
    return { panels: [panel('Hotelling T²', pts, pts.map((p) => finite(p.t2)), [upper(pts, 'ucl')], (p) => p.signal, (p) => `T² above its limit (phase ${p.phase})`)],
      note: `${d.baseline.m} readings of ${d.baseline.p} measurements together; ${d.baseline.dropped_units} left out because a measurement was missing at that time. ${NOTE}` };
  },
  t2sub(d) {
    const pts = d.points;
    return { panels: [panel('Hotelling T² of subgroup means', pts, pts.map((p) => finite(p.t2)), [upper(pts, 'ucl')], (p) => p.signal, (p) => `T² above its limit (phase ${p.phase})`)],
      note: `${d.baseline.m} subgroups of about ${num(d.baseline.n)} readings; ${d.baseline.dropped_units} left out. ${d.baseline.approximate ? 'The limit is an approximation. ' : ''}${NOTE}` };
  },
  mewma(d) {
    const pts = d.points;
    return { panels: [panel('MEWMA T²', pts, pts.map((p) => finite(p.t2)), [constant('UCL', 'lim', d.design.H, pts.length)], (p) => p.signal, () => 'above the MEWMA limit')],
      note: `The backend's own settings: λ ${num(d.design.lambda)}, limit H ${num(d.design.H)}, in-control run length ${d.design.arl0}. ${d.dropped_units} left out. ${NOTE}` };
  },
  mcusum(d) {
    const pts = d.points;
    return { panels: [panel('MCUSUM statistic', pts, pts.map((p) => finite(p.c)), [constant('UCL', 'lim', d.design.h, pts.length)], (p) => p.signal, () => 'above the MCUSUM limit')],
      note: `The backend's own settings: k ${num(d.design.k)}, limit h ${num(d.design.h)}, in-control run length ${d.design.arl0}. ${d.dropped_units} left out. ${NOTE}` };
  },
  pca(d) {
    const pts = d.points;
    const panels = [panel('T² of the principal components', pts, pts.map((p) => finite(p.t2)), [constant('UCL', 'lim', d.t2_ucl, pts.length)], (p) => p.t2_signal, () => 'T² above its limit')];
    if (finite(d.spe_ucl) !== null) panels.push(panel('Squared prediction error (SPE)', pts, pts.map((p) => finite(p.spe)), [constant('UCL', 'lim', d.spe_ucl, pts.length)], (p) => p.spe_signal, () => 'SPE above its limit'));
    return { panels, note: `${d.a} components kept, with these shares of the variation: ${d.explained_variance.map((v) => num(v)).join(', ')} (${words(d.scaling)}). ${d.warnings.length ? `Backend warnings: ${d.warnings.map(words).join('; ')}. ` : ''}${NOTE}` };
  },
  gv(d) {
    const pts = d.points;
    const lim = d.limits;
    return { panels: [panel('Determinant of the covariance matrix', pts, pts.map((p) => finite(p.det_s)),
      [constant('UCL', 'lim', lim.ucl, pts.length), constant('CL', 'cl', lim.cl, pts.length), constant('LCL', 'lim', lim.lcl, pts.length)], (p) => p.signals.length > 0, (p) => p.signals.map(words).join(', '))],
      note: `${NOTE}${d.in_control ? '' : ' The backend says this chart is not in control.'}` };
  },
};

/** {panels, note} or null when the answer holds no points to draw. */
export function multivariatePanels(kind, data) {
  if (!data?.points?.length) return null;
  const built = BUILD[kind](data);
  return built.panels.every((p) => p.y.every((v) => v === null)) ? null : built;
}
