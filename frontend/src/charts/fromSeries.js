// Turns the backend's chart answer (GET /charts/{id}/series) into the panels the viewer draws. It only CHOOSES which backend field is plotted and WORDS the
// backend's own flags: no limit, signal or statistic is worked out here.
import { num } from './words.js';
import { dot, words } from '../lib/format.js';

export const WIDE_NOTE = 'WIDE LIMITS: these readings drift, so UCL and LCL are the centre line ± 3 standard deviations of all the plotted points. These are not standard control limits: they show only unusually high or low points, not drift or small shifts. Zone scores are not shown. Untick “Wide limits when readings drift” for the standard limits.';

/** Chart types whose plotted statistic is not `value` (checked against backend/app/spc/series.py and app/services/charts.py). `value` is the reading there. */
const PLOTTED = {
  EWMA: ['z', 'EWMA of the readings'],
  ZMR: ['z', 'Z of each reading, against its product'],
  EWMA_PRED: ['error', 'Forecast error'],
  RESIDUAL_AR1: ['residual', 'Residual'],
};

/** Chart types that have a second panel, and the panels asked for (GET ...?panel=). */
export const SECOND_PANELS = { I_MR: ['spread'], I_OVERALL: ['spread'], XBAR_R: ['spread'], XBAR_S: ['spread'], ZMR: ['spread'], THREE_WAY: ['mr_of_means', 'within'] };
const PANEL_TITLE = {
  spread: { I_MR: 'Moving range', I_OVERALL: 'Moving range', XBAR_R: 'Subgroup range', XBAR_S: 'Subgroup standard deviation', ZMR: 'Moving range of Z' },
  mr_of_means: { THREE_WAY: 'Moving range of the subgroup means' },
  within: { THREE_WAY: 'Within-subgroup spread' },
};

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
function times(points) {
  const parsed = points.map((p) => new Date(p.t));
  const two = (n) => String(n).padStart(2, '0');
  return {
    at: parsed.map((d) => [`${two(d.getUTCDate())} ${MONTHS[d.getUTCMonth()]}`, `${two(d.getUTCHours())}:${two(d.getUTCMinutes())}`]),
    stamps: parsed.map((d) => `${two(d.getUTCDate())} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}, ${two(d.getUTCHours())}:${two(d.getUTCMinutes())} UTC`),
  };
}

const finite = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const LINES = [['UCL', 'lim', 'ucl'], ['CL', 'cl', 'cl'], ['LCL', 'lim', 'lcl']];

/**
 * One panel.
 * `rows`  {point, y, lines:{cl,ucl,lcl}, signals} per point; `frozenIds` the ids of the frozen limit rows;
 * `blocked` a text when the backend does not judge the points of this chart.
 */
function panel(title, rows, { frozenIds, trialOnly, blocked, tags }) {
  const state = rows.map((r) => {
    const signals = r.signals || [];
    const limited = ['cl', 'ucl', 'lcl'].some((k) => r.lines[k] !== null);
    const frozen = r.point.limit_id !== undefined && r.point.limit_id !== null ? frozenIds.has(r.point.limit_id) : !trialOnly && frozenIds.size === 1 && limited;
    if (r.point.is_excluded) return ['Excluded: not judged', false];
    if (blocked) return [blocked, false];
    if (r.y === null || r.point.evaluated === false) return ['Not judged', false];
    if (signals.length) {
      const warningOnly = signals.every((s) => s.decision === 'warning');
      return [`${warningOnly ? 'Warning' : 'Signal'}: ${[...new Set(signals.map((s) => words(s.rule_code)))].join(', ')}${frozen ? '' : ' (trial limits)'}`, !warningOnly];
    }
    if (!limited) return ['Not judged: no limits for this point', false];
    return [frozen ? 'No signal' : 'Trial limits: no signal listed', false];
  });
  const lines = LINES.map(([n, k, key]) => ({ n, k, v: rows.map((r) => r.lines[key]) })).filter((l) => l.v.some((v) => v !== null));
  const { at, stamps } = times(rows.map((r) => r.point));
  return {
    t: title, y: rows.map((r) => r.y), lines, at, stamps, state,
    red: state.flatMap(([, bad], i) => (bad ? [i] : [])),
    warn: state.flatMap(([text], i) => (text.startsWith('Warning') ? [i] : [])),
    ...(tags ? { tags } : {}),
  };
}

const limitsOf = (point) => ({ cl: finite(point.cl), ucl: finite(point.ucl), lcl: finite(point.lcl) });

const isSaved = (l) => l.limit_id !== null && l.limit_id !== undefined;           // a stored limit row; limits worked out on the spot have no id

/** What the limit lines are, in words. */
export function limitState(series) {
  const rows = series.limits || [];
  if (rows.some((l) => isSaved(l) && !l.is_trial)) return { kind: 'frozen', text: 'Frozen limits. Points outside their time of validity are not judged.' };
  if (rows.some(isSaved)) return { kind: 'saved-trial', text: 'Saved limits that the backend marks as TRIAL (made from fewer baseline points than it asks for). Do not treat this as a stability check.' };
  if (rows.length) return { kind: 'trial', text: 'TRIAL limits, worked out by the backend from the readings shown. They are not saved frozen limits: do not treat this as a stability check.' };
  return { kind: 'none', text: 'The backend gave no limits for this chart.' };
}

const blockedText = (series) => (series.interpretation_blocked ? 'Not judged: the range chart is out of control' : null);

/** The panels of the main answer. */
export function mainPanels(chartType, series, view) {
  const points = series.points || [];
  if (!points.length) return [];
  const rows = series.limits || [];
  const frozenIds = new Set(rows.filter((l) => !l.is_trial && l.limit_id !== null && l.limit_id !== undefined).map((l) => l.limit_id));
  const options = { frozenIds, trialOnly: frozenIds.size === 0, blocked: blockedText(series) };

  if (chartType === 'CUSUM' && view === 'vmask') {
    const mask = series.mask;
    const arm = (list) => { const at = new Map((list || []).map(([j, v]) => [j, v])); return points.map((p) => (at.has(p.i) ? finite(at.get(p.i)) : null)); };
    const drawn = panel('Cumulative sum S of the readings, with the V-mask of the latest point', points.map((point) => ({
      point, y: finite(point.cusum), lines: { cl: null, ucl: null, lcl: null }, signals: point.signals })), options);
    drawn.lines = mask ? [{ n: 'Arm', k: 'lim', v: arm(mask.upper_arm) }, { n: 'Arm', k: 'lim', v: arm(mask.lower_arm) }] : [];
    drawn.state = drawn.state.map(([text, bad]) => (text.startsWith('Not judged: no limits') ? ['Trial limits: no signal listed', false] : [text, bad]));
    return [drawn];
  }
  if (chartType === 'CUSUM') {
    const H = finite(series.design?.H);
    const side = (title, field, wanted) => panel(title, points.map((point) => ({
      point, y: finite(point[field]),
      lines: { cl: finite(point[field]) === null ? null : 0, ucl: finite(point[field]) === null ? null : H, lcl: null },
      signals: (point.signals || []).filter((s) => s.side === wanted),
    })), options);
    return [side('C+ (shift upwards)', 'c_plus', 'high'), side('C− (shift downwards)', 'c_minus', 'low')];
  }

  const [field, title] = chartType === 'EWMA_PRED' && view === 'moving_cl' ? ['value', 'Reading, with the forecast as the centre line'] : PLOTTED[chartType] || ['value', ''];
  // Some answers give limits only as one limit row, not on each point (for example the T chart): that single row is drawn across.
  const noPointLimits = points.every((p) => Object.values(limitsOf(p)).every((v) => v === null));
  const single = noPointLimits && rows.length === 1 ? { cl: finite(rows[0].cl), ucl: finite(rows[0].ucl), lcl: finite(rows[0].lcl) } : null;
  const tags = chartType === 'ZONE' ? points.map((p) => (p.score === null || p.score === undefined ? '' : String(p.score))) : null;
  return [panel(title, points.map((point) => ({ point, y: finite(point[field]), lines: single ?? limitsOf(point), signals: point.signals })), { ...options, tags })];
}

/** The panel of a second answer (range, standard deviation, moving range ...). */
export function secondPanel(chartType, name, spread) {
  const points = spread.points || [];
  if (!points.length) return null;
  const rows = spread.limits || [];
  const frozenIds = new Set(rows.filter((l) => !l.is_trial && l.limit_id !== null && l.limit_id !== undefined).map((l) => l.limit_id));
  return panel(PANEL_TITLE[name]?.[chartType] || words(name), points.map((point) => ({ point, y: finite(point.value), lines: limitsOf(point), signals: point.signals })),
    { frozenIds, trialOnly: rows.length > 0 && rows.every((l) => l.is_trial), blocked: null });
}

/**
 * The summary boxes of a panel. A line's value is shown when it is the same wherever the line exists. A point counts as judged only when the backend judged it
 * against saved frozen limits or listed a signal or warning on it: a trial-limit point with nothing listed is NOT counted, so that it never reads as a pass.
 */
function summary(p) {
  const value = (v) => { const set = v.filter((x) => x !== null); return set.every((x) => x === set[0]) ? num(set[0]) : 'changes by point'; };
  const judged = p.state.filter(([text]) => text === 'No signal' || text.startsWith('Signal:') || text.startsWith('Warning:')).length;
  const signals = p.red.length;
  return [...p.lines.map((l) => [l.n, value(l.v), false]),
    ['Points judged', `${judged} of ${p.y.length}`, false],
    ['Signals', signals ? String(signals) : judged ? '0' : 'not judged', signals > 0]];
}

const EXPLAIN = {
  frozen: 'The backend judged the points against frozen limits and returned the signals shown. This page only draws them.',
  trial: 'These limits are worked out from the same readings that are drawn. Where no signal is listed, that does not show the process is stable.',
  'saved-trial': 'These limits are saved, but the backend marks them as trial. Where no signal is listed, that does not show the process is stable.',
  none: 'Without limits, no point is judged.',
};

/** One configured chart with its answers, as an item of the viewer; null when there is nothing to draw. */
export function toItem(chart, series, seconds = [], problems = []) {
  const main = mainPanels(chart.chart_type, series, chart.view);
  const panels = [...main, ...seconds.map(({ name, data }) => secondPanel(chart.chart_type, name, data)).filter(Boolean)]
    .filter((p) => p.y.some((v) => v !== null));
  if (!panels.length) return null;
  for (const p of panels) p.tileList = summary(p);
  const limits = limitState(series);
  const stream = dot(`Machine: ${chart.chart_machine_id ?? 'all of the parameter’s readings'}`, `Product: ${chart.chart_product_id ?? 'all (the chart has no product of its own)'}`);
  const notes = [
    limits.text,
    limits.kind === 'trial' && chart.has_frozen_limits ? 'This chart has saved frozen limits, but the backend did not apply them to this time range. Try a later start or end time.' : null,
    series.interpretation_blocked ? 'The range chart is out of control, so the backend does not judge the points of this chart.' : null,
    chart.is_active === false ? 'This chart is switched off.' : null,
    series.warnings?.length ? `Backend warnings: ${series.warnings.map(words).join('; ')}.` : null,
    ...problems,
  ].filter(Boolean);
  return {
    num: chart.chart_id, g: 'mine', limits: limits.kind,
    name: `${words(chart.chart_type)} · chart ${chart.chart_id}`,
    panels, note: notes.join(' '),
    h1: 'Chart settings',
    use: dot(`Type ${chart.chart_type}`, chart.subgroup_size ? `Subgroups of ${chart.subgroup_size}` : null, chart.rule_set ? `Rules: ${chart.rule_set}` : null, stream),
    h2: 'How the points were judged', read: EXPLAIN[limits.kind],
  };
}
