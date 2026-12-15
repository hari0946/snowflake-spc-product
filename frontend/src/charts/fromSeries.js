// Turns the backend's chart answer (GET /charts/{id}/series) into the panels the viewer draws. It only CHOOSES which backend field is plotted and WORDS the
// backend's own flags: no limit, signal or statistic is worked out here.
// Bring in the helper that turns a number into readable text.
import { num } from './words.js';
// Bring in the helpers that join text with dots and turn code words into readable words.
import { dot, words } from '../lib/format.js';

// Export the note shown under a chart when wide limits are used, saying these are not standard control limits.
export const WIDE_NOTE = 'WIDE LIMITS: these readings drift, so UCL and LCL are the centre line ± 3 standard deviations of all the plotted points. These are not standard control limits: they show only unusually high or low points, not drift or small shifts. Zone scores are not shown. Untick “Wide limits when readings drift” for the standard limits.';

/** Chart types whose plotted statistic is not `value` (checked against backend/app/spc/series.py and app/services/charts.py). `value` is the reading there. */
// Start a table of chart types whose plotted value is not the plain reading.
const PLOTTED = {
  // EWMA charts plot the smoothed value z.
  EWMA: ['z', 'EWMA of the readings'],
  // Z-MR charts plot the Z score of each reading.
  ZMR: ['z', 'Z of each reading, against its product'],
  // EWMA prediction charts plot the forecast error.
  EWMA_PRED: ['error', 'Forecast error'],
  // AR(1) residual charts plot the residual.
  RESIDUAL_AR1: ['residual', 'Residual'],
};

/** Chart types that have a second panel, and the panels asked for (GET ...?panel=). */
// Export the chart types that have a second panel and the names of the panels to ask for.
export const SECOND_PANELS = { I_MR: ['spread'], I_OVERALL: ['spread'], XBAR_R: ['spread'], XBAR_S: ['spread'], ZMR: ['spread'], THREE_WAY: ['mr_of_means', 'within'] };
// Start a table of titles for the second panels.
const PANEL_TITLE = {
  // Titles for the spread panel, depending on the chart type.
  spread: { I_MR: 'Moving range', I_OVERALL: 'Moving range', XBAR_R: 'Subgroup range', XBAR_S: 'Subgroup standard deviation', ZMR: 'Moving range of Z' },
  // Title for the moving range of the subgroup means.
  mr_of_means: { THREE_WAY: 'Moving range of the subgroup means' },
  // Title for the within-subgroup spread.
  within: { THREE_WAY: 'Within-subgroup spread' },
};

// The short month names used when writing dates.
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
// Start a helper that turns the points into the date and time texts shown under the chart.
function times(points) {
  // Turn the time of each point into a date object.
  const parsed = points.map((p) => new Date(p.t));
  // Small helper that writes a number with two digits, adding a zero in front when needed.
  const two = (n) => String(n).padStart(2, '0');
  // Return the two lists of texts.
  return {
    // For each point, build the short date and time shown on the axis.
    at: parsed.map((d) => [`${two(d.getUTCDate())} ${MONTHS[d.getUTCMonth()]}`, `${two(d.getUTCHours())}:${two(d.getUTCMinutes())}`]),
    // For each point, build the full date and time shown when the person hovers.
    stamps: parsed.map((d) => `${two(d.getUTCDate())} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}, ${two(d.getUTCHours())}:${two(d.getUTCMinutes())} UTC`),
  };
}

// Helper that keeps a value only if it is a real finite number, otherwise null.
const finite = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);
// The three limit lines: upper, centre and lower, with their field names.
const LINES = [['UCL', 'lim', 'ucl'], ['CL', 'cl', 'cl'], ['LCL', 'lim', 'lcl']];

/**
 * One panel.
 * `rows`  {point, y, lines:{cl,ucl,lcl}, signals} per point; `frozenIds` the ids of the frozen limit rows;
 * `blocked` a text when the backend does not judge the points of this chart.
 */
// Start the helper that builds one drawable panel from the rows of points.
function panel(title, rows, { frozenIds, trialOnly, blocked, tags }) {
  // Work out a status text and a red flag for each row.
  const state = rows.map((r) => {
    // Take the signals of the row, or an empty list.
    const signals = r.signals || [];
    // Check whether at least one limit line exists for this row.
    const limited = ['cl', 'ucl', 'lcl'].some((k) => r.lines[k] !== null);
    // Decide whether this row was judged against saved frozen limits.
    const frozen = r.point.limit_id !== undefined && r.point.limit_id !== null ? frozenIds.has(r.point.limit_id) : !trialOnly && frozenIds.size === 1 && limited;
    // If the point is excluded, say so and do not mark it red.
    if (r.point.is_excluded) return ['Excluded: not judged', false];
    // If the whole chart is blocked, show that reason and do not mark it red.
    if (blocked) return [blocked, false];
    // If the point has no value or was not judged, say so.
    if (r.y === null || r.point.evaluated === false) return ['Not judged', false];
    // If the point has signals, build its message.
    if (signals.length) {
      // Check whether every signal is only a warning.
      const warningOnly = signals.every((s) => s.decision === 'warning');
      // Return the signal or warning text with the rule names, and mark it red only for real signals.
      return [`${warningOnly ? 'Warning' : 'Signal'}: ${[...new Set(signals.map((s) => words(s.rule_code)))].join(', ')}${frozen ? '' : ' (trial limits)'}`, !warningOnly];
    }
    // If there are no limits for the point, say it was not judged.
    if (!limited) return ['Not judged: no limits for this point', false];
    // Otherwise say either "No signal" (frozen limits) or that trial limits listed no signal.
    return [frozen ? 'No signal' : 'Trial limits: no signal listed', false];
  });
  // Build the list of limit lines that actually have values.
  const lines = LINES.map(([n, k, key]) => ({ n, k, v: rows.map((r) => r.lines[key]) })).filter((l) => l.v.some((v) => v !== null));
  // Build the date and time texts for the points.
  const { at, stamps } = times(rows.map((r) => r.point));
  // Return the finished panel.
  return {
    // Put in the title, the values, the lines, the date texts and the status of each point.
    t: title, y: rows.map((r) => r.y), lines, at, stamps, state,
    // List the positions of the points to show in red.
    red: state.flatMap(([, bad], i) => (bad ? [i] : [])),
    // List the positions of the points to show as warnings.
    warn: state.flatMap(([text], i) => (text.startsWith('Warning') ? [i] : [])),
    // Add the zone scores only if there are any.
    ...(tags ? { tags } : {}),
  };
}

// Helper that reads cl, ucl and lcl from a point, as numbers or null.
const limitsOf = (point) => ({ cl: finite(point.cl), ucl: finite(point.ucl), lcl: finite(point.lcl) });

// Helper that says whether a limit row was saved in the database (it has an id).
const isSaved = (l) => l.limit_id !== null && l.limit_id !== undefined;           // a stored limit row; limits worked out on the spot have no id

/** What the limit lines are, in words. */
// Export limitState, which describes in words what kind of limit lines are shown.
export function limitState(series) {
  // Take the limit rows from the answer.
  const rows = series.limits || [];
  // If a saved non-trial limit exists, say the limits are frozen.
  if (rows.some((l) => isSaved(l) && !l.is_trial)) return { kind: 'frozen', text: 'Frozen limits. Points outside their time of validity are not judged.' };
  // If only a saved trial limit exists, warn that it is a trial.
  if (rows.some(isSaved)) return { kind: 'saved-trial', text: 'Saved limits that the backend marks as TRIAL (made from fewer baseline points than it asks for). Do not treat this as a stability check.' };
  // If limits were worked out on the spot, say they are trial limits.
  if (rows.length) return { kind: 'trial', text: 'TRIAL limits, worked out by the backend from the readings shown. They are not saved frozen limits: do not treat this as a stability check.' };
  // If no limits came back, say so.
  return { kind: 'none', text: 'The backend gave no limits for this chart.' };
}

// Helper that returns a message when the range chart is out of control, otherwise nothing.
const blockedText = (series) => (series.interpretation_blocked ? 'Not judged: the range chart is out of control' : null);

/** The panels of the main answer. */
// Export mainPanels, which builds the main panel or panels of a chart.
export function mainPanels(chartType, series, view) {
  // Take the points of the answer, or an empty list.
  const points = series.points || [];
  // If there are no points, there is nothing to draw.
  if (!points.length) return [];
  // Take the limit rows of the answer.
  const rows = series.limits || [];
  // Collect the ids of the limit rows that are frozen (saved and not trial).
  const frozenIds = new Set(rows.filter((l) => !l.is_trial && l.limit_id !== null && l.limit_id !== undefined).map((l) => l.limit_id));
  // Settings shared by all panels: which limits are frozen, whether only trial limits exist, and any blocking message.
  const options = { frozenIds, trialOnly: frozenIds.size === 0, blocked: blockedText(series) };

  // If the chart is a CUSUM drawn as a V-mask, build that special drawing.
  if (chartType === 'CUSUM' && view === 'vmask') {
    // Take the mask information from the answer.
    const mask = series.mask;
    // Helper that turns a list of arm positions into one value per point.
    const arm = (list) => { const at = new Map((list || []).map(([j, v]) => [j, v])); return points.map((p) => (at.has(p.i) ? finite(at.get(p.i)) : null)); };
    // Build the panel of the cumulative sum, with the V-mask of the latest point.
    const drawn = panel('Cumulative sum S of the readings, with the V-mask of the latest point', points.map((point) => ({
      // Each point supplies its cumulative sum and its signals, with no limit lines.
      point, y: finite(point.cusum), lines: { cl: null, ucl: null, lcl: null }, signals: point.signals })), options);
    // Add the two arms of the V-mask as lines, or none when the mask is missing.
    drawn.lines = mask ? [{ n: 'Arm', k: 'lim', v: arm(mask.upper_arm) }, { n: 'Arm', k: 'lim', v: arm(mask.lower_arm) }] : [];
    // Change the "no limits" status to "trial limits" because the mask is the limit here.
    drawn.state = drawn.state.map(([text, bad]) => (text.startsWith('Not judged: no limits') ? ['Trial limits: no signal listed', false] : [text, bad]));
    // Return the V-mask panel on its own.
    return [drawn];
  }
  // If the chart is a normal CUSUM, build its two panels.
  if (chartType === 'CUSUM') {
    // Take the decision limit H from the design settings.
    const H = finite(series.design?.H);
    // Helper that builds the panel for one side of the CUSUM.
    const side = (title, field, wanted) => panel(title, points.map((point) => ({
      // Each point supplies the value of that side.
      point, y: finite(point[field]),
      // Draw zero as the centre line and H as the upper limit.
      lines: { cl: finite(point[field]) === null ? null : 0, ucl: finite(point[field]) === null ? null : H, lcl: null },
      // Keep only the signals that belong to this side.
      signals: (point.signals || []).filter((s) => s.side === wanted),
    // Close the helper and add the shared settings.
    })), options);
    // Return the upward shift panel and the downward shift panel.
    return [side('C+ (shift upwards)', 'c_plus', 'high'), side('C− (shift downwards)', 'c_minus', 'low')];
  }

  // For other charts, choose which field is plotted and the panel title.
  const [field, title] = chartType === 'EWMA_PRED' && view === 'moving_cl' ? ['value', 'Reading, with the forecast as the centre line'] : PLOTTED[chartType] || ['value', ''];
  // Some answers give limits only as one limit row, not on each point (for example the T chart): that single row is drawn across.
  // Check whether none of the points carries its own limits.
  const noPointLimits = points.every((p) => Object.values(limitsOf(p)).every((v) => v === null));
  // If so and there is exactly one limit row, use it for every point.
  const single = noPointLimits && rows.length === 1 ? { cl: finite(rows[0].cl), ucl: finite(rows[0].ucl), lcl: finite(rows[0].lcl) } : null;
  // For zone charts, take the zone score of each point as a label.
  const tags = chartType === 'ZONE' ? points.map((p) => (p.score === null || p.score === undefined ? '' : String(p.score))) : null;
  // Return the single main panel.
  return [panel(title, points.map((point) => ({ point, y: finite(point[field]), lines: single ?? limitsOf(point), signals: point.signals })), { ...options, tags })];
}

/** The panel of a second answer (range, standard deviation, moving range ...). */
// Export secondPanel, which builds the extra panel (range, standard deviation and so on).
export function secondPanel(chartType, name, spread) {
  // Take the points of the second answer.
  const points = spread.points || [];
  // If there are no points, return nothing.
  if (!points.length) return null;
  // Take the limit rows of the second answer.
  const rows = spread.limits || [];
  // Collect the ids of the frozen limit rows.
  const frozenIds = new Set(rows.filter((l) => !l.is_trial && l.limit_id !== null && l.limit_id !== undefined).map((l) => l.limit_id));
  // Build the panel with the right title, using each point value and its limits.
  return panel(PANEL_TITLE[name]?.[chartType] || words(name), points.map((point) => ({ point, y: finite(point.value), lines: limitsOf(point), signals: point.signals })),
    // Pass the frozen ids and whether all the limits are trial.
    { frozenIds, trialOnly: rows.length > 0 && rows.every((l) => l.is_trial), blocked: null });
}

/**
 * The summary boxes of a panel. A line's value is shown when it is the same wherever the line exists. A point counts as judged only when the backend judged it
 * against saved frozen limits or listed a signal or warning on it: a trial-limit point with nothing listed is NOT counted, so that it never reads as a pass.
 */
// Start the helper that builds the summary boxes of a panel.
function summary(p) {
  // Helper that shows a line value if it is the same everywhere, otherwise "changes by point".
  const value = (v) => { const set = v.filter((x) => x !== null); return set.every((x) => x === set[0]) ? num(set[0]) : 'changes by point'; };
  // Count the points the backend really judged.
  const judged = p.state.filter(([text]) => text === 'No signal' || text.startsWith('Signal:') || text.startsWith('Warning:')).length;
  // Count the red points as signals.
  const signals = p.red.length;
  // Return the box for each limit line.
  return [...p.lines.map((l) => [l.n, value(l.v), false]),
    // Add a box with the number of judged points.
    ['Points judged', `${judged} of ${p.y.length}`, false],
    // Add a box with the number of signals, or "not judged" if none were judged.
    ['Signals', signals ? String(signals) : judged ? '0' : 'not judged', signals > 0]];
}

// Start a table of plain explanations for each kind of limit.
const EXPLAIN = {
  // Explanation when the limits are frozen.
  frozen: 'The backend judged the points against frozen limits and returned the signals shown. This page only draws them.',
  // Explanation when the limits are trial limits.
  trial: 'These limits are worked out from the same readings that are drawn. Where no signal is listed, that does not show the process is stable.',
  // Explanation when saved limits are marked as trial.
  'saved-trial': 'These limits are saved, but the backend marks them as trial. Where no signal is listed, that does not show the process is stable.',
  // Explanation when there are no limits.
  none: 'Without limits, no point is judged.',
};

/** One configured chart with its answers, as an item of the viewer; null when there is nothing to draw. */
// Export toItem, which turns one configured chart and its answers into an item for the viewer.
export function toItem(chart, series, seconds = [], problems = []) {
  // Build the main panels.
  const main = mainPanels(chart.chart_type, series, chart.view);
  // Add the second panels, dropping any that are empty.
  const panels = [...main, ...seconds.map(({ name, data }) => secondPanel(chart.chart_type, name, data)).filter(Boolean)]
    // Keep only panels that have at least one real value.
    .filter((p) => p.y.some((v) => v !== null));
  // If nothing can be drawn, return nothing.
  if (!panels.length) return null;
  // Add the summary boxes to each panel.
  for (const p of panels) p.tileList = summary(p);
  // Work out the kind of limits in words.
  const limits = limitState(series);
  // Write the machine and product the chart covers.
  const stream = dot(`Machine: ${chart.chart_machine_id ?? 'all of the parameter’s readings'}`, `Product: ${chart.chart_product_id ?? 'all (the chart has no product of its own)'}`);
  // Start the list of notes shown with the chart.
  const notes = [
    // First note: the description of the limits.
    limits.text,
    // Note that frozen limits exist but were not used for this time range.
    limits.kind === 'trial' && chart.has_frozen_limits ? 'This chart has saved frozen limits, but the backend did not apply them to this time range. Try a later start or end time.' : null,
    // Note that the range chart is out of control so points are not judged.
    series.interpretation_blocked ? 'The range chart is out of control, so the backend does not judge the points of this chart.' : null,
    // Note that the chart is switched off.
    chart.is_active === false ? 'This chart is switched off.' : null,
    // Note the warnings given by the backend.
    series.warnings?.length ? `Backend warnings: ${series.warnings.map(words).join('; ')}.` : null,
    // Add any extra problems that were passed in.
    ...problems,
  // Remove empty notes.
  ].filter(Boolean);
  // Return the item for the viewer.
  return {
    // The chart number, the group and the kind of limits.
    num: chart.chart_id, g: 'mine', limits: limits.kind,
    // A readable name made from the chart type and number.
    name: `${words(chart.chart_type)} · chart ${chart.chart_id}`,
    // The panels, and all notes joined into one text.
    panels, note: notes.join(' '),
    // Heading above the chart settings.
    h1: 'Chart settings',
    // A line describing the chart type, subgroup size, rule set and stream.
    use: dot(`Type ${chart.chart_type}`, chart.subgroup_size ? `Subgroups of ${chart.subgroup_size}` : null, chart.rule_set ? `Rules: ${chart.rule_set}` : null, stream),
    // Heading above the explanation of how points were judged, and the explanation itself.
    h2: 'How the points were judged', read: EXPLAIN[limits.kind],
  };
}
