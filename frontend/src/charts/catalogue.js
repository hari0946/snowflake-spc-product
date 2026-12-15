// Where each of the design's 57 chart entries gets REAL data. No entry has sample data. An entry either
//   preview: asks GET /api/v1/charts/preview/series (a chart of the real readings with trial limits; nothing is saved),
//   shape:   asks a read-only result about the readings themselves (histogram, box plot ...),
//   multi:   asks a read-only calculation about SEVERAL parameters together (POST /api/v1/analysis/multivariate/..., nothing is saved),
//   or has `why`: the reason this page cannot draw it from real data.
// Build one catalogue entry that says "draw this from the preview chart of this type", plus any extra settings.
const preview = (type, extra = {}) => ({ preview: { type, ...extra } });
// Build an entry for charts of grouped readings (subgroups) by marking the preview entry as grouped.
const grouped = (type, extra = {}) => preview(type, { grouped: true, ...extra });
// Build an entry for count charts (number of defects) by marking the preview entry as counts.
const counts = (type, extra = {}) => preview(type, { counts: true, ...extra });
// The two settings an EWMA chart needs from the person: lambda and L.
const EWMA = ['lambda', 'ewma_l'];
// The two settings a CUSUM chart needs from the person: k and h.
const CUSUM = ['cusum_k', 'cusum_h'];

// Build an entry for calculations that use several parameters together, remembering which calculation to ask for.
const multi = (kind) => ({ multi: kind });
// The message shown when a multi-parameter chart is chosen but only one parameter is picked.
const MULTI = 'Needs two or more parameters measured on the same unit. Tick a second parameter under “Also use”; if there is none, upload readings of a second measurement first.';

// Bring in ROUTES, the table that says which backend address each multi-parameter calculation uses.
import { ROUTES } from './multivariate.js';

// Export SOURCES, the table that says where each chart number of the design gets its real data.
export const SOURCES = {
  // Chart 33: individuals chart, showing its main panel.
  33: preview('I_MR', { panels: 'main' }),
  // Chart 34: individuals chart with fixed limits (phase 2), which needs a baseline end date.
  34: preview('I_MR', { phase2: true }),
  // Chart 35: X-bar and S chart with grouped readings.
  35: grouped('XBAR_S_VARIABLE'),
  // Chart 36: X-bar and R chart (subgroup averages and ranges).
  36: grouped('XBAR_R'),
  // Chart 37: X-bar and S chart (subgroup averages and standard deviations).
  37: grouped('XBAR_S'),
  // Chart 38: X-bar chart using the spread between subgroups.
  38: grouped('XBAR_BETWEEN'),
  // Chart 39: the second (range) panel of the X-bar and R chart.
  39: grouped('XBAR_R', { panels: 'second' }),
  // Chart 40: the second (spread) panel of the X-bar and S chart.
  40: grouped('XBAR_S', { panels: 'second' }),
  // Chart 41: chart of the variance of each subgroup.
  41: grouped('S2'),
  // Chart 42: individuals chart, main panel.
  42: preview('I_MR', { panels: 'main' }),
  // Chart 43: individuals chart using the overall standard deviation.
  43: preview('I_OVERALL', { panels: 'main' }),
  // Chart 44: the second (moving range) panel of the individuals chart.
  44: preview('I_MR', { panels: 'second' }),
  // Chart 45: median and range chart for grouped readings.
  45: grouped('MEDIAN_XR'),
  // Chart 46: midrange chart for grouped readings.
  46: grouped('MIDRANGE'),
  // Chart 47: moving average and moving range chart.
  47: grouped('MAMR'),
  // Chart 48: three-way chart (between and within subgroup spread).
  48: grouped('THREE_WAY'),
  // Chart 49: trend chart for readings that slowly rise or fall.
  49: preview('TREND'),
  // Chart 50: residual chart, which shows what is left after predicting each reading from the one before.
  50: preview('RESIDUAL_AR1'),
  // Chart 51: Z and moving range chart (readings turned into Z scores).
  51: preview('ZMR'),
  // Chart 52: X-bar chart in Z units for grouped readings.
  52: grouped('XBAR_Z'),
  // Chart 53: run chart, drawn from the read-only run chart answer.
  53: { shape: 'runChart' },
  // Chart 54: zone chart, where points get scores by how far they are from the centre.
  54: preview('ZONE'),
  // Chart 55: pre-control chart, which also needs the specification limits.
  55: { shape: 'preControl', spec: true },
  // Chart 56: modified chart for grouped readings, which also needs the specification limits.
  56: grouped('MODIFIED', { spec: true }),
  // Chart 57: Levey-Jennings chart.
  57: preview('LEVEY_JENNINGS'),
  // Chart 58: EWMA chart; the person must give lambda and L first.
  58: preview('EWMA', { design: EWMA }),
  // Chart 59: EWMA chart with steady-state limits.
  59: preview('EWMA', { design: EWMA, query: { limit_form: 'steady_state' } }),
  // Chart 60: CUSUM chart; the person must give k and h first.
  60: preview('CUSUM', { design: CUSUM }),
  // Chart 61: CUSUM chart with a head start (fast initial response).
  61: preview('CUSUM', { design: CUSUM, query: { fir_fraction: '0.5' } }),
  // Chart 62: CUSUM chart drawn as a V-mask.
  62: preview('CUSUM', { design: CUSUM, view: 'vmask', query: { view: 'vmask' } }),
  // Chart 63: CUSUM chart combined with a Shewhart limit.
  63: preview('CUSUM', { design: CUSUM, query: { shewhart_l: '3.5' } }),
  // Chart 64: EWMA prediction chart; the person must give lambda first.
  64: preview('EWMA_PRED', { design: ['lambda'] }),
  // Chart 65: EWMA prediction chart with a moving centre line.
  65: preview('EWMA_PRED', { design: ['lambda'], view: 'moving_cl', query: { view: 'moving_cl' } }),
  // Chart 66: P chart (share of defective items).
  66: counts('P_CHART'),
  // Chart 67: NP chart (number of defective items).
  67: counts('NP_CHART'),
  // Chart 68: C chart (number of defects).
  68: counts('C_CHART'),
  // Chart 69: U chart (defects per unit).
  69: counts('U_CHART'),
  // Chart 70: Laney P prime chart for count data that varies more than usual.
  70: counts('LANEY_P'),
  // Chart 71: Z chart for the share of defective items.
  71: counts('Z_P'),
  // Chart 72: G chart (number of items between defects).
  72: counts('G_CHART'),
  // Chart 73: T chart (time between events).
  73: counts('T_CHART'),
  // Chart 74: D chart for counts.
  74: counts('D_CHART'),
  // Chart 75: CCC chart (count of conforming items until a defect).
  75: counts('CCC_CHART'),
  // Chart 76: NP chart with limits worked out from probability.
  76: counts('NP_CHART', { query: { limit_form: 'probability' } }),
  // Charts 77 to 82: multi-parameter calculations (T squared, subgroup T squared, MEWMA, MCUSUM, PCA and generalised variance).
  77: multi('t2'), 78: multi('t2sub'), 79: multi('mewma'), 80: multi('mcusum'), 81: multi('pca'), 82: multi('gv'),
  // Chart 109: histogram of the readings.
  109: { shape: 'histogram' },
  // Chart 110: normal curve drawn over the histogram.
  110: { shape: 'normalCurve' },
  // Chart 111: box plot of the readings.
  111: { shape: 'boxPlot' },
  // Chart 119: probability plot to check if the readings follow a normal curve.
  119: { shape: 'probabilityPlot' },
  // Chart 148: Pareto chart of defect classes.
  148: { shape: 'pareto' },
  // Chart 157: gauge stability chart.
  157: { shape: 'gaugeStability' },
  // Chart 164: operating characteristic curve of a sampling plan.
  164: { oc: true },
};

// Export the readable names of the four settings the person can enter.
export const DESIGN_NAMES = { lambda: 'EWMA λ', ewma_l: 'EWMA L', cusum_k: 'CUSUM k', cusum_h: 'CUSUM h' };
/** Starting values of the sampling plan boxes (sample size, accept number): a common textbook example that the developer chose, NOT a plan of the plant. */
// Export the starting values of the sampling plan boxes (sample size, accept number and lot size).
export const STARTING_PLAN = { n: '50', c: '1', lot_size: '' };
// The message shown when a fixed-limit chart is chosen but no baseline end date is given.
const NEEDS_BASELINE = 'Enter where the baseline ends (the limits are fixed from the readings of the baseline period) above.';

/** Starting values of the four boxes: common textbook values that the developer chose, NOT backend values. The person changes them to their own. */
// Export the starting values of the four design boxes; the person is expected to change them.
export const STARTING_DESIGN = { lambda: '0.2', ewma_l: '3', cusum_k: '0.5', cusum_h: '5' };
// The message shown when the sampling plan numbers are missing.
const NEEDS_PLAN = 'Enter the numbers of a sampling plan (sample size n and accept number c) above.';

/** The specification limits typed in the card values sheet, sent for one request only (otherwise the backend uses the limits saved with the measurement). */
// Helper that turns typed specification limits into request settings, or an empty set when none were typed.
const typed = (limits) => (limits && (limits.lsl || limits.usl) ? { lsl: limits.lsl, usl: limits.usl } : {});

/** The request an entry needs for a selection, or {why} when something the user must give is missing. */
// Export requestFor, the function that builds the backend request for one chart entry and the current selection.
export function requestFor(source, selection) {
  // Take out all the pieces of the selection that the request may need.
  const { paramId, machineId, productId, from, to, size, ruleSet, design, others = [], limits, plan, baselineFrom, baselineTo, widen } = selection;
  // If the entry cannot be drawn from real data, return the reason instead of a request.
  if (source.why) return { why: source.why };
  // If the entry is an operating characteristic curve, build its special request.
  if (source.oc) {
    // If the sample size or accept number is missing, return the message asking for them.
    if (!plan?.n || String(plan?.c ?? '') === '') return { why: NEEDS_PLAN };
    // Return the sampling plan request, sending the sample size, accept number and lot size (only if given) as numbers.
    return { path: '/api/v1/sampling/oc-curve', body: { n: Number(plan.n), c: Number(plan.c), ...(plan.lot_size ? { lot_size: Number(plan.lot_size) } : {}) } };
  }
  // If the entry needs several parameters together, build the multi-parameter request.
  if (source.multi) {
    // If no second parameter was picked, return the message asking for one.
    if (!others.length) return { why: MULTI };
    // Look up the backend address and whether subgroups are used for this calculation.
    const { route, size: grouped } = ROUTES[source.multi];
    // Return the multi-parameter request with the parameter ids, the baseline period and the subgroup size when needed.
    return { path: `/api/v1/analysis/multivariate/${route}`, body: { param_ids: [paramId, ...others], baseline: { from, to }, ...(grouped ? { subgroup_size: Number(size) } : {}) } };
  }
  // Collect the settings that every request shares: dates, machine and product.
  const base = { from, to, machine_id: machineId, product_id: productId };
  // If the entry is a drawing about the readings themselves (histogram, box plot and so on), build that request.
  if (source.shape) {
    // Work out the start of the backend address for this parameter.
    const root = `/api/v1/parameters/${paramId}`;
    // For the Pareto chart return its own address with the defect class grouping.
    if (source.shape === 'pareto') return { path: '/api/v1/quality/pareto', query: { param_id: paramId, dimension: 'defect_class', from, to } };
    // Choose the backend address that matches the drawing wanted, starting with these shapes.
    const path = { runChart: `${root}/run-chart`, histogram: `${root}/histogram`, normalCurve: `${root}/histogram`, boxPlot: `${root}/boxplot`, probabilityPlot: `${root}/probability-plot`,
      // Continue the list of addresses, then pick the one for the chosen shape.
      preControl: `${root}/pre-control`, gaugeStability: `${root}/gauge-stability` }[source.shape];
    // For the gauge stability drawing with wide limits ticked, ask the backend to widen the limits for drift.
    if (source.shape === 'gaugeStability' && widen) return { path, query: { ...base, widen_drift: true } };
    // Return the address, adding the typed specification limits only when this drawing needs them.
    return { path, query: source.spec ? { ...base, ...typed(limits) } : base };      // the backend uses the limits saved with the measurement unless typed ones are sent
  }
  // Take the preview settings of the entry, which describe a chart drawn from the readings.
  const p = source.preview;
  // If the chart needs fixed limits but no baseline end was given, return the message asking for it.
  if (p.phase2 && !baselineTo) return { why: NEEDS_BASELINE };
  // Find the design settings (such as lambda) that the person has left empty.
  const missing = (p.design || []).filter((k) => String(design?.[k] ?? '').trim() === '');
  // If any are empty, return a message naming them rather than inventing a value.
  if (missing.length) return { why: `Enter ${missing.map((k) => DESIGN_NAMES[k]).join(' and ')} above. The backend has no value of its own, and none is made up.` };
  // Turn the typed design settings into a plain object of text values for the request.
  const settings = Object.fromEntries((p.design || []).map((k) => [k, String(design[k]).trim()]));
  // Return the preview request.
  return {
    // The backend address that draws a chart from the readings.
    path: '/api/v1/charts/preview/series',
    // The settings sent with the request.
    query: {
      // Send the parameter, chart type, shared settings and the subgroup choice.
      param_id: paramId, chart_type: p.type, ...base, subgroup_mode: p.grouped ? 'size' : 'column', subgroup_size: p.grouped ? size : undefined,
      // Send the rule set, design settings, extra settings, specification limits and the baseline dates.
      rule_set: ruleSet, ...settings, ...(p.query || {}), ...(p.spec ? typed(limits) : {}), ...(p.phase2 ? { ...(baselineFrom ? { baseline_from: baselineFrom } : {}), baseline_to: baselineTo } : {}),
      // Add the wide-limits request only for charts that are not fixed-limit charts, when the box is ticked.
      ...(widen && !p.phase2 ? { widen_drift: true } : {}),      // the backend widens only when the readings drift
    },
  };
}
