// Where each of the design's 57 chart entries gets REAL data. No entry has sample data. An entry either
//   preview: asks GET /api/v1/charts/preview/series (a chart of the real readings with trial limits; nothing is saved),
//   shape:   asks a read-only result about the readings themselves (histogram, box plot ...),
//   multi:   asks a read-only calculation about SEVERAL parameters together (POST /api/v1/analysis/multivariate/..., nothing is saved),
//   or has `why`: the reason this page cannot draw it from real data.
const preview = (type, extra = {}) => ({ preview: { type, ...extra } });
const grouped = (type, extra = {}) => preview(type, { grouped: true, ...extra });
const counts = (type, extra = {}) => preview(type, { counts: true, ...extra });
const EWMA = ['lambda', 'ewma_l'];
const CUSUM = ['cusum_k', 'cusum_h'];

const multi = (kind) => ({ multi: kind });
const MULTI = 'Needs two or more parameters measured on the same unit. Tick a second parameter under “Also use”; if there is none, upload readings of a second measurement first.';

import { ROUTES } from './multivariate.js';

export const SOURCES = {
  33: preview('I_MR', { panels: 'main' }),
  34: preview('I_MR', { phase2: true }),
  35: grouped('XBAR_S_VARIABLE'),
  36: grouped('XBAR_R'),
  37: grouped('XBAR_S'),
  38: grouped('XBAR_BETWEEN'),
  39: grouped('XBAR_R', { panels: 'second' }),
  40: grouped('XBAR_S', { panels: 'second' }),
  41: grouped('S2'),
  42: preview('I_MR', { panels: 'main' }),
  43: preview('I_OVERALL', { panels: 'main' }),
  44: preview('I_MR', { panels: 'second' }),
  45: grouped('MEDIAN_XR'),
  46: grouped('MIDRANGE'),
  47: grouped('MAMR'),
  48: grouped('THREE_WAY'),
  49: preview('TREND'),
  50: preview('RESIDUAL_AR1'),
  51: preview('ZMR'),
  52: grouped('XBAR_Z'),
  53: { shape: 'runChart' },
  54: preview('ZONE'),
  55: { shape: 'preControl', spec: true },
  56: grouped('MODIFIED', { spec: true }),
  57: preview('LEVEY_JENNINGS'),
  58: preview('EWMA', { design: EWMA }),
  59: preview('EWMA', { design: EWMA, query: { limit_form: 'steady_state' } }),
  60: preview('CUSUM', { design: CUSUM }),
  61: preview('CUSUM', { design: CUSUM, query: { fir_fraction: '0.5' } }),
  62: preview('CUSUM', { design: CUSUM, view: 'vmask', query: { view: 'vmask' } }),
  63: preview('CUSUM', { design: CUSUM, query: { shewhart_l: '3.5' } }),
  64: preview('EWMA_PRED', { design: ['lambda'] }),
  65: preview('EWMA_PRED', { design: ['lambda'], view: 'moving_cl', query: { view: 'moving_cl' } }),
  66: counts('P_CHART'),
  67: counts('NP_CHART'),
  68: counts('C_CHART'),
  69: counts('U_CHART'),
  70: counts('LANEY_P'),
  71: counts('Z_P'),
  72: counts('G_CHART'),
  73: counts('T_CHART'),
  74: counts('D_CHART'),
  75: counts('CCC_CHART'),
  76: counts('NP_CHART', { query: { limit_form: 'probability' } }),
  77: multi('t2'), 78: multi('t2sub'), 79: multi('mewma'), 80: multi('mcusum'), 81: multi('pca'), 82: multi('gv'),
  109: { shape: 'histogram' },
  110: { shape: 'normalCurve' },
  111: { shape: 'boxPlot' },
  119: { shape: 'probabilityPlot' },
  148: { shape: 'pareto' },
  157: { shape: 'gaugeStability' },
  164: { oc: true },
};

export const DESIGN_NAMES = { lambda: 'EWMA λ', ewma_l: 'EWMA L', cusum_k: 'CUSUM k', cusum_h: 'CUSUM h' };
/** Starting values of the sampling plan boxes (sample size, accept number): a common textbook example that the developer chose, NOT a plan of the plant. */
export const STARTING_PLAN = { n: '50', c: '1', lot_size: '' };
const NEEDS_BASELINE = 'Enter where the baseline ends (the limits are fixed from the readings of the baseline period) above.';

/** Starting values of the four boxes: common textbook values that the developer chose, NOT backend values. The person changes them to their own. */
export const STARTING_DESIGN = { lambda: '0.2', ewma_l: '3', cusum_k: '0.5', cusum_h: '5' };
const NEEDS_PLAN = 'Enter the numbers of a sampling plan (sample size n and accept number c) above.';

/** The specification limits typed in the card values sheet, sent for one request only (otherwise the backend uses the limits saved with the measurement). */
const typed = (limits) => (limits && (limits.lsl || limits.usl) ? { lsl: limits.lsl, usl: limits.usl } : {});

/** The request an entry needs for a selection, or {why} when something the user must give is missing. */
export function requestFor(source, selection) {
  const { paramId, machineId, productId, from, to, size, ruleSet, design, others = [], limits, plan, baselineFrom, baselineTo, widen } = selection;
  if (source.why) return { why: source.why };
  if (source.oc) {
    if (!plan?.n || String(plan?.c ?? '') === '') return { why: NEEDS_PLAN };
    return { path: '/api/v1/sampling/oc-curve', body: { n: Number(plan.n), c: Number(plan.c), ...(plan.lot_size ? { lot_size: Number(plan.lot_size) } : {}) } };
  }
  if (source.multi) {
    if (!others.length) return { why: MULTI };
    const { route, size: grouped } = ROUTES[source.multi];
    return { path: `/api/v1/analysis/multivariate/${route}`, body: { param_ids: [paramId, ...others], baseline: { from, to }, ...(grouped ? { subgroup_size: Number(size) } : {}) } };
  }
  const base = { from, to, machine_id: machineId, product_id: productId };
  if (source.shape) {
    const root = `/api/v1/parameters/${paramId}`;
    if (source.shape === 'pareto') return { path: '/api/v1/quality/pareto', query: { param_id: paramId, dimension: 'defect_class', from, to } };
    const path = { runChart: `${root}/run-chart`, histogram: `${root}/histogram`, normalCurve: `${root}/histogram`, boxPlot: `${root}/boxplot`, probabilityPlot: `${root}/probability-plot`,
      preControl: `${root}/pre-control`, gaugeStability: `${root}/gauge-stability` }[source.shape];
    if (source.shape === 'gaugeStability' && widen) return { path, query: { ...base, widen_drift: true } };
    return { path, query: source.spec ? { ...base, ...typed(limits) } : base };      // the backend uses the limits saved with the measurement unless typed ones are sent
  }
  const p = source.preview;
  if (p.phase2 && !baselineTo) return { why: NEEDS_BASELINE };
  const missing = (p.design || []).filter((k) => String(design?.[k] ?? '').trim() === '');
  if (missing.length) return { why: `Enter ${missing.map((k) => DESIGN_NAMES[k]).join(' and ')} above. The backend has no value of its own, and none is made up.` };
  const settings = Object.fromEntries((p.design || []).map((k) => [k, String(design[k]).trim()]));
  return {
    path: '/api/v1/charts/preview/series',
    query: {
      param_id: paramId, chart_type: p.type, ...base, subgroup_mode: p.grouped ? 'size' : 'column', subgroup_size: p.grouped ? size : undefined,
      rule_set: ruleSet, ...settings, ...(p.query || {}), ...(p.spec ? typed(limits) : {}), ...(p.phase2 ? { ...(baselineFrom ? { baseline_from: baselineFrom } : {}), baseline_to: baselineTo } : {}),
      ...(widen && !p.phase2 ? { widen_drift: true } : {}),      // the backend widens only when the readings drift
    },
  };
}
