// What the Statistics page asks the backend for: two combined, read-only GETs per selection. The backend runs each result's own route and shares the
// database reads inside each request (backend/app/services/page_statistics.py). Both carry the selected machine, product, start and end.
// RULE: every result about readings is limited to those four. A result whose route cannot take all four is not asked for, and its card says why
// (see cards.js). The only exception is the constants table, which does not depend on readings.

/** Interval levels, sent with each request so that the labels on the cards state what was actually asked for. */
export const CONFIDENCE = 0.95;
export const COVERAGE = 0.99;

/** The results in each group. 'slow' ones (curve fits and the stability check) come in their own request so that they do not hold back the rest. */
export const RESULT_KEYS = {
  quick: ['mean', 'median', 'mode', 'range', 'variance', 'stddev', 'popvar', 'sem', 'cv', 'skewness', 'kurtosis', 'percentile', 'quartiles', 'mad', 'zscores',
    'movingRange', 'meanCi', 'sigmaCi', 'tolerance', 'pooled', 'grandMean', 'subgroups', 'subgroupStats', 'constants', 'sigma', 'nonNormal', 'normality',
    'modifiedZ', 'grubbs', 'dixon', 'acf', 'ljung', 'runs', 'trend'],
  slow: ['prediction', 'capability', 'boxcox', 'johnson', 'distFit'],
};

export function buildRequests(ctx) {
  const { paramId, machineId, productId, from, to, size } = ctx;
  const query = { from, to, machine_id: machineId, product_id: productId, subgroup_size: size, confidence: CONFIDENCE, coverage: COVERAGE };
  for (const k of ['lsl', 'usl', 'target', 'resolution']) if (ctx[k] !== undefined) query[k] = ctx[k];             // only when typed
  return Object.fromEntries(Object.keys(RESULT_KEYS).map((group) => [group, { path: `/api/v1/parameters/${paramId}/page-statistics`, query: { ...query, group } }]));
}
