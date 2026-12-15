// What the Statistics page asks the backend for: two combined, read-only GETs per selection. The backend runs each result's own route and shares the
// database reads inside each request (backend/app/services/page_statistics.py). Both carry the selected machine, product, start and end.
// RULE: every result about readings is limited to those four. A result whose route cannot take all four is not asked for, and its card says why
// (see cards.js). The only exception is the constants table, which does not depend on readings.

/** Interval levels, sent with each request so that the labels on the cards state what was actually asked for. */
// Export the confidence level used for intervals (95 percent).
export const CONFIDENCE = 0.95;
// Export the coverage level used for tolerance intervals (99 percent).
export const COVERAGE = 0.99;

/** The results in each group. 'slow' ones (curve fits and the stability check) come in their own request so that they do not hold back the rest. */
// Export RESULT_KEYS, which groups the results into quick ones and slow ones.
export const RESULT_KEYS = {
  // The quick results, first part.
  quick: ['mean', 'median', 'mode', 'range', 'variance', 'stddev', 'popvar', 'sem', 'cv', 'skewness', 'kurtosis', 'percentile', 'quartiles', 'mad', 'zscores',
    // The quick results, second part.
    'movingRange', 'meanCi', 'sigmaCi', 'tolerance', 'pooled', 'grandMean', 'subgroups', 'subgroupStats', 'constants', 'sigma', 'nonNormal', 'normality',
    // The quick results, last part.
    'modifiedZ', 'grubbs', 'dixon', 'acf', 'ljung', 'runs', 'trend'],
  // The slow results.
  slow: ['prediction', 'capability', 'boxcox', 'johnson', 'distFit'],
};

// Export buildRequests, which builds the backend requests for a selection.
export function buildRequests(ctx) {
  // Take the selection details.
  const { paramId, machineId, productId, from, to, size } = ctx;
  // Build the query that all requests share.
  const query = { from, to, machine_id: machineId, product_id: productId, subgroup_size: size, confidence: CONFIDENCE, coverage: COVERAGE };
  // Add the limits and the measuring step only if the person typed them.
  for (const k of ['lsl', 'usl', 'target', 'resolution']) if (ctx[k] !== undefined) query[k] = ctx[k];             // only when typed
  // Build one request for each result group.
  return Object.fromEntries(Object.keys(RESULT_KEYS).map((group) => [group, { path: `/api/v1/parameters/${paramId}/page-statistics`, query: { ...query, group } }]));
}
