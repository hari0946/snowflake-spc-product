// One entry per card of the design reference, in its order and with its names.
// A card either reads a field of one backend answer (`from` + `pick`) or says why this page cannot fill it (`needs`).
// `pick` returns {value, note?, dim?} or null when the answer holds no number.
// Bring in the helpers that write numbers, intervals and words as readable text.
import { dot, interval, num, pText, words } from '../lib/format.js';
// Bring in the helper that finds caveats (small warnings) for a result.
import { caveats } from './caveats.js';
// Bring in the confidence and coverage levels used for the requests.
import { CONFIDENCE, COVERAGE } from './requests.js';

// Write the confidence level as text, such as "95 % confidence".
const CONF = `${Math.round(CONFIDENCE * 100)} % confidence`;
// Write the coverage level as text, such as "99 % coverage".
const COVER = `${Math.round(COVERAGE * 100)} % coverage`;

// Helper that makes a value for a card (text and note), or nothing if there is no value.
const v = (value, note) => (value === null || value === undefined ? null : { value: String(value), note });
// Helper that adds a unit such as " %" after a value, or nothing if there is no value.
const suffix = (x, s) => (x === null ? null : `${x}${s}`);
// Helper that writes a name and a number together, or nothing if there is no number.
const named = (name, x) => (num(x) === null ? null : `${name} ${num(x)}`);

// Start a helper that reads a normality test result by its name.
const test = (name) => (d) => {
  // Find the test in the answer.
  const t = d.tests?.find((x) => x.name === name);
  // If the test is missing or not valid, show nothing.
  if (!t || t.valid === false) return null;
  // If the test has a p-value, show it and say if normality was rejected.
  if (num(t.p_value) !== null) return v(pText(t.p_value), t.reject ? 'Normality rejected' : 'Normality not rejected');
  // If it has only a statistic, show that and say if normality was rejected.
  if (num(t.statistic) !== null) return v(num(t.statistic), t.reject === null ? undefined : t.reject ? 'Normality rejected' : 'Normality not rejected');
  // Otherwise show nothing.
  return null;
};

// STABILITY. The backend's stability check reads the charts of the parameter. It applies the selected start and end time, but NOT the selected machine,
// product or group size: each chart is checked with its own settings. So a value that depends on this check is always greyed, with a note that names
// those filters, and is never presented as having passed for the selection, whatever the check answered.
// Export the list of filters that the stability check ignores.
export const IGNORED_FILTERS = 'machine, product and group size';
// Export the note shown when stability was not checked.
export const STABILITY_NOTE = `Stability not checked for this selection. The chart check ignores your ${IGNORED_FILTERS} filters.`;

/** What the chart check answered, worded so that it cannot be read as a verdict on the selection. */
// Start a helper that words the answer of the chart stability check.
const chartCheck = (answer) => {
  // If no chart with frozen limits covers the time range, say so.
  if (answer === 'unknown') return 'No chart with frozen limits covers this time range.';
  // If the chart found a stability problem, say so.
  if (answer === 'unstable') return 'On its own settings it found a stability problem: not predictive.';
  // Otherwise say nothing.
  return null;
};
/** Whole sentences, joined with a space. */
// Helper that joins the stability note with other notes.
const stabilityText = (...more) => [STABILITY_NOTE, ...more].filter(Boolean).join(' ');

// Start a helper that builds the pick function of capability cards.
const capability = (read, note) => (d) => {
  // Build the value with its note.
  const out = v(read(d), note);
  // If there is no value, show nothing.
  if (!out) return null;
  // Take the capability checks (gates) of the answer.
  const g = d.gates || {};
  // If other capability checks failed, prepare a note about them.
  const otherChecks = g.stability_ok && g.gates_passed === false ? 'Other capability checks not passed.' : null;
  // Return the value, dimmed, with the stability notes added.
  return { ...out, dim: true, note: dot(out.note || null, stabilityText(chartCheck(g.stability), otherChecks)) };
};
// Helper that builds one capability card.
const cap = (g, name, read, note) => ({ g, name, from: 'capability', pick: capability(read, note) });

// Start the list of card group A (basic statistics).
const A = [
  // Card for the mean.
  ['Mean', 'mean', (d) => v(num(d.mean))],
  // Card for the median.
  ['Median', 'median', (d) => v(num(d.median))],
  // Card for the mode, with a note if there is more than one.
  ['Mode', 'mode', (d) => (d.modes?.length ? v(d.modes.map(num).join(', '), d.is_multimodal ? 'More than one mode' : undefined) : null)],
  // Card for the range, with a note if the range is not recommended.
  ['Range', 'range', (d) => v(num(d.groups?.[0]?.range), d.range_not_recommended ? 'Range is not recommended for this many readings' : undefined)],
  // Card for the sample variance.
  ['Sample variance', 'variance', (d) => v(num(d.variance))],
  // Card for the sample standard deviation, with a note when readings are few.
  ['Sample standard deviation', 'stddev', (d) => v(num(d.s), d.low_confidence ? 'Few readings: low confidence' : undefined)],
  // Card for the population variance and standard deviation.
  ['Population variance and standard deviation', 'popvar', (d) => v(dot(num(d.variance_pop), num(d.stddev_pop)), 'Variance · standard deviation')],
  // Card for the standard error of the mean.
  ['Standard error of the mean', 'sem', (d) => v(num(d.sem), d.independence_warning ? 'Readings may not be independent' : undefined)],
  // Card for the coefficient of variation as a percent.
  ['Coefficient of variation', 'cv', (d) => v(suffix(num(d.cv_pct), ' %'))],
  // Card for the skewness.
  ['Skewness', 'skewness', (d) => v(words(d.classification) || num(d.skewness), words(d.classification) ? num(d.skewness) : undefined)],
  // Card for the excess kurtosis.
  ['Excess kurtosis', 'kurtosis', (d) => v(words(d.classification) || num(d.excess_kurtosis), words(d.classification) ? num(d.excess_kurtosis) : undefined)],
  // Card for the 90th percentile.
  ['90th percentile', 'percentile', (d) => v(num(d.values?.[0]?.value), d.values?.[0]?.is_extrapolation_risk ? 'Extrapolation risk' : undefined)],
  // Card for the quartiles and the interquartile range.
  ['Quartiles and IQR', 'quartiles', (d) => v(num(d.iqr), num(d.q1) === null ? undefined : `IQR · Q1 ${num(d.q1)} · Q3 ${num(d.q3)}`)],
  // Card for the median absolute deviation.
  ['Median absolute deviation (MAD)', 'mad', (d) => v(num(d.mad))],
  // Card for the Z-score farthest from the mean.
  ['Z-score: reading farthest from the mean', 'zscores', (d) => {
    // Take all Z-scores that are numbers.
    const zs = (d.points || []).map((p) => p.z).filter((z) => num(z) !== null);
    // If there are none, show nothing.
    if (!zs.length) return null;
    // Show the Z-score with the biggest size.
    return v(num(zs.reduce((a, b) => (Math.abs(b) > Math.abs(a) ? b : a))), 'Mean and standard deviation of these readings');
  }],
  // Card for the moving range.
  ['Moving range', 'movingRange', (d) => v(num(d.mr_bar), 'Average moving range')],
  // Card for the pooled standard deviation.
  ['Pooled standard deviation', 'pooled', (d) => v(num(d.s_pooled))],
  // Card for the weighted grand mean.
  ['Weighted grand mean', 'grandMean', (d) => v(num(d.grand_mean))],
  // Card for the confidence interval of the mean.
  ['Confidence interval for the mean', 'meanCi', (d) => v(interval(d.lower, d.upper), CONF)],
  // Card for the confidence interval of the standard deviation.
  ['Confidence interval for the standard deviation', 'sigmaCi', (d) => v(interval(d.lower, d.upper), dot(CONF, d.normality_warning ? 'normality doubtful' : null))],
  // Card for the tolerance interval.
  ['Tolerance interval', 'tolerance', (d) => v(interval(d.lower, d.upper), dot(CONF, COVER, d.normality_warning ? 'normality doubtful' : null))],
  // Card for the prediction interval.
  ['Prediction interval', 'prediction', (d) => {
    // Build the interval with its notes.
    const out = v(interval(d.lower, d.upper), dot(CONF, 'next reading', d.normality_warning ? 'normality doubtful' : null));
    // Show it dimmed with the stability note.
    return out && { ...out, dim: true, note: dot(out.note, stabilityText(chartCheck(d.stability_gate))) };
  }],
// End the list and turn each row into a card of group A.
].map(([name, from, pick]) => ({ g: 'A', name, from, pick }));

// Helper that builds a card for a table constant.
const constant = (name, text, read) => ({ g: 'B', name, from: 'constants', pick: (d) => v(read(d), text(d)) });
// The note for table constants that depend on the subgroup size.
const forN = (d) => `Table constant for subgroups of ${d.n}; not calculated from readings`;
// Start the list of card group B (subgroups and constants).
const B = [
  // Card for the sequential subgroups.
  { g: 'B', name: 'Sequential subgroups', from: 'subgroups', pick: (d) => v(d.k, dot(`Subgroups of ${d.subgroup_size}`, d.n_leftover ? `${d.n_leftover} readings left over` : null)) },
  // Card for the mean, range and standard deviation of the last subgroup.
  { g: 'B', name: 'Subgroup mean, range and standard deviation', from: 'subgroupStats', pick: (d) => { const p = d.points?.[d.points.length - 1]; return p ? v(dot(num(p.xbar), num(p.r), num(p.s)), 'Latest subgroup: mean · range · s') : null; } },
  // Two values. The average spread (R-bar, S-bar) has no backend route for selected readings: the backend works it out only over a chart's baseline window.
  // It is shown as a dash with that reason and is never calculated here.
  // Card for the grand mean and the average spread.
  { g: 'B', name: 'Grand mean and average spread', from: 'grandMean', pick: (d) => v(num(d.grand_mean) === null ? null : `${num(d.grand_mean)} \u00b7 \u2014`,
    // The note that no spread is given outside a chart baseline.
    'Grand mean \u00b7 average spread. No spread: the backend gives it only for a chart\u2019s baseline window.') },
  // Card for the constant d2.
  constant('d2(n)', forN, (d) => num(d.d2)),
  // Card for the constant d3.
  constant('d3(n)', forN, (d) => num(d.d3)),
  // Card for the constant c4.
  constant('c4(n)', forN, (d) => num(d.c4)),
  // Card for the constants A2 and A3.
  constant('A2 and A3', forN, (d) => dot(named('A2', d.A2), named('A3', d.A3))),
  // Card for the constants D3 and D4.
  constant('D3 and D4', forN, (d) => dot(named('D3', d.D3), named('D4', d.D4))),
  // Card for the constants B3 and B4.
  constant('B3 and B4', forN, (d) => dot(named('B3', d.B3), named('B4', d.B4))),
  // Card for the sigma estimates.
  { g: 'B', name: 'Sigma estimates', from: 'sigma', pick: (d) => { const ok = (d.estimates || []).filter((e) => num(e.sigma) !== null); return ok.length ? v(dot(...ok.map((e) => num(e.sigma))), ok.map((e) => e.method).join(' · ')) : null; } },
];

// The message for cards that need two or more parameters.
const TWO_PARAMS = 'Needs two or more parameters measured on the same unit.';
// Build the cards of group F, which need two or more parameters.
const F = ['Mahalanobis distance', 'Multivariate capability (MCp)'].map((name) => ({ g: 'F', name, needs: TWO_PARAMS }));

// The message for cards that cannot use a product filter.
const NO_COUNT_FILTER = 'Inspection counts have no product, so they cannot be limited to this selection.';
// Helper that says how many readings are outside the limits.
const observedNote = (d) => (d.observed ? `${d.observed.n_below + d.observed.n_above} of ${d.observed.n} outside the limits` : undefined);
// Start the list of card group G (capability).
const G = [
  // Card for the within sigma.
  cap('G', 'Within sigma', (d) => num(d.sigma_within)),
  // Card for the overall sigma.
  cap('G', 'Overall sigma', (d) => num(d.sigma_overall)),
  // Card for CPU and CPL.
  cap('G', 'CPU and CPL', (d) => dot(num(d.cpu), num(d.cpl)), 'CPU · CPL'),
  // Card for Cp.
  cap('G', 'Cp', (d) => num(d.cp)),
  // Card for Cpk.
  cap('G', 'Cpk', (d) => num(d.cpk)),
  // Card for PPU, PPL, Pp and Ppk.
  cap('G', 'PPU, PPL, Pp, Ppk', (d) => num(d.ppk), 'Ppk'),
  // Card for Cpm.
  cap('G', 'Cpm (Taguchi)', (d) => num(d.cpm)),
  // Card for Cpmk.
  cap('G', 'Cpmk', (d) => num(d.cpmk)),
  // Card for the capability ratio Cr.
  cap('G', 'Capability ratio Cr', (d) => num(d.cr)),
  // Card for the centring index K.
  cap('G', 'Centring index K', (d) => num(d.k)),
  // Card for the Z values.
  cap('G', 'Z-USL, Z-LSL, Z-bench', (d) => num(d.z_bench_within), 'Z-bench, within sigma'),
  // Card for the sigma level.
  cap('G', 'Sigma level', (d) => num(d.sigma_level)),
  // Card for the Z shift.
  cap('G', 'Z shift', (d) => num(d.z_shift_actual)),
  // Card for the observed parts per million.
  { g: 'G', name: 'Observed parts per million', from: 'capability', pick: (d) => { const x = num(d.observed?.ppm_total); return v(suffix(x, ' ppm'), observedNote(d)); } },
  // Card for the expected parts per million.
  cap('G', 'Expected parts per million', (d) => suffix(num(d.expected?.ppm_total_within), ' ppm'), 'Normal model, within sigma'),
  // Card for the yield.
  cap('G', 'Yield', (d) => suffix(num(d.yield_expected_within_pct), ' %'), 'Expected, within sigma'),
  // Card for DPU, DPO and DPMO, which cannot be calculated here.
  { g: 'G', name: 'DPU, DPO, DPMO', needs: NO_COUNT_FILTER },
  // Card for first-pass yield, which needs more input.
  { g: 'G', name: 'First-pass yield, rolled throughput yield', needs: 'Needs the yield of each process step.' },
  // Card for the percentile method for non-normal data.
  { g: 'G', name: 'Percentile method (non-normal)', from: 'nonNormal', pick: (d) => {
    // Build the value from Ppk and the distribution name.
    const out = v(num(d.ppk), dot('Ppk', words(d.distribution)));
    // Show it dimmed, noting that stability is not checked.
    return out && { ...out, dim: true, note: dot(out.note, 'No stability check is made for this value.') };
  } },
  // Card for the Box-Cox transformation.
  { g: 'G', name: 'Box-Cox transformation', from: 'boxcox', pick: (d) => {
    // Prepare a note if the backend reports a loss of precision.
    const precision = d.warnings?.includes('PRECISION_LOSS') ? 'The backend reports a loss of precision.' : null;
    // If the transformation is not adequate, build the warning.
    if (d.adequate === false) {
      // Build the lambda value with the warning.
      const out = v(num(d.lambda_hat), ['Lambda. Not adequate: it is at the edge of the search range (−5 to 5). Do not use this transformation.', precision].filter(Boolean).join(' '));
      // Show it dimmed.
      return out && { ...out, dim: true };
    }
    // Otherwise show lambda with its notes.
    return v(num(d.lambda_hat), dot('Lambda', d.transform_needed === false ? 'no transformation needed' : null, precision));
  } },
  // Card for the Johnson transformation.
  { g: 'G', name: 'Johnson transformation', from: 'johnson', pick: (d) => (d.transformable === false ? null : v(d.family, 'Fitted family')) },
  // Card for capability of count data, which cannot be calculated here.
  { g: 'G', name: 'Capability for count data', needs: NO_COUNT_FILTER },
  // Card for the capability confidence intervals.
  cap('G', 'Capability confidence intervals', (d) => interval(d.cp_lower, d.cp_upper), `Cp \u00b7 ${CONF}`),
  // Card for the Taguchi loss function, which needs more input.
  { g: 'G', name: 'Taguchi loss function', needs: 'Needs the cost of a unit at each specification limit.' },
];

// The readable names of the trend directions.
const TREND = { rising: 'Rising trend', falling: 'Falling trend', none: 'No trend shown' };
// The message for tests that need a reference distribution.
const REFERENCE_DIST = 'Needs a reference distribution that you choose.';
// Start the list of card group H (tests).
const H = [
  // Card for the Shapiro-Wilk test.
  { g: 'H', name: 'Shapiro–Wilk test', from: 'normality', pick: test('shapiro_wilk') },
  // Card for the Anderson-Darling test.
  { g: 'H', name: 'Anderson–Darling test', from: 'normality', pick: test('anderson_darling') },
  // Card for the D'Agostino K squared test.
  { g: 'H', name: 'D\'Agostino K²', from: 'normality', pick: test('dagostino_k2') },
  // Card for the Jarque-Bera test.
  { g: 'H', name: 'Jarque–Bera test', from: 'normality', pick: test('jarque_bera') },
  // Card for the Kolmogorov-Smirnov test, which needs a reference.
  { g: 'H', name: 'Kolmogorov–Smirnov', needs: REFERENCE_DIST },
  // Card for the Lilliefors and Ryan-Joiner tests.
  { g: 'H', name: 'Lilliefors and Ryan–Joiner', from: 'normality', pick: (d) => { const l = d.tests?.find((t) => t.name === 'lilliefors'); const r = d.tests?.find((t) => t.name === 'ryan_joiner'); return v(dot(l?.valid !== false ? pText(l?.p_value) : null, r?.valid !== false && num(r?.statistic) !== null ? `r = ${num(r.statistic)}` : null), 'Lilliefors · Ryan–Joiner'); } },
  // Card for the chi-square goodness of fit, which needs more input.
  { g: 'H', name: 'Chi-square goodness of fit', needs: 'Needs observed and expected counts.' },
  // Card for AIC and BIC.
  { g: 'H', name: 'AIC and BIC', from: 'distFit', pick: (d) => { const c = d.candidates?.find((x) => x.dist === d.selected); return c ? v(`AIC ${num(c.aic)}`, `${words(c.dist)} · BIC ${num(c.bic)}`) : null; } },
  // Card for the Grubbs outlier test.
  { g: 'H', name: 'Grubbs outlier test', from: 'grubbs', pick: (d) => (d.valid === false ? null
    // Show the G value, the p-value and whether an outlier was found.
    : v(num(d.g) === null ? null : `G = ${num(d.g)}`, dot(pText(d.p_value), d.is_outlier ? `Outlier: ${num(d.suspect?.value)}` : 'No outlier shown'))) },
  // Card for Dixon's Q test.
  { g: 'H', name: 'Dixon\'s Q test', from: 'dixon', pick: (d) => (d.valid === false ? null
    // Show the Q value, the critical value and whether an outlier was found.
    : v(num(d.q) === null ? null : `Q = ${num(d.q)}`, dot(num(d.q_critical) === null ? null : `Critical ${num(d.q_critical)}`, d.is_outlier ? `Outlier: ${num(d.suspect_value)}` : 'No outlier shown'))) },
  // Card for the modified Z-score.
  { g: 'H', name: 'Modified z-score', from: 'modifiedZ', pick: (d) => { const ms = (d.points || []).map((p) => p.m).filter((m) => num(m) !== null); return ms.length ? v(num(ms.reduce((a, b) => (Math.abs(b) > Math.abs(a) ? b : a))), `Largest score · ${d.n_flagged} flagged`) : null; } },
  // Card for the autocorrelation function.
  { g: 'H', name: 'Autocorrelation function', from: 'acf', pick: (d) => v(words(d.verdict) || num(d.r1), num(d.r1) === null ? undefined : `Lag 1: r = ${num(d.r1)}`) },
  // Card for the Ljung-Box test.
  { g: 'H', name: 'Ljung–Box test', from: 'ljung', pick: (d) => v(pText(d.p_value), d.reject ? 'Readings are not independent' : 'No dependence shown') },
  // Card for the Durbin-Watson test, which the backend does not give.
  { g: 'H', name: 'Durbin–Watson', needs: 'The backend has no route that returns this statistic for readings.' },
  // Card for the runs test.
  { g: 'H', name: 'Runs test', from: 'runs', pick: (d) => (d.valid === false ? null : v(num(d.runs) === null ? null : `${d.runs} runs`, pText(d.p_value))) },
  // Card for the Mann-Kendall trend test.
  { g: 'H', name: 'Mann–Kendall trend test', from: 'trend', pick: (d) => v(num(d.s) === null ? null : `S = ${num(d.s)}`, dot(pText(d.p_value), TREND[d.direction])) },
];

// The message for tests that need groups.
const TWO_GROUPS = 'Needs groups or a second variable that you choose.';
// Start the list of card group I (comparison tests), written as names only.
const I = ['One-sample t-test', 'Two-sample t-test (pooled)', 'Welch t-test', 'Paired t-test', 'F-test for two variances', 'Levene\'s test', 'Bartlett\'s test',
  // More names of tests.
  'One-way ANOVA', 'Tukey comparison', 'Kruskal–Wallis', 'Mann–Whitney', 'Tests for proportions', 'Chi-square test of independence', 'Pearson correlation',
  // More names of tests, and the end of the list of names.
  'Spearman correlation', 'Simple regression', 'Multiple regression', 'Power and sample size', 'Variance components']
  // Turn each name into a card that says what input it needs.
  .map((name) => ({ g: 'I', name, needs: name === 'One-sample t-test' ? 'Needs a test value that you choose.' : name === 'Power and sample size' ? 'Needs an effect size and the power you want.' : TWO_GROUPS }));

// The message for gauge cards that cover the whole parameter.
const WHOLE_PARAMETER = 'The gauge status covers the whole parameter and cannot be limited to this product and time window.';
// The message for gauge cards that need a chosen study.
const STUDY = 'Needs a gauge study of this kind to be chosen.';
// Start the list of card group J (measurement system).
const J = [
  // Card for Gauge R&R by the ANOVA method.
  { g: 'J', name: 'Gauge R&R (ANOVA method)', needs: WHOLE_PARAMETER },
  // Card for Gauge R&R by the average and range method.
  { g: 'J', name: 'Gauge R&R (average and range method)', needs: STUDY },
  // Card for the percent of tolerance.
  { g: 'J', name: '% of tolerance', needs: WHOLE_PARAMETER },
  // Cards for bias, linearity, type 1 study and attribute agreement.
  ...['Bias', 'Linearity', 'Type 1 gauge study', 'Attribute agreement (kappa)'].map((name) => ({ g: 'J', name, needs: STUDY })),
  // Card for measurement uncertainty.
  { g: 'J', name: 'Measurement uncertainty', needs: 'Needs the uncertainty sources.' },
];

// The message for cards that need design inputs.
const DESIGN = 'Needs design inputs that you choose.';
// Names of the cards of group K (chart design).
const K = ['Average run length in control', 'Average run length after a shift', 'Chance an X-bar chart detects a shift', 'Average time to signal', 'Sample size to detect a shift',
  // More names, then turn each into a card that needs design inputs.
  'Combined false-alarm rate of several rules'].map((name) => ({ g: 'K', name, needs: DESIGN }));

// Names of the cards of group L (other methods), turned into cards that need other data.
const L = ['AOQ, AOQL, ATI', 'Variables sampling plan', 'Sequential sampling (SPRT)', 'Weibull reliability', 'MTBF and availability', 'OEE', 'Cost of poor quality',
  // More names of group L cards.
  'Factorial effects', 'Response surface model', 'Taguchi signal-to-noise ratio'].map((name) => ({ g: 'L', name, needs: 'Needs data or inputs that are not part of these readings.' }));

// Export CARDS, the full list of all cards in order.
export const CARDS = [...A, ...B, ...F, ...G, ...H, ...I, ...J, ...K, ...L];

/** What a card shows, from the state of the requests. kind: loading | value | none (with the reason). */
// Export cardState, which works out what a card shows.
export function cardState(card, results, selection) {
  // If the card needs input from the person, say so.
  if (card.needs) return { kind: 'none', reason: card.needs, input: true };
  // Take the result for this card.
  const r = results?.[card.from];
  // If there is no result yet, ask to choose readings.
  if (!r) return { kind: 'none', reason: 'Choose readings to calculate this.' };
  // If it is loading, show that.
  if (r.status === 'loading') return { kind: 'loading' };
  // If it was skipped, show the reason.
  if (r.status === 'skipped') return { kind: 'none', reason: r.reason };
  // If it failed, show the error.
  if (r.status === 'error') return { kind: 'none', reason: r.error.detail, code: r.error.code, failed: r.error.status >= 500 || r.error.status === 0 };
  // Pick the value for the card from the answer.
  const out = card.pick(r.data, selection);
  // If there is a value, add its caveats.
  if (out) {
    // Find the caveats.
    const said = caveats(card, r.data);
    // Check whether limits typed by the person were used.
    const typed = (card.from === 'capability' || card.from === 'nonNormal') && ['lsl', 'usl', 'target'].some((k) => selection?.[k] !== undefined);
    // If so, say that the limits are not saved.
    if (typed) said.texts.unshift('Uses the limits you typed (not saved).');
    // If the measuring step was typed, say that too.
    if (card.from === 'mode' && selection?.resolution !== undefined) said.texts.unshift('Uses the measuring step you gave (not saved).');
    // If there is nothing to add, return the value as it is.
    if (!said.texts.length && !said.doubt) return { kind: 'value', ...out };
    // Otherwise return the value with the caveats added to its note.
    return { kind: 'value', ...out, dim: out.dim || said.doubt || undefined, note: [out.note, ...said.texts].filter(Boolean).join(' · ') };
  }
  // If there is no value, return the reason.
  return { kind: 'none', reason: r.data?.hint || words(r.data?.reason_code) || 'No single number for these readings.' };
}
