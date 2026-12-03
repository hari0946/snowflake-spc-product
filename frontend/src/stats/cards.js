// One entry per card of the design reference, in its order and with its names.
// A card either reads a field of one backend answer (`from` + `pick`) or says why this page cannot fill it (`needs`).
// `pick` returns {value, note?, dim?} or null when the answer holds no number.
import { dot, interval, num, pText, words } from '../lib/format.js';
import { caveats } from './caveats.js';
import { CONFIDENCE, COVERAGE } from './requests.js';

const CONF = `${Math.round(CONFIDENCE * 100)} % confidence`;
const COVER = `${Math.round(COVERAGE * 100)} % coverage`;

const v = (value, note) => (value === null || value === undefined ? null : { value: String(value), note });
const suffix = (x, s) => (x === null ? null : `${x}${s}`);
const named = (name, x) => (num(x) === null ? null : `${name} ${num(x)}`);

const test = (name) => (d) => {
  const t = d.tests?.find((x) => x.name === name);
  if (!t || t.valid === false) return null;
  if (num(t.p_value) !== null) return v(pText(t.p_value), t.reject ? 'Normality rejected' : 'Normality not rejected');
  if (num(t.statistic) !== null) return v(num(t.statistic), t.reject === null ? undefined : t.reject ? 'Normality rejected' : 'Normality not rejected');
  return null;
};

// STABILITY. The backend's stability check reads the charts of the parameter. It applies the selected start and end time, but NOT the selected machine,
// product or group size: each chart is checked with its own settings. So a value that depends on this check is always greyed, with a note that names
// those filters, and is never presented as having passed for the selection, whatever the check answered.
export const IGNORED_FILTERS = 'machine, product and group size';
export const STABILITY_NOTE = `Stability not checked for this selection. The chart check ignores your ${IGNORED_FILTERS} filters.`;

/** What the chart check answered, worded so that it cannot be read as a verdict on the selection. */
const chartCheck = (answer) => {
  if (answer === 'unknown') return 'No chart with frozen limits covers this time range.';
  if (answer === 'unstable') return 'On its own settings it found a stability problem: not predictive.';
  return null;
};
/** Whole sentences, joined with a space. */
const stabilityText = (...more) => [STABILITY_NOTE, ...more].filter(Boolean).join(' ');

const capability = (read, note) => (d) => {
  const out = v(read(d), note);
  if (!out) return null;
  const g = d.gates || {};
  const otherChecks = g.stability_ok && g.gates_passed === false ? 'Other capability checks not passed.' : null;
  return { ...out, dim: true, note: dot(out.note || null, stabilityText(chartCheck(g.stability), otherChecks)) };
};
const cap = (g, name, read, note) => ({ g, name, from: 'capability', pick: capability(read, note) });

const A = [
  ['Mean', 'mean', (d) => v(num(d.mean))],
  ['Median', 'median', (d) => v(num(d.median))],
  ['Mode', 'mode', (d) => (d.modes?.length ? v(d.modes.map(num).join(', '), d.is_multimodal ? 'More than one mode' : undefined) : null)],
  ['Range', 'range', (d) => v(num(d.groups?.[0]?.range), d.range_not_recommended ? 'Range is not recommended for this many readings' : undefined)],
  ['Sample variance', 'variance', (d) => v(num(d.variance))],
  ['Sample standard deviation', 'stddev', (d) => v(num(d.s), d.low_confidence ? 'Few readings: low confidence' : undefined)],
  ['Population variance and standard deviation', 'popvar', (d) => v(dot(num(d.variance_pop), num(d.stddev_pop)), 'Variance · standard deviation')],
  ['Standard error of the mean', 'sem', (d) => v(num(d.sem), d.independence_warning ? 'Readings may not be independent' : undefined)],
  ['Coefficient of variation', 'cv', (d) => v(suffix(num(d.cv_pct), ' %'))],
  ['Skewness', 'skewness', (d) => v(words(d.classification) || num(d.skewness), words(d.classification) ? num(d.skewness) : undefined)],
  ['Excess kurtosis', 'kurtosis', (d) => v(words(d.classification) || num(d.excess_kurtosis), words(d.classification) ? num(d.excess_kurtosis) : undefined)],
  ['90th percentile', 'percentile', (d) => v(num(d.values?.[0]?.value), d.values?.[0]?.is_extrapolation_risk ? 'Extrapolation risk' : undefined)],
  ['Quartiles and IQR', 'quartiles', (d) => v(num(d.iqr), num(d.q1) === null ? undefined : `IQR · Q1 ${num(d.q1)} · Q3 ${num(d.q3)}`)],
  ['Median absolute deviation (MAD)', 'mad', (d) => v(num(d.mad))],
  ['Z-score: reading farthest from the mean', 'zscores', (d) => {
    const zs = (d.points || []).map((p) => p.z).filter((z) => num(z) !== null);
    if (!zs.length) return null;
    return v(num(zs.reduce((a, b) => (Math.abs(b) > Math.abs(a) ? b : a))), 'Mean and standard deviation of these readings');
  }],
  ['Moving range', 'movingRange', (d) => v(num(d.mr_bar), 'Average moving range')],
  ['Pooled standard deviation', 'pooled', (d) => v(num(d.s_pooled))],
  ['Weighted grand mean', 'grandMean', (d) => v(num(d.grand_mean))],
  ['Confidence interval for the mean', 'meanCi', (d) => v(interval(d.lower, d.upper), CONF)],
  ['Confidence interval for the standard deviation', 'sigmaCi', (d) => v(interval(d.lower, d.upper), dot(CONF, d.normality_warning ? 'normality doubtful' : null))],
  ['Tolerance interval', 'tolerance', (d) => v(interval(d.lower, d.upper), dot(CONF, COVER, d.normality_warning ? 'normality doubtful' : null))],
  ['Prediction interval', 'prediction', (d) => {
    const out = v(interval(d.lower, d.upper), dot(CONF, 'next reading', d.normality_warning ? 'normality doubtful' : null));
    return out && { ...out, dim: true, note: dot(out.note, stabilityText(chartCheck(d.stability_gate))) };
  }],
].map(([name, from, pick]) => ({ g: 'A', name, from, pick }));

const constant = (name, text, read) => ({ g: 'B', name, from: 'constants', pick: (d) => v(read(d), text(d)) });
const forN = (d) => `Table constant for subgroups of ${d.n}; not calculated from readings`;
const B = [
  { g: 'B', name: 'Sequential subgroups', from: 'subgroups', pick: (d) => v(d.k, dot(`Subgroups of ${d.subgroup_size}`, d.n_leftover ? `${d.n_leftover} readings left over` : null)) },
  { g: 'B', name: 'Subgroup mean, range and standard deviation', from: 'subgroupStats', pick: (d) => { const p = d.points?.[d.points.length - 1]; return p ? v(dot(num(p.xbar), num(p.r), num(p.s)), 'Latest subgroup: mean · range · s') : null; } },
  // Two values. The average spread (R-bar, S-bar) has no backend route for selected readings: the backend works it out only over a chart's baseline window.
  // It is shown as a dash with that reason and is never calculated here.
  { g: 'B', name: 'Grand mean and average spread', from: 'grandMean', pick: (d) => v(num(d.grand_mean) === null ? null : `${num(d.grand_mean)} \u00b7 \u2014`,
    'Grand mean \u00b7 average spread. No spread: the backend gives it only for a chart\u2019s baseline window.') },
  constant('d2(n)', forN, (d) => num(d.d2)),
  constant('d3(n)', forN, (d) => num(d.d3)),
  constant('c4(n)', forN, (d) => num(d.c4)),
  constant('A2 and A3', forN, (d) => dot(named('A2', d.A2), named('A3', d.A3))),
  constant('D3 and D4', forN, (d) => dot(named('D3', d.D3), named('D4', d.D4))),
  constant('B3 and B4', forN, (d) => dot(named('B3', d.B3), named('B4', d.B4))),
  { g: 'B', name: 'Sigma estimates', from: 'sigma', pick: (d) => { const ok = (d.estimates || []).filter((e) => num(e.sigma) !== null); return ok.length ? v(dot(...ok.map((e) => num(e.sigma))), ok.map((e) => e.method).join(' · ')) : null; } },
];

const TWO_PARAMS = 'Needs two or more parameters measured on the same unit.';
const F = ['Mahalanobis distance', 'Multivariate capability (MCp)'].map((name) => ({ g: 'F', name, needs: TWO_PARAMS }));

const NO_COUNT_FILTER = 'Inspection counts have no product, so they cannot be limited to this selection.';
const observedNote = (d) => (d.observed ? `${d.observed.n_below + d.observed.n_above} of ${d.observed.n} outside the limits` : undefined);
const G = [
  cap('G', 'Within sigma', (d) => num(d.sigma_within)),
  cap('G', 'Overall sigma', (d) => num(d.sigma_overall)),
  cap('G', 'CPU and CPL', (d) => dot(num(d.cpu), num(d.cpl)), 'CPU · CPL'),
  cap('G', 'Cp', (d) => num(d.cp)),
  cap('G', 'Cpk', (d) => num(d.cpk)),
  cap('G', 'PPU, PPL, Pp, Ppk', (d) => num(d.ppk), 'Ppk'),
  cap('G', 'Cpm (Taguchi)', (d) => num(d.cpm)),
  cap('G', 'Cpmk', (d) => num(d.cpmk)),
  cap('G', 'Capability ratio Cr', (d) => num(d.cr)),
  cap('G', 'Centring index K', (d) => num(d.k)),
  cap('G', 'Z-USL, Z-LSL, Z-bench', (d) => num(d.z_bench_within), 'Z-bench, within sigma'),
  cap('G', 'Sigma level', (d) => num(d.sigma_level)),
  cap('G', 'Z shift', (d) => num(d.z_shift_actual)),
  { g: 'G', name: 'Observed parts per million', from: 'capability', pick: (d) => { const x = num(d.observed?.ppm_total); return v(suffix(x, ' ppm'), observedNote(d)); } },
  cap('G', 'Expected parts per million', (d) => suffix(num(d.expected?.ppm_total_within), ' ppm'), 'Normal model, within sigma'),
  cap('G', 'Yield', (d) => suffix(num(d.yield_expected_within_pct), ' %'), 'Expected, within sigma'),
  { g: 'G', name: 'DPU, DPO, DPMO', needs: NO_COUNT_FILTER },
  { g: 'G', name: 'First-pass yield, rolled throughput yield', needs: 'Needs the yield of each process step.' },
  { g: 'G', name: 'Percentile method (non-normal)', from: 'nonNormal', pick: (d) => {
    const out = v(num(d.ppk), dot('Ppk', words(d.distribution)));
    return out && { ...out, dim: true, note: dot(out.note, 'No stability check is made for this value.') };
  } },
  { g: 'G', name: 'Box-Cox transformation', from: 'boxcox', pick: (d) => {
    const precision = d.warnings?.includes('PRECISION_LOSS') ? 'The backend reports a loss of precision.' : null;
    if (d.adequate === false) {
      const out = v(num(d.lambda_hat), ['Lambda. Not adequate: it is at the edge of the search range (−5 to 5). Do not use this transformation.', precision].filter(Boolean).join(' '));
      return out && { ...out, dim: true };
    }
    return v(num(d.lambda_hat), dot('Lambda', d.transform_needed === false ? 'no transformation needed' : null, precision));
  } },
  { g: 'G', name: 'Johnson transformation', from: 'johnson', pick: (d) => (d.transformable === false ? null : v(d.family, 'Fitted family')) },
  { g: 'G', name: 'Capability for count data', needs: NO_COUNT_FILTER },
  cap('G', 'Capability confidence intervals', (d) => interval(d.cp_lower, d.cp_upper), `Cp \u00b7 ${CONF}`),
  { g: 'G', name: 'Taguchi loss function', needs: 'Needs the cost of a unit at each specification limit.' },
];

const TREND = { rising: 'Rising trend', falling: 'Falling trend', none: 'No trend shown' };
const REFERENCE_DIST = 'Needs a reference distribution that you choose.';
const H = [
  { g: 'H', name: 'Shapiro–Wilk test', from: 'normality', pick: test('shapiro_wilk') },
  { g: 'H', name: 'Anderson–Darling test', from: 'normality', pick: test('anderson_darling') },
  { g: 'H', name: 'D\'Agostino K²', from: 'normality', pick: test('dagostino_k2') },
  { g: 'H', name: 'Jarque–Bera test', from: 'normality', pick: test('jarque_bera') },
  { g: 'H', name: 'Kolmogorov–Smirnov', needs: REFERENCE_DIST },
  { g: 'H', name: 'Lilliefors and Ryan–Joiner', from: 'normality', pick: (d) => { const l = d.tests?.find((t) => t.name === 'lilliefors'); const r = d.tests?.find((t) => t.name === 'ryan_joiner'); return v(dot(l?.valid !== false ? pText(l?.p_value) : null, r?.valid !== false && num(r?.statistic) !== null ? `r = ${num(r.statistic)}` : null), 'Lilliefors · Ryan–Joiner'); } },
  { g: 'H', name: 'Chi-square goodness of fit', needs: 'Needs observed and expected counts.' },
  { g: 'H', name: 'AIC and BIC', from: 'distFit', pick: (d) => { const c = d.candidates?.find((x) => x.dist === d.selected); return c ? v(`AIC ${num(c.aic)}`, `${words(c.dist)} · BIC ${num(c.bic)}`) : null; } },
  { g: 'H', name: 'Grubbs outlier test', from: 'grubbs', pick: (d) => (d.valid === false ? null
    : v(num(d.g) === null ? null : `G = ${num(d.g)}`, dot(pText(d.p_value), d.is_outlier ? `Outlier: ${num(d.suspect?.value)}` : 'No outlier shown'))) },
  { g: 'H', name: 'Dixon\'s Q test', from: 'dixon', pick: (d) => (d.valid === false ? null
    : v(num(d.q) === null ? null : `Q = ${num(d.q)}`, dot(num(d.q_critical) === null ? null : `Critical ${num(d.q_critical)}`, d.is_outlier ? `Outlier: ${num(d.suspect_value)}` : 'No outlier shown'))) },
  { g: 'H', name: 'Modified z-score', from: 'modifiedZ', pick: (d) => { const ms = (d.points || []).map((p) => p.m).filter((m) => num(m) !== null); return ms.length ? v(num(ms.reduce((a, b) => (Math.abs(b) > Math.abs(a) ? b : a))), `Largest score · ${d.n_flagged} flagged`) : null; } },
  { g: 'H', name: 'Autocorrelation function', from: 'acf', pick: (d) => v(words(d.verdict) || num(d.r1), num(d.r1) === null ? undefined : `Lag 1: r = ${num(d.r1)}`) },
  { g: 'H', name: 'Ljung–Box test', from: 'ljung', pick: (d) => v(pText(d.p_value), d.reject ? 'Readings are not independent' : 'No dependence shown') },
  { g: 'H', name: 'Durbin–Watson', needs: 'The backend has no route that returns this statistic for readings.' },
  { g: 'H', name: 'Runs test', from: 'runs', pick: (d) => (d.valid === false ? null : v(num(d.runs) === null ? null : `${d.runs} runs`, pText(d.p_value))) },
  { g: 'H', name: 'Mann–Kendall trend test', from: 'trend', pick: (d) => v(num(d.s) === null ? null : `S = ${num(d.s)}`, dot(pText(d.p_value), TREND[d.direction])) },
];

const TWO_GROUPS = 'Needs groups or a second variable that you choose.';
const I = ['One-sample t-test', 'Two-sample t-test (pooled)', 'Welch t-test', 'Paired t-test', 'F-test for two variances', 'Levene\'s test', 'Bartlett\'s test',
  'One-way ANOVA', 'Tukey comparison', 'Kruskal–Wallis', 'Mann–Whitney', 'Tests for proportions', 'Chi-square test of independence', 'Pearson correlation',
  'Spearman correlation', 'Simple regression', 'Multiple regression', 'Power and sample size', 'Variance components']
  .map((name) => ({ g: 'I', name, needs: name === 'One-sample t-test' ? 'Needs a test value that you choose.' : name === 'Power and sample size' ? 'Needs an effect size and the power you want.' : TWO_GROUPS }));

const WHOLE_PARAMETER = 'The gauge status covers the whole parameter and cannot be limited to this product and time window.';
const STUDY = 'Needs a gauge study of this kind to be chosen.';
const J = [
  { g: 'J', name: 'Gauge R&R (ANOVA method)', needs: WHOLE_PARAMETER },
  { g: 'J', name: 'Gauge R&R (average and range method)', needs: STUDY },
  { g: 'J', name: '% of tolerance', needs: WHOLE_PARAMETER },
  ...['Bias', 'Linearity', 'Type 1 gauge study', 'Attribute agreement (kappa)'].map((name) => ({ g: 'J', name, needs: STUDY })),
  { g: 'J', name: 'Measurement uncertainty', needs: 'Needs the uncertainty sources.' },
];

const DESIGN = 'Needs design inputs that you choose.';
const K = ['Average run length in control', 'Average run length after a shift', 'Chance an X-bar chart detects a shift', 'Average time to signal', 'Sample size to detect a shift',
  'Combined false-alarm rate of several rules'].map((name) => ({ g: 'K', name, needs: DESIGN }));

const L = ['AOQ, AOQL, ATI', 'Variables sampling plan', 'Sequential sampling (SPRT)', 'Weibull reliability', 'MTBF and availability', 'OEE', 'Cost of poor quality',
  'Factorial effects', 'Response surface model', 'Taguchi signal-to-noise ratio'].map((name) => ({ g: 'L', name, needs: 'Needs data or inputs that are not part of these readings.' }));

export const CARDS = [...A, ...B, ...F, ...G, ...H, ...I, ...J, ...K, ...L];

/** What a card shows, from the state of the requests. kind: loading | value | none (with the reason). */
export function cardState(card, results, selection) {
  if (card.needs) return { kind: 'none', reason: card.needs, input: true };
  const r = results?.[card.from];
  if (!r) return { kind: 'none', reason: 'Choose readings to calculate this.' };
  if (r.status === 'loading') return { kind: 'loading' };
  if (r.status === 'skipped') return { kind: 'none', reason: r.reason };
  if (r.status === 'error') return { kind: 'none', reason: r.error.detail, code: r.error.code, failed: r.error.status >= 500 || r.error.status === 0 };
  const out = card.pick(r.data, selection);
  if (out) {
    const said = caveats(card, r.data);
    const typed = (card.from === 'capability' || card.from === 'nonNormal') && ['lsl', 'usl', 'target'].some((k) => selection?.[k] !== undefined);
    if (typed) said.texts.unshift('Uses the limits you typed (not saved).');
    if (card.from === 'mode' && selection?.resolution !== undefined) said.texts.unshift('Uses the measuring step you gave (not saved).');
    if (!said.texts.length && !said.doubt) return { kind: 'value', ...out };
    return { kind: 'value', ...out, dim: out.dim || said.doubt || undefined, note: [out.note, ...said.texts].filter(Boolean).join(' · ') };
  }
  return { kind: 'none', reason: r.data?.hint || words(r.data?.reason_code) || 'No single number for these readings.' };
}
