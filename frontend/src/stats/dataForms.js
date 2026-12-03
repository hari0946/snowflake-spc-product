// Cards that need a CHOICE: which of your stored data to compare, or counts, tables and gauge readings you type. All requests only calculate: nothing
// is saved. Boxes marked `init` start with the parameter, time range and machine already chosen on the page; every other box starts empty.
import { dot, num, pText, words } from '../lib/format.js';
import { apiWindow } from '../lib/time.js';
import { f, opt, choose, value, rowsOfReadings } from './formParts.js';

const param = (name = 'param_id', label = 'Parameter') => f(name, label, 'param', { init: 'param' });
const WINDOW = [f('from', 'Start (UTC)', 'time', { init: 'from' }), f('to', 'End (UTC)', 'time', { init: 'to' })];
const ALTERNATIVE = choose('alternative', 'Direction tested', [['two-sided', 'Either direction'], ['greater', 'Greater'], ['less', 'Less']], false, 'Empty: either direction');
const ALPHA = opt('alpha', 'Significance level', 'number', 'Empty: 0.05');
const group = (key, title) => [f(`${key}_from`, `${title}: start (UTC)`, 'time'), f(`${key}_to`, `${title}: end (UTC)`, 'time'),
  opt(`${key}_product`, `${title}: product`, 'product', 'Empty: all products')];
const TWO_GROUPS = [param(), ...group('a', 'First group'), ...group('b', 'Second group')];
const GROUP_BY = choose('group_by', 'Compare the groups made by', [['product', 'Product'], ['machine', 'Machine'], ['day', 'Day'], ['subgroup', 'Subgroup']]);
const GROUPED = [param(), ...WINDOW, GROUP_BY];

const given = (o) => Object.fromEntries(Object.entries(o).filter(([, v]) => v !== undefined && v !== null && v !== ''));
const analysis = (name, body) => ({ path: `/api/v1/analysis/${name}`, body });
const groupOf = (v, key) => given({ window: apiWindow(v[`${key}_from`], v[`${key}_to`]), product_id: v[`${key}_product`] });
const twoGroups = (v, extra, names = ['group_a', 'group_b']) => given({ param_id: Number(v.param_id), [names[0]]: groupOf(v, 'a'), [names[1]]: groupOf(v, 'b'), ...extra });
const windowed = ({ param_id, from, to, ...rest }) => given({ param_id: Number(param_id), window: apiWindow(from, to), ...rest });

const warned = (d) => (d.warnings || []).map(words);
const verdictOf = (d, yes, no) => (d.reject === true ? yes : d.reject === false ? no : null);
/** A test result: the p-value, what the backend decided, and its notes. A test the backend calls invalid shows no value. */
const test = (d, parts, yes = 'A difference is shown', no = 'No difference shown') => (d.valid === false || d.p_value === null || d.p_value === undefined ? null
  : value(pText(d.p_value), dot(verdictOf(d, yes, no), ...parts, d.note, d.reason, ...warned(d))));

const comparing = (path, extra, pick, fields = TWO_GROUPS) => ({ fields: [...fields, ALPHA], request: (v) => analysis(path, twoGroups(v, { ...extra, alpha: v.alpha, alternative: v.alternative })), pick });
const grouped = (path, pick) => ({ fields: [...GROUPED, ALPHA], request: (v) => analysis(path, windowed(v)), pick });

const PAIR_FIELDS = [param('param_x', 'First parameter (x)'), f('param_y', 'Second parameter (y)', 'param'), ...WINDOW,
  opt('time_tolerance_s', 'Largest time gap between paired readings (seconds)', 'int', 'Empty: the backend’s own')];
const pairBody = ({ from, to, param_x, param_y, ...rest }) => given({ param_x: Number(param_x), param_y: Number(param_y), window: apiWindow(from, to), ...rest });
const correlation = (method) => ({ fields: PAIR_FIELDS, request: (v) => analysis('correlation', pairBody({ ...v, method })),
  pick: (d) => { const r = method === 'spearman' ? d.rho : d.r; return d.valid === false || num(r) === null ? null : value(`${method === 'spearman' ? 'ρ' : 'r'} = ${num(r)}`, dot(pText(d.p_value), `${d.n_pairs} pairs`, ...warned(d))); } });
const simple = (pick) => ({ fields: PAIR_FIELDS, request: (v) => analysis('regression/simple', pairBody(v)), pick });

const COUNTS = opt('counts', 'Inspection records, instead of the stored ones: items checked, bad items, defects, chances for a defect on each item (the last may be empty)', 'counts', 'Empty: the stored inspection records');

const manyParams = () => [f('param_ids', 'Parameters measured on the same unit (choose two or more)', 'params'), ...WINDOW];

const READINGS_HINT = 'One reading per line: part number, operator, trial number, value, reference value (only where the study has one)';
const study = (kind, studyType, extra, pick, query, ratings = false) => ({
  source: 'From the gauge readings you typed (not saved)',
  fields: [param(), f('readings', ratings ? 'Ratings' : 'Gauge readings', 'readings', { hint: ratings ? 'One per line: part number, operator, trial number, rating, correct rating (if known)' : READINGS_HINT }),
    ...extra, opt('lsl', 'Lower limit (LSL)', 'number', 'Empty: the stored limit, if any'), opt('usl', 'Upper limit (USL)', 'number', 'Empty: the stored limit, if any')],
  request: (v) => {
    const { param_id, readings, lsl, usl, ...rest } = v;
    return { path: `/api/v1/msa/studies/preview/${kind}`, query: given({ lsl, usl, ...query(rest) }),
      body: { param_id: Number(param_id), study_type: studyType, readings: rowsOfReadings(readings, ratings) } };
  },
  pick,
});
const asTyped = (rest) => rest;
const grr = (method, field, title) => study('grr', 'GRR', [], (d) => (num(d[field]) === null ? null
  : value(`${num(d[field])} %`, dot(title, d.verdict ? `Backend verdict: ${words(d.verdict)}` : null, d.ndc === null || d.ndc === undefined ? null : `ndc ${d.ndc}`, d.tolerance_reason ? words(d.tolerance_reason) : null, d.note))), () => ({ method }));

const FROM_DATA = {
  'One-sample t-test': { fields: [param(), ...WINDOW, opt('mu0', 'Value to test against', 'number', 'Empty: the parameter’s stored target'), ALTERNATIVE, ALPHA],
    request: (v) => analysis('t-test/one-sample', windowed(v)),
    pick: (d) => test(d, [`mean ${num(d.mean)} against ${num(d.mu0)}`, 'all machines and products of the parameter'], 'The mean differs from the test value', 'No difference from the test value shown') },
  'Two-sample t-test (pooled)': comparing('t-test/two-sample', { equal_var: true }, (d) => test(d, [`means ${num(d.mean1)} and ${num(d.mean2)}`, d.method === 'welch' || d.welch_promoted ? 'The backend advises the Welch result: the spreads or sizes differ' : null]), [...TWO_GROUPS, ALTERNATIVE]),
  'Welch t-test': comparing('t-test/two-sample', { equal_var: false }, (d) => test(d, [`means ${num(d.mean1)} and ${num(d.mean2)}`]), [...TWO_GROUPS, ALTERNATIVE]),
  'Paired t-test': {
    fields: [...TWO_GROUPS, ALTERNATIVE, ALPHA],
    request: (v) => analysis('t-test/paired', twoGroups(v, { alpha: v.alpha, alternative: v.alternative }, ['condition_a', 'condition_b'])),
    pick: (d) => test(d, [`mean difference ${num(d.mean_diff)}`, `${d.n_pairs} pairs`, d.pairing === 'position' ? 'paired in time order: use only if both sets measure the same units' : null]),
  },
  'F-test for two variances': comparing('variance-test/two-sample', {}, (d) => test(d, [`F ${num(d.f)}`, d.normality_warning ? 'normality doubtful' : null, d.gate_note], 'The variances differ', 'No difference in variance shown')),
  'Mann–Whitney': comparing('mann-whitney', {}, (d) => test(d, [`medians ${num(d.median_1)} and ${num(d.median_2)}`, d.interpretation, d.spreads]), [...TWO_GROUPS, ALTERNATIVE]),
  'Levene\'s test': grouped('variance-test/levene', (d) => test(d, [`${d.k} groups`], 'The spreads differ', 'No difference in spread shown')),
  'Bartlett\'s test': grouped('variance-test/bartlett', (d) => test(d, [`${d.k} groups`, d.normality_warning ? 'normality doubtful' : null], 'The variances differ', 'No difference in variance shown')),
  'One-way ANOVA': grouped('anova/one-way', (d) => test(d, [`${d.k} groups`, d.welch_promoted && d.welch ? `Welch ${pText(d.welch.p_value)}` : null], 'The group means differ', 'No difference in means shown')),
  'Tukey comparison': grouped('anova/tukey', (d) => {
    if (d.valid === false) return null;
    const differ = d.pairs.filter((p) => p.significant);
    return value(`${differ.length} of ${d.n_comparisons} pairs differ`, dot(differ.slice(0, 5).map((p) => `${p.a} and ${p.b}`).join(', ') || null, d.note));
  }),
  'Kruskal–Wallis': grouped('kruskal-wallis', (d) => test(d, [`${d.k} groups`])),
  'Tests for proportions': { source: 'From the counts you typed',
    fields: [f('d1', 'Defective items, group 1', 'int'), f('n1', 'Items checked, group 1', 'int'), opt('d2', 'Defective items, group 2', 'int', 'Fill both group 2 boxes to compare two groups'), opt('n2', 'Items checked, group 2', 'int'),
      opt('p0', 'Fraction to test against (one group only, 0 to 1)'), ALTERNATIVE, ALPHA],
    request: (v) => {
      const two = v.d2 !== undefined || v.n2 !== undefined;
      return analysis('proportion-test', given({ mode: two ? 'two' : 'one', group_a: { defectives: v.d1, n: v.n1 }, group_b: two ? given({ defectives: v.d2, n: v.n2 }) : undefined, p0: v.p0, alternative: v.alternative, alpha: v.alpha }));
    },
    pick: (d) => test(d, [`share ${num(d.p1)}${d.p2 === null ? '' : ` and ${num(d.p2)}`}`]) },
  'Chi-square test of independence': { source: 'From the table you typed', fields: [f('table', 'Table of counts: one row per line, counts separated by commas', 'matrix'), ALPHA],
    request: (v) => analysis('chi-square-independence', v), pick: (d) => test(d, [`χ² ${num(d.chi2)}`, `Cramér’s V ${num(d.cramers_v)}`], 'Rows and columns are related', 'No relation shown') },
  'Pearson correlation': correlation('pearson'),
  'Spearman correlation': correlation('spearman'),
  'Simple regression': simple((d) => value(`slope ${num(d.slope)}`, dot(`y = ${num(d.intercept)} + slope × x`, `R² ${num(d.r_squared)}`, pText(d.slope_p), `${d.n} pairs`, d.note))),
  'Durbin–Watson': simple((d) => (num(d.diagnostics?.durbin_watson) === null ? null : value(num(d.diagnostics.durbin_watson), 'Of the residuals of a straight-line fit of y on x'))),
  'Multiple regression': { fields: [param('param_y', 'Result parameter (y)'), f('params_x', 'Explaining parameters (x)', 'params'), ...WINDOW],
    request: ({ from, to, param_y, params_x }) => analysis('regression/multiple', { param_y: Number(param_y), params_x, window: apiWindow(from, to) }),
    pick: (d) => value(`R² ${num(d.r_squared)}`, dot(d.coefficients.map((c) => `${c.term}: ${num(c.estimate)}`).join(', '), d.collinearity_warning ? 'the x values move together: coefficients are unreliable' : null, d.caption)) },
  'Variance components': { fields: [param(), ...WINDOW, choose('nesting', 'Split the variation by', [['day', 'Day'], ['subgroup', 'Subgroup'], ['machine', 'Machine'], ['day+subgroup', 'Day, then subgroup'], ['machine+day', 'Machine, then day']])],
    request: ({ nesting, ...v }) => analysis('variance-components', windowed({ ...v, nesting: nesting.split('+') })),
    pick: (d) => value(d.components.map((c) => `${num(c.pct_contribution)} %`).join(' · '), dot(d.components.map((c) => words(c.source)).join(' · '), 'share of the total variance', d.components.some((c) => c.imprecise) ? 'imprecise: few groups' : null)) },
  'Kolmogorov–Smirnov': { fields: [param(), ...WINDOW,
    choose('distribution', 'Reference distribution', [['normal', 'Normal'], ['lognormal', 'Lognormal'], ['weibull', 'Weibull'], ['gamma', 'Gamma'], ['exponential', 'Exponential'], ['logistic', 'Logistic'], ['uniform', 'Uniform']]),
    f('params', 'Its fixed numbers, separated by commas', 'numbers', { hint: 'For normal: mean, standard deviation. Use numbers known in advance, not ones calculated from these readings.' })],
    request: (v) => analysis('ks', windowed(v)), pick: (d) => test(d, [`D ${num(d.d)}`, `${d.n} readings`, 'all machines and products of the parameter']) },
  'Chi-square goodness of fit': { source: 'From the counts you typed', fields: [f('observed', 'Observed counts, separated by commas', 'numbers'), f('expected', 'Expected counts, separated by commas', 'numbers')],
    request: (v) => analysis('chi-square-gof', v), pick: (d) => test(d, [`χ² ${num(d.chi2)}`], 'The counts differ from what was expected', 'No difference from the expected counts shown') },
  'Mahalanobis distance': { fields: manyParams(), request: (v) => analysis('mahalanobis', { param_ids: v.param_ids, reference: apiWindow(v.from, v.to) }),
    pick: (d) => {
      if (!d.points?.length) return null;
      const top = d.points.reduce((a, b) => (b.d2 > a.d2 ? b : a));
      return value(num(top.d2), dot('Largest squared distance', `cut-off ${num(top.cutoff)}`, `${d.points.filter((p) => p.is_outlier).length} of ${d.points.length} units beyond it`));
    } },
  'Multivariate capability (MCp)': { fields: [...manyParams(), opt('limits', 'Limits of each parameter: parameter, lower limit, upper limit', 'paramlimits', 'Empty: the stored limits')],
    request: (v) => analysis('multivariate-capability', given({ param_ids: v.param_ids, window: apiWindow(v.from, v.to), limits: v.limits })),
    pick: (d) => (num(d.mcp) === null ? null : value(num(d.mcp), dot('MCp', num(d.mcpm) === null ? null : `MCpm ${num(d.mcpm)}`, 'stability not checked', d.normality_warning ? 'normality doubtful' : null, ...warned(d)))) },
  'DPU, DPO, DPMO': { fields: [param(), ...WINDOW, COUNTS],
    request: (v) => {
      const query = { param_id: v.param_id, ...apiWindow(v.from, v.to) };
      return v.counts ? { path: '/api/v1/quality/preview/dpmo', query, body: { rows: v.counts } } : { path: '/api/v1/quality/dpmo', query };
    },
    pick: (d) => {
      const r = d.rows?.[0];
      return r ? value(num(r.dpmo) === null ? `DPU ${num(r.dpu)}` : `DPMO ${num(r.dpmo)}`, dot(words(r.key), `DPU ${num(r.dpu)}`, num(r.dpo) === null ? null : `DPO ${num(r.dpo)}`, d.rows.length > 1 ? `first of ${d.rows.length} groups` : null, 'inspection records have no product')) : null;
    } },
  'Capability for count data': { fields: [param(), ...WINDOW, choose('model', 'Kind of count', [['binomial', 'Defective items'], ['poisson', 'Defects']]), COUNTS],
    request: ({ param_id, from, to, model, counts }) => (counts
      ? { path: '/api/v1/quality/preview/attribute-capability', query: { param_id, ...apiWindow(from, to), model }, body: { rows: counts } }
      : { path: `/api/v1/parameters/${param_id}/capability/attribute`, query: { ...apiWindow(from, to), model } }),
    pick: (d) => value(num(d.pct_defective) === null ? (num(d.dpu) === null ? null : `DPU ${num(d.dpu)}`) : `${num(d.pct_defective)} % defective`,
      dot(num(d.ppm) === null ? null : `${num(d.ppm)} ppm`, num(d.z) === null ? null : `Z ${num(d.z)}`, d.gates?.stability_ok === false ? 'not stable: not predictive' : null, d.gates?.dispersion_ok === false ? 'counts vary more than the model allows' : null, 'inspection records have no product')) },
  'MTBF and availability': { empty: 'There is no number: no machine failure records give one for this machine and time range.',
    fields: [f('machine', 'Machine', 'text', { init: 'machine' }), ...WINDOW,
      opt('stops', 'Machine stops, instead of the stored records: type, start, end (UTC, YYYY-MM-DD HH:MM; end may be empty). Types: FAILURE, BREAKDOWN, PLANNED_STOP, MAINTENANCE', 'events', 'Empty: the stored machine records')],
    request: ({ machine, from, to, stops }) => {
      const path = `/api/v1/assets/${encodeURIComponent(machine)}/reliability`;
      return stops ? { path: `${path}-preview`, query: apiWindow(from, to), body: { events: stops } } : { path, query: apiWindow(from, to) };
    },
    pick: (d) => (num(d.mtbf_h) === null ? null : value(`MTBF ${num(d.mtbf_h)} h`, dot(num(d.availability) === null ? null : `availability ${num(d.availability)}`, num(d.mttr_h) === null ? null : `MTTR ${num(d.mttr_h)} h`, `${d.failures} failures`, d.open_event ? 'one stop is still open' : null))) },
  'Factorial effects': { source: 'From the experiment you typed',
    fields: [f('levels', 'Factor settings: one run per line, -1 or 1, separated by commas', 'matrix'), f('responses', 'Results: one run per line (repeats separated by commas)', 'matrix'), ALPHA],
    request: (v) => ({ path: '/api/v1/doe/effects', body: v }),
    pick: (d) => {
      const sorted = [...(d.effects || [])].sort((a, b) => Math.abs(b.effect) - Math.abs(a.effect));
      return sorted.length ? value(`${sorted[0].term}: ${num(sorted[0].effect)}`, dot('Largest effect', sorted.slice(1, 4).map((x) => `${x.term} ${num(x.effect)}`).join(', ') || null, `significant: ${sorted.filter((x) => x.significant).map((x) => x.term).join(', ') || 'none'}`, d.note)) : null;
    } },
};

// Two cards that the readings alone do not fill.
const OTHER = {
  'First-pass yield, rolled throughput yield': { source: 'From the process steps you typed',
    fields: [f('steps', 'One process step per line: items that entered, items good the first time', 'matrix')],
    request: (v) => ({ path: '/api/v1/calculators/rolled-throughput-yield', body: { steps: v.steps.map(([units_in, first_pass_good]) => ({ units_in, first_pass_good })) } }),
    pick: (d) => (num(d.rty) === null ? null : value(num(d.rty), dot('Rolled throughput yield (share of 1)', `first-pass yields ${d.fpy.map((x) => num(x) ?? '—').join(', ')}`, d.worst_step === null || d.worst_step === undefined ? null : `weakest step ${d.worst_step + 1}`))) },
  // Dixon takes 3 to 30 readings. When the page's own selection is longer, the sheet gives it a shorter window.
  'Dixon\'s Q test': { source: 'For the shorter time range in your sheet',
    fields: [param(), f('from', 'Start (UTC) of a range with 3 to 30 readings', 'time'), f('to', 'End (UTC) of that range', 'time'), opt('product', 'Product', 'product', 'Empty: all products')],
    request: ({ param_id, from, to, product }) => ({ path: `/api/v1/parameters/${param_id}/outliers/dixon`, query: given({ ...apiWindow(from, to), product_id: product }) }),
    pick: (d) => (d.valid === false || num(d.q) === null ? null : value(`Q = ${num(d.q)}`, dot(`Critical ${num(d.q_critical)}`, d.is_outlier ? `Outlier: ${num(d.suspect_value)}` : 'No outlier shown', `${d.n} readings`))) },
};

const GAUGE = {
  'Gauge R&R (ANOVA method)': grr('anova', 'pct_grr_tv', 'GRR as a share of the study variation'),
  'Gauge R&R (average and range method)': grr('xbar_r', 'pct_grr_tv', 'GRR as a share of the study variation'),
  '% of tolerance': grr('anova', 'pct_grr_tol', 'GRR as a share of the tolerance'),
  Bias: study('bias', 'BIAS', [opt('reference', 'Reference value of the master', 'number', 'Empty: taken from the readings')],
    (d) => value(num(d.bias), dot(d.significant ? 'The bias is significant' : 'No significant bias shown', `${d.n} readings`, pText(d.p_value), d.low_n ? 'few readings' : null, d.note)), asTyped),
  Linearity: study('linearity', 'LINEARITY', [f('process_variation', 'Process variation (for example 6 × sigma)')],
    (d) => value(num(d.pct_linearity) === null ? null : `${num(d.pct_linearity)} %`, dot('Linearity', d.acceptable ? 'Backend: acceptable' : 'Backend: not acceptable', `slope ${num(d.slope)}`, d.low_n ? 'few readings' : null, d.note)), asTyped),
  'Type 1 gauge study': study('type1', 'TYPE1', [opt('reference', 'Reference value of the master', 'number', 'Empty: taken from the readings'), opt('resolution', 'Gauge resolution')],
    (d) => (num(d.cg) === null ? null : value(`Cg ${num(d.cg)} · Cgk ${num(d.cgk)}`, dot(d.pass ? 'Backend: pass' : 'Backend: fail', `${d.n} readings`, d.low_n ? 'few readings' : null, d.note))), asTyped),
  'Attribute agreement (kappa)': study('attribute-agreement', 'ATTRIBUTE', [opt('good', 'Rating that means a good part', 'number', 'Empty: 1')],
    (d) => value(d.verdict ? words(d.verdict) : num(d.between?.fleiss_kappa), dot('Backend verdict', num(d.between?.fleiss_kappa) === null ? null : `Fleiss kappa ${num(d.between.fleiss_kappa)}`, `${d.appraisers.length} operators`, `${d.n_parts} parts`, d.few_parts ? 'few parts' : null)), asTyped, true),
};

export const DATA_FORMS = {
  ...Object.fromEntries(Object.entries(FROM_DATA).map(([name, form]) => [name, { source: 'From the data you chose in the form', ...form }])),
  ...GAUGE,
  ...OTHER,
};
