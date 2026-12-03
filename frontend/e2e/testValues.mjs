// Made-up TEST values for every input card, shared by the browser checks. They are not plant data.

const SURFACE_X = '-1,-1\n1,-1\n-1,1\n1,1\n0,0\n0,0\n0,0\n-1.414,0\n1.414,0\n0,-1.414\n0,1.414';
export const CALCULATOR_VALUES = {
  'Average run length in control': { chart_family: 'xbar', n: '5' },
  'Average run length after a shift': { chart_family: 'xbar', n: '5', shift: '1' },
  'Chance an X-bar chart detects a shift': { n: '5', shift_sigma: '1' },
  'Average time to signal': { arl: '10', interval: '3600' },
  'Sample size to detect a shift': { shift_sigma: '1', power: '0.9' },
  'Combined false-alarm rate of several rules': { rules: 'WE1, WE2' },
  'AOQ, AOQL, ATI': { lot_size: '1000', n: '50', c: '1', p: '0.02' },
  'Variables sampling plan': { p1: '0.01', alpha: '0.05', p2: '0.08', beta: '0.1' },
  'Sequential sampling (SPRT)': { p0: '0.01', p1: '0.08', alpha: '0.05', beta: '0.1' },
  'Weibull reliability': { failures: '12, 25, 31, 47, 52, 66, 71, 90, 104, 130' },
  OEE: { planned_min: '480', run_min: '420', total_count: '800', good_count: '780', ideal_cycle_min: '0.5' },
  'Cost of poor quality': { period: '2026-01', internal_failure: '100', external_failure: '50' },
  'Response surface model': { x: SURFACE_X, y: '76.5,78,77,79.5,79.9,80.3,80,75.6,78.4,77,78.5' },
  'Taguchi signal-to-noise ratio': { type: 'larger', levels: '1\n-1', responses: '10,11\n12,13' },
  'Taguchi loss function': { y: '10.5', target: '10', limit: '11', cost_at_limit: '5' },
  'Measurement uncertainty': { sources: 'ruler, B, 0.01, rectangular' },
  'Power and sample size': { sigma: '1', delta: '0.5' },
};
// Made-up two-parameter readings for the cards that compare stored data (loaded only into the in-memory test backend).
let seed = 7;
const noise = (sd) => { let t = 0; for (let i = 0; i < 12; i += 1) { seed = (seed * 16807) % 2147483647; t += seed / 2147483647; } return (t - 6) * sd; };
const two = (n) => String(n).padStart(2, '0');
const rows = ['MACHINE_ID,TAG,TS,VALUE,QUALITY,PRODUCT_ID'];
for (const [product, day, hour, shift] of [['P1', 3, 8, 0], ['P2', 3, 10, 0.6], ['P3', 4, 12, 1.2]]) {
  for (let i = 0; i < 60; i += 1) {
    const x = 50 + shift + noise(1);
    const at = `2026-01-0${day} ${two(hour)}:${two(i)}:00`;
    rows.push(`ORDYN_FORMS,TEST_X,${at},${x.toFixed(3)},192,${product}`, `ORDYN_FORMS,TEST_Y,${at},${(0.8 * x + noise(0.4)).toFixed(3)},192,${product}`);
  }
}
export const TEST_CSV = rows.join('\n');

/** The values of the data forms, for the parameter IDs of TEST_X and TEST_Y. */
export function dataValues(X, Y) {
  const INSPECTIONS = Array.from({ length: 12 }, (_, i) => `100, ${3 + (i % 4)}, ${4 + (i % 5)}, 4`).join('\n');
  const WINDOW = { param_id: X, from: '2026-01-03T08:00:00', to: '2026-01-03T10:59:00' };
  const ALL = { ...WINDOW, to: '2026-01-04T12:59:00' };
  const GROUPS = { param_id: X, a_from: '2026-01-03T08:00:00', a_to: '2026-01-03T08:59:00', b_from: '2026-01-03T10:00:00', b_to: '2026-01-03T10:59:00' };
  const PAIR = { param_x: X, param_y: Y, from: WINDOW.from, to: WINDOW.to };
  const MANY = { param_ids: [X, Y], from: WINDOW.from, to: WINDOW.to };
  const lines = (items) => items.map((r) => r.join(', ')).join('\n');
  const grr = [];
  for (let part = 1; part <= 10; part += 1) for (const [k, op] of ['A', 'B', 'C'].entries()) for (const trial of [1, 2]) grr.push([part, op, trial, (10 + 0.3 * part + 0.02 * k + noise(0.03)).toFixed(4)]);
  const bias = Array.from({ length: 25 }, (_, i) => [1, 'A', i + 1, (10.02 + noise(0.02)).toFixed(4), 10]);
  const linear = [];
  [2, 4, 6, 8, 10].forEach((ref, p) => { for (let t = 1; t <= 12; t += 1) linear.push([p + 1, 'A', t, (ref + 0.01 * p + noise(0.02)).toFixed(4), ref]); });
  const attribute = [];
  for (let part = 1; part <= 20; part += 1) for (const op of ['A', 'B', 'C']) for (const trial of [1, 2]) attribute.push([part, op, trial, part % 3 === 0 ? 0 : 1, part % 3 === 0 ? 0 : 1]);

  return {
    'One-sample t-test': { ...WINDOW, mu0: '50' }, 'Two-sample t-test (pooled)': GROUPS, 'Welch t-test': GROUPS, 'Paired t-test': GROUPS, 'F-test for two variances': GROUPS, 'Mann–Whitney': GROUPS,
    'Levene\'s test': { ...WINDOW, group_by: 'product' }, 'Bartlett\'s test': { ...WINDOW, group_by: 'product' }, 'One-way ANOVA': { ...WINDOW, group_by: 'product' }, 'Tukey comparison': { ...ALL, group_by: 'product' }, 'Kruskal–Wallis': { ...WINDOW, group_by: 'product' },
    'Tests for proportions': { d1: '12', n1: '200', d2: '25', n2: '210' }, 'Chi-square test of independence': { table: '30,10\n15,25' },
    'Pearson correlation': PAIR, 'Spearman correlation': PAIR, 'Simple regression': PAIR, 'Durbin–Watson': PAIR, 'Multiple regression': { param_y: Y, params_x: [X], from: WINDOW.from, to: WINDOW.to },
    'Variance components': { ...ALL, nesting: 'day' }, 'Kolmogorov–Smirnov': { ...WINDOW, distribution: 'normal', params: '50, 1' }, 'Chi-square goodness of fit': { observed: '18,22,20', expected: '20,20,20' },
    'Mahalanobis distance': MANY, 'Multivariate capability (MCp)': { ...MANY, limits: `${X}, 45, 56\n${Y}, 36, 46` },
    'DPU, DPO, DPMO': { ...WINDOW, counts: INSPECTIONS }, 'Capability for count data': { ...WINDOW, model: 'binomial', counts: INSPECTIONS },
  'MTBF and availability': { machine: 'ORDYN_FORMS', from: WINDOW.from, to: WINDOW.to, stops: 'BREAKDOWN, 2026-01-03 08:20, 2026-01-03 08:30\nBREAKDOWN, 2026-01-03 09:40, 2026-01-03 09:45\nPLANNED_STOP, 2026-01-03 09:00, 2026-01-03 09:15' },
  'First-pass yield, rolled throughput yield': { steps: '1000, 970\n970, 941\n941, 922' },
  'Dixon\'s Q test': { param_id: X, from: '2026-01-03T08:00:00', to: '2026-01-03T08:19:00' },
    'Factorial effects': { levels: '-1,-1\n1,-1\n-1,1\n1,1', responses: '10,11\n14,15\n11,12\n18,19' },
    'Gauge R&R (ANOVA method)': { param_id: X, readings: lines(grr), lsl: '8', usl: '16' }, 'Gauge R&R (average and range method)': { param_id: X, readings: lines(grr) }, '% of tolerance': { param_id: X, readings: lines(grr), lsl: '8', usl: '16' },
    Bias: { param_id: X, readings: lines(bias) }, Linearity: { param_id: X, readings: lines(linear), process_variation: '3' }, 'Type 1 gauge study': { param_id: X, readings: lines(bias), lsl: '9.5', usl: '10.5' },
    'Attribute agreement (kappa)': { param_id: X, readings: lines(attribute) },
  };
}
