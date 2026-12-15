// Made-up TEST values for every input card, shared by the browser checks. They are not plant data.

// Define the table of levels for the response surface test, as text.
const SURFACE_X = '-1,-1\n1,-1\n-1,1\n1,1\n0,0\n0,0\n0,0\n-1.414,0\n1.414,0\n0,-1.414\n0,1.414';
// Start the list of made-up values for the calculator cards.
export const CALCULATOR_VALUES = {
  // Set the values for the average run length in control.
  'Average run length in control': { chart_family: 'xbar', n: '5' },
  // Set the values for the average run length after a shift.
  'Average run length after a shift': { chart_family: 'xbar', n: '5', shift: '1' },
  // Set the values for the chance that an X-bar chart detects a shift.
  'Chance an X-bar chart detects a shift': { n: '5', shift_sigma: '1' },
  // Set the values for the average time to signal.
  'Average time to signal': { arl: '10', interval: '3600' },
  // Set the values for the sample size to detect a shift.
  'Sample size to detect a shift': { shift_sigma: '1', power: '0.9' },
  // Set the values for the combined false-alarm rate of several rules.
  'Combined false-alarm rate of several rules': { rules: 'WE1, WE2' },
  // Set the values for AOQ, AOQL and ATI.
  'AOQ, AOQL, ATI': { lot_size: '1000', n: '50', c: '1', p: '0.02' },
  // Set the values for the variables sampling plan.
  'Variables sampling plan': { p1: '0.01', alpha: '0.05', p2: '0.08', beta: '0.1' },
  // Set the values for sequential sampling.
  'Sequential sampling (SPRT)': { p0: '0.01', p1: '0.08', alpha: '0.05', beta: '0.1' },
  // Set the failure times for the Weibull reliability card.
  'Weibull reliability': { failures: '12, 25, 31, 47, 52, 66, 71, 90, 104, 130' },
  // Set the values for OEE.
  OEE: { planned_min: '480', run_min: '420', total_count: '800', good_count: '780', ideal_cycle_min: '0.5' },
  // Set the values for the cost of poor quality.
  'Cost of poor quality': { period: '2026-01', internal_failure: '100', external_failure: '50' },
  // Set the table and responses for the response surface model.
  'Response surface model': { x: SURFACE_X, y: '76.5,78,77,79.5,79.9,80.3,80,75.6,78.4,77,78.5' },
  // Set the values for the Taguchi signal-to-noise ratio.
  'Taguchi signal-to-noise ratio': { type: 'larger', levels: '1\n-1', responses: '10,11\n12,13' },
  // Set the values for the Taguchi loss function.
  'Taguchi loss function': { y: '10.5', target: '10', limit: '11', cost_at_limit: '5' },
  // Set the values for the measurement uncertainty.
  'Measurement uncertainty': { sources: 'ruler, B, 0.01, rectangular' },
  // Set the values for power and sample size.
  'Power and sample size': { sigma: '1', delta: '0.5' },
};
// Made-up two-parameter readings for the cards that compare stored data (loaded only into the in-memory test backend).
// Start a seed number so that the made-up noise is the same every time.
let seed = 7;
// Define a function that makes made-up noise with a given spread.
const noise = (sd) => { let t = 0; for (let i = 0; i < 12; i += 1) { seed = (seed * 16807) % 2147483647; t += seed / 2147483647; } return (t - 6) * sd; };
// Define a helper that pads a number to two digits.
const two = (n) => String(n).padStart(2, '0');
// Start the list of file rows with the header line.
const rows = ['MACHINE_ID,TAG,TS,VALUE,QUALITY,PRODUCT_ID'];
// Loop over three products with their day, hour and shift of the mean.
for (const [product, day, hour, shift] of [['P1', 3, 8, 0], ['P2', 3, 10, 0.6], ['P3', 4, 12, 1.2]]) {
  // Loop over 60 readings per product.
  for (let i = 0; i < 60; i += 1) {
    // Make the value of the first measurement.
    const x = 50 + shift + noise(1);
    // Make the time of the reading.
    const at = `2026-01-0${day} ${two(hour)}:${two(i)}:00`;
    // Add one row for each of the two measurements.
    rows.push(`ORDYN_FORMS,TEST_X,${at},${x.toFixed(3)},192,${product}`, `ORDYN_FORMS,TEST_Y,${at},${(0.8 * x + noise(0.4)).toFixed(3)},192,${product}`);
  }
}
// Join the rows into the text of the test file.
export const TEST_CSV = rows.join('\n');

/** The values of the data forms, for the parameter IDs of TEST_X and TEST_Y. */
// Define a function that builds the values of the data forms for the two parameters.
export function dataValues(X, Y) {
  // Make twelve made-up inspection rows.
  const INSPECTIONS = Array.from({ length: 12 }, (_, i) => `100, ${3 + (i % 4)}, ${4 + (i % 5)}, 4`).join('\n');
  // Define the window of the first product.
  const WINDOW = { param_id: X, from: '2026-01-03T08:00:00', to: '2026-01-03T10:59:00' };
  // Define a window that covers all products.
  const ALL = { ...WINDOW, to: '2026-01-04T12:59:00' };
  // Define the two groups to compare.
  const GROUPS = { param_id: X, a_from: '2026-01-03T08:00:00', a_to: '2026-01-03T08:59:00', b_from: '2026-01-03T10:00:00', b_to: '2026-01-03T10:59:00' };
  // Define the pair of parameters.
  const PAIR = { param_x: X, param_y: Y, from: WINDOW.from, to: WINDOW.to };
  // Define the list of parameters.
  const MANY = { param_ids: [X, Y], from: WINDOW.from, to: WINDOW.to };
  // Define a helper that turns rows into lines of text.
  const lines = (items) => items.map((r) => r.join(', ')).join('\n');
  // Start an empty list of gauge study readings.
  const grr = [];
  // Make readings for 10 parts, 3 operators and 2 trials.
  for (let part = 1; part <= 10; part += 1) for (const [k, op] of ['A', 'B', 'C'].entries()) for (const trial of [1, 2]) grr.push([part, op, trial, (10 + 0.3 * part + 0.02 * k + noise(0.03)).toFixed(4)]);
  // Make readings for the bias study.
  const bias = Array.from({ length: 25 }, (_, i) => [1, 'A', i + 1, (10.02 + noise(0.02)).toFixed(4), 10]);
  // Start an empty list for the linearity study.
  const linear = [];
  // Make readings for five reference values.
  [2, 4, 6, 8, 10].forEach((ref, p) => { for (let t = 1; t <= 12; t += 1) linear.push([p + 1, 'A', t, (ref + 0.01 * p + noise(0.02)).toFixed(4), ref]); });
  // Start an empty list for the attribute study.
  const attribute = [];
  // Make agreement readings for 20 parts, 3 operators and 2 trials.
  for (let part = 1; part <= 20; part += 1) for (const op of ['A', 'B', 'C']) for (const trial of [1, 2]) attribute.push([part, op, trial, part % 3 === 0 ? 0 : 1, part % 3 === 0 ? 0 : 1]);

  // Return the values of every card.
  return {
    // Set the values for the t-tests, the variance test and the Mann-Whitney test.
    'One-sample t-test': { ...WINDOW, mu0: '50' }, 'Two-sample t-test (pooled)': GROUPS, 'Welch t-test': GROUPS, 'Paired t-test': GROUPS, 'F-test for two variances': GROUPS, 'Mann–Whitney': GROUPS,
    // Set the values for the Levene, Bartlett, ANOVA and Tukey tests.
    'Levene\'s test': { ...WINDOW, group_by: 'product' }, 'Bartlett\'s test': { ...WINDOW, group_by: 'product' }, 'One-way ANOVA': { ...WINDOW, group_by: 'product' }, 'Tukey comparison': { ...ALL, group_by: 'product' }, 'Kruskal–Wallis': { ...WINDOW, group_by: 'product' },
    // Set the values for the proportion tests and the chi-square test.
    'Tests for proportions': { d1: '12', n1: '200', d2: '25', n2: '210' }, 'Chi-square test of independence': { table: '30,10\n15,25' },
    // Set the values for the correlation and regression cards.
    'Pearson correlation': PAIR, 'Spearman correlation': PAIR, 'Simple regression': PAIR, 'Durbin–Watson': PAIR, 'Multiple regression': { param_y: Y, params_x: [X], from: WINDOW.from, to: WINDOW.to },
    // Set the values for the variance components and the goodness of fit tests.
    'Variance components': { ...ALL, nesting: 'day' }, 'Kolmogorov–Smirnov': { ...WINDOW, distribution: 'normal', params: '50, 1' }, 'Chi-square goodness of fit': { observed: '18,22,20', expected: '20,20,20' },
    // Set the values for the multivariate cards.
    'Mahalanobis distance': MANY, 'Multivariate capability (MCp)': { ...MANY, limits: `${X}, 45, 56\n${Y}, 36, 46` },
    // Set the values for the defect counts cards.
    'DPU, DPO, DPMO': { ...WINDOW, counts: INSPECTIONS }, 'Capability for count data': { ...WINDOW, model: 'binomial', counts: INSPECTIONS },
  // Set the values for the MTBF and availability card.
  'MTBF and availability': { machine: 'ORDYN_FORMS', from: WINDOW.from, to: WINDOW.to, stops: 'BREAKDOWN, 2026-01-03 08:20, 2026-01-03 08:30\nBREAKDOWN, 2026-01-03 09:40, 2026-01-03 09:45\nPLANNED_STOP, 2026-01-03 09:00, 2026-01-03 09:15' },
  // Set the values for the yield card.
  'First-pass yield, rolled throughput yield': { steps: '1000, 970\n970, 941\n941, 922' },
  // Set the values for Dixon's Q test.
  'Dixon\'s Q test': { param_id: X, from: '2026-01-03T08:00:00', to: '2026-01-03T08:19:00' },
    // Set the values for the factorial effects card.
    'Factorial effects': { levels: '-1,-1\n1,-1\n-1,1\n1,1', responses: '10,11\n14,15\n11,12\n18,19' },
    // Set the values for the gauge R and R cards.
    'Gauge R&R (ANOVA method)': { param_id: X, readings: lines(grr), lsl: '8', usl: '16' }, 'Gauge R&R (average and range method)': { param_id: X, readings: lines(grr) }, '% of tolerance': { param_id: X, readings: lines(grr), lsl: '8', usl: '16' },
    // Set the values for the bias, linearity and type 1 gauge cards.
    Bias: { param_id: X, readings: lines(bias) }, Linearity: { param_id: X, readings: lines(linear), process_variation: '3' }, 'Type 1 gauge study': { param_id: X, readings: lines(bias), lsl: '9.5', usl: '10.5' },
    // Set the values for the attribute agreement card.
    'Attribute agreement (kappa)': { param_id: X, readings: lines(attribute) },
  };
}
