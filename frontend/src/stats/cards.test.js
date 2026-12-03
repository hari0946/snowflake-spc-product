import { describe, expect, it } from 'vitest';
import reference from '../test/reference-cards.json';
import { STAT_GROUPS } from '../components/menu.js';
import { CARDS, cardState } from './cards.js';
import { RESULT_KEYS, buildRequests } from './requests.js';
import PAGE_RESULTS from '../test/page-results.json';

const ctx = { paramId: 1, machineId: 'M1', productId: 'P1', productCount: 1, from: 'a', to: 'b', size: 5 };

describe('cards', () => {
  it('are exactly the cards of the design reference, in order', () => {
    const RENAMED = { Percentile: '90th percentile', 'Z-score': 'Z-score: reading farthest from the mean' };       // asked for by the product owner
    expect(CARDS.map((c) => [c.g, c.name])).toEqual(reference.map(([g, name]) => [g, RENAMED[name] ?? name]));
    for (const [key, , count] of STAT_GROUPS) expect(CARDS.filter((c) => c.g === key)).toHaveLength(count);
  });
  it('either read a request that exists or say why they cannot be filled', () => {
    const keys = Object.values(RESULT_KEYS).flat();
    for (const c of CARDS) {
      if (c.needs) expect(c.from).toBeUndefined();
      else expect(keys).toContain(c.from);
    }
  });
  it('never show a value for a missing field', () => {
    const empty = { points: [], groups: [], tests: [], estimates: [], candidates: [], modes: [], values: [], observed: null, expected: {} };
    for (const c of CARDS.filter((x) => !x.needs)) {
      const s = cardState(c, { [c.from]: { status: 'ok', data: empty } });
      expect([c.name, s.kind]).toEqual([c.name, 'none']);
      expect(s.reason).toBeTruthy();
    }
  });
  it('grey capability numbers while the backend gates are not passed', () => {
    const cp = CARDS.find((c) => c.name === 'Cp');
    expect(cardState(cp, { capability: { status: 'ok', data: { cp: 1.2, gates: { gates_passed: false, stability_ok: false } } } }))
      .toMatchObject({ kind: 'value', value: '1.2', dim: true, note: expect.stringContaining('Stability not checked for this selection') });
  });
  it('request only reads or calculations', () => {
    for (const s of Object.values(buildRequests(ctx))) expect([s.method, s.body]).toEqual([undefined, undefined]);          // plain GETs
    for (const r of PAGE_RESULTS) if (r.method === 'POST') expect(r.path).toMatch(/transform\/(box-cox|johnson)\/fit|distribution-fit/);
  });
  it('limit every result to the selected machine, product and time range', () => {
    for (const [group, s] of Object.entries(buildRequests({ ...ctx, productCount: 3 }))) {
      expect([group, s.query?.machine_id, s.query?.product_id, s.query?.from, s.query?.to]).toEqual([group, 'M1', 'P1', 'a', 'b']);
    }
    for (const r of PAGE_RESULTS) {                                    // each result the backend runs for those two requests (its test compares this list)
      if (r.key === 'constants') continue;                                                // a table lookup: no readings involved
      expect([r.key, r.query.machine_id, r.query.product_id, r.query.from, r.query.to]).toEqual([r.key, '{machine}', '{product}', '{from}', '{to}']);
    }
  });
  it('show no count-data, gauge-status or unfilterable test result', () => {
    for (const name of ['DPU, DPO, DPMO', 'Capability for count data', 'First-pass yield, rolled throughput yield', 'Tests for proportions', 'Chi-square test of independence',
      'Chi-square goodness of fit', 'Gauge R&R (ANOVA method)', '% of tolerance']) {
      const c = CARDS.find((x) => x.name === name);
      expect([name, c.from, cardState(c, {}).kind]).toEqual([name, undefined, 'none']);
      expect(cardState(c, {}).reason).toBeTruthy();
    }
  });
  it('send and state the interval levels', () => {
    for (const s of Object.values(buildRequests(ctx))) expect(s.query).toMatchObject({ coverage: 0.99, confidence: 0.95 });
    const listed = Object.fromEntries(PAGE_RESULTS.map((r) => [r.key, r.query]));
    expect(listed.tolerance).toMatchObject({ coverage: 0.99, confidence: 0.95 });
    for (const k of ['meanCi', 'sigmaCi', 'prediction', 'capability']) expect(listed[k].confidence).toBe(0.95);
    const note = (name, from, data) => cardState(CARDS.find((c) => c.name === name), { [from]: { status: 'ok', data } }, ctx).note;
    expect(note('Confidence interval for the mean', 'meanCi', { lower: 1, upper: 2 })).toBe('95 % confidence');
    expect(note('Confidence interval for the standard deviation', 'sigmaCi', { lower: 1, upper: 2 })).toBe('95 % confidence');
    expect(note('Tolerance interval', 'tolerance', { lower: 1, upper: 2 })).toBe('95 % confidence \u00b7 99 % coverage');
    expect(note('Prediction interval', 'prediction', { lower: 1, upper: 2 })).toContain('95 % confidence');
    expect(note('Capability confidence intervals', 'capability', { cp_lower: 1, cp_upper: 2 })).toContain('95 % confidence');
  });
  it('show the grand mean with a dash and a reason for the average spread, calculating nothing', () => {
    const c = CARDS.find((x) => x.name === 'Grand mean and average spread');
    const s = cardState(c, { grandMean: { status: 'ok', data: { grand_mean: 13.5, k: 4 } } }, ctx);
    expect(s.value).toBe('13.5 \u00b7 \u2014');
    expect(s.note).toMatch(/No spread: the backend gives it only for a chart/);
  });
  it('never present a value that depends on the stability check as passed for the selection, and name the ignored filters', () => {
    const dependent = CARDS.filter((c) => c.from === 'capability' && c.name !== 'Observed parts per million');
    expect(dependent).toHaveLength(16);
    const everything = { sigma_within: 1, sigma_overall: 1, cpu: 1, cpl: 1, cp: 1, cpk: 1, ppk: 1, cpm: 1, cpmk: 1, cr: 1, k: 1, z_bench_within: 1, sigma_level: 1,
      z_shift_actual: 1, expected: { ppm_total_within: 1 }, yield_expected_within_pct: 1, cp_lower: 1, cp_upper: 2 };
    // even with every backend gate passed, a 'stable' answer and one product only
    const gates = { gates_passed: true, stability_ok: true, stability: 'stable' };
    const cases = [...dependent.map((c) => [c, { capability: { status: 'ok', data: { ...everything, gates } } }]),
      [CARDS.find((c) => c.name === 'Prediction interval'), { prediction: { status: 'ok', data: { lower: 1, upper: 2, stability_gate: 'stable' } } }]];
    for (const [card, results] of cases) {
      const s = cardState(card, results, ctx);
      expect([card.name, s.kind, s.dim]).toEqual([card.name, 'value', true]);
      expect(s.note).toContain('Stability not checked for this selection. The chart check ignores your machine, product and group size filters.');
      expect(s.note).not.toMatch(/\bstable\b|passed|in control/i);
    }
  });
  it('say what the chart check answered without turning it into a verdict on the selection', () => {
    const cp = CARDS.find((c) => c.name === 'Cp');
    const note = (gates) => cardState(cp, { capability: { status: 'ok', data: { cp: 1.2, gates } } }, ctx).note;
    expect(note({ gates_passed: false, stability_ok: false, stability: 'unknown' })).toContain('No chart with frozen limits covers this time range.');
    expect(note({ gates_passed: false, stability_ok: false, stability: 'unstable' })).toContain('found a stability problem: not predictive');
    expect(note({ gates_passed: false, stability_ok: true, stability: 'stable' })).toContain('Other capability checks not passed.');
    const prediction = cardState(CARDS.find((c) => c.name === 'Prediction interval'), { prediction: { status: 'ok', data: { lower: 1, upper: 2, stability_gate: 'unknown' } } }, ctx);
    expect(prediction.note).toContain('No chart with frozen limits covers this time range.');
  });
  it('grey the non-normal capability value, for which no stability check is made', () => {
    const c = CARDS.find((x) => x.name === 'Percentile method (non-normal)');
    expect(cardState(c, { nonNormal: { status: 'ok', data: { ppk: 1.1, distribution: 'weibull' } } }, ctx))
      .toMatchObject({ value: '1.1', dim: true, note: expect.stringContaining('No stability check is made') });
  });
  it('grey a Box-Cox fit that the backend calls not adequate, and say so', () => {
    const c = CARDS.find((x) => x.name === 'Box-Cox transformation');
    const card = (data) => cardState(c, { boxcox: { status: 'ok', data } }, ctx);
    const edge = card({ lambda_hat: -5, adequate: false, transform_needed: true, warnings: ['TRANSFORMATION_NOT_ADEQUATE'] });
    expect(edge).toMatchObject({ kind: 'value', value: '−5', dim: true,note: expect.stringContaining('Not adequate') });
    expect(card({ lambda_hat: -5, adequate: false, transform_needed: false }).note).not.toContain('no transformation needed');
    const good = card({ lambda_hat: 0.5, adequate: true, transform_needed: true, warnings: [] });
    expect([good.note, good.dim]).toEqual(['Lambda', undefined]);
    expect(card({ lambda_hat: 0.5, adequate: true, warnings: ['PRECISION_LOSS'] }).note).toContain('loss of precision');
  });
  it('show what the backend says about a value, and grey a value it doubts', () => {
    const state = (name, from, data) => cardState(CARDS.find((c) => c.name === name), { [from]: { status: 'ok', data } }, ctx);
    expect(state('Confidence interval for the mean', 'meanCi', { lower: 1, upper: 2, independence_warning: true }))
      .toMatchObject({ dim: true, note: expect.stringContaining('may not be independent') });
    expect(state('Percentile method (non-normal)', 'nonNormal', { ppk: 1, distribution: 'weibull', warnings: ['POOR_FIT', 'QUANTILE_EXTRAPOLATED'] }).note)
      .toMatch(/Poor fit.*extrapolation/);
    expect(state('Mean', 'mean', { mean: 3, hint: 'single reading' }).note).toBe('Single reading.');
    expect(state('Mean', 'mean', { mean: 3, hint: null }).note).toBeUndefined();
    expect(state('Observed parts per million', 'capability', { observed: { ppm_total: 0, n_below: 0, n_above: 0, n: 40, n_excluded_out_of_spec: 2 }, warnings: [] }).note)
      .toContain('not counted here: 2.');
    const cp = state('Cp', 'capability', { cp: 1.2, warnings: ['MEAN_OUTSIDE_SPECIFICATION', 'SOME_NEW_CODE'], gates: { msa_status: 'unacceptable' } });
    expect(cp.note).toContain('The mean is outside the specification.');
    expect(cp.note).toContain('Backend warning:');                                           // a code without a sentence is still shown
    expect(cp.note).toContain('rated not acceptable');
    expect(state('Jarque–Bera test', 'normality', { tests: [{ name: 'jarque_bera', p_value: 0.4, reject: false, approximate: true, valid: true }] }).note)
      .toContain('The p-value is approximate.');
  });
  it('show the two outlier tests as the backend answered them', () => {
    const state = (name, from, data) => cardState(CARDS.find((c) => c.name === name), { [from]: { status: 'ok', data } }, ctx);
    expect(state('Grubbs outlier test', 'grubbs', { g: 3.5, p_value: 0.001, is_outlier: true, suspect: { value: 54.9 }, valid: true }))
      .toMatchObject({ value: 'G = 3.5', note: expect.stringContaining('Outlier: 54.9') });
    expect(state('Grubbs outlier test', 'grubbs', { g: null, valid: false, note: 'all readings identical' }).kind).toBe('none');
    expect(state('Dixon\'s Q test', 'dixon', { q: 0.2, q_critical: 0.5, is_outlier: false, valid: true }))
      .toMatchObject({ value: 'Q = 0.2', note: 'Critical 0.5 · No outlier shown' });
  });
  it('word the trend direction, never "None"', () => {
    const c = CARDS.find((x) => x.name === 'Mann–Kendall trend test');
    const note = (direction) => cardState(c, { trend: { status: 'ok', data: { s: -433, p_value: 0.198, direction } } }, ctx).note;
    expect(note('none')).toBe('p = 0.198 \u00b7 No trend shown');
    expect(note('rising')).toBe('p = 0.198 \u00b7 Rising trend');
    expect(note('falling')).toBe('p = 0.198 \u00b7 Falling trend');
  });
});
