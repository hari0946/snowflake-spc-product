// What the backend says ABOUT a result: its warnings, hints, notes and validity flags. Every card shows them beside its value, so that a number the
// backend doubts is never shown as a plain result. Nothing is judged or calculated here: each sentence stands for one thing the backend answered.
// A warning code with no sentence below is still shown, in its own words.
import { words } from '../lib/format.js';

const CODES = {
  POOR_FIT: 'Poor fit: the fitted distribution does not match these readings well.',
  QUANTILE_EXTRAPOLATED: 'It reaches beyond the readings (extrapolation).',
  FEW_DISTINCT_VALUES: 'Fewer than 10 different values.',
  MEAN_OUTSIDE_SPECIFICATION: 'The mean is outside the specification.',
  NOT_REPRESENTATIVE_SHORT_SPAN: 'The readings cover too short a time to represent the process.',
  NORMALITY_REJECTED: 'Normality is rejected.',
  NORMALITY_REJECTED_LOOK_FOR_CAUSES_THEN_USE_A_NON_NORMAL_METHOD: 'Normality is rejected: look for causes, then use a non-normal method.',
  NORMALITY_ACCEPTED_BY_ENGINEER: 'Normality was accepted by an engineer with a recorded reason.',
  FEWER_THAN_20_READINGS_NORMALITY_NOT_ASSESSED: 'Fewer than 20 readings: normality was not assessed.',
  COARSE_RESOLUTION_NORMALITY_NOT_ASSESSED: 'The measuring step is too coarse to assess normality.',
  COARSE_RESOLUTION_TIES: 'Many readings repeat: the measuring step may be too coarse.',
  TOO_FEW_OR_IDENTICAL_READINGS: 'Too few or identical readings to assess normality.',
  MR_UNDERSTATES_LONG_TERM: 'The moving-range sigma is smaller than the longer-term spread.',
};
// Said by the stability note that these cards already carry.
const SAID_ELSEWHERE = new Set(['PROCESS_NOT_SHOWN_STABLE', 'NORMALITY_NOT_ASSESSED_PROCESS_NOT_STABLE']);

const sentence = (text) => { const t = String(text).trim(); return `${t.charAt(0).toUpperCase()}${t.slice(1)}${/[.!?]$/.test(t) ? '' : '.'}`; };
const code = (c) => CODES[c] ?? sentence(`Backend warning: ${words(c)}`);
const codes = (list) => (list || []).filter((c) => !SAID_ELSEWHERE.has(c)).map(code);

// `doubt` greys the value.
const NOT_INDEPENDENT = 'The readings may not be independent, so the interval is likely too narrow.';

function general(d) {
  const texts = [];
  if (typeof d.hint === 'string' && d.hint) texts.push(sentence(d.hint));
  if (typeof d.note === 'string' && d.note) texts.push(sentence(d.note));
  return texts;
}

const BY_RESULT = {
  mode: (d) => ({ texts: d.ties_truncated ? ['More values tie than are listed.'] : [] }),
  meanCi: (d) => ({ texts: d.independence_warning ? [NOT_INDEPENDENT] : [], doubt: Boolean(d.independence_warning) }),
  pooled: (d) => ({ texts: d.n_subgroups_skipped > 0 ? [`Groups with a single reading, left out: ${d.n_subgroups_skipped}.`] : [] }),
  grandMean: (d) => ({ texts: d.n_subgroups_dropped > 0 ? [`Groups left out: ${d.n_subgroups_dropped}.`] : [] }),
  subgroupStats: (d) => ({ texts: d.points?.[d.points.length - 1]?.range_not_recommended ? ['The range is not recommended for groups this large: use s.'] : [] }),
  sigma: (d) => ({ texts: (d.estimates || []).filter((e) => e.sigma !== null && e.hint).map((e) => sentence(`${e.method}: ${e.hint}`)) }),
  trend: (d) => ({ texts: d.autocorrelation_corrected ? ['Corrected for dependence between readings.'] : [] }),
  nonNormal: (d) => ({ texts: codes(d.warnings), doubt: Boolean(d.warnings?.includes('POOR_FIT')) }),
  johnson: (d) => ({ texts: codes(d.warnings) }),
};

/** Capability answers carry their warnings once for many cards. */
function capabilityCaveats(card, d) {
  const texts = codes(d.warnings);
  const excluded = d.observed?.n_excluded_out_of_spec;
  if (excluded > 0) texts.push(`Excluded readings outside the specification, not counted here: ${excluded}.`);
  if (d.gates?.msa_status === 'unacceptable') texts.push('The measuring system is rated not acceptable.');
  if (d.gates?.n_ok === false) texts.push('Too few readings for a dependable capability figure.');
  if (/^(Expected parts|Yield)/.test(card.name) && d.expected?.normality_ok === false) texts.push('This assumes normal data, which these readings are not.');
  if (card.name === 'Capability confidence intervals' && d.intervals_valid === false) texts.push('The interval is not valid for non-normal data.');
  return { texts };
}

/** The notes of the tests a normality card shows. */
const NORMALITY_CARDS = { 'Shapiro–Wilk test': ['shapiro_wilk'], 'Anderson–Darling test': ['anderson_darling'], 'D\'Agostino K²': ['dagostino_k2'],
  'Jarque–Bera test': ['jarque_bera'], 'Lilliefors and Ryan–Joiner': ['lilliefors', 'ryan_joiner'] };
function normalityCaveats(card, d) {
  const tests = (d.tests || []).filter((t) => NORMALITY_CARDS[card.name]?.includes(t.name));
  const texts = tests.flatMap((t) => [t.approximate ? 'The p-value is approximate.' : null, t.note ? sentence(t.note) : null]).filter(Boolean);
  return { texts: [...new Set(texts)] };
}

export function caveats(card, data) {
  if (!data || card.from === 'constants' || card.from === 'boxcox') return { texts: [], doubt: false };       // the Box-Cox card words its own flags
  if (card.from === 'capability') return { doubt: false, ...capabilityCaveats(card, data) };
  if (card.from === 'normality') return { doubt: false, ...normalityCaveats(card, data) };
  const own = BY_RESULT[card.from]?.(data) ?? { texts: [] };
  return { texts: [...general(data), ...own.texts], doubt: Boolean(own.doubt) };
}
