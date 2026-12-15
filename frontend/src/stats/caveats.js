// What the backend says ABOUT a result: its warnings, hints, notes and validity flags. Every card shows them beside its value, so that a number the
// backend doubts is never shown as a plain result. Nothing is judged or calculated here: each sentence stands for one thing the backend answered.
// A warning code with no sentence below is still shown, in its own words.
// Bring in the helper that turns code words into readable words.
import { words } from '../lib/format.js';

// Start the table that turns warning codes into sentences.
const CODES = {
  // Poor fit warning.
  POOR_FIT: 'Poor fit: the fitted distribution does not match these readings well.',
  // Extrapolation warning.
  QUANTILE_EXTRAPOLATED: 'It reaches beyond the readings (extrapolation).',
  // Few distinct values warning.
  FEW_DISTINCT_VALUES: 'Fewer than 10 different values.',
  // Mean outside the specification warning.
  MEAN_OUTSIDE_SPECIFICATION: 'The mean is outside the specification.',
  // Short time span warning.
  NOT_REPRESENTATIVE_SHORT_SPAN: 'The readings cover too short a time to represent the process.',
  // Normality rejected warning.
  NORMALITY_REJECTED: 'Normality is rejected.',
  // Normality rejected with advice.
  NORMALITY_REJECTED_LOOK_FOR_CAUSES_THEN_USE_A_NON_NORMAL_METHOD: 'Normality is rejected: look for causes, then use a non-normal method.',
  // Normality accepted by an engineer.
  NORMALITY_ACCEPTED_BY_ENGINEER: 'Normality was accepted by an engineer with a recorded reason.',
  // Fewer than 20 readings warning.
  FEWER_THAN_20_READINGS_NORMALITY_NOT_ASSESSED: 'Fewer than 20 readings: normality was not assessed.',
  // Coarse resolution warning.
  COARSE_RESOLUTION_NORMALITY_NOT_ASSESSED: 'The measuring step is too coarse to assess normality.',
  // Many repeated readings warning.
  COARSE_RESOLUTION_TIES: 'Many readings repeat: the measuring step may be too coarse.',
  // Too few readings warning.
  TOO_FEW_OR_IDENTICAL_READINGS: 'Too few or identical readings to assess normality.',
  // Moving range understates long-term spread warning.
  MR_UNDERSTATES_LONG_TERM: 'The moving-range sigma is smaller than the longer-term spread.',
};
// Said by the stability note that these cards already carry.
// The codes that are said somewhere else, so they are left out here.
const SAID_ELSEWHERE = new Set(['PROCESS_NOT_SHOWN_STABLE', 'NORMALITY_NOT_ASSESSED_PROCESS_NOT_STABLE']);

// Helper that makes a text start with a capital letter and end with a full stop.
const sentence = (text) => { const t = String(text).trim(); return `${t.charAt(0).toUpperCase()}${t.slice(1)}${/[.!?]$/.test(t) ? '' : '.'}`; };
// Helper that turns a code into its sentence, or into a "Backend warning" sentence if the code is not known.
const code = (c) => CODES[c] ?? sentence(`Backend warning: ${words(c)}`);
// Helper that turns a list of codes into sentences, skipping those said elsewhere.
const codes = (list) => (list || []).filter((c) => !SAID_ELSEWHERE.has(c)).map(code);

// `doubt` greys the value.
// The sentence for readings that may not be independent.
const NOT_INDEPENDENT = 'The readings may not be independent, so the interval is likely too narrow.';

// Start the function that collects the general notes of an answer.
function general(d) {
  // Make a list for the notes.
  const texts = [];
  // If the answer has a hint, add it.
  if (typeof d.hint === 'string' && d.hint) texts.push(sentence(d.hint));
  // If the answer has a note, add it.
  if (typeof d.note === 'string' && d.note) texts.push(sentence(d.note));
  // Return the notes.
  return texts;
}

// Start the table of notes for each kind of result.
const BY_RESULT = {
  // For the mode, say if more values tie than are listed.
  mode: (d) => ({ texts: d.ties_truncated ? ['More values tie than are listed.'] : [] }),
  // For the mean interval, warn if readings may not be independent.
  meanCi: (d) => ({ texts: d.independence_warning ? [NOT_INDEPENDENT] : [], doubt: Boolean(d.independence_warning) }),
  // For the pooled value, say how many single-reading groups were left out.
  pooled: (d) => ({ texts: d.n_subgroups_skipped > 0 ? [`Groups with a single reading, left out: ${d.n_subgroups_skipped}.`] : [] }),
  // For the grand mean, say how many groups were left out.
  grandMean: (d) => ({ texts: d.n_subgroups_dropped > 0 ? [`Groups left out: ${d.n_subgroups_dropped}.`] : [] }),
  // For the subgroup statistics, say if the range is not recommended.
  subgroupStats: (d) => ({ texts: d.points?.[d.points.length - 1]?.range_not_recommended ? ['The range is not recommended for groups this large: use s.'] : [] }),
  // For the sigma estimates, add each method's hint.
  sigma: (d) => ({ texts: (d.estimates || []).filter((e) => e.sigma !== null && e.hint).map((e) => sentence(`${e.method}: ${e.hint}`)) }),
  // For the trend, say if it was corrected for dependence.
  trend: (d) => ({ texts: d.autocorrelation_corrected ? ['Corrected for dependence between readings.'] : [] }),
  // For the non-normal method, list the warnings and doubt if the fit is poor.
  nonNormal: (d) => ({ texts: codes(d.warnings), doubt: Boolean(d.warnings?.includes('POOR_FIT')) }),
  // For the Johnson transformation, list the warnings.
  johnson: (d) => ({ texts: codes(d.warnings) }),
};

/** Capability answers carry their warnings once for many cards. */
// Start the function that collects the caveats of capability cards.
function capabilityCaveats(card, d) {
  // Take the warnings of the answer.
  const texts = codes(d.warnings);
  // Take the number of readings left out for being outside the specification.
  const excluded = d.observed?.n_excluded_out_of_spec;
  // If any were left out, say how many.
  if (excluded > 0) texts.push(`Excluded readings outside the specification, not counted here: ${excluded}.`);
  // If the measuring system is not acceptable, say so.
  if (d.gates?.msa_status === 'unacceptable') texts.push('The measuring system is rated not acceptable.');
  // If there are too few readings, say so.
  if (d.gates?.n_ok === false) texts.push('Too few readings for a dependable capability figure.');
  // For expected value cards, warn that normal data is assumed.
  if (/^(Expected parts|Yield)/.test(card.name) && d.expected?.normality_ok === false) texts.push('This assumes normal data, which these readings are not.');
  // For the confidence interval card, warn if it is not valid.
  if (card.name === 'Capability confidence intervals' && d.intervals_valid === false) texts.push('The interval is not valid for non-normal data.');
  // Return the notes.
  return { texts };
}

/** The notes of the tests a normality card shows. */
// The table that says which normality tests each card shows.
const NORMALITY_CARDS = { 'Shapiro–Wilk test': ['shapiro_wilk'], 'Anderson–Darling test': ['anderson_darling'], 'D\'Agostino K²': ['dagostino_k2'],
  // More entries of that table.
  'Jarque–Bera test': ['jarque_bera'], 'Lilliefors and Ryan–Joiner': ['lilliefors', 'ryan_joiner'] };
// Start the function that collects the caveats of normality cards.
function normalityCaveats(card, d) {
  // Take the tests that belong to this card.
  const tests = (d.tests || []).filter((t) => NORMALITY_CARDS[card.name]?.includes(t.name));
  // Collect the notes of each test.
  const texts = tests.flatMap((t) => [t.approximate ? 'The p-value is approximate.' : null, t.note ? sentence(t.note) : null]).filter(Boolean);
  // Return the notes without repeats.
  return { texts: [...new Set(texts)] };
}

// Export caveats, which gives the notes and the doubt flag for a card.
export function caveats(card, data) {
  // If there is no data, or the card is a constant or Box-Cox card, there are no notes.
  if (!data || card.from === 'constants' || card.from === 'boxcox') return { texts: [], doubt: false };       // the Box-Cox card words its own flags
  // For capability cards, use the capability notes.
  if (card.from === 'capability') return { doubt: false, ...capabilityCaveats(card, data) };
  // For normality cards, use the normality notes.
  if (card.from === 'normality') return { doubt: false, ...normalityCaveats(card, data) };
  // Find the notes that belong to this kind of result.
  const own = BY_RESULT[card.from]?.(data) ?? { texts: [] };
  // Return the general notes and the notes of this card.
  return { texts: [...general(data), ...own.texts], doubt: Boolean(own.doubt) };
}
