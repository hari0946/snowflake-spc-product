// The inputs file: ONE CSV that holds what the input cards would otherwise be asked for, one box per row: CARD, FIELD, VALUE.
// A box that takes several lines (gauge readings, tables, sources) is written as several rows with the same CARD and FIELD.
// The blank file is made from the forms themselves, so it always matches the page. It holds no values: nothing is made up.
// Bring in the forms, which say which boxes each card has.
import { FORMS } from './forms.js';
// Bring in the helper that fills starting values.
import { startValues } from './runForm.js';

// Export the name of the card that holds the specification limits.
export const LIMITS_CARD = 'Specification limits';
// The name and explanation of the row that says which parameter the limits are for.
const LIMIT_OWNER = ['parameter', 'The parameter these limits are for: its tag or ID. Empty: the parameter of the readings file uploaded with this sheet, when it has only one'];
// The names and explanations of the limit rows.
const LIMIT_FIELDS = [['lsl', 'Lower limit (LSL) of the parameter chosen on screen'], ['usl', 'Upper limit (USL)'], ['target', 'Target'], ['resolution', 'The smallest step your gauge can read, for example 0.1. Mode needs it']];
// The header names of the card values sheet.
const HEADER = ['CARD', 'FIELD', 'VALUE', 'NEEDED', 'WHAT TO WRITE'];
// The fields that can be written on several rows, and the text that joins them.
const SEVERAL_ROWS = { matrix: '\n', readings: '\n', sources: '\n', counts: '\n', events: '\n', paramlimits: '\n', numbers: ', ', params: ',' };
// Export the largest allowed size of the sheet (2 MB).
export const MAX_FILE_BYTES = 2 * 1024 * 1024;

/** All rows of a CSV text. Quoted cells may hold commas, quotes ("") and line breaks. */
// Export parseCsv, which cuts a CSV text into rows and cells.
export function parseCsv(text) {
  // Start an empty list of rows.
  const rows = [];
  // Start the first row with one empty cell.
  let row = [''];
  // Remember whether we are inside quotes.
  let quoted = false;
  // Remove the invisible mark at the start of the text.
  const s = text.replace(/^﻿/, '');
  // Go through each character.
  for (let i = 0; i < s.length; i += 1) {
    // Take the character.
    const ch = s[i];
    // If inside quotes, handle it.
    if (quoted) {
      // Two quotes mean one quote letter; one quote ends the quote mode; other characters are added.
      if (ch === '"' && s[i + 1] === '"') { row[row.length - 1] += '"'; i += 1; } else if (ch === '"') quoted = false; else row[row.length - 1] += ch;
    // If a quote starts, switch the quote mode on.
    } else if (ch === '"') quoted = true;
    // A comma starts a new cell.
    else if (ch === ',') row.push('');
    // A new line ends the row.
    else if (ch === '\n' || ch === '\r') {
      // Skip the second character of a Windows line break.
      if (ch === '\r' && s[i + 1] === '\n') i += 1;
      // Add the row to the list.
      rows.push(row);
      // Start a new row.
      row = [''];
    // Any other character is added to the current cell.
    } else row[row.length - 1] += ch;
  }
  // Add the last row if it is not empty.
  if (row.length > 1 || row[0] !== '') rows.push(row);
  // Return the rows without extra spaces.
  return rows.map((r) => r.map((c) => c.trim()));
}

// Helper that puts a text in quotes if it needs them.
const quote = (v) => (/[",\r\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v);

// Start the function that explains a field in words.
function about(field) {
  // The table of explanations for each kind of field.
  const kind = {
    // Explanations for whole numbers, numbers, lists and dates.
    int: 'A whole number', number: 'A number', numbers: 'Numbers separated by commas', time: 'Date and time in UTC, written YYYY-MM-DD HH:MM',
    // Explanations for parameters and products.
    param: 'A parameter: its tag or its ID', params: 'Parameters: tags or IDs separated by ; (or one row each)', product: 'A product ID',
    // Explanation for tables.
    matrix: 'One row of this file for each line of the table; values separated by commas',
    // Explanation for gauge readings.
    readings: 'One row of this file for each reading: part, operator, trial, value, reference',
    // Explanation for sources and text.
    sources: 'One row of this file for each source: name, A or B, value, distribution', text: 'Text',
    // Explanation for counts, stops and limits of parameters.
    counts: 'One row of this file for each inspection', events: 'One row of this file for each machine stop', paramlimits: 'One row of this file for each parameter (tag or ID first)',
  // Pick the explanation of this field.
  }[field.type];
  // For a choice field, list the choices.
  const choices = field.type === 'select' ? `One of: ${field.options.map(([id]) => id).join(' | ')}` : kind;
  // Add the text for fields that are left empty.
  const empty = { param: 'Empty: the parameter chosen on screen', from: 'Empty: the start chosen on screen', to: 'Empty: the end chosen on screen', machine: 'Empty: the machine chosen on screen' }[field.init];
  // Join the explanations.
  return [choices, empty, field.hint].filter(Boolean).join('. ');
}

/** The blank inputs file: every box of every input card, with VALUE empty. `names` gives the order (the order of the page). */
// Export blankFile, which builds the blank card values sheet.
export function blankFile(names) {
  // Build the header and the rows of the limits card.
  const rows = [HEADER, [LIMITS_CARD, LIMIT_OWNER[0], '', 'optional', LIMIT_OWNER[1]], ...LIMIT_FIELDS.map(([field, text]) => [LIMITS_CARD, field, '', 'optional', `A number. ${text}`])];
  // Go through each card that has a form.
  for (const name of names.filter((n) => FORMS[n])) {
    // Add one row for each field of the card.
    for (const field of FORMS[name].fields) rows.push([name, field.name, '', field.init ? 'optional' : field.required ? 'needed' : 'optional', `${field.label}. ${about(field)}`]);
  }
  // Return the sheet as CSV text.
  return `﻿${rows.map((r) => r.map(quote).join(',')).join('\r\n')}\r\n`;
}

// Start the function that finds a parameter by its tag or id.
function parameterId(text, parameters) {
  // Take the text without extra spaces.
  const t = text.trim();
  // If it is an id that exists, return it.
  if (/^\d+$/.test(t) && parameters.some((p) => String(p.param_id) === t)) return { id: t };
  // Find the parameters with that tag.
  const named = parameters.filter((p) => String(p.tag ?? '').toLowerCase() === t.toLowerCase());
  // If exactly one parameter has the tag, return its id.
  if (named.length === 1) return { id: String(named[0].param_id) };
  // Otherwise return a problem message.
  return { problem: named.length ? `“${t}” is the tag of ${named.length} parameters: write the ID.` : `there is no parameter “${t}”.` };
}

/** One box of the file, written the way the card's own window holds it: {text} or {problem}. */
// Start the function that turns the values of a field into the text of a box.
function boxText(field, values, parameters) {
  // If several rows were written for a field that allows only one, return a problem.
  if (values.length > 1 && !SEVERAL_ROWS[field.type]) return { problem: `${field.name} is written on more than one row.` };
  // Join the values.
  const text = values.join(SEVERAL_ROWS[field.type] ?? '');
  // If the field is a choice, handle it.
  if (field.type === 'select') {
    // Find the choice that matches.
    const hit = field.options.find(([id, label]) => [String(id).toLowerCase(), String(label).toLowerCase()].includes(text.toLowerCase()));
    // Return it, or a problem message listing the choices.
    return hit ? { text: hit[0] } : { problem: `${field.name}: write one of ${field.options.map(([id]) => id).join(', ')}.` };
  }
  // If the field is a date, handle it.
  if (field.type === 'time') {
    // Check the format of the date.
    const m = /^(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}(:\d{2})?)Z?$/.exec(text);
    // Return the date in the format of the page, if it is valid.
    return m && !Number.isNaN(Date.parse(`${m[1]}T${m[2]}Z`)) ? { text: `${m[1]}T${m[2].length === 5 ? `${m[2]}:00` : m[2]}` }
      // Otherwise return a problem message.
      : { problem: `${field.name}: write the date and time as YYYY-MM-DD HH:MM (a spreadsheet may have changed the format).` };
  }
  // If the field is limits of parameters, handle it.
  if (field.type === 'paramlimits') {                              // the first cell of each line names a parameter
    // Find the parameter of each line.
    const lines = text.split('\n').map((line) => { const [name, ...rest] = line.split(','); return { found: parameterId(name, parameters), rest }; });
    // Find the first line with a problem.
    const bad = lines.find((x) => x.found.problem);
    // Return the problem, or the lines with parameter ids.
    return bad ? { problem: `${field.name}: ${bad.found.problem}` } : { text: lines.map((x) => [x.found.id, ...x.rest].join(',')).join('\n') };
  }
  // If the field is a parameter or a list of parameters, handle it.
  if (field.type === 'param' || field.type === 'params') {
    // Split the text into parts.
    const parts = field.type === 'param' ? [text] : values.flatMap((v) => v.split(/[;,]/)).map((v) => v.trim()).filter(Boolean);
    // Find each parameter.
    const found = parts.map((p) => parameterId(p, parameters));
    // Find the first problem.
    const bad = found.find((x) => x.problem);
    // Return the problem, or the ids.
    return bad ? { problem: `${field.name}: ${bad.problem}` } : { text: found.map((x) => x.id).join(',') };
  }
  // Otherwise return the text.
  return { text };
}

/**
 * A filled file read against the page: {limits, cards: [{name, typed}], problems: [{card, text}], blank} or {error}.
 * A card is used only when at least one of its boxes is filled. Nothing is requested here.
 */
// Export readInputs, which reads a card values sheet.
export function readInputs(text, context) {
  // Cut the text into rows.
  const rows = parseCsv(text);
  // Take the header names in capital letters.
  const head = (rows[0] ?? []).map((h) => h.toUpperCase());
  // Find the positions of the CARD, FIELD and VALUE columns.
  const [c, f, v] = ['CARD', 'FIELD', 'VALUE'].map((h) => head.indexOf(h));
  // If a column is missing, return an error.
  if (c < 0 || f < 0 || v < 0) return { error: 'This is not an inputs file: it needs the columns CARD, FIELD and VALUE. Download the blank file and fill its VALUE column.' };
  // Make a map of the values given for each card.
  const given = new Map();
  // Make a list for problems.
  const problems = [];
  // Make a set of unknown rows.
  const unknown = new Set();
  // Go through each data row.
  for (const row of rows.slice(1)) {
    // Take the card, field and value of the row.
    const [card, field, val] = [row[c] ?? '', row[f] ?? '', row[v] ?? ''];
    // Skip rows without a card or a value.
    if (!card || !val) continue;
    // Check that the page has this box.
    const known = card === LIMITS_CARD ? field === LIMIT_OWNER[0] || LIMIT_FIELDS.some(([k]) => k === field) : FORMS[card]?.fields.some((x) => x.name === field);
    // If not, remember the row as unknown and skip it.
    if (!known) { unknown.add(`${card} / ${field}`); continue; }
    // If the card has no boxes yet, make them.
    if (!given.has(card)) given.set(card, new Map());
    // Take the boxes of the card.
    const boxes = given.get(card);
    // Add the value to the box.
    boxes.set(field, [...(boxes.get(field) ?? []), val]);
  }
  // Add a problem for each unknown row.
  for (const u of unknown) problems.push({ card: u, text: 'the page has no such box, so this row was not used.' });

  // Make an object for the limits.
  const limits = {};
  // Remember which parameter the limits are for.
  let limitsFor = null;                                    // the parameter ID the sheet names for its limits
  // Go through the limit rows.
  for (const [field, values] of given.get(LIMITS_CARD) ?? []) {
    // If the row says which parameter the limits are for, handle it.
    if (field === LIMIT_OWNER[0]) {
      // Find the parameter.
      const found = parameterId(values[0], context.parameters ?? []);
      // Keep the problem or the parameter id.
      if (found.problem) problems.push({ card: LIMITS_CARD, text: found.problem }); else limitsFor = Number(found.id);
    // If a limit is not one number, add a problem.
    } else if (values.length > 1 || !Number.isFinite(Number(values[0]))) problems.push({ card: LIMITS_CARD, text: `${field} must be one number.` });
    // Otherwise keep the limit.
    else limits[field] = values[0];
  }
  // Make a list of cards.
  const cards = [];
  // Go through each card in the sheet.
  for (const [name, boxes] of given) {
    // Skip the limits card.
    if (name === LIMITS_CARD) continue;
    // Find the form of the card.
    const form = FORMS[name];
    // Take the starting values of the form.
    const typed = startValues(form, context);
    // Remember whether there is a problem.
    let bad = null;
    // Go through each field of the form.
    for (const field of form.fields) {
      // Skip fields the sheet does not fill.
      if (!boxes.has(field.name)) continue;
      // Turn the values into the text of the box.
      const box = boxText(field, boxes.get(field.name), context.parameters ?? []);
      // If there is a problem, remember it and stop.
      if (box.problem) { bad = box.problem; break; }
      // Otherwise keep the text.
      typed[field.name] = box.text;
    }
    // Add a problem or the card.
    if (bad) problems.push({ card: name, text: bad }); else cards.push({ name, typed });
  }
  // Count the filled values.
  const filled = [...given.values()].reduce((a, boxes) => a + [...boxes.values()].reduce((b, v) => b + v.length, 0), 0);
  // Check whether the sheet names the parameter of the limits.
  const namesOwner = given.get(LIMITS_CARD)?.has(LIMIT_OWNER[0]) ?? false;
  // Return everything that was read.
  return { limits, limitsFor, namesOwner, cards, problems, filled, blank: Object.keys(FORMS).filter((n) => !given.has(n)).length };
}
