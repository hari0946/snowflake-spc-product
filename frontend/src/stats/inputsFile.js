// The inputs file: ONE CSV that holds what the input cards would otherwise be asked for, one box per row: CARD, FIELD, VALUE.
// A box that takes several lines (gauge readings, tables, sources) is written as several rows with the same CARD and FIELD.
// The blank file is made from the forms themselves, so it always matches the page. It holds no values: nothing is made up.
import { FORMS } from './forms.js';
import { startValues } from './runForm.js';

export const LIMITS_CARD = 'Specification limits';
const LIMIT_OWNER = ['parameter', 'The parameter these limits are for: its tag or ID. Empty: the parameter of the readings file uploaded with this sheet, when it has only one'];
const LIMIT_FIELDS = [['lsl', 'Lower limit (LSL) of the parameter chosen on screen'], ['usl', 'Upper limit (USL)'], ['target', 'Target'], ['resolution', 'The smallest step your gauge can read, for example 0.1. Mode needs it']];
const HEADER = ['CARD', 'FIELD', 'VALUE', 'NEEDED', 'WHAT TO WRITE'];
const SEVERAL_ROWS = { matrix: '\n', readings: '\n', sources: '\n', counts: '\n', events: '\n', paramlimits: '\n', numbers: ', ', params: ',' };
export const MAX_FILE_BYTES = 2 * 1024 * 1024;

/** All rows of a CSV text. Quoted cells may hold commas, quotes ("") and line breaks. */
export function parseCsv(text) {
  const rows = [];
  let row = [''];
  let quoted = false;
  const s = text.replace(/^﻿/, '');
  for (let i = 0; i < s.length; i += 1) {
    const ch = s[i];
    if (quoted) {
      if (ch === '"' && s[i + 1] === '"') { row[row.length - 1] += '"'; i += 1; } else if (ch === '"') quoted = false; else row[row.length - 1] += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ',') row.push('');
    else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && s[i + 1] === '\n') i += 1;
      rows.push(row);
      row = [''];
    } else row[row.length - 1] += ch;
  }
  if (row.length > 1 || row[0] !== '') rows.push(row);
  return rows.map((r) => r.map((c) => c.trim()));
}

const quote = (v) => (/[",\r\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v);

function about(field) {
  const kind = {
    int: 'A whole number', number: 'A number', numbers: 'Numbers separated by commas', time: 'Date and time in UTC, written YYYY-MM-DD HH:MM',
    param: 'A parameter: its tag or its ID', params: 'Parameters: tags or IDs separated by ; (or one row each)', product: 'A product ID',
    matrix: 'One row of this file for each line of the table; values separated by commas',
    readings: 'One row of this file for each reading: part, operator, trial, value, reference',
    sources: 'One row of this file for each source: name, A or B, value, distribution', text: 'Text',
    counts: 'One row of this file for each inspection', events: 'One row of this file for each machine stop', paramlimits: 'One row of this file for each parameter (tag or ID first)',
  }[field.type];
  const choices = field.type === 'select' ? `One of: ${field.options.map(([id]) => id).join(' | ')}` : kind;
  const empty = { param: 'Empty: the parameter chosen on screen', from: 'Empty: the start chosen on screen', to: 'Empty: the end chosen on screen', machine: 'Empty: the machine chosen on screen' }[field.init];
  return [choices, empty, field.hint].filter(Boolean).join('. ');
}

/** The blank inputs file: every box of every input card, with VALUE empty. `names` gives the order (the order of the page). */
export function blankFile(names) {
  const rows = [HEADER, [LIMITS_CARD, LIMIT_OWNER[0], '', 'optional', LIMIT_OWNER[1]], ...LIMIT_FIELDS.map(([field, text]) => [LIMITS_CARD, field, '', 'optional', `A number. ${text}`])];
  for (const name of names.filter((n) => FORMS[n])) {
    for (const field of FORMS[name].fields) rows.push([name, field.name, '', field.init ? 'optional' : field.required ? 'needed' : 'optional', `${field.label}. ${about(field)}`]);
  }
  return `﻿${rows.map((r) => r.map(quote).join(',')).join('\r\n')}\r\n`;
}

function parameterId(text, parameters) {
  const t = text.trim();
  if (/^\d+$/.test(t) && parameters.some((p) => String(p.param_id) === t)) return { id: t };
  const named = parameters.filter((p) => String(p.tag ?? '').toLowerCase() === t.toLowerCase());
  if (named.length === 1) return { id: String(named[0].param_id) };
  return { problem: named.length ? `“${t}” is the tag of ${named.length} parameters: write the ID.` : `there is no parameter “${t}”.` };
}

/** One box of the file, written the way the card's own window holds it: {text} or {problem}. */
function boxText(field, values, parameters) {
  if (values.length > 1 && !SEVERAL_ROWS[field.type]) return { problem: `${field.name} is written on more than one row.` };
  const text = values.join(SEVERAL_ROWS[field.type] ?? '');
  if (field.type === 'select') {
    const hit = field.options.find(([id, label]) => [String(id).toLowerCase(), String(label).toLowerCase()].includes(text.toLowerCase()));
    return hit ? { text: hit[0] } : { problem: `${field.name}: write one of ${field.options.map(([id]) => id).join(', ')}.` };
  }
  if (field.type === 'time') {
    const m = /^(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}(:\d{2})?)Z?$/.exec(text);
    return m && !Number.isNaN(Date.parse(`${m[1]}T${m[2]}Z`)) ? { text: `${m[1]}T${m[2].length === 5 ? `${m[2]}:00` : m[2]}` }
      : { problem: `${field.name}: write the date and time as YYYY-MM-DD HH:MM (a spreadsheet may have changed the format).` };
  }
  if (field.type === 'paramlimits') {                              // the first cell of each line names a parameter
    const lines = text.split('\n').map((line) => { const [name, ...rest] = line.split(','); return { found: parameterId(name, parameters), rest }; });
    const bad = lines.find((x) => x.found.problem);
    return bad ? { problem: `${field.name}: ${bad.found.problem}` } : { text: lines.map((x) => [x.found.id, ...x.rest].join(',')).join('\n') };
  }
  if (field.type === 'param' || field.type === 'params') {
    const parts = field.type === 'param' ? [text] : values.flatMap((v) => v.split(/[;,]/)).map((v) => v.trim()).filter(Boolean);
    const found = parts.map((p) => parameterId(p, parameters));
    const bad = found.find((x) => x.problem);
    return bad ? { problem: `${field.name}: ${bad.problem}` } : { text: found.map((x) => x.id).join(',') };
  }
  return { text };
}

/**
 * A filled file read against the page: {limits, cards: [{name, typed}], problems: [{card, text}], blank} or {error}.
 * A card is used only when at least one of its boxes is filled. Nothing is requested here.
 */
export function readInputs(text, context) {
  const rows = parseCsv(text);
  const head = (rows[0] ?? []).map((h) => h.toUpperCase());
  const [c, f, v] = ['CARD', 'FIELD', 'VALUE'].map((h) => head.indexOf(h));
  if (c < 0 || f < 0 || v < 0) return { error: 'This is not an inputs file: it needs the columns CARD, FIELD and VALUE. Download the blank file and fill its VALUE column.' };
  const given = new Map();
  const problems = [];
  const unknown = new Set();
  for (const row of rows.slice(1)) {
    const [card, field, val] = [row[c] ?? '', row[f] ?? '', row[v] ?? ''];
    if (!card || !val) continue;
    const known = card === LIMITS_CARD ? field === LIMIT_OWNER[0] || LIMIT_FIELDS.some(([k]) => k === field) : FORMS[card]?.fields.some((x) => x.name === field);
    if (!known) { unknown.add(`${card} / ${field}`); continue; }
    if (!given.has(card)) given.set(card, new Map());
    const boxes = given.get(card);
    boxes.set(field, [...(boxes.get(field) ?? []), val]);
  }
  for (const u of unknown) problems.push({ card: u, text: 'the page has no such box, so this row was not used.' });

  const limits = {};
  let limitsFor = null;                                    // the parameter ID the sheet names for its limits
  for (const [field, values] of given.get(LIMITS_CARD) ?? []) {
    if (field === LIMIT_OWNER[0]) {
      const found = parameterId(values[0], context.parameters ?? []);
      if (found.problem) problems.push({ card: LIMITS_CARD, text: found.problem }); else limitsFor = Number(found.id);
    } else if (values.length > 1 || !Number.isFinite(Number(values[0]))) problems.push({ card: LIMITS_CARD, text: `${field} must be one number.` });
    else limits[field] = values[0];
  }
  const cards = [];
  for (const [name, boxes] of given) {
    if (name === LIMITS_CARD) continue;
    const form = FORMS[name];
    const typed = startValues(form, context);
    let bad = null;
    for (const field of form.fields) {
      if (!boxes.has(field.name)) continue;
      const box = boxText(field, boxes.get(field.name), context.parameters ?? []);
      if (box.problem) { bad = box.problem; break; }
      typed[field.name] = box.text;
    }
    if (bad) problems.push({ card: name, text: bad }); else cards.push({ name, typed });
  }
  const filled = [...given.values()].reduce((a, boxes) => a + [...boxes.values()].reduce((b, v) => b + v.length, 0), 0);
  const namesOwner = given.get(LIMITS_CARD)?.has(LIMIT_OWNER[0]) ?? false;
  return { limits, limitsFor, namesOwner, cards, problems, filled, blank: Object.keys(FORMS).filter((n) => !given.has(n)).length };
}
