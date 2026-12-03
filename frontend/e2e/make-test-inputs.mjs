// Writes test_data/TEST_ONLY_made_up_inputs.csv: the inputs file filled with the MADE-UP values of the browser checks. For trying the screens on the
// in-memory test backend (it names the made-up parameters TEST_X and TEST_Y). It is not plant data.   node e2e/make-test-inputs.mjs
import { mkdirSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { FORMS } from '../src/stats/forms.js';
import { readInputs } from '../src/stats/inputsFile.js';
import { CALCULATOR_VALUES, dataValues } from './testValues.mjs';

const quote = (v) => (/[",\r\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v);
const rows = [['CARD', 'FIELD', 'VALUE'], ['Specification limits', 'parameter', 'TEST_X'], ['Specification limits', 'lsl', '45'], ['Specification limits', 'usl', '55'], ['Specification limits', 'target', '50'], ['Specification limits', 'resolution', '0.1']];
const all = { ...CALCULATOR_VALUES, ...dataValues('TEST_X', 'TEST_Y') };
for (const [card, values] of Object.entries(all)) {
  for (const field of FORMS[card].fields) {
    if (!(field.name in values)) continue;
    let v = values[field.name];
    if (Array.isArray(v)) v = field.type === 'params' ? v.join(';') : v.join(', ');
    if (field.type === 'time') v = String(v).replace('T', ' ');
    for (const line of ['matrix', 'readings', 'sources', 'counts', 'events', 'paramlimits'].includes(field.type) ? String(v).split('\n') : [String(v)]) rows.push([card, field.name, line]);
  }
}
const text = `﻿${rows.map((r) => r.map(quote).join(',')).join('\r\n')}\r\n`;
const read = readInputs(text, { parameters: [{ param_id: 2, tag: 'TEST_X' }, { param_id: 3, tag: 'TEST_Y' }], draft: {} });
if (read.error || read.problems.length || read.cards.length !== Object.keys(FORMS).length) throw new Error(JSON.stringify(read.error ?? read.problems));
const folder = new URL('../../test_data/', import.meta.url);
mkdirSync(folder, { recursive: true });
const out = new URL('TEST_ONLY_made_up_inputs.csv', folder);
writeFileSync(out, text, 'utf-8');
console.log(`${fileURLToPath(out)}: ${rows.length - 1} rows, ${read.cards.length} cards`);
