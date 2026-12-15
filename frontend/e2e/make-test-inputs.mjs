// Writes test_data/TEST_ONLY_made_up_inputs.csv: the inputs file filled with the MADE-UP values of the browser checks. For trying the screens on the
// in-memory test backend (it names the made-up parameters TEST_X and TEST_Y). It is not plant data.   node e2e/make-test-inputs.mjs
// Import tools to create a folder and write a file.
import { mkdirSync, writeFileSync } from 'node:fs';
// Import a tool that turns a file address into a normal path.
import { fileURLToPath } from 'node:url';
// Import the list of card forms.
import { FORMS } from '../src/stats/forms.js';
// Import the function that reads a values file.
import { readInputs } from '../src/stats/inputsFile.js';
// Import the made-up test values.
import { CALCULATOR_VALUES, dataValues } from './testValues.mjs';

// Define a helper that puts text in quotes when it has a quote, comma or line break.
const quote = (v) => (/[",\r\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v);
// Start the list of rows with the header row and the specification limits.
const rows = [['CARD', 'FIELD', 'VALUE'], ['Specification limits', 'parameter', 'TEST_X'], ['Specification limits', 'lsl', '45'], ['Specification limits', 'usl', '55'], ['Specification limits', 'target', '50'], ['Specification limits', 'resolution', '0.1']];
// Join the calculator values and the data values into one object.
const all = { ...CALCULATOR_VALUES, ...dataValues('TEST_X', 'TEST_Y') };
// Loop over each card and its values.
for (const [card, values] of Object.entries(all)) {
  // Loop over each field of the card's form.
  for (const field of FORMS[card].fields) {
    // Skip fields that have no test value.
    if (!(field.name in values)) continue;
    // Read the value of the field.
    let v = values[field.name];
    // If it is a list, join it with the separator that suits the field.
    if (Array.isArray(v)) v = field.type === 'params' ? v.join(';') : v.join(', ');
    // For time fields, replace the T with a space.
    if (field.type === 'time') v = String(v).replace('T', ' ');
    // Add one row for each line of the value.
    for (const line of ['matrix', 'readings', 'sources', 'counts', 'events', 'paramlimits'].includes(field.type) ? String(v).split('\n') : [String(v)]) rows.push([card, field.name, line]);
  }
}
// Build the file text, with a byte order mark, quoted cells and Windows line endings.
const text = `﻿${rows.map((r) => r.map(quote).join(',')).join('\r\n')}\r\n`;
// Read the text back with the app's own reader to check it.
const read = readInputs(text, { parameters: [{ param_id: 2, tag: 'TEST_X' }, { param_id: 3, tag: 'TEST_Y' }], draft: {} });
// Stop with an error if the reader finds a problem or the wrong number of cards.
if (read.error || read.problems.length || read.cards.length !== Object.keys(FORMS).length) throw new Error(JSON.stringify(read.error ?? read.problems));
// Point to the test data folder.
const folder = new URL('../../test_data/', import.meta.url);
// Create it if it does not exist.
mkdirSync(folder, { recursive: true });
// Name the output file.
const out = new URL('TEST_ONLY_made_up_inputs.csv', folder);
// Write the file.
writeFileSync(out, text, 'utf-8');
// Print the file path, the number of rows and the number of cards.
console.log(`${fileURLToPath(out)}: ${rows.length - 1} rows, ${read.cards.length} cards`);
