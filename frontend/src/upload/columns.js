// What the backend's upload needs: backend/app/services/csv_readings.py (REQUIRED and OPTIONAL). It upper-cases and trims the column names.
// Export the columns every measurement file needs, with their meaning.
export const REQUIRED = [['MACHINE_ID', 'Which machine'], ['TAG', 'What was measured'], ['TS', 'Date and time (UTC)'], ['VALUE', 'The measured number (may be blank)'],
  // The last required column, the quality code.
  ['QUALITY', 'Quality code from the machine (a whole number)']];
// Export the optional columns of a measurement file, starting with the product.
export const OPTIONAL = [['PRODUCT_ID', 'Which product. Optional, but readings without it cannot be chosen on Statistics.'],
  // The lot column.
  ['LOT_ID', 'Which control lot the reading belongs to. Optional: only the Levey-Jennings chart needs it.'],
  // The lower specification limit column.
  ['LSL', 'Lower specification limit of the measurement. Optional; saved only for a NEW measurement (same on every row of it).'],
  // The upper specification limit column.
  ['USL', 'Upper specification limit of the measurement. Optional; saved only for a NEW measurement.'],
  // The target column.
  ['TARGET', 'Target of the measurement. Optional; saved only for a NEW measurement.']];

/** The defect file: backend/app/services/csv_defect_records.py. ONE csv; RECORD_TYPE says what each row is, and each kind fills only its own columns. */
// Export the columns every defect records file needs.
export const COUNT_REQUIRED = [['RECORD_TYPE', 'What the row is: INSPECTION, EVENT or DEFECT'], ['MACHINE_ID', 'Which machine']];
// Export the optional columns of a defect records file.
export const COUNT_OPTIONAL = [
  // The tag and date columns.
  ['TAG', 'INSPECTION and DEFECT rows: what was inspected (the check or station)'], ['TS', 'INSPECTION and DEFECT rows: date and time of the inspection (UTC)'],
  // The sample size and defective counts.
  ['SAMPLE_SIZE', 'INSPECTION: how many items were inspected (a whole number, 1 or more)'], ['DEFECTIVES', 'INSPECTION: how many items were bad (0 up to SAMPLE_SIZE)'],
  // The defects and opportunities counts.
  ['DEFECTS', 'INSPECTION: how many defects were found (0 or more)'], ['OPPORTUNITIES', 'INSPECTION: defect chances per item (1 or more, optional)'],
  // The columns that describe an event.
  ['EVENT_TYPE', 'EVENT: the name of the event, such as BREAKDOWN'], ['STARTED_AT', 'EVENT: when it started (UTC)'], ['ENDED_AT', 'EVENT: when it ended (optional)'], ['NOTE', 'EVENT: a note (optional)'],
  // The columns that describe a defect.
  ['DEFECT_CLASS', 'DEFECT: the kind of defect, such as SCRATCH'], ['DEFECT_COUNT', 'DEFECT: how many of that kind were found in that inspection'], ['WEIGHT', 'DEFECT: the demerit weight of the class (above 0)'],
];
// Export an example defect records file, starting with the header line of all column names.
export const COUNT_EXAMPLE_CSV = `${[...COUNT_REQUIRED, ...COUNT_OPTIONAL].map(([name]) => name).join(',')}\r\n`
  // An example inspection row.
  + 'INSPECTION,M01,FINAL_CHECK,2026-11-27 08:00:00,50,2,3,5,,,,,,,\r\n'
  // An example event row.
  + 'EVENT,M01,,,,,,,BREAKDOWN,2026-11-27 08:20:00,2026-11-27 08:30:00,motor stopped,,,\r\n'
  // An example defect row.
  + 'DEFECT,M01,FINAL_CHECK,2026-11-27 08:00:00,,,,,,,,,SCRATCH,3,1\r\n';

// Export an example measurements file with one row.
export const EXAMPLE_CSV = `${[...REQUIRED, ...OPTIONAL].map(([name]) => name).join(',')}\r\nM01,TEMP,2026-11-27 08:00:00,50.2,192,P1,LOT1,45,55,50\r\n`;

/** One CSV line as cells (quoted cells allowed). Used only to SHOW the first lines; the backend reads and checks the file itself. */
// Export cells, which cuts one CSV line into its cells.
export function cells(line) {
  // Start the list with one empty cell.
  const out = [''];
  // Remember whether we are inside quotes.
  let quoted = false;
  // Go through each character of the line.
  for (let i = 0; i < line.length; i += 1) {
    // Take the character.
    const ch = line[i];
    // A double quote inside quotes means one quote letter; a single quote switches the quote mode.
    if (quoted && ch === '"' && line[i + 1] === '"') { out[out.length - 1] += '"'; i += 1; } else if (ch === '"') quoted = !quoted;
    // A comma outside quotes starts a new cell.
    else if (ch === ',' && !quoted) out.push('');
    // Any other character is added to the current cell.
    else out[out.length - 1] += ch;
  }
  // Return the cells without extra spaces.
  return out.map((c) => c.trim());
}

/** The header and the first data row of the start of a file. */
// Export preview, which looks at the first two lines of a file and matches the columns.
export function preview(text, kind = 'measurements') {
  // Take the header line and the first data line.
  const [head = '', first = ''] = text.replace(/^\uFEFF/, '').split(/\r?\n/);
  // Take the column names in capital letters.
  const names = cells(head).map((n) => n.toUpperCase());
  // Take the values of the first data line.
  const values = first ? cells(first) : [];
  // Helper that checks if a column is found and takes its first value.
  const match = ([name]) => ({ name, found: names.includes(name), first: names.includes(name) ? values[names.indexOf(name)] ?? '' : '' });
  // Check if the file holds counts.
  const counts = kind === 'counts';
  // Return the preview.
  return {
    // The matched required and optional columns, and whether the file has any data row.
    required: (counts ? COUNT_REQUIRED : REQUIRED).map(match), optional: (counts ? COUNT_OPTIONAL : OPTIONAL).map(match), hasData: Boolean(first.trim()),
    // The flag that tells if at least one of two columns is needed.
    needsOne: false,
  };
}
