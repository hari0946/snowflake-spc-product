// What the backend's upload needs: backend/app/services/csv_readings.py (REQUIRED and OPTIONAL). It upper-cases and trims the column names.
export const REQUIRED = [['MACHINE_ID', 'Which machine'], ['TAG', 'What was measured'], ['TS', 'Date and time (UTC)'], ['VALUE', 'The measured number (may be blank)'],
  ['QUALITY', 'Quality code from the machine (a whole number)']];
export const OPTIONAL = [['PRODUCT_ID', 'Which product. Optional, but readings without it cannot be chosen on Statistics.'],
  ['LOT_ID', 'Which control lot the reading belongs to. Optional: only the Levey-Jennings chart needs it.'],
  ['LSL', 'Lower specification limit of the measurement. Optional; saved only for a NEW measurement (same on every row of it).'],
  ['USL', 'Upper specification limit of the measurement. Optional; saved only for a NEW measurement.'],
  ['TARGET', 'Target of the measurement. Optional; saved only for a NEW measurement.']];

/** The defect file: backend/app/services/csv_defect_records.py. ONE csv; RECORD_TYPE says what each row is, and each kind fills only its own columns. */
export const COUNT_REQUIRED = [['RECORD_TYPE', 'What the row is: INSPECTION, EVENT or DEFECT'], ['MACHINE_ID', 'Which machine']];
export const COUNT_OPTIONAL = [
  ['TAG', 'INSPECTION and DEFECT rows: what was inspected (the check or station)'], ['TS', 'INSPECTION and DEFECT rows: date and time of the inspection (UTC)'],
  ['SAMPLE_SIZE', 'INSPECTION: how many items were inspected (a whole number, 1 or more)'], ['DEFECTIVES', 'INSPECTION: how many items were bad (0 up to SAMPLE_SIZE)'],
  ['DEFECTS', 'INSPECTION: how many defects were found (0 or more)'], ['OPPORTUNITIES', 'INSPECTION: defect chances per item (1 or more, optional)'],
  ['EVENT_TYPE', 'EVENT: the name of the event, such as BREAKDOWN'], ['STARTED_AT', 'EVENT: when it started (UTC)'], ['ENDED_AT', 'EVENT: when it ended (optional)'], ['NOTE', 'EVENT: a note (optional)'],
  ['DEFECT_CLASS', 'DEFECT: the kind of defect, such as SCRATCH'], ['DEFECT_COUNT', 'DEFECT: how many of that kind were found in that inspection'], ['WEIGHT', 'DEFECT: the demerit weight of the class (above 0)'],
];
export const COUNT_EXAMPLE_CSV = `${[...COUNT_REQUIRED, ...COUNT_OPTIONAL].map(([name]) => name).join(',')}\r\n`
  + 'INSPECTION,M01,FINAL_CHECK,2026-11-27 08:00:00,50,2,3,5,,,,,,,\r\n'
  + 'EVENT,M01,,,,,,,BREAKDOWN,2026-11-27 08:20:00,2026-11-27 08:30:00,motor stopped,,,\r\n'
  + 'DEFECT,M01,FINAL_CHECK,2026-11-27 08:00:00,,,,,,,,,SCRATCH,3,1\r\n';

export const EXAMPLE_CSV = `${[...REQUIRED, ...OPTIONAL].map(([name]) => name).join(',')}\r\nM01,TEMP,2026-11-27 08:00:00,50.2,192,P1,LOT1,45,55,50\r\n`;

/** One CSV line as cells (quoted cells allowed). Used only to SHOW the first lines; the backend reads and checks the file itself. */
export function cells(line) {
  const out = [''];
  let quoted = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (quoted && ch === '"' && line[i + 1] === '"') { out[out.length - 1] += '"'; i += 1; } else if (ch === '"') quoted = !quoted;
    else if (ch === ',' && !quoted) out.push('');
    else out[out.length - 1] += ch;
  }
  return out.map((c) => c.trim());
}

/** The header and the first data row of the start of a file. */
export function preview(text, kind = 'measurements') {
  const [head = '', first = ''] = text.replace(/^\uFEFF/, '').split(/\r?\n/);
  const names = cells(head).map((n) => n.toUpperCase());
  const values = first ? cells(first) : [];
  const match = ([name]) => ({ name, found: names.includes(name), first: names.includes(name) ? values[names.indexOf(name)] ?? '' : '' });
  const counts = kind === 'counts';
  return {
    required: (counts ? COUNT_REQUIRED : REQUIRED).map(match), optional: (counts ? COUNT_OPTIONAL : OPTIONAL).map(match), hasData: Boolean(first.trim()),
    needsOne: false,
  };
}
