// Small pieces shared by the input forms.
// Export f, which builds a required form field.
export const f = (name, label, type = 'number', extra = {}) => ({ name, label, type, required: true, ...extra });
// Export opt, which builds an optional form field.
export const opt = (name, label, type = 'number', hint) => ({ name, label, type, required: false, hint });
// Export choose, which builds a field with a list to choose from.
export const choose = (name, label, options, required = true, hint) => ({ name, label, type: 'select', options, required, hint });
// Export value, which builds a result with a value and a note, or nothing if there is no value.
export const value = (v, note) => (v === null || v === undefined ? null : { value: String(v), note });

/** Gauge readings already split into [part, operator, trial, value, reference] rows, as the backend's study takes them. */
// Export rowsOfReadings, which turns rows of a table into the records the backend expects.
export function rowsOfReadings(rows, ratings) {
  // Go through each row.
  return rows.map(([part, operator, trial, amount, reference]) => ({
    // Build the record with the part, operator, trial, value (or rating) and the reference value if there is one.
    part_no: part, operator_id: operator, trial_no: trial, [ratings ? 'rating' : 'value']: amount, ...(reference === null ? {} : { reference_value: reference }),
  }));
}
