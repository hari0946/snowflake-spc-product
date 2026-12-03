// Small pieces shared by the input forms.
export const f = (name, label, type = 'number', extra = {}) => ({ name, label, type, required: true, ...extra });
export const opt = (name, label, type = 'number', hint) => ({ name, label, type, required: false, hint });
export const choose = (name, label, options, required = true, hint) => ({ name, label, type: 'select', options, required, hint });
export const value = (v, note) => (v === null || v === undefined ? null : { value: String(v), note });

/** Gauge readings already split into [part, operator, trial, value, reference] rows, as the backend's study takes them. */
export function rowsOfReadings(rows, ratings) {
  return rows.map(([part, operator, trial, amount, reference]) => ({
    part_no: part, operator_id: operator, trial_no: trial, [ratings ? 'rating' : 'value']: amount, ...(reference === null ? {} : { reference_value: reference }),
  }));
}
