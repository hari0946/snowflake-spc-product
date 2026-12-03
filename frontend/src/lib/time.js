// The backend stores and returns UTC. The inputs show and edit UTC wall-clock time, so nothing is converted to the browser's zone.

/** ISO time -> value of a datetime-local input (UTC, whole seconds). roundUp keeps a fraction of a second inside the range. */
export function toInput(iso, { roundUp = false } = {}) {
  const ms = Date.parse(iso);
  const whole = (roundUp ? Math.ceil(ms / 1000) : Math.floor(ms / 1000)) * 1000;
  return new Date(whole).toISOString().slice(0, 19);
}

export const inputToMs = (v) => (v ? Date.parse(`${v.length === 16 ? `${v}:00` : v}Z`) : NaN);

/** The window sent to the backend. Its `to` is exclusive, so one second is added: a reading at the chosen end time is included. */
export function apiWindow(start, end) {
  return { from: new Date(inputToMs(start)).toISOString(), to: new Date(inputToMs(end) + 1000).toISOString() };
}

export function validateWindow(start, end, bounds) {
  const a = inputToMs(start);
  const b = inputToMs(end);
  if (Number.isNaN(a) || Number.isNaN(b)) return 'Enter a start time and an end time.';
  if (a > b) return 'The start time must not be after the end time.';
  if (bounds && (a < inputToMs(bounds.min) || b > inputToMs(bounds.max))) {
    return 'Choose times inside the available readings.';
  }
  return null;
}

export const prettyUtc = (iso) => `${toInput(iso).replace('T', ' ')} UTC`;
