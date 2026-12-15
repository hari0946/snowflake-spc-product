// The backend stores and returns UTC. The inputs show and edit UTC wall-clock time, so nothing is converted to the browser's zone.

/** ISO time -> value of a datetime-local input (UTC, whole seconds). roundUp keeps a fraction of a second inside the range. */
// Export toInput, which turns an ISO time into the text a date-time input box uses (UTC, whole seconds).
export function toInput(iso, { roundUp = false } = {}) {
  // Convert the time to milliseconds.
  const ms = Date.parse(iso);
  // Cut it to whole seconds, rounding up when roundUp is set so the end stays inside the range.
  const whole = (roundUp ? Math.ceil(ms / 1000) : Math.floor(ms / 1000)) * 1000;
  // Format as UTC text and keep the first 19 characters.
  return new Date(whole).toISOString().slice(0, 19);
}

// Export inputToMs, which turns an input box value into milliseconds (UTC), or NaN when it is empty.
export const inputToMs = (v) => (v ? Date.parse(`${v.length === 16 ? `${v}:00` : v}Z`) : NaN);

/** The window sent to the backend. Its `to` is exclusive, so one second is added: a reading at the chosen end time is included. */
// Export apiWindow, which makes the from/to times sent to the backend.
export function apiWindow(start, end) {
  // "from" is the start; "to" is the end plus one second because the backend treats the end as exclusive.
  return { from: new Date(inputToMs(start)).toISOString(), to: new Date(inputToMs(end) + 1000).toISOString() };
}

// Export validateWindow, which checks a start and end time and returns a message or null.
export function validateWindow(start, end, bounds) {
  // Convert the start to milliseconds.
  const a = inputToMs(start);
  // Convert the end to milliseconds.
  const b = inputToMs(end);
  // If either is not a valid time, ask for both.
  if (Number.isNaN(a) || Number.isNaN(b)) return 'Enter a start time and an end time.';
  // If the start is after the end, say so.
  if (a > b) return 'The start time must not be after the end time.';
  // If limits were given and the times fall outside them...
  if (bounds && (a < inputToMs(bounds.min) || b > inputToMs(bounds.max))) {
    // ...ask for times inside the available readings.
    return 'Choose times inside the available readings.';
  }
  // Otherwise the times are fine, so return null.
  return null;
}

// Export prettyUtc, which shows a time as "YYYY-MM-DD HH:MM:SS UTC".
export const prettyUtc = (iso) => `${toInput(iso).replace('T', ' ')} UTC`;
