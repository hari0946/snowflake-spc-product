// One card's calculation, the same for the card's own window and for a loaded inputs file. These requests only calculate: nothing is saved.
// Bring in the helper that sends requests to the backend.
import { request } from '../lib/api.js';
// Bring in the forms and the helpers that read them.
import { FORMS, SOURCE_TYPED, readForm } from './forms.js';

/** What a box starts with: the page's own selection for boxes marked `init`, otherwise nothing. */
// Export startValues, which fills a form with values from the page.
export function startValues(form, context) {
  // Take the form values being edited.
  const draft = context?.draft ?? {};
  // Collect what the page already knows: parameter, dates and machine.
  const own = { param: draft.paramId, from: draft.start, to: draft.end, machine: context?.machine };
  // Build the starting values for each field that has an initial source.
  return Object.fromEntries(form.fields.filter((x) => x.init && own[x.init] !== undefined && own[x.init] !== null).map((x) => [x.name, String(own[x.init])]));
}

/** {result} to show on the card, or {problem} in words. An aborted request throws. */
// Export calculate, which runs one form against the backend.
export async function calculate(name, typed, signal) {
  // Find the form.
  const form = FORMS[name];
  // Read and check the typed values.
  const read = readForm(form, typed);
  // If a value is wrong, return the problem.
  if (read.problem) return { problem: read.problem };
  // Try to ask the backend.
  try {
    // Build the request of this form.
    const { path, query, body } = form.request(read.values);
    // Send the request and wait for the answer.
    const answer = await request(path, { query, body, signal });
    // Pick the result from the answer.
    const result = form.pick(answer.data);
    // If there is no result, return a reason.
    if (!result) return { problem: answer.data?.reason_code ? `The backend gave no number: ${answer.data.reason_code}.` : form.empty ?? 'The backend gave no number for these values.' };
    // Return the result with its source.
    return { result: { ...result, source: form.source ?? SOURCE_TYPED } };
  // If the request failed, handle the error.
  } catch (error) {
    // If it was cancelled on purpose, pass it up.
    if (error.name === 'AbortError') throw error;
    // Otherwise return the problem.
    return { problem: error.detail ?? 'This result could not be read.' };
  }
}
