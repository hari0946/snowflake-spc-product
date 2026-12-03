// One card's calculation, the same for the card's own window and for a loaded inputs file. These requests only calculate: nothing is saved.
import { request } from '../lib/api.js';
import { FORMS, SOURCE_TYPED, readForm } from './forms.js';

/** What a box starts with: the page's own selection for boxes marked `init`, otherwise nothing. */
export function startValues(form, context) {
  const draft = context?.draft ?? {};
  const own = { param: draft.paramId, from: draft.start, to: draft.end, machine: context?.machine };
  return Object.fromEntries(form.fields.filter((x) => x.init && own[x.init] !== undefined && own[x.init] !== null).map((x) => [x.name, String(own[x.init])]));
}

/** {result} to show on the card, or {problem} in words. An aborted request throws. */
export async function calculate(name, typed, signal) {
  const form = FORMS[name];
  const read = readForm(form, typed);
  if (read.problem) return { problem: read.problem };
  try {
    const { path, query, body } = form.request(read.values);
    const answer = await request(path, { query, body, signal });
    const result = form.pick(answer.data);
    if (!result) return { problem: answer.data?.reason_code ? `The backend gave no number: ${answer.data.reason_code}.` : form.empty ?? 'The backend gave no number for these values.' };
    return { result: { ...result, source: form.source ?? SOURCE_TYPED } };
  } catch (error) {
    if (error.name === 'AbortError') throw error;
    return { problem: error.detail ?? 'This result could not be read.' };
  }
}
