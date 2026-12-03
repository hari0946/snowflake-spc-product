// The card values sheet, asked for on the Upload page: ONE CSV with every value the Statistics cards cannot get from readings. Choosing it uploads no file
// and saves nothing in the database; Statistics then calculates its cards right away (each card's values go to that card's calculation, which saves
// nothing). This browser remembers it, and every "Show results" calculates its cards again.
import { useRef, useState } from 'react';
import { CARDS } from '../stats/cards.js';
import { MAX_FILE_BYTES, blankFile, readInputs } from '../stats/inputsFile.js';
import { rememberFile } from '../stats/useInputCards.js';

const readText = (file) => new Promise((resolve, reject) => {
  const reader = new FileReader();
  reader.onload = () => resolve(String(reader.result));
  reader.onerror = () => reject(reader.error);
  reader.readAsText(file);
});

function download() {
  const url = URL.createObjectURL(new Blob([blankFile(CARDS.map((c) => c.name))], { type: 'text/csv;charset=utf-8' }));
  Object.assign(document.createElement('a'), { href: url, download: 'card_values_blank.csv' }).click();
  URL.revokeObjectURL(url);
}

/** Does this text start like a card values sheet (and not like a readings file)? */
export const looksLikeCardSheet = (text) => {
  const head = text.replace(/^﻿/, '').split(/\r?\n/, 1)[0].split(',').map((h) => h.trim().replace(/^"|"$/g, '').toUpperCase());
  return ['CARD', 'FIELD', 'VALUE'].every((h) => head.includes(h)) && !head.includes('MACHINE_ID');
};

/** Reads a card values sheet and remembers it: {sheet, filled} or {error}. */
export async function takeCardSheet(chosen) {
  if (!/\.csv$/i.test(chosen.name)) return { error: `“${chosen.name}” is not a .csv file.` };
  if (chosen.size > MAX_FILE_BYTES) return { error: 'The card values sheet is larger than 2 MB.' };
  let text;
  try { text = await readText(chosen); } catch { return { error: `“${chosen.name}” could not be read.` }; }
  // Parameters are not looked up here: Statistics does that against the parameters stored at the time.
  const read = readInputs(text, { parameters: [], draft: {} });
  if (read.error) return { error: read.error };
  const filled = read.filled;
  if (!filled) return { error: `“${chosen.name}” has no filled VALUE. Write your values in the VALUE column first.` };
  const sheet = { name: chosen.name, text, stamp: Date.now() };
  rememberFile(sheet);
  return { sheet };
}

const BUTTON = 'rounded-full border px-5 py-2.5 text-[13px]';

export default function CardSheet({ sheet, problem, onChoose, onRemove }) {
  const picker = useRef(null);
  const [own, setOwn] = useState(null);
  const filled = sheet ? readInputs(sheet.text, { parameters: [], draft: {} }).filled ?? 0 : 0;
  return (
    <section aria-label="Card values sheet" className="upload-box min-w-0 rounded-[18px_8px] border border-line bg-card px-[18px] py-4">
      <h2 className="m-0 mb-1 text-base font-bold">Card values sheet (CSV)</h2>
      <p className="m-0 mb-3 text-[13px] leading-normal text-mut">
        Readings cannot tell Statistics your costs, times, limits, gauge readings or what to compare. Write all of them in this one sheet and choose it here.
        Statistics then needs only “Show results”. A card whose rows you leave empty gets no result. This sheet is not saved in the database: this browser remembers it.
      </p>
      <div className="flex flex-wrap items-center gap-2.5">
        <button type="button" className={`${BUTTON} border-line bg-card text-fg`} onClick={download}>Download blank card values sheet</button>
        <button type="button" className={`${BUTTON} border-solid bg-solid text-white`} onClick={() => picker.current.click()}>{sheet ? 'Choose another sheet' : 'Choose card values sheet'}</button>
        <input ref={picker} type="file" accept=".csv,text/csv" className="sr-only" tabIndex={-1} aria-label="Card values file"
          onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ''; if (f) { setOwn(null); onChoose(f).then((error) => setOwn(error)); } }} />
      </div>
      {sheet && (
        <p data-card-sheet className="m-0 mt-3 flex flex-wrap items-center gap-3 text-[13px] font-semibold">
          <span>✓ {sheet.name}: {filled} filled row{filled === 1 ? '' : 's'}. Statistics will use it.</span>
          <button type="button" onClick={onRemove} className="rounded-full border border-line bg-card px-3 py-1 text-[12px] text-fg">Remove sheet</button>
        </p>
      )}
      {(own || problem) && <p role="alert" className="m-0 mt-2 text-[13px] font-semibold text-bad">{own || problem}</p>}
    </section>
  );
}
