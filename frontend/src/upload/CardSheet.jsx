// The card values sheet, asked for on the Upload page: ONE CSV with every value the Statistics cards cannot get from readings. Choosing it uploads no file
// and saves nothing in the database; Statistics then calculates its cards right away (each card's values go to that card's calculation, which saves
// nothing). This browser remembers it, and every "Show results" calculates its cards again.
// Bring in the React tools for references and state.
import { useRef, useState } from 'react';
// Bring in the list of result cards.
import { CARDS } from '../stats/cards.js';
// Bring in the helpers that read the card values sheet.
import { MAX_FILE_BYTES, blankFile, readInputs } from '../stats/inputsFile.js';
// Bring in the helper that remembers the sheet.
import { rememberFile } from '../stats/useInputCards.js';

// Start a helper that reads a file as text and waits for the answer (a promise).
const readText = (file) => new Promise((resolve, reject) => {
  // Make a file reader.
  const reader = new FileReader();
  // When it finishes, give back the text.
  reader.onload = () => resolve(String(reader.result));
  // If it fails, give back the error.
  reader.onerror = () => reject(reader.error);
  // Start reading the file as text.
  reader.readAsText(file);
});

// Start the function that downloads the blank card values sheet.
function download() {
  // Make a temporary link to the blank sheet text.
  const url = URL.createObjectURL(new Blob([blankFile(CARDS.map((c) => c.name))], { type: 'text/csv;charset=utf-8' }));
  // Create a hidden link, set its file name and click it to start the download.
  Object.assign(document.createElement('a'), { href: url, download: 'card_values_blank.csv' }).click();
  // Free the temporary link.
  URL.revokeObjectURL(url);
}

/** Does this text start like a card values sheet (and not like a readings file)? */
// Export looksLikeCardSheet, which checks if a text is a card values sheet.
export const looksLikeCardSheet = (text) => {
  // Take the column names of the first line, in capital letters without quotes.
  const head = text.replace(/^﻿/, '').split(/\r?\n/, 1)[0].split(',').map((h) => h.trim().replace(/^"|"$/g, '').toUpperCase());
  // It is a card values sheet if it has the CARD, FIELD and VALUE columns and no MACHINE_ID column.
  return ['CARD', 'FIELD', 'VALUE'].every((h) => head.includes(h)) && !head.includes('MACHINE_ID');
};

/** Reads a card values sheet and remembers it: {sheet, filled} or {error}. */
// Export takeCardSheet, which checks and remembers a chosen sheet.
export async function takeCardSheet(chosen) {
  // If it is not a .csv file, return an error.
  if (!/\.csv$/i.test(chosen.name)) return { error: `“${chosen.name}” is not a .csv file.` };
  // If it is bigger than 2 MB, return an error.
  if (chosen.size > MAX_FILE_BYTES) return { error: 'The card values sheet is larger than 2 MB.' };
  // Make a place for the text.
  let text;
  // Try to read the file, or return an error.
  try { text = await readText(chosen); } catch { return { error: `“${chosen.name}” could not be read.` }; }
  // Parameters are not looked up here: Statistics does that against the parameters stored at the time.
  // Read the sheet.
  const read = readInputs(text, { parameters: [], draft: {} });
  // If the sheet has an error, return it.
  if (read.error) return { error: read.error };
  // Take the number of filled rows.
  const filled = read.filled;
  // If no value is filled in, return an error.
  if (!filled) return { error: `“${chosen.name}” has no filled VALUE. Write your values in the VALUE column first.` };
  // Build the sheet with its name, text and time.
  const sheet = { name: chosen.name, text, stamp: Date.now() };
  // Remember the sheet in this browser.
  rememberFile(sheet);
  // Return the sheet.
  return { sheet };
}

// The look of the buttons.
const BUTTON = 'rounded-full border px-5 py-2.5 text-[13px]';

// Export CardSheet, the box that handles the card values sheet.
export default function CardSheet({ sheet, problem, onChoose, onRemove }) {
  // A reference to the hidden file chooser.
  const picker = useRef(null);
  // Remember an error found when choosing a sheet.
  const [own, setOwn] = useState(null);
  // Count the filled rows of the sheet.
  const filled = sheet ? readInputs(sheet.text, { parameters: [], draft: {} }).filled ?? 0 : 0;
  // Return the box.
  return (
    // The section of the box.
    <section aria-label="Card values sheet" className="upload-box min-w-0 rounded-[18px_8px] border border-line bg-card px-[18px] py-4">
      {/* The heading. */}
      <h2 className="m-0 mb-1 text-base font-bold">Card values sheet (CSV)</h2>
      {/* The explanation text. */}
      <p className="m-0 mb-3 text-[13px] leading-normal text-mut">
        Readings cannot tell Statistics your costs, times, limits, gauge readings or what to compare. Write all of them in this one sheet and choose it here.
        Statistics then needs only “Show results”. A card whose rows you leave empty gets no result. This sheet is not saved in the database: this browser remembers it.
      </p>
      {/* The row of buttons. */}
      <div className="flex flex-wrap items-center gap-2.5">
        {/* The button that downloads the blank sheet. */}
        <button type="button" className={`${BUTTON} border-line bg-card text-fg`} onClick={download}>Download blank card values sheet</button>
        {/* The button that opens the file chooser. */}
        <button type="button" className={`${BUTTON} border-solid bg-solid text-white`} onClick={() => picker.current.click()}>{sheet ? 'Choose another sheet' : 'Choose card values sheet'}</button>
        {/* The hidden file chooser. */}
        <input ref={picker} type="file" accept=".csv,text/csv" className="sr-only" tabIndex={-1} aria-label="Card values file"
          // When a file is chosen, clear the error and pass it to the page, then keep any error returned.
          onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ''; if (f) { setOwn(null); onChoose(f).then((error) => setOwn(error)); } }} />
      </div>
      {/* If a sheet exists, show its summary. */}
      {sheet && (
        // The summary paragraph.
        <p data-card-sheet className="m-0 mt-3 flex flex-wrap items-center gap-3 text-[13px] font-semibold">
          {/* The sheet name and the number of filled rows. */}
          <span>✓ {sheet.name}: {filled} filled row{filled === 1 ? '' : 's'}. Statistics will use it.</span>
          {/* The button that removes the sheet. */}
          <button type="button" onClick={onRemove} className="rounded-full border border-line bg-card px-3 py-1 text-[12px] text-fg">Remove sheet</button>
        </p>
      )}
      {/* If there is an error, show it. */}
      {(own || problem) && <p role="alert" className="m-0 mt-2 text-[13px] font-semibold text-bad">{own || problem}</p>}
    </section>
  );
}
