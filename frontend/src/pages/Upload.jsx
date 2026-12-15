// Upload CSV: the four steps of the design reference, CONNECTED to POST /api/v1/readings/csv. That route SAVES readings, so nothing is sent until the
// person presses the upload button. Where the design differs from the backend, the screens say what the backend does: it has no column matching (the names
// must be right), no check without saving, and it accepts a whole file or nothing. The backend checks every row; this page only shows the first lines.
// Bring in the React tools for references and state.
import { useRef, useState } from 'react';
// Bring in the icon component.
import Icon from '../components/Icon.jsx';
// Bring in the card values sheet box and its two helpers.
import CardSheet, { looksLikeCardSheet, takeCardSheet } from '../upload/CardSheet.jsx';
// Bring in the helpers that remember the card values sheet.
import { rememberFile, rememberedFile } from '../stats/useInputCards.js';
// Bring in the helper that sends a file to the backend.
import { uploadFile } from '../lib/api.js';
// Bring in the column lists, the example files and the helper that previews a file.
import { COUNT_EXAMPLE_CSV, COUNT_OPTIONAL, COUNT_REQUIRED, EXAMPLE_CSV, OPTIONAL, REQUIRED, preview } from '../upload/columns.js';

// The backend address for each kind of file: measurements or defect records.
const ROUTES = { measurements: '/api/v1/readings/csv', counts: '/api/v1/defect-records/csv' };
// How many bytes of the start of the file are read to look at its columns (64 KB).
const HEAD_BYTES = 64 * 1024;
// The names of the four steps shown at the top.
const STEPS = ['Choose file', 'Match columns', 'Check results', 'Upload done'];
// The look of the white boxes.
const BOX = 'upload-box min-w-0 rounded-[18px_8px] border border-line bg-card px-[18px] py-4 shadow-[0_12px_28px_-24px_rgba(44,46,45,.45)]';
// The look of the dark buttons.
const BTN = 'rounded-full border border-solid bg-solid px-5 py-2.5 text-[13px] text-white disabled:opacity-50';
// The look of the light buttons.
const ALT = 'rounded-full border border-line bg-card px-5 py-2.5 text-[13px] text-fg disabled:opacity-50';
// The look of table header cells.
const TH = 'border-b border-line px-2.5 py-2 text-left text-[11.5px] text-mut';
// The look of table cells.
const TD = 'border-b border-line px-2.5 py-2 text-left';
// The look of the code-like text.
const MONO = 'whitespace-nowrap font-mono text-[12.5px]';

// Start a small component for a heading with a small text below.
const Heading = ({ children, sub }) => (
  // Start a group without an extra wrapper.
  <>
    {/* The heading text. */}
    <h2 className="m-0 mb-1 text-base font-bold">{children}</h2>
    {/* The small text, shown only when given. */}
    {sub && <p className="m-0 mb-3 text-[13px] leading-normal text-mut">{sub}</p>}
  </>
);

// Start a small component that draws a table.
function Table({ label, head, children }) {
  // Return the table.
  return (
    // The box that can be scrolled sideways and focused with the keyboard.
    <div className="overflow-x-auto" tabIndex={0} role="region" aria-label={label}>
      {/* The table itself. */}
      <table className="w-full border-collapse text-[13px]">
        {/* The header row with one cell for each head name. */}
        <thead><tr>{head.map((h) => <th key={h} className={TH}>{h}</th>)}</tr></thead>
        {/* The body that holds the rows given to it. */}
        <tbody>{children}</tbody>
      </table>
    </div>
  );
}

// Start a small component that shows a row of buttons with an optional note.
const Actions = ({ note, children }) => (
  // The row holding the note and buttons.
  <div className="flex flex-wrap items-center justify-end gap-2.5">
    {/* Show the note, if there is one. */}
    {note && <p className="m-0 mr-auto text-[13px] text-mut">{note}</p>}
    {/* Show the buttons. */}
    {children}
  </div>
);

// Helper that reads only the start of a file as text.
const readStart = (file) => file.slice(0, HEAD_BYTES).text();
// Helper that writes a file size in bytes, KB or MB.
const size = (bytes) => (bytes < 1024 ? `${bytes} bytes` : bytes < 1024 * 1024 ? `${(bytes / 1024).toFixed(1)} KB` : `${(bytes / 1048576).toFixed(1)} MB`);
// Helper that writes a time as plain text.
const utc = (iso) => String(iso).replace('T', ' ').replace(/(\.\d+)?Z$/, ' UTC');

/** What a failed upload means for the data. Only an answer the backend gives BEFORE it saves proves that nothing was saved. */
// Start the function that turns an upload error into a message type.
function failure(error) {
  // If the data already exists, say so.
  if (error.code === 'DATA_EXISTS') return { kind: 'exists', text: error.detail };
  // If the backend refused the file (a 4xx error), say that nothing was saved.
  if (error.status >= 400 && error.status < 500) return { kind: 'refused', text: error.detail };
  // Otherwise it is an unknown problem.
  return { kind: 'unknown', text: error.detail };
}

// Export Upload, the page that uploads a CSV file.
export default function Upload({ onUploaded, onSeeStatistics }) {
  // Remember which step is shown.
  const [step, setStep] = useState(1);
  // Remember the kind of file chosen.
  const [kind, setKind] = useState('measurements');
  // Remember the picked file and its columns.
  const [picked, setPicked] = useState(null);            // {file, columns}
  // Remember the message about a problem with the chosen file.
  const [problem, setProblem] = useState(null);
  // Remember whether a file is being dragged over the box.
  const [over, setOver] = useState(false);
  // Remember whether the file is being sent.
  const [sending, setSending] = useState(false);
  // Remember a failed upload.
  const [failed, setFailed] = useState(null);
  // Remember the lower and upper limits typed for a file without such columns.
  const [specs, setSpecs] = useState({ lsl: '', usl: '' });   // lower and upper specification limit typed for a file without LSL and USL columns
  // Remember whether the person agreed to replace earlier uploads.
  const [agreed, setAgreed] = useState(false);           // the person agreed to replace stored uploads
  // Remember the answer of a finished upload.
  const [result, setResult] = useState(null);
  // Remember the card values sheet, which is kept by this browser and never sent here.
  const [sheet, setSheet] = useState(rememberedFile);    // the card values sheet: remembered by this browser, never sent here
  // A reference to the hidden file chooser.
  const picker = useRef(null);
  // A reference that stops two uploads at the same time.
  const busy = useRef(false);

  // Check whether the file holds counts.
  const counts = kind === 'counts';
  // List the columns the file lacks.
  const missing = picked ? [...picked.columns.required.filter((c) => !c.found).map((c) => c.name), ...(picked.columns.needsOne ? ['DEFECTIVES or DEFECTS (at least one)'] : [])] : [];
  // Decide whether to ask for limits (when the file has no LSL or USL column).
  const askSpecs = !counts && !!picked && !picked.columns.optional.some((c) => (c.name === 'LSL' || c.name === 'USL') && c.found);
  // Check whether the typed limits are wrong.
  const specBad = askSpecs && ((specs.lsl !== '' && !Number.isFinite(Number(specs.lsl))) || (specs.usl !== '' && !Number.isFinite(Number(specs.usl))) || (specs.lsl !== '' && specs.usl !== '' && Number(specs.lsl) >= Number(specs.usl)));
  // Work out how far the person may go in the steps.
  const reachable = result ? 4 : !picked ? 1 : missing.length || !picked.columns.hasData ? 2 : 3;
  // Helper that goes to a step, clears the problem and scrolls to the top.
  const go = (n) => { setStep(n); setProblem(null); window.scrollTo(0, 0); };
  // Helper that clears everything and goes back to step 1.
  const reset = () => { setPicked(null); setResult(null); setFailed(null); setAgreed(false); go(1); };

  // Start the helper that takes a card values sheet.
  const chooseSheet = async (file) => {
    // Read the sheet.
    const out = await takeCardSheet(file);
    // If there is an error, return it.
    if (out.error) return out.error;
    // Keep the sheet and clear the problem.
    setSheet(out.sheet); setProblem(null);
    // Return no error.
    return null;
  };
  // Helper that forgets the card values sheet.
  const removeSheet = () => { rememberFile(null); setSheet(null); };

  // Start the helper that takes the chosen files.
  const take = async (files) => {
    // Stop showing the drag highlight.
    setOver(false);
    // If there are no files, or an upload is running, do nothing.
    if (!files?.length || sending) return;
    // If more than one file was given, show a message and stop.
    if (files.length > 1) { setProblem('Choose one file at a time.'); return; }
    // Take the one file.
    const file = files[0];
    // If it is not a .csv file, show a message and stop.
    if (!/\.csv$/i.test(file.name)) { setProblem(`“${file.name}” is not a .csv file.`); return; }
    // If it is empty, show a message and stop.
    if (!file.size) { setProblem(`“${file.name}” is empty.`); return; }
    // Try to read the file.
    try {
      // Read the start of the file.
      const start = await readStart(file);
      // If it looks like a card values sheet, handle it as one.
      if (looksLikeCardSheet(start)) {                      // a card values sheet dropped here is taken as one: it is not readings and is not uploaded
        // Take the sheet.
        const error = await chooseSheet(file);
        // If there was an error, show it.
        if (error) setProblem(error);
        // Stop here, because the sheet is not uploaded.
        return;
      }
      // Look at the columns of the file.
      const columns = preview(start, kind);
      // Keep the file and its columns, and clear old results.
      setPicked({ file, columns }); setResult(null); setFailed(null); setAgreed(false);
      // Go to step 2.
      go(2);
    // If the file could not be read, handle it.
    } catch {
      // Show a message that the file could not be read.
      setProblem(`“${file.name}” could not be read.`);
    }
  };

  // Start the helper that uploads the file.
  const send = async (replace) => {
    // If an upload is already running, do nothing.
    if (busy.current) return;                            // never two uploads at once
    // Mark the upload as running and clear old failures.
    busy.current = true; setSending(true); setFailed(null);
    // Try to upload.
    try {
      // Send the file to the backend, with the replace choice and the typed limits if needed.
      const answer = await uploadFile(ROUTES[kind], picked.file, { query: counts ? {} : { ...(replace ? { replace: true } : {}), ...(askSpecs && specs.lsl !== '' ? { lsl: specs.lsl } : {}), ...(askSpecs && specs.usl !== '' ? { usl: specs.usl } : {}) } });
      // Keep the answer.
      setResult(answer.data);
      // limits in the sheet that name no parameter belong to the one parameter of the readings uploaded with it
      // If the card values sheet exists and the file has one parameter, remember which parameter the sheet belongs to.
      if (!counts && sheet && answer.data.parameters?.length === 1) { const kept = { ...sheet, paramId: answer.data.parameters[0].param_id }; rememberFile(kept); setSheet(kept); }
      // Tell the page that new readings were uploaded.
      onUploaded();
      // Go to step 4.
      go(4);
    // If the upload failed, handle it.
    } catch (error) {
      // Keep the failure and clear the agreement.
      setFailed(failure(error)); setAgreed(false);
    // Whatever happened, do this at the end.
    } finally {
      // Mark the upload as finished.
      busy.current = false; setSending(false);
    }
  };

  // Start the helper that downloads an example file.
  const example = () => {
    // Make a temporary link to the example CSV text.
    const url = URL.createObjectURL(new Blob([counts ? COUNT_EXAMPLE_CSV : EXAMPLE_CSV], { type: 'text/csv' }));
    // Create a hidden link, set its file name and click it to start the download.
    Object.assign(document.createElement('a'), { href: url, download: counts ? 'ordyn-inspection-counts-example.csv' : 'ordyn-example.csv' }).click();
    // Free the temporary link.
    URL.revokeObjectURL(url);
  };

  // Return the page.
  return (
    // The outer box.
    <div className="flex flex-col gap-3.5">
      {/* The list of the four steps. */}
      <ol aria-label="Upload steps" className="m-0 flex list-none flex-wrap gap-2 p-0">
        {/* Go through the steps. */}
        {STEPS.map((name, i) => (
          // One list item for each step.
          <li key={name}>
            {/* The button that goes to the step, switched off when it cannot be reached. */}
            <button type="button" onClick={() => go(i + 1)} aria-current={step === i + 1 ? 'step' : undefined} disabled={sending || i + 1 > reachable || (result && i < 3)}
              // The look of the button, which is different for the current step.
              className={`flex items-center gap-[9px] rounded-full border py-2 pr-4 pl-2 text-[12.5px] disabled:opacity-60 ${step === i + 1 ? 'border-solid bg-solid text-white !opacity-100' : 'border-line bg-card text-mut'}`}>
              {/* The number of the step and its name. */}
              <i className={`grid size-6 place-items-center rounded-full font-mono text-[11px] not-italic ${step === i + 1 ? 'bg-orange text-[#2c2e2d]' : 'bg-panel2 text-fg'}`}>{i + 1}</i>{name}
            </button>
          </li>
        ))}
      </ol>

      {/* If step 1 is shown, show the file choice. */}
      {step === 1 && (
        // Start a group without an extra wrapper.
        <>
          {/* The box for the choice of file type. */}
          <fieldset className={`${BOX} m-0`}>
            {/* The heading for screen readers. */}
            <legend className="sr-only">What is in your file?</legend>
            {/* The visible heading. */}
            <Heading sub="Pick one. It decides which columns are needed.">What is in your file?</Heading>
            {/* The grid of the two choices. */}
            <div className="grid grid-cols-[repeat(auto-fit,minmax(min(260px,100%),1fr))] gap-3">
              {/* The choice of measurements. */}
              {[['measurements', 'Measurements', 'Numbers you measure, such as temperature, length or weight.'],
                // The choice of defect records, then go through the choices.
                ['counts', 'Defect records', 'Inspection counts, event records and defect classes, all in one file.']].map(([key, name, text]) => (
                // The label of one choice.
                <label key={key} className={`grid cursor-pointer grid-cols-[20px_1fr] gap-x-2.5 gap-y-1 rounded-[14px] px-[15px] py-[13px] ${kind === key ? 'border-2 border-solid bg-panel2' : 'border border-line'}`}>
                  {/* The radio button that selects the file type and clears the picked file. */}
                  <input type="radio" name="kind" value={key} checked={kind === key} onChange={() => { setKind(key); setPicked(null); setResult(null); }} className="row-span-2 mt-0.5 size-[18px] accent-[#c9302a]" />
                  {/* The name and the explanation of the choice. */}
                  <b className="text-[14.5px]">{name}</b><span className="text-[13px] leading-normal text-mut">{text}</span>
                </label>
              ))}
            </div>
          </fieldset>
          {/* Start the area that holds the drop box and the columns table. */}
          {(
            // The grid holding the two boxes.
            <div className="grid grid-cols-[minmax(0,1fr)] gap-3.5 min-[981px]:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)]">
              {/* The drop box that takes a dragged file. */}
              <div data-testid="drop" onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)} onDrop={(e) => { e.preventDefault(); take(e.dataTransfer.files); }}
                // The look of the drop box, changing while a file is dragged over.
                className={`flex flex-col items-center justify-center gap-2.5 rounded-[18px_8px] border-2 border-dashed border-orange px-[18px] py-[34px] text-center ${over ? 'bg-panel2' : 'bg-card'}`}>
                {/* The upload icon. */}
                <Icon name="upload" className="size-[46px] text-brand" />
                {/* The text "Drag your CSV file here". */}
                <strong className="font-display text-lg">Drag your CSV file here</strong><small className="text-[12.5px] text-mut">or</small>
                {/* The button that opens the file chooser. */}
                <button type="button" className={BTN} onClick={() => picker.current.click()}>Choose file</button>
                {/* The hidden file chooser. */}
                <input ref={picker} type="file" accept=".csv,text/csv" className="sr-only" tabIndex={-1} aria-label="CSV file" onChange={(e) => { take(e.target.files); e.target.value = ''; }} />
                {/* A note that only .csv files are accepted and that choosing does not upload. */}
                <small className="text-[12.5px] text-mut">Only .csv files. The first line should have the column names. Choosing a file does not upload it.</small>
                {/* If there is a problem, show it. */}
                {problem && <p role="alert" className="m-0 text-[13px] font-semibold text-bad">{problem}</p>}
              </div>
              {/* The box that lists the columns the file needs. */}
              <div className={BOX}>
                {/* The heading of the box. */}
                <Heading sub={counts ? 'For inspection counts' : 'For measurements'}>Columns your file needs</Heading>
                {/* For defect records, a note about blank cells. */}
                {counts && <p className="m-0 mb-2 text-[12.5px] text-mut">Every row says what it is in RECORD_TYPE and fills only the columns of its kind. A cell you leave blank stays blank: nothing is filled in for you. Upload the inspections and the defect counts together: the counts attach to the inspections at the same time.</p>}
                {/* The table of columns and their meaning. */}
                <Table label={counts ? 'Columns a defect records file needs' : 'Columns a measurement file needs'} head={['Column name', 'What it means']}>
                  {/* One row for each column. */}
                  {(counts ? [...COUNT_REQUIRED, ...COUNT_OPTIONAL] : [...REQUIRED, ...OPTIONAL]).map(([name, meaning]) => <tr key={name}><td className={`${TD} ${MONO}`}>{name}</td><td className={TD}>{meaning}</td></tr>)}
                </Table>
                {/* The button that downloads the example file. */}
                <div className="mt-3 flex justify-end"><button type="button" className={ALT} onClick={example}>Download example file</button></div>
              </div>
            </div>
          )}
        </>
      )}

      {/* In steps 1 and 3, show the card values sheet box for measurements. */}
      {(step === 1 || step === 3) && kind === 'measurements' && <CardSheet sheet={sheet} onChoose={chooseSheet} onRemove={removeSheet} />}
      {/* In step 1, show a note and a button to go to Statistics when a sheet exists. */}
      {step === 1 && sheet && <Actions note="The card values sheet is ready. To use it with readings already stored, go straight to Statistics."><button type="button" className={BTN} onClick={onSeeStatistics}>See statistics</button></Actions>}

      {/* If step 2 is shown, show the column matching. */}
      {step === 2 && picked && (
        // Start a group without an extra wrapper.
        <>
          {/* The box showing the chosen file. */}
          <div className={`${BOX} flex flex-wrap items-center gap-3`}>
            {/* The "CSV" badge. */}
            <span className="grid size-11 place-items-center rounded-xl bg-solid font-mono text-[11px] font-bold text-white">CSV</span>
            {/* The file name and size. */}
            <div className="min-w-0"><b className="block text-[14.5px] [overflow-wrap:anywhere]">{picked.file.name}</b><small className="text-[12.5px] text-mut">{size(picked.file.size)}</small></div>
            {/* The button that goes back to choose another file. */}
            <button type="button" className={`${ALT} ml-auto`} onClick={reset}>Change file</button>
          </div>
          {/* The box for the column matching. */}
          <div className={BOX}>
            {/* The heading of the box. */}
            <Heading sub="Columns are matched by name (capital letters do not matter). A column cannot be matched by hand: rename it in your file.">Match your columns</Heading>
            {/* The table of needed columns. */}
            <Table label="Column matching" head={['We need', 'First value in your file', 'Status']}>
              {/* Go through the required and the optional columns. */}
              {[...picked.columns.required.map((c) => [c, true]), ...picked.columns.optional.map((c) => [c, false])].map(([c, needed]) => (
                // One row for the column.
                <tr key={c.name} data-column={c.name}>
                  {/* The name of the column. */}
                  <td className={`${TD} ${MONO}`}>{c.name}</td>
                  {/* The first value found in the file, or a dash. */}
                  <td className={`${TD} ${MONO}`}>{c.found ? c.first || '(blank)' : '—'}</td>
                  {/* The status cell. */}
                  <td className={TD}>
                    {/* The status text, in a colour that depends on the status. */}
                    <span className={`text-xs font-bold ${c.found ? 'text-[#2e7d4f]' : needed ? 'text-bad' : 'text-orange-ink'}`}>
                      {/* Say found, missing or not in the file. */}
                      {c.found ? '✓ Found' : needed ? 'Missing' : 'Not in the file (optional)'}
                    </span>
                  </td>
                </tr>
              ))}
            </Table>
            {/* If there is no PRODUCT_ID column, warn that readings cannot be chosen on Statistics. */}
            {!counts && !picked.columns.optional[0].found && <p className="m-0 mt-3 text-[13px] font-semibold text-orange-ink">Without a PRODUCT_ID column these readings cannot be chosen on Statistics.</p>}
            {/* If columns are missing, list them. */}
            {missing.length > 0 && <p role="alert" className="m-0 mt-3 text-[13px] font-semibold text-bad">Missing column{missing.length > 1 ? 's' : ''}: {missing.join(', ')}. Fix the file and choose it again.</p>}
            {/* If the file has no data rows, say so. */}
            {!missing.length && !picked.columns.hasData && <p role="alert" className="m-0 mt-3 text-[13px] font-semibold text-bad">The file has no data rows.</p>}
          </div>
          {/* The buttons for step 2: go back, or check the file. */}
          <Actions><button type="button" className={ALT} onClick={reset}>Back</button><button type="button" className={BTN} disabled={reachable < 3} onClick={() => go(3)}>Check my file</button></Actions>
        </>
      )}

      {/* If step 3 is shown, show the check before the upload. */}
      {step === 3 && picked && (
        // Start a group without an extra wrapper.
        <>
          {/* The box about what happens next. */}
          <div className={BOX}>
            {/* The heading, saying nothing has been sent yet. */}
            <Heading sub="Nothing has been sent yet.">Before you upload</Heading>
            {/* The file name and size. */}
            <p className="m-0 mb-2 text-[13.5px] leading-relaxed"><b className="[overflow-wrap:anywhere]">{picked.file.name}</b> ({size(picked.file.size)}) has the needed columns.</p>
            {/* The list of what will happen. */}
            <ul className="m-0 pl-5 text-[13.5px] leading-relaxed">
              {/* The server checks every row when the file is uploaded. */}
              <li>The server checks every row when you upload. It cannot check a file without saving it.</li>
              {/* If any row is wrong, nothing is saved. */}
              <li>If any row is wrong, <b>nothing is saved</b>, and you see which rows to fix. No row is left out on its own.</li>
              {/* If all rows are right, they are saved in the database. */}
              <li>If all rows are right, they are <b>saved in the database</b>. A new machine and tag also becomes a new parameter.</li>
              {/* For defect records, say that existing records are never replaced. */}
              {counts && <li>Records that already exist are <b>never replaced</b> here: the whole upload is refused. Inspections, events and defect counts are saved together or not at all.</li>}
              {/* Say that the upload is recorded without a name, since sign-in is not connected. */}
              <li>Sign-in is not connected, so the upload is recorded without your name.</li>
            </ul>
          </div>
          {/* If limits are needed, show their box. */}
          {askSpecs && (
            // The box for limits.
            <div className={BOX} data-specs>
              {/* The heading that explains the limits. */}
              <Heading sub="The file has no LSL and USL columns. Type the limits of the measurement here; they are used for every NEW measurement in this file and are what Cpk on Plant health is worked out from. Leave them empty to upload without limits.">Specification limits</Heading>
              {/* The row holding the two limit boxes. */}
              <div className="flex flex-wrap gap-4">
                {/* Go through the lower and upper limit. */}
                {[['lsl', 'Lower specification limit (LSL)'], ['usl', 'Upper specification limit (USL)']].map(([key, label]) => (
                  // The label of one limit.
                  <label key={key} className="flex flex-col gap-1 text-[13px]">{label}
                    {/* The number input of one limit. */}
                    <input type="number" step="any" value={specs[key]} onChange={(e) => setSpecs({ ...specs, [key]: e.target.value })} className="w-48 rounded-lg border border-line bg-card px-3 py-2 font-mono text-[13px]" />
                  </label>
                ))}
              </div>
              {/* If the limits are wrong, show a message. */}
              {specBad && <p role="alert" className="m-0 mt-2 text-[13px] font-semibold text-bad">Both limits must be numbers, and the lower limit must be below the upper limit.</p>}
              {/* A note that limits are saved only for a new measurement. */}
              <p className="m-0 mt-2 text-[12.5px] text-mut">A limit is saved only for a measurement (machine and tag) that is new. A measurement that already exists keeps the limits it has.</p>
            </div>
          )}
          {/* If the upload failed, show a red box. */}
          {failed && (
            // The red box.
            <div role="alert" className={`${BOX} !border-[#c9302a]`}>
              {/* The title of the failure. */}
              <h2 className="m-0 mb-1 text-base font-bold text-bad">
                {/* The text depends on the kind of failure. */}
                {failed.kind === 'exists' ? (counts ? 'Records of this file are already saved' : 'Readings are already uploaded for this file') : failed.kind === 'refused' ? 'Nothing was saved' : 'We do not know whether the file was saved'}
              </h2>
              {/* The details given by the backend. */}
              <p className="m-0 text-[13.5px] leading-relaxed [overflow-wrap:anywhere]">{failed.text}</p>
              {/* If the failure is unknown, tell the person to check Statistics before uploading again. */}
              {failed.kind === 'unknown' && <p className="m-0 mt-2 text-[13.5px] font-semibold">Check Statistics for these readings before you upload this file again.</p>}
              {/* If the data already exists, show the replace choice. */}
              {failed.kind === 'exists' && !counts && (
                // Start a group without an extra wrapper.
                <>
                  {/* A warning that replacing deletes all earlier readings of the machine and tag pairs. */}
                  <p className="m-0 mt-2 text-[13.5px] font-semibold">Nothing was saved. Replacing deletes ALL readings uploaded earlier for the machine and tag pairs named above, then saves this file. This cannot be undone here.</p>
                  {/* The tick box with which the person agrees to replace. */}
                  <label className="mt-2 flex items-start gap-2 text-[13.5px]"><input type="checkbox" checked={agreed} onChange={(e) => setAgreed(e.target.checked)} className="mt-1 size-4 accent-[#c9302a]" />I want to delete those earlier readings and save this file.</label>
                  {/* The button that uploads again with replacement, switched off until the person agrees. */}
                  <button type="button" disabled={!agreed || sending} onClick={() => send(true)} className="mt-3 rounded-full border border-[#c9302a] bg-[#c9302a] px-5 py-2.5 text-[13px] text-white disabled:opacity-50">Delete and replace</button>
                </>
              )}
            </div>
          )}
          {/* The buttons of step 3, with a note while uploading. */}
          <Actions note={sending ? 'Uploading. Keep this page open.' : null}>
            {/* The button that goes back to fix the file. */}
            <button type="button" className={ALT} disabled={sending} onClick={reset}>Fix and choose again</button>
            {/* The "Upload and save" button, hidden when the data already exists. */}
            {failed?.kind !== 'exists' && <button type="button" className={BTN} disabled={sending || specBad} onClick={() => send(false)}>{sending ? 'Uploading…' : 'Upload and save'}</button>}
          </Actions>
        </>
      )}

      {/* If step 4 is shown, show the finished upload. */}
      {step === 4 && result && (
        // The box with the result.
        <div className={`${BOX} !py-[34px] text-center`}>
          {/* The green tick. */}
          <div aria-hidden="true" className="mx-auto mb-3.5 grid size-[66px] place-items-center rounded-full bg-[#2e7d4f] text-[32px] text-white">✓</div>
          {/* The heading "Your file is uploaded". */}
          <h2 className="m-0 mb-1 text-[22px] font-bold">Your file is uploaded</h2>
          {/* The file name, the kind and the period it covers. */}
          <p className="m-0 mb-4 text-[13px] text-mut [overflow-wrap:anywhere]">{picked.file.name} · {counts ? 'records' : 'readings'} from {utc(result.from)} to {utc(result.to)}</p>
          {/* The box with the details. */}
          <div className="mx-auto max-w-[520px] text-left">
            {/* The number of rows saved. */}
            <div className="upload-box rounded-[18px_8px] border border-l-4 border-line border-l-[#2e7d4f] bg-card px-4 py-[13px] text-[13px] text-mut">Rows saved<b className="block font-mono text-[26px] text-fg">{result.rows_loaded}</b></div>
            {/* For defect records, show what was saved. */}
            {counts ? (
              // The table of what was saved.
              <Table label="Records in the file" head={['What was saved']}>
                {/* One row for each saved item. */}
                {result.items.map((x) => <tr key={x}><td className={`${TD} ${MONO}`}>{x}</td></tr>)}
              </Table>
            // Otherwise show the parameters of the file.
            ) : (
              // The table of machines, tags and parameter ids.
              <Table label="Parameters in the file" head={['Machine', 'Tag', 'Parameter ID']}>
                {/* One row for each parameter. */}
                {result.parameters.map((x) => <tr key={x.param_id}><td className={`${TD} ${MONO}`}>{x.machine_id}</td><td className={`${TD} ${MONO}`}>{x.tag}</td><td className={`${TD} ${MONO}`}>{x.param_id}</td></tr>)}
              </Table>
            )}
          </div>
          {/* The row of buttons. */}
          <div className="mt-[18px] flex flex-wrap justify-center gap-2.5">
            {/* The button that starts another upload. */}
            <button type="button" className={ALT} onClick={reset}>Upload another file</button>
            {/* For measurements, the button that opens the statistics. */}
            {!counts && <button type="button" className={BTN} onClick={onSeeStatistics}>See statistics</button>}
          </div>
        </div>
      )}
    </div>
  );
}
