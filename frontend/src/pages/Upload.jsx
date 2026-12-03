// Upload CSV: the four steps of the design reference, CONNECTED to POST /api/v1/readings/csv. That route SAVES readings, so nothing is sent until the
// person presses the upload button. Where the design differs from the backend, the screens say what the backend does: it has no column matching (the names
// must be right), no check without saving, and it accepts a whole file or nothing. The backend checks every row; this page only shows the first lines.
import { useRef, useState } from 'react';
import Icon from '../components/Icon.jsx';
import CardSheet, { looksLikeCardSheet, takeCardSheet } from '../upload/CardSheet.jsx';
import { rememberFile, rememberedFile } from '../stats/useInputCards.js';
import { uploadFile } from '../lib/api.js';
import { COUNT_EXAMPLE_CSV, COUNT_OPTIONAL, COUNT_REQUIRED, EXAMPLE_CSV, OPTIONAL, REQUIRED, preview } from '../upload/columns.js';

const ROUTES = { measurements: '/api/v1/readings/csv', counts: '/api/v1/defect-records/csv' };
const HEAD_BYTES = 64 * 1024;
const STEPS = ['Choose file', 'Match columns', 'Check results', 'Upload done'];
const BOX = 'upload-box min-w-0 rounded-[18px_8px] border border-line bg-card px-[18px] py-4 shadow-[0_12px_28px_-24px_rgba(44,46,45,.45)]';
const BTN = 'rounded-full border border-solid bg-solid px-5 py-2.5 text-[13px] text-white disabled:opacity-50';
const ALT = 'rounded-full border border-line bg-card px-5 py-2.5 text-[13px] text-fg disabled:opacity-50';
const TH = 'border-b border-line px-2.5 py-2 text-left text-[11.5px] text-mut';
const TD = 'border-b border-line px-2.5 py-2 text-left';
const MONO = 'whitespace-nowrap font-mono text-[12.5px]';

const Heading = ({ children, sub }) => (
  <>
    <h2 className="m-0 mb-1 text-base font-bold">{children}</h2>
    {sub && <p className="m-0 mb-3 text-[13px] leading-normal text-mut">{sub}</p>}
  </>
);

function Table({ label, head, children }) {
  return (
    <div className="overflow-x-auto" tabIndex={0} role="region" aria-label={label}>
      <table className="w-full border-collapse text-[13px]">
        <thead><tr>{head.map((h) => <th key={h} className={TH}>{h}</th>)}</tr></thead>
        <tbody>{children}</tbody>
      </table>
    </div>
  );
}

const Actions = ({ note, children }) => (
  <div className="flex flex-wrap items-center justify-end gap-2.5">
    {note && <p className="m-0 mr-auto text-[13px] text-mut">{note}</p>}
    {children}
  </div>
);

const readStart = (file) => file.slice(0, HEAD_BYTES).text();
const size = (bytes) => (bytes < 1024 ? `${bytes} bytes` : bytes < 1024 * 1024 ? `${(bytes / 1024).toFixed(1)} KB` : `${(bytes / 1048576).toFixed(1)} MB`);
const utc = (iso) => String(iso).replace('T', ' ').replace(/(\.\d+)?Z$/, ' UTC');

/** What a failed upload means for the data. Only an answer the backend gives BEFORE it saves proves that nothing was saved. */
function failure(error) {
  if (error.code === 'DATA_EXISTS') return { kind: 'exists', text: error.detail };
  if (error.status >= 400 && error.status < 500) return { kind: 'refused', text: error.detail };
  return { kind: 'unknown', text: error.detail };
}

export default function Upload({ onUploaded, onSeeStatistics }) {
  const [step, setStep] = useState(1);
  const [kind, setKind] = useState('measurements');
  const [picked, setPicked] = useState(null);            // {file, columns}
  const [problem, setProblem] = useState(null);
  const [over, setOver] = useState(false);
  const [sending, setSending] = useState(false);
  const [failed, setFailed] = useState(null);
  const [specs, setSpecs] = useState({ lsl: '', usl: '' });   // lower and upper specification limit typed for a file without LSL and USL columns
  const [agreed, setAgreed] = useState(false);           // the person agreed to replace stored uploads
  const [result, setResult] = useState(null);
  const [sheet, setSheet] = useState(rememberedFile);    // the card values sheet: remembered by this browser, never sent here
  const picker = useRef(null);
  const busy = useRef(false);

  const counts = kind === 'counts';
  const missing = picked ? [...picked.columns.required.filter((c) => !c.found).map((c) => c.name), ...(picked.columns.needsOne ? ['DEFECTIVES or DEFECTS (at least one)'] : [])] : [];
  const askSpecs = !counts && !!picked && !picked.columns.optional.some((c) => (c.name === 'LSL' || c.name === 'USL') && c.found);
  const specBad = askSpecs && ((specs.lsl !== '' && !Number.isFinite(Number(specs.lsl))) || (specs.usl !== '' && !Number.isFinite(Number(specs.usl))) || (specs.lsl !== '' && specs.usl !== '' && Number(specs.lsl) >= Number(specs.usl)));
  const reachable = result ? 4 : !picked ? 1 : missing.length || !picked.columns.hasData ? 2 : 3;
  const go = (n) => { setStep(n); setProblem(null); window.scrollTo(0, 0); };
  const reset = () => { setPicked(null); setResult(null); setFailed(null); setAgreed(false); go(1); };

  const chooseSheet = async (file) => {
    const out = await takeCardSheet(file);
    if (out.error) return out.error;
    setSheet(out.sheet); setProblem(null);
    return null;
  };
  const removeSheet = () => { rememberFile(null); setSheet(null); };

  const take = async (files) => {
    setOver(false);
    if (!files?.length || sending) return;
    if (files.length > 1) { setProblem('Choose one file at a time.'); return; }
    const file = files[0];
    if (!/\.csv$/i.test(file.name)) { setProblem(`“${file.name}” is not a .csv file.`); return; }
    if (!file.size) { setProblem(`“${file.name}” is empty.`); return; }
    try {
      const start = await readStart(file);
      if (looksLikeCardSheet(start)) {                      // a card values sheet dropped here is taken as one: it is not readings and is not uploaded
        const error = await chooseSheet(file);
        if (error) setProblem(error);
        return;
      }
      const columns = preview(start, kind);
      setPicked({ file, columns }); setResult(null); setFailed(null); setAgreed(false);
      go(2);
    } catch {
      setProblem(`“${file.name}” could not be read.`);
    }
  };

  const send = async (replace) => {
    if (busy.current) return;                            // never two uploads at once
    busy.current = true; setSending(true); setFailed(null);
    try {
      const answer = await uploadFile(ROUTES[kind], picked.file, { query: counts ? {} : { ...(replace ? { replace: true } : {}), ...(askSpecs && specs.lsl !== '' ? { lsl: specs.lsl } : {}), ...(askSpecs && specs.usl !== '' ? { usl: specs.usl } : {}) } });
      setResult(answer.data);
      // limits in the sheet that name no parameter belong to the one parameter of the readings uploaded with it
      if (!counts && sheet && answer.data.parameters?.length === 1) { const kept = { ...sheet, paramId: answer.data.parameters[0].param_id }; rememberFile(kept); setSheet(kept); }
      onUploaded();
      go(4);
    } catch (error) {
      setFailed(failure(error)); setAgreed(false);
    } finally {
      busy.current = false; setSending(false);
    }
  };

  const example = () => {
    const url = URL.createObjectURL(new Blob([counts ? COUNT_EXAMPLE_CSV : EXAMPLE_CSV], { type: 'text/csv' }));
    Object.assign(document.createElement('a'), { href: url, download: counts ? 'ordyn-inspection-counts-example.csv' : 'ordyn-example.csv' }).click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="flex flex-col gap-3.5">
      <ol aria-label="Upload steps" className="m-0 flex list-none flex-wrap gap-2 p-0">
        {STEPS.map((name, i) => (
          <li key={name}>
            <button type="button" onClick={() => go(i + 1)} aria-current={step === i + 1 ? 'step' : undefined} disabled={sending || i + 1 > reachable || (result && i < 3)}
              className={`flex items-center gap-[9px] rounded-full border py-2 pr-4 pl-2 text-[12.5px] disabled:opacity-60 ${step === i + 1 ? 'border-solid bg-solid text-white !opacity-100' : 'border-line bg-card text-mut'}`}>
              <i className={`grid size-6 place-items-center rounded-full font-mono text-[11px] not-italic ${step === i + 1 ? 'bg-orange text-[#2c2e2d]' : 'bg-panel2 text-fg'}`}>{i + 1}</i>{name}
            </button>
          </li>
        ))}
      </ol>

      {step === 1 && (
        <>
          <fieldset className={`${BOX} m-0`}>
            <legend className="sr-only">What is in your file?</legend>
            <Heading sub="Pick one. It decides which columns are needed.">What is in your file?</Heading>
            <div className="grid grid-cols-[repeat(auto-fit,minmax(min(260px,100%),1fr))] gap-3">
              {[['measurements', 'Measurements', 'Numbers you measure, such as temperature, length or weight.'],
                ['counts', 'Defect records', 'Inspection counts, event records and defect classes, all in one file.']].map(([key, name, text]) => (
                <label key={key} className={`grid cursor-pointer grid-cols-[20px_1fr] gap-x-2.5 gap-y-1 rounded-[14px] px-[15px] py-[13px] ${kind === key ? 'border-2 border-solid bg-panel2' : 'border border-line'}`}>
                  <input type="radio" name="kind" value={key} checked={kind === key} onChange={() => { setKind(key); setPicked(null); setResult(null); }} className="row-span-2 mt-0.5 size-[18px] accent-[#c9302a]" />
                  <b className="text-[14.5px]">{name}</b><span className="text-[13px] leading-normal text-mut">{text}</span>
                </label>
              ))}
            </div>
          </fieldset>
          {(
            <div className="grid grid-cols-[minmax(0,1fr)] gap-3.5 min-[981px]:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)]">
              <div data-testid="drop" onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)} onDrop={(e) => { e.preventDefault(); take(e.dataTransfer.files); }}
                className={`flex flex-col items-center justify-center gap-2.5 rounded-[18px_8px] border-2 border-dashed border-orange px-[18px] py-[34px] text-center ${over ? 'bg-panel2' : 'bg-card'}`}>
                <Icon name="upload" className="size-[46px] text-brand" />
                <strong className="font-display text-lg">Drag your CSV file here</strong><small className="text-[12.5px] text-mut">or</small>
                <button type="button" className={BTN} onClick={() => picker.current.click()}>Choose file</button>
                <input ref={picker} type="file" accept=".csv,text/csv" className="sr-only" tabIndex={-1} aria-label="CSV file" onChange={(e) => { take(e.target.files); e.target.value = ''; }} />
                <small className="text-[12.5px] text-mut">Only .csv files. The first line should have the column names. Choosing a file does not upload it.</small>
                {problem && <p role="alert" className="m-0 text-[13px] font-semibold text-bad">{problem}</p>}
              </div>
              <div className={BOX}>
                <Heading sub={counts ? 'For inspection counts' : 'For measurements'}>Columns your file needs</Heading>
                {counts && <p className="m-0 mb-2 text-[12.5px] text-mut">Every row says what it is in RECORD_TYPE and fills only the columns of its kind. A cell you leave blank stays blank: nothing is filled in for you. Upload the inspections and the defect counts together: the counts attach to the inspections at the same time.</p>}
                <Table label={counts ? 'Columns a defect records file needs' : 'Columns a measurement file needs'} head={['Column name', 'What it means']}>
                  {(counts ? [...COUNT_REQUIRED, ...COUNT_OPTIONAL] : [...REQUIRED, ...OPTIONAL]).map(([name, meaning]) => <tr key={name}><td className={`${TD} ${MONO}`}>{name}</td><td className={TD}>{meaning}</td></tr>)}
                </Table>
                <div className="mt-3 flex justify-end"><button type="button" className={ALT} onClick={example}>Download example file</button></div>
              </div>
            </div>
          )}
        </>
      )}

      {(step === 1 || step === 3) && kind === 'measurements' && <CardSheet sheet={sheet} onChoose={chooseSheet} onRemove={removeSheet} />}
      {step === 1 && sheet && <Actions note="The card values sheet is ready. To use it with readings already stored, go straight to Statistics."><button type="button" className={BTN} onClick={onSeeStatistics}>See statistics</button></Actions>}

      {step === 2 && picked && (
        <>
          <div className={`${BOX} flex flex-wrap items-center gap-3`}>
            <span className="grid size-11 place-items-center rounded-xl bg-solid font-mono text-[11px] font-bold text-white">CSV</span>
            <div className="min-w-0"><b className="block text-[14.5px] [overflow-wrap:anywhere]">{picked.file.name}</b><small className="text-[12.5px] text-mut">{size(picked.file.size)}</small></div>
            <button type="button" className={`${ALT} ml-auto`} onClick={reset}>Change file</button>
          </div>
          <div className={BOX}>
            <Heading sub="Columns are matched by name (capital letters do not matter). A column cannot be matched by hand: rename it in your file.">Match your columns</Heading>
            <Table label="Column matching" head={['We need', 'First value in your file', 'Status']}>
              {[...picked.columns.required.map((c) => [c, true]), ...picked.columns.optional.map((c) => [c, false])].map(([c, needed]) => (
                <tr key={c.name} data-column={c.name}>
                  <td className={`${TD} ${MONO}`}>{c.name}</td>
                  <td className={`${TD} ${MONO}`}>{c.found ? c.first || '(blank)' : '—'}</td>
                  <td className={TD}>
                    <span className={`text-xs font-bold ${c.found ? 'text-[#2e7d4f]' : needed ? 'text-bad' : 'text-orange-ink'}`}>
                      {c.found ? '✓ Found' : needed ? 'Missing' : 'Not in the file (optional)'}
                    </span>
                  </td>
                </tr>
              ))}
            </Table>
            {!counts && !picked.columns.optional[0].found && <p className="m-0 mt-3 text-[13px] font-semibold text-orange-ink">Without a PRODUCT_ID column these readings cannot be chosen on Statistics.</p>}
            {missing.length > 0 && <p role="alert" className="m-0 mt-3 text-[13px] font-semibold text-bad">Missing column{missing.length > 1 ? 's' : ''}: {missing.join(', ')}. Fix the file and choose it again.</p>}
            {!missing.length && !picked.columns.hasData && <p role="alert" className="m-0 mt-3 text-[13px] font-semibold text-bad">The file has no data rows.</p>}
          </div>
          <Actions><button type="button" className={ALT} onClick={reset}>Back</button><button type="button" className={BTN} disabled={reachable < 3} onClick={() => go(3)}>Check my file</button></Actions>
        </>
      )}

      {step === 3 && picked && (
        <>
          <div className={BOX}>
            <Heading sub="Nothing has been sent yet.">Before you upload</Heading>
            <p className="m-0 mb-2 text-[13.5px] leading-relaxed"><b className="[overflow-wrap:anywhere]">{picked.file.name}</b> ({size(picked.file.size)}) has the needed columns.</p>
            <ul className="m-0 pl-5 text-[13.5px] leading-relaxed">
              <li>The server checks every row when you upload. It cannot check a file without saving it.</li>
              <li>If any row is wrong, <b>nothing is saved</b>, and you see which rows to fix. No row is left out on its own.</li>
              <li>If all rows are right, they are <b>saved in the database</b>. A new machine and tag also becomes a new parameter.</li>
              {counts && <li>Records that already exist are <b>never replaced</b> here: the whole upload is refused. Inspections, events and defect counts are saved together or not at all.</li>}
              <li>Sign-in is not connected, so the upload is recorded without your name.</li>
            </ul>
          </div>
          {askSpecs && (
            <div className={BOX} data-specs>
              <Heading sub="The file has no LSL and USL columns. Type the limits of the measurement here; they are used for every NEW measurement in this file and are what Cpk on Plant health is worked out from. Leave them empty to upload without limits.">Specification limits</Heading>
              <div className="flex flex-wrap gap-4">
                {[['lsl', 'Lower specification limit (LSL)'], ['usl', 'Upper specification limit (USL)']].map(([key, label]) => (
                  <label key={key} className="flex flex-col gap-1 text-[13px]">{label}
                    <input type="number" step="any" value={specs[key]} onChange={(e) => setSpecs({ ...specs, [key]: e.target.value })} className="w-48 rounded-lg border border-line bg-card px-3 py-2 font-mono text-[13px]" />
                  </label>
                ))}
              </div>
              {specBad && <p role="alert" className="m-0 mt-2 text-[13px] font-semibold text-bad">Both limits must be numbers, and the lower limit must be below the upper limit.</p>}
              <p className="m-0 mt-2 text-[12.5px] text-mut">A limit is saved only for a measurement (machine and tag) that is new. A measurement that already exists keeps the limits it has.</p>
            </div>
          )}
          {failed && (
            <div role="alert" className={`${BOX} !border-[#c9302a]`}>
              <h2 className="m-0 mb-1 text-base font-bold text-bad">
                {failed.kind === 'exists' ? (counts ? 'Records of this file are already saved' : 'Readings are already uploaded for this file') : failed.kind === 'refused' ? 'Nothing was saved' : 'We do not know whether the file was saved'}
              </h2>
              <p className="m-0 text-[13.5px] leading-relaxed [overflow-wrap:anywhere]">{failed.text}</p>
              {failed.kind === 'unknown' && <p className="m-0 mt-2 text-[13.5px] font-semibold">Check Statistics for these readings before you upload this file again.</p>}
              {failed.kind === 'exists' && !counts && (
                <>
                  <p className="m-0 mt-2 text-[13.5px] font-semibold">Nothing was saved. Replacing deletes ALL readings uploaded earlier for the machine and tag pairs named above, then saves this file. This cannot be undone here.</p>
                  <label className="mt-2 flex items-start gap-2 text-[13.5px]"><input type="checkbox" checked={agreed} onChange={(e) => setAgreed(e.target.checked)} className="mt-1 size-4 accent-[#c9302a]" />I want to delete those earlier readings and save this file.</label>
                  <button type="button" disabled={!agreed || sending} onClick={() => send(true)} className="mt-3 rounded-full border border-[#c9302a] bg-[#c9302a] px-5 py-2.5 text-[13px] text-white disabled:opacity-50">Delete and replace</button>
                </>
              )}
            </div>
          )}
          <Actions note={sending ? 'Uploading. Keep this page open.' : null}>
            <button type="button" className={ALT} disabled={sending} onClick={reset}>Fix and choose again</button>
            {failed?.kind !== 'exists' && <button type="button" className={BTN} disabled={sending || specBad} onClick={() => send(false)}>{sending ? 'Uploading…' : 'Upload and save'}</button>}
          </Actions>
        </>
      )}

      {step === 4 && result && (
        <div className={`${BOX} !py-[34px] text-center`}>
          <div aria-hidden="true" className="mx-auto mb-3.5 grid size-[66px] place-items-center rounded-full bg-[#2e7d4f] text-[32px] text-white">✓</div>
          <h2 className="m-0 mb-1 text-[22px] font-bold">Your file is uploaded</h2>
          <p className="m-0 mb-4 text-[13px] text-mut [overflow-wrap:anywhere]">{picked.file.name} · {counts ? 'records' : 'readings'} from {utc(result.from)} to {utc(result.to)}</p>
          <div className="mx-auto max-w-[520px] text-left">
            <div className="upload-box rounded-[18px_8px] border border-l-4 border-line border-l-[#2e7d4f] bg-card px-4 py-[13px] text-[13px] text-mut">Rows saved<b className="block font-mono text-[26px] text-fg">{result.rows_loaded}</b></div>
            {counts ? (
              <Table label="Records in the file" head={['What was saved']}>
                {result.items.map((x) => <tr key={x}><td className={`${TD} ${MONO}`}>{x}</td></tr>)}
              </Table>
            ) : (
              <Table label="Parameters in the file" head={['Machine', 'Tag', 'Parameter ID']}>
                {result.parameters.map((x) => <tr key={x.param_id}><td className={`${TD} ${MONO}`}>{x.machine_id}</td><td className={`${TD} ${MONO}`}>{x.tag}</td><td className={`${TD} ${MONO}`}>{x.param_id}</td></tr>)}
              </Table>
            )}
          </div>
          <div className="mt-[18px] flex flex-wrap justify-center gap-2.5">
            <button type="button" className={ALT} onClick={reset}>Upload another file</button>
            {!counts && <button type="button" className={BTN} onClick={onSeeStatistics}>See statistics</button>}
          </div>
        </div>
      )}
    </div>
  );
}
