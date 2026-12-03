// What the card values sheet (added on Upload CSV) did in the last "Show results". Statistics asks for nothing here.
export default function InputsSummary({ file, summary, onUpload }) {
  if (!file) {
    return (
      <p data-no-sheet className="m-0 flex flex-wrap items-center gap-2 text-[12.5px] text-mut">
        <span>No card values sheet is added, so cards that need your own values stay empty.</span>
        {onUpload && <button type="button" onClick={onUpload} className="rounded-full border border-orange bg-card px-3 py-1 text-[12px] font-bold text-orange-ink">Add it on Upload CSV</button>}
      </p>
    );
  }
  if (!summary) return null;
  return (
    <div data-file-summary data-running={summary.running ? 'yes' : 'no'} className="rounded-[14px] border border-line bg-card px-[18px] py-2.5 text-[13px] leading-relaxed">
      <p role="status" className="m-0 font-semibold">
        {summary.error ? `${summary.file}: ${summary.error}`
          : summary.running ? `${summary.file}: calculating ${summary.done} of ${summary.asked}…`
            : `Card values from ${summary.file}: ${summary.calculated} of ${summary.asked} filled cards calculated · ${summary.blank} input cards have no values in the sheet.`}
      </p>
      {summary.problems.length > 0 && (
        <details>
          <summary className="cursor-pointer text-[12.5px] text-mut">Not calculated or not used ({summary.problems.length})</summary>
          <ul className="m-0 mt-1 max-h-[220px] list-none overflow-y-auto p-0">
            {summary.problems.map((p, i) => <li key={i} data-file-problem={p.card} className="border-t border-line py-1"><b>{p.card}</b> — {p.text}</li>)}
          </ul>
        </details>
      )}
    </div>
  );
}
