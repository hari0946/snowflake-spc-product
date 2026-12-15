// What the card values sheet (added on Upload CSV) did in the last "Show results". Statistics asks for nothing here.
// Define InputsSummary, which tells the person what the card values sheet did in the last run.
export default function InputsSummary({ file, summary, onUpload }) {
  // If no sheet has been added...
  if (!file) {
    // ...return a short message.
    return (
      // Draw a small note paragraph.
      <p data-no-sheet className="m-0 flex flex-wrap items-center gap-2 text-[12.5px] text-mut">
        {/* Say that no sheet is added, so cards that need the person's own values stay empty. */}
        <span>No card values sheet is added, so cards that need your own values stay empty.</span>
        {/* If an upload action was given, show a button that takes the person to the Upload CSV page. */}
        {onUpload && <button type="button" onClick={onUpload} className="rounded-full border border-orange bg-card px-3 py-1 text-[12px] font-bold text-orange-ink">Add it on Upload CSV</button>}
      </p>
    );
  }
  // If there is a sheet but no summary yet, show nothing.
  if (!summary) return null;
  // Otherwise return the summary box.
  return (
    // Draw the box and record whether the run is still going.
    <div data-file-summary data-running={summary.running ? 'yes' : 'no'} className="rounded-[14px] border border-line bg-card px-[18px] py-2.5 text-[13px] leading-relaxed">
      {/* Draw the status line. */}
      <p role="status" className="m-0 font-semibold">
        {/* If the run had an error, show the file name and the error. */}
        {summary.error ? `${summary.file}: ${summary.error}`
          // Otherwise, if it is still running, show how many cards are done out of the number asked.
          : summary.running ? `${summary.file}: calculating ${summary.done} of ${summary.asked}…`
            // Otherwise show how many cards were calculated and how many input cards had no values in the sheet.
            : `Card values from ${summary.file}: ${summary.calculated} of ${summary.asked} filled cards calculated · ${summary.blank} input cards have no values in the sheet.`}
      </p>
      {/* If some cards were not calculated or not used... */}
      {summary.problems.length > 0 && (
        // ...open a collapsible section.
        <details>
          {/* Show its title with the number of problems; clicking it opens or closes the list. */}
          <summary className="cursor-pointer text-[12.5px] text-mut">Not calculated or not used ({summary.problems.length})</summary>
          {/* Draw a scrollable list. */}
          <ul className="m-0 mt-1 max-h-[220px] list-none overflow-y-auto p-0">
            {/* Show one list item per problem, with the card name in bold and the explanation. */}
            {summary.problems.map((p, i) => <li key={i} data-file-problem={p.card} className="border-t border-line py-1"><b>{p.card}</b> — {p.text}</li>)}
          </ul>
        </details>
      )}
    </div>
  );
}
