// A list of chart cards, grouped, with a detail view for one of them: the design reference's Charts page (its Warnings page is built the same way).
// Bring in the React tools for callbacks, effects, remembered values and references.
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
// Bring in the Draw component that draws the charts.
import Draw from './Draw.jsx';
// Bring in the boundary that stops a drawing error from breaking the page.
import DrawBoundary from './DrawBoundary.jsx';
// Bring in helpers that describe points, numbers and statuses as text.
import { describe, num, status, tiles, when } from './words.js';

// The look of the white boxes.
const BOX = 'chart-box mb-3 min-w-0 rounded-2xl border border-line bg-card px-4 py-3.5';
// The look of the round buttons.
const PILL = 'rounded-full border px-3.5 py-2 text-[12.5px] disabled:opacity-40';

// Start the key component that explains what the marks and lines mean.
function Key({ warnings }) {
  // The look shared by every key item.
  const row = 'inline-flex items-center gap-1.5';
  // Return the key.
  return (
    // The row that holds all key items.
    <div className="flex flex-wrap items-center gap-x-[18px] gap-y-1.5 text-xs text-mut" role="group" aria-label="Chart key">
      {/* Key item for the readings line. */}
      <span className={row}><i className="inline-block w-5 border-t-2 border-fg" />Your readings</span>
      {/* Key item for the centre line. */}
      <span className={row}><i className="inline-block w-5 border-t border-[#8a8480]" />Centre</span>
      {/* Key item for the limits. */}
      <span className={row}><i className="inline-block w-5 border-t-2 border-dashed border-orange" />Limits</span>
      {/* For rule charts, add a key item for points that are part of a pattern. */}
      {warnings && <span className={row}><i className="inline-block size-[9px] bg-orange" />Part of the pattern</span>}
      {/* Key item for signals or rule warnings. */}
      <span className={row}><i className="inline-block size-2.5 rotate-45 bg-[#c9302a]" />{warnings ? 'Rule warns here' : 'Signal'}</span>
    </div>
  );
}

// Start the card component that shows one small chart.
function Card({ item, onOpen, cardRef, attribute }) {
  // Check whether the chart has several panels.
  const many = item.panels.length > 1;
  // Return the card.
  return (
    // The card opens when clicked, and can be focused for keyboard users.
    <article ref={cardRef} tabIndex={0} role="button" aria-label={`Open ${item.name}`} {...{ [attribute]: item.num }} onClick={onOpen}
      // It also opens with the Enter key or the space bar.
      onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onOpen(); } }}
      // The look of the card.
      className="chart-card chart-box min-w-0 cursor-pointer rounded-[18px_8px] border border-l-4 border-line border-l-[#c9302a] bg-card px-3.5 pt-[11px] pb-2 shadow-[0_12px_28px_-22px_rgba(44,46,45,.45)] transition-[transform,box-shadow] duration-150 hover:-translate-y-0.5">
      {/* The row with the title and the "Open" link. */}
      <div className="flex items-baseline justify-between gap-2.5">
        {/* The chart name. */}
        <h3 className="m-0 mb-1 text-sm font-semibold leading-[1.35]">{item.name}</h3>
        {/* The "Open" hint for the card. */}
        <span aria-hidden="true" className="whitespace-nowrap text-[11px] font-bold text-orange-ink">Open →</span>
      </div>
      {/* Go through each panel. */}
      {item.panels.map((p, i) => (
        // One box for each panel.
        <div key={i}>
          {/* Show the panel title if it has one. */}
          {p.t && <p className="m-0 mt-[7px] text-[11px] font-semibold text-mut">{p.t}</p>}
          {/* Draw the panel small, inside the error boundary. */}
          <DrawBoundary><Draw panel={p} height={many ? 122 : 200} label={item.name + (p.t ? `, ${p.t}` : '')} /></DrawBoundary>
        </div>
      ))}
    </article>
  );
}

// Start the table component that lists every point.
function Table({ item }) {
  // The look of the header cells.
  const th = 'whitespace-nowrap border-b border-line px-2.5 py-1.5 text-left text-[11.5px] text-mut';
  // The look of the other cells.
  const td = 'whitespace-nowrap border-b border-line px-2.5 py-1.5 text-left';
  // Take the panels of the chart.
  const panels = item.panels;
  // Take the first panel.
  const first = panels[0];
  // If the first panel has point statuses, build the full table for each panel.
  if (first.state) {
    // A connected chart: one table per panel. Panels need not have the same points (a moving range starts at the second one), so rows are never paired.
    // Go through each panel and return its table.
    return panels.map((p, j) => (
      // Start the table of this panel.
      <table key={j} className="mb-3 w-full border-collapse text-[13px] last:mb-0">
        {/* If there are several panels, show the panel name above the table. */}
        {panels.length > 1 && <caption className="py-1 text-left text-xs font-bold">{p.t || 'Plotted value'}</caption>}
        {/* The header row: point, date and time, value and result. */}
        <thead><tr>{['Point', 'Date and time', p.t || 'Value', 'Result'].map((h, k) => <th key={k} className={th}>{h}</th>)}</tr></thead>
        {/* Start the table body. */}
        <tbody>
          {/* Go through each value. */}
          {p.y.map((value, i) => (
            // Mark the row red if the point is a signal.
            <tr key={i} className={p.state[i][1] ? 'chart-bad' : ''}>
              {/* Show the point number and date and time. */}
              <td className={td}>{i + 1}</td><td className={`${td} font-mono`}>{when(p, i)}</td>
              {/* Show the value, or a dash if there is none. */}
              <td className={`${td} font-mono`}>{value === null ? '\u2014' : num(value)}</td>
              {/* Show the result text, in bold red for signals. */}
              <td className={`${td} ${p.state[i][1] ? 'font-bold text-bad' : ''}`}>{p.state[i][0]}</td>
            </tr>
          ))}
        </tbody>
      </table>
    ));
  }
  // If the drawing is a special kind, build its own table.
  if (first.kind) {
    // Return the table.
    return (
      // Start the table.
      <table className="w-full border-collapse text-[13px]">
        {/* Show the header cells. */}
        <thead><tr>{first.table.head.map((h) => <th key={h} className={th}>{h}</th>)}</tr></thead>
        {/* Show each row, marking the bad rows. */}
        <tbody>{first.table.rows.map((row, i) => <tr key={i} className={first.table.bad.includes(i) ? 'chart-bad' : ''}>{row.map((x, j) => <td key={j} className={`${td} font-mono`}>{x}</td>)}</tr>)}</tbody>
      </table>
    );
  }
  // Otherwise return a table with one row per point and all panels.
  return (
    // Start the table.
    <table className="w-full border-collapse text-[13px]">
      {/* Start the header. */}
      <thead>
        {/* Start the header row. */}
        <tr>
          {/* Show the point number and date and time headers. */}
          <th className={th}>Point</th><th className={th}>Date and time</th>
          {/* Add a value header and a result header for each panel. */}
          {panels.map((p, j) => { const t = p.t || 'Value'; return [<th key={`v${j}`} className={th}>{t}</th>, <th key={`r${j}`} className={th}>{`Result${panels.length > 1 ? `: ${t.toLowerCase()}` : ''}`}</th>]; })}
          {/* If the chart has scores, add a score header. */}
          {first.tags && <th className={th}>Score</th>}
        </tr>
      </thead>
      {/* Start the body. */}
      <tbody>
        {/* Go through each point. */}
        {first.y.map((_, i) => {
          // Work out the result of this point in each panel.
          const results = panels.map((p) => status(item, p, i));
          // Return the row.
          return (
            // Mark the row red if any panel flagged it.
            <tr key={i} className={results.some((r) => r[1]) ? 'chart-bad' : ''}>
              {/* Show the point number and date and time. */}
              <td className={td}>{i + 1}</td><td className={`${td} font-mono`}>{when(first, i)}</td>
              {/* Show the value of each panel, or a dash if there is none. */}
              {panels.map((p, j) => [<td key={`v${j}`} className={`${td} font-mono`}>{p.y[i] === null ? '—' : num(p.y[i], p.dp)}</td>,
                // Show the result text of each panel, in bold red for signals.
                <td key={`r${j}`} className={`${td} ${results[j][1] ? 'font-bold text-bad' : ''}`}>{results[j][0]}</td>])}
              {/* If the chart has scores, show the score. */}
              {first.tags && <td className={`${td} font-mono`}>{first.tags[i]}</td>}
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

// Start the detail component that shows one chart in full size with its tables.
function Detail({ item, backLabel, onBack, onPrev, onNext }) {
  // Check whether the chart has several panels.
  const many = item.panels.length > 1;
  // A reference to the box, used to measure its width.
  const box = useRef(null);
  // A reference to the back button, used to give it focus.
  const back = useRef(null);
  // Remember the width of the drawing.
  const [width, setWidth] = useState(1000);
  // Remember the sentence shown below each chart when the person clicks it.
  const [said, setSaid] = useState({});
  // Run this before the screen is drawn, so the size is right.
  useLayoutEffect(() => {
    // Work out the drawing width from the box width, with a minimum.
    const measure = () => setWidth(Math.max(640, (box.current?.clientWidth || 1034) - 34));
    // Measure once now.
    measure();
    // Measure again each time the window is resized.
    window.addEventListener('resize', measure);
    // When the component goes away, stop listening.
    return () => window.removeEventListener('resize', measure);
  // Run once when the detail opens.
  }, []);
  // Clear old sentences, focus the back button and scroll to the top when another chart opens.
  useEffect(() => { setSaid({}); back.current?.focus({ preventScroll: true }); window.scrollTo(0, 0); }, [item]);
  // Run this effect to listen for the Escape key.
  useEffect(() => {
    // Go back when Escape is pressed.
    const keys = (e) => { if (e.key === 'Escape') onBack(); };
    // Start listening to the keyboard.
    document.addEventListener('keydown', keys);
    // When the component goes away, stop listening.
    return () => document.removeEventListener('keydown', keys);
  // Run again if the back function changes.
  }, [onBack]);

  // Return the detail view.
  return (
    // The outer box, marked with the chart number.
    <div ref={box} data-detail={item.num}>
      {/* The row with the buttons. */}
      <div className="mb-3 flex flex-wrap justify-between gap-2.5">
        {/* The back button. */}
        <button ref={back} type="button" onClick={onBack} className={`${PILL} border-solid bg-solid text-white`}>← {backLabel}</button>
        {/* The group of previous and next buttons. */}
        <div className="flex gap-2">
          {/* The "Previous" button, switched off when there is no previous chart. */}
          <button type="button" onClick={onPrev ?? undefined} disabled={!onPrev} className={`${PILL} border-line bg-card text-fg`}>Previous</button>
          {/* The "Next" button, switched off when there is no next chart. */}
          <button type="button" onClick={onNext ?? undefined} disabled={!onNext} className={`${PILL} border-line bg-card text-fg`}>Next</button>
        </div>
      </div>
      {/* The grid holding the "what it is used for" and "how to read it" boxes. */}
      <div className="grid grid-cols-[repeat(auto-fit,minmax(min(300px,100%),1fr))] gap-x-3">
        {/* Go through the two boxes. */}
        {[[item.h1 || 'What it is used for', item.use], [item.h2 || 'How to read it', item.read]].map(([title, body]) => (
          // Show the heading and the text of each box.
          <div key={title} className={BOX}><h4 className="m-0 mb-1.5 text-[13px] font-bold">{title}</h4><p className="m-0 text-[13.5px] leading-relaxed">{body}</p></div>
        ))}
      </div>
      {/* Go through each panel. */}
      {item.panels.map((p, j) => (
        // The box of this panel.
        <div key={`${item.num}-${j}`} className={BOX}>
          {/* The panel title. */}
          <h2 className="m-0 mb-2 text-lg font-bold">{item.name}{p.t ? ` · ${p.t}` : ''}</h2>
          {/* The row of summary boxes. */}
          <div className="my-2 flex flex-wrap gap-2">
            {/* Go through each summary box. */}
            {tiles(item, p).map(([name, value, bad]) => (
              // Show the name and value, in red if it is bad.
              <div key={name} className={`rounded-[10px] border px-[11px] py-1.5 text-[11px] text-mut ${bad ? 'border-[#c9302a]' : 'border-line'}`}>{name}<b className={`block font-mono text-sm ${bad ? 'text-bad' : 'text-fg'}`}>{value}</b></div>
            ))}
          </div>
          {/* The scrollable area holding the drawing. */}
          <div className="chart-scroll overflow-x-auto" tabIndex={0} role="region" aria-label={`Chart ${j + 1}`}>
            {/* Draw the panel big and say what was clicked. */}
            <DrawBoundary><Draw panel={p} width={width} height={many ? 248 : 340} big label={item.name} onPick={(x) => setSaid((s) => ({ ...s, [j]: typeof x === 'number' ? describe(item, p, x) : x }))} /></DrawBoundary>
          </div>
          {/* The sentence shown below the chart, or a hint to click the chart. */}
          <p aria-live="polite" data-said={j} className="m-0 mt-1 rounded-lg bg-panel2 px-[11px] py-[7px] text-[12.5px]">{said[j] ?? `Click ${p.kind ? 'a part of' : 'a point on'} the chart to see its values.`}</p>
        </div>
      ))}
      {/* The box holding the full table. */}
      <div className={BOX}>
        {/* The heading above the table. */}
        <h4 className="m-0 mb-1.5 text-[13px] font-bold">{item.panels[0].kind ? 'Details' : 'All points'}</h4>
        {/* The scrollable area holding the table. */}
        <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="All values"><Table item={item} /></div>
      </div>
    </div>
  );
}

/** `groups` = [[key, name]]. `group` is a key or 'all'. `onTitle(name | null)` tells the banner which item is open. */
// Export Viewer, the component that shows a grid of chart cards and a detail view.
export default function Viewer({ items, groups, group, search, onSearch, onTitle, noun, backLabel, warnings = false, attribute = 'data-chart' }) {
  // Remember which chart is open, if any.
  const [open, setOpen] = useState(null);                  // {list, index} while a detail view is open
  // Keep references to all the cards, so focus can return to the right one.
  const cards = useRef(new Map());
  // Remember the scroll position and chart to return to.
  const back = useRef({ scroll: 0, num: null });
  // Remember whether a chart was open before.
  const wasOpen = useRef(false);
  // Work out which charts are visible after the group and search are applied.
  const visible = useMemo(() => {
    // Take the search text in lower case.
    const q = search.trim().toLowerCase();
    // Keep the charts in the group whose name contains the search text.
    return items.filter((c) => (group === 'all' || c.g === group) && c.name.toLowerCase().includes(q));
  // Recalculate only when the charts, group or search change.
  }, [items, group, search]);

  // Find the chart that is open, if any.
  const item = open ? open.list[open.index] : null;
  // Remember whether this viewer has changed the page title.
  const titled = useRef(false);                            // two viewers can share a page: only the one that opened something changes the title
  // Run this when the open chart changes.
  useEffect(() => {
    // Tell the page the name of the open chart, or clear it when the chart closes.
    if (item) { titled.current = true; onTitle(item.name); } else if (titled.current) { titled.current = false; onTitle(null); }
  // Run again when these values change.
  }, [item, onTitle]);
  // When the viewer goes away, clear the page title if it was changed.
  useEffect(() => () => { if (titled.current) onTitle(null); }, [onTitle]);
  // Run this when the detail view opens or closes.
  useEffect(() => {                                           // back in the list: same place, focus on the card that was open
    // After closing, scroll back and focus the card that was open.
    if (wasOpen.current && !open) { window.scrollTo(0, back.current.scroll); cards.current.get(back.current.num)?.focus({ preventScroll: true }); }
    // Remember whether a chart is open now.
    wasOpen.current = Boolean(open);
  // Run again when the open state changes.
  }, [open]);
  // Helper that closes the detail view.
  const close = useCallback(() => setOpen(null), []);

  // Helper that opens a chart in detail.
  const show = (index, list) => {
    // If no chart was open, remember the scroll position.
    if (!open) back.current.scroll = window.scrollY;
    // Remember the number of the chart.
    back.current.num = list[index].num;
    // Open the chart.
    setOpen({ list, index });
  };

  // If a chart is open, show its detail view.
  if (item) {
    // Show the detail view with a back button.
    return <Detail item={item} backLabel={backLabel} onBack={close}
      // Add the previous and next buttons when there are other charts.
      onPrev={open.index > 0 ? () => show(open.index - 1, open.list) : null} onNext={open.index < open.list.length - 1 ? () => show(open.index + 1, open.list) : null} />;
  }
  // Otherwise return the list of cards.
  return (
    // Start a group without an extra wrapper.
    <>
      {/* The top row with the key and the search box. */}
      <div className="flex flex-wrap items-center justify-between gap-2.5">
        {/* Show the key. */}
        <Key warnings={warnings} />
        {/* The search box, which sends what the person types to the page. */}
        <input type="search" value={search} onChange={(e) => onSearch(e.target.value)} placeholder={`Find a ${noun}`} aria-label="Search"
          // Style the search box.
          className="w-[240px] max-w-full rounded-[10px] border border-line bg-card px-3 py-[9px] text-[13px] text-fg" />
      </div>
      {/* The grid of cards. */}
      <div className="grid grid-cols-[repeat(auto-fill,minmax(min(440px,100%),1fr))] items-start gap-3.5">
        {/* Go through the groups that have visible charts. */}
        {groups.filter(([key]) => visible.some((c) => c.g === key)).map(([key, name]) => {
          // Take the charts of this group.
          const inGroup = visible.filter((c) => c.g === key);
          // Return the group.
          return (
            // The section of this group.
            <section key={key} className="contents" aria-label={name}>
              {/* The group heading row. */}
              <div className="col-span-full flex items-baseline gap-2.5 border-b-2 border-line pt-2 pb-1.5">
                {/* Show the group name and the number of charts. */}
                <h2 className="m-0 text-[17px] font-bold">{name}</h2><span className="text-xs text-mut">{inGroup.length} {noun}{inGroup.length > 1 ? 's' : ''}</span>
              </div>
              {/* Show a card for each chart; clicking it opens the detail view. */}
              {inGroup.map((c) => <Card key={c.num} item={c} attribute={attribute} cardRef={(el) => cards.current.set(c.num, el)} onOpen={() => show(visible.indexOf(c), visible)} />)}
            </section>
          );
        })}
        {/* If no chart matches the search, show a message. */}
        {!visible.length && <div className="col-span-full rounded-[14px] border border-dashed border-line p-[30px] text-center text-mut">Nothing matches. Clear the search.</div>}
      </div>
    </>
  );
}
