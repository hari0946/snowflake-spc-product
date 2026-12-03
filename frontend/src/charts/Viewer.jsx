// A list of chart cards, grouped, with a detail view for one of them: the design reference's Charts page (its Warnings page is built the same way).
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import Draw from './Draw.jsx';
import DrawBoundary from './DrawBoundary.jsx';
import { describe, num, status, tiles, when } from './words.js';

const BOX = 'chart-box mb-3 min-w-0 rounded-2xl border border-line bg-card px-4 py-3.5';
const PILL = 'rounded-full border px-3.5 py-2 text-[12.5px] disabled:opacity-40';

function Key({ warnings }) {
  const row = 'inline-flex items-center gap-1.5';
  return (
    <div className="flex flex-wrap items-center gap-x-[18px] gap-y-1.5 text-xs text-mut" role="group" aria-label="Chart key">
      <span className={row}><i className="inline-block w-5 border-t-2 border-fg" />Your readings</span>
      <span className={row}><i className="inline-block w-5 border-t border-[#8a8480]" />Centre</span>
      <span className={row}><i className="inline-block w-5 border-t-2 border-dashed border-orange" />Limits</span>
      {warnings && <span className={row}><i className="inline-block size-[9px] bg-orange" />Part of the pattern</span>}
      <span className={row}><i className="inline-block size-2.5 rotate-45 bg-[#c9302a]" />{warnings ? 'Rule warns here' : 'Signal'}</span>
    </div>
  );
}

function Card({ item, onOpen, cardRef, attribute }) {
  const many = item.panels.length > 1;
  return (
    <article ref={cardRef} tabIndex={0} role="button" aria-label={`Open ${item.name}`} {...{ [attribute]: item.num }} onClick={onOpen}
      onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onOpen(); } }}
      className="chart-card chart-box min-w-0 cursor-pointer rounded-[18px_8px] border border-l-4 border-line border-l-[#c9302a] bg-card px-3.5 pt-[11px] pb-2 shadow-[0_12px_28px_-22px_rgba(44,46,45,.45)] transition-[transform,box-shadow] duration-150 hover:-translate-y-0.5">
      <div className="flex items-baseline justify-between gap-2.5">
        <h3 className="m-0 mb-1 text-sm font-semibold leading-[1.35]">{item.name}</h3>
        <span aria-hidden="true" className="whitespace-nowrap text-[11px] font-bold text-orange-ink">Open →</span>
      </div>
      {item.panels.map((p, i) => (
        <div key={i}>
          {p.t && <p className="m-0 mt-[7px] text-[11px] font-semibold text-mut">{p.t}</p>}
          <DrawBoundary><Draw panel={p} height={many ? 122 : 200} label={item.name + (p.t ? `, ${p.t}` : '')} /></DrawBoundary>
        </div>
      ))}
    </article>
  );
}

function Table({ item }) {
  const th = 'whitespace-nowrap border-b border-line px-2.5 py-1.5 text-left text-[11.5px] text-mut';
  const td = 'whitespace-nowrap border-b border-line px-2.5 py-1.5 text-left';
  const panels = item.panels;
  const first = panels[0];
  if (first.state) {
    // A connected chart: one table per panel. Panels need not have the same points (a moving range starts at the second one), so rows are never paired.
    return panels.map((p, j) => (
      <table key={j} className="mb-3 w-full border-collapse text-[13px] last:mb-0">
        {panels.length > 1 && <caption className="py-1 text-left text-xs font-bold">{p.t || 'Plotted value'}</caption>}
        <thead><tr>{['Point', 'Date and time', p.t || 'Value', 'Result'].map((h, k) => <th key={k} className={th}>{h}</th>)}</tr></thead>
        <tbody>
          {p.y.map((value, i) => (
            <tr key={i} className={p.state[i][1] ? 'chart-bad' : ''}>
              <td className={td}>{i + 1}</td><td className={`${td} font-mono`}>{when(p, i)}</td>
              <td className={`${td} font-mono`}>{value === null ? '\u2014' : num(value)}</td>
              <td className={`${td} ${p.state[i][1] ? 'font-bold text-bad' : ''}`}>{p.state[i][0]}</td>
            </tr>
          ))}
        </tbody>
      </table>
    ));
  }
  if (first.kind) {
    return (
      <table className="w-full border-collapse text-[13px]">
        <thead><tr>{first.table.head.map((h) => <th key={h} className={th}>{h}</th>)}</tr></thead>
        <tbody>{first.table.rows.map((row, i) => <tr key={i} className={first.table.bad.includes(i) ? 'chart-bad' : ''}>{row.map((x, j) => <td key={j} className={`${td} font-mono`}>{x}</td>)}</tr>)}</tbody>
      </table>
    );
  }
  return (
    <table className="w-full border-collapse text-[13px]">
      <thead>
        <tr>
          <th className={th}>Point</th><th className={th}>Date and time</th>
          {panels.map((p, j) => { const t = p.t || 'Value'; return [<th key={`v${j}`} className={th}>{t}</th>, <th key={`r${j}`} className={th}>{`Result${panels.length > 1 ? `: ${t.toLowerCase()}` : ''}`}</th>]; })}
          {first.tags && <th className={th}>Score</th>}
        </tr>
      </thead>
      <tbody>
        {first.y.map((_, i) => {
          const results = panels.map((p) => status(item, p, i));
          return (
            <tr key={i} className={results.some((r) => r[1]) ? 'chart-bad' : ''}>
              <td className={td}>{i + 1}</td><td className={`${td} font-mono`}>{when(first, i)}</td>
              {panels.map((p, j) => [<td key={`v${j}`} className={`${td} font-mono`}>{p.y[i] === null ? '—' : num(p.y[i], p.dp)}</td>,
                <td key={`r${j}`} className={`${td} ${results[j][1] ? 'font-bold text-bad' : ''}`}>{results[j][0]}</td>])}
              {first.tags && <td className={`${td} font-mono`}>{first.tags[i]}</td>}
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

function Detail({ item, backLabel, onBack, onPrev, onNext }) {
  const many = item.panels.length > 1;
  const box = useRef(null);
  const back = useRef(null);
  const [width, setWidth] = useState(1000);
  const [said, setSaid] = useState({});
  useLayoutEffect(() => {
    const measure = () => setWidth(Math.max(640, (box.current?.clientWidth || 1034) - 34));
    measure();
    window.addEventListener('resize', measure);
    return () => window.removeEventListener('resize', measure);
  }, []);
  useEffect(() => { setSaid({}); back.current?.focus({ preventScroll: true }); window.scrollTo(0, 0); }, [item]);
  useEffect(() => {
    const keys = (e) => { if (e.key === 'Escape') onBack(); };
    document.addEventListener('keydown', keys);
    return () => document.removeEventListener('keydown', keys);
  }, [onBack]);

  return (
    <div ref={box} data-detail={item.num}>
      <div className="mb-3 flex flex-wrap justify-between gap-2.5">
        <button ref={back} type="button" onClick={onBack} className={`${PILL} border-solid bg-solid text-white`}>← {backLabel}</button>
        <div className="flex gap-2">
          <button type="button" onClick={onPrev ?? undefined} disabled={!onPrev} className={`${PILL} border-line bg-card text-fg`}>Previous</button>
          <button type="button" onClick={onNext ?? undefined} disabled={!onNext} className={`${PILL} border-line bg-card text-fg`}>Next</button>
        </div>
      </div>
      <div className="grid grid-cols-[repeat(auto-fit,minmax(min(300px,100%),1fr))] gap-x-3">
        {[[item.h1 || 'What it is used for', item.use], [item.h2 || 'How to read it', item.read]].map(([title, body]) => (
          <div key={title} className={BOX}><h4 className="m-0 mb-1.5 text-[13px] font-bold">{title}</h4><p className="m-0 text-[13.5px] leading-relaxed">{body}</p></div>
        ))}
      </div>
      {item.panels.map((p, j) => (
        <div key={`${item.num}-${j}`} className={BOX}>
          <h2 className="m-0 mb-2 text-lg font-bold">{item.name}{p.t ? ` · ${p.t}` : ''}</h2>
          <div className="my-2 flex flex-wrap gap-2">
            {tiles(item, p).map(([name, value, bad]) => (
              <div key={name} className={`rounded-[10px] border px-[11px] py-1.5 text-[11px] text-mut ${bad ? 'border-[#c9302a]' : 'border-line'}`}>{name}<b className={`block font-mono text-sm ${bad ? 'text-bad' : 'text-fg'}`}>{value}</b></div>
            ))}
          </div>
          <div className="chart-scroll overflow-x-auto" tabIndex={0} role="region" aria-label={`Chart ${j + 1}`}>
            <DrawBoundary><Draw panel={p} width={width} height={many ? 248 : 340} big label={item.name} onPick={(x) => setSaid((s) => ({ ...s, [j]: typeof x === 'number' ? describe(item, p, x) : x }))} /></DrawBoundary>
          </div>
          <p aria-live="polite" data-said={j} className="m-0 mt-1 rounded-lg bg-panel2 px-[11px] py-[7px] text-[12.5px]">{said[j] ?? `Click ${p.kind ? 'a part of' : 'a point on'} the chart to see its values.`}</p>
        </div>
      ))}
      <div className={BOX}>
        <h4 className="m-0 mb-1.5 text-[13px] font-bold">{item.panels[0].kind ? 'Details' : 'All points'}</h4>
        <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="All values"><Table item={item} /></div>
      </div>
    </div>
  );
}

/** `groups` = [[key, name]]. `group` is a key or 'all'. `onTitle(name | null)` tells the banner which item is open. */
export default function Viewer({ items, groups, group, search, onSearch, onTitle, noun, backLabel, warnings = false, attribute = 'data-chart' }) {
  const [open, setOpen] = useState(null);                  // {list, index} while a detail view is open
  const cards = useRef(new Map());
  const back = useRef({ scroll: 0, num: null });
  const wasOpen = useRef(false);
  const visible = useMemo(() => {
    const q = search.trim().toLowerCase();
    return items.filter((c) => (group === 'all' || c.g === group) && c.name.toLowerCase().includes(q));
  }, [items, group, search]);

  const item = open ? open.list[open.index] : null;
  const titled = useRef(false);                            // two viewers can share a page: only the one that opened something changes the title
  useEffect(() => {
    if (item) { titled.current = true; onTitle(item.name); } else if (titled.current) { titled.current = false; onTitle(null); }
  }, [item, onTitle]);
  useEffect(() => () => { if (titled.current) onTitle(null); }, [onTitle]);
  useEffect(() => {                                           // back in the list: same place, focus on the card that was open
    if (wasOpen.current && !open) { window.scrollTo(0, back.current.scroll); cards.current.get(back.current.num)?.focus({ preventScroll: true }); }
    wasOpen.current = Boolean(open);
  }, [open]);
  const close = useCallback(() => setOpen(null), []);

  const show = (index, list) => {
    if (!open) back.current.scroll = window.scrollY;
    back.current.num = list[index].num;
    setOpen({ list, index });
  };

  if (item) {
    return <Detail item={item} backLabel={backLabel} onBack={close}
      onPrev={open.index > 0 ? () => show(open.index - 1, open.list) : null} onNext={open.index < open.list.length - 1 ? () => show(open.index + 1, open.list) : null} />;
  }
  return (
    <>
      <div className="flex flex-wrap items-center justify-between gap-2.5">
        <Key warnings={warnings} />
        <input type="search" value={search} onChange={(e) => onSearch(e.target.value)} placeholder={`Find a ${noun}`} aria-label="Search"
          className="w-[240px] max-w-full rounded-[10px] border border-line bg-card px-3 py-[9px] text-[13px] text-fg" />
      </div>
      <div className="grid grid-cols-[repeat(auto-fill,minmax(min(440px,100%),1fr))] items-start gap-3.5">
        {groups.filter(([key]) => visible.some((c) => c.g === key)).map(([key, name]) => {
          const inGroup = visible.filter((c) => c.g === key);
          return (
            <section key={key} className="contents" aria-label={name}>
              <div className="col-span-full flex items-baseline gap-2.5 border-b-2 border-line pt-2 pb-1.5">
                <h2 className="m-0 text-[17px] font-bold">{name}</h2><span className="text-xs text-mut">{inGroup.length} {noun}{inGroup.length > 1 ? 's' : ''}</span>
              </div>
              {inGroup.map((c) => <Card key={c.num} item={c} attribute={attribute} cardRef={(el) => cards.current.set(c.num, el)} onOpen={() => show(visible.indexOf(c), visible)} />)}
            </section>
          );
        })}
        {!visible.length && <div className="col-span-full rounded-[14px] border border-dashed border-line p-[30px] text-center text-mut">Nothing matches. Clear the search.</div>}
      </div>
    </>
  );
}
