// What the viewer writes about a chart point, ported from the design reference. These describe flags that are ALREADY in the data (red, warn, cols);
// nothing here decides whether a point is a signal. When a page is connected, those flags must come from the backend.

export function num(v, dp) {
  const a = Math.abs(v);
  const s = dp ? v.toFixed(dp) : Number.isInteger(v) && a >= 1 ? String(v) : v.toFixed(a >= 100 ? 1 : 2);
  return s.replace('-', '−');
}

export const when = (panel, i) => panel.stamps?.[i] ?? `${panel.at[i][0]} 2026, ${panel.at[i][1]}`;      // sample panels are of 2026

const MEDIAN_CHART = 53;                            // the run chart of the design: points are described against the median

/** [text, is it a signal] for point i of a panel. */
export function status(item, p, i) {
  if (p.state) return p.state[i];                  // a connected panel: the backend's flags, already worded
  if (p.y[i] === null) return ['—', false];
  if (p.cols) return { g: ['Green', false], y: ['Yellow', false], r: ['Red', true] }[p.cols[i]];
  if (p.red.includes(i)) return [p.rule ? 'Rule warns here' : 'Signal', true];
  const against = (middle) => (p.y[i] > middle ? 'Above median' : p.y[i] < middle ? 'Below median' : 'On median');
  if (p.rule && p.runs) return [against(p.lines[0].v[i]), false];
  if (p.rule) return [(p.warn || []).includes(i) ? 'Part of the pattern' : 'No warning', false];
  if ((p.warn || []).includes(i)) return ['Warning', false];
  if (item.num === MEDIAN_CHART) return [against(p.lines[0].v[i]), false];
  return ['No signal', false];
}

const isFlat = (values) => values.every((v) => v === values[0]);
const namedLine = (l) => l.k !== 'zone' && l.n !== 'Arm';

/** The summary boxes above a chart in its detail view: [label, value, is bad]. */
export function tiles(item, p) {
  if (p.tileList) return p.tileList;
  if (p.kind) return p.tiles.map(([label, value, bad]) => [label, value, Boolean(bad)]);
  const out = p.lines.filter(namedLine).map((l) => [l.n || 'Line', isFlat(l.v) ? num(l.v[0], p.dp) : 'changes by point', false]);
  if (item.num !== MEDIAN_CHART && !p.runs) {
    const at = p.red.map((i) => `${p.at[i][0]} ${p.at[i][1]}`);
    out.push([p.rule ? 'Rule warns at' : 'Signals at', at.length ? at.join(', ') : 'none', at.length > 0]);
  }
  for (const [label, value] of p.more || []) out.push([label, value, false]);
  return out;
}

/** The sentence shown when a point is chosen. */
export function describe(item, p, i) {
  let s = p.y[i] === null ? `Point ${i + 1} · no value` : `Point ${i + 1} · ${when(p, i)} · Value ${num(p.y[i], p.dp)}`;
  for (const l of p.lines) if (l.k !== 'zone' && l.n && l.n !== 'Arm' && l.v[i] !== null) s += ` · ${l.n} ${num(l.v[i], p.dp)}`;
  if (p.tags) s += ` · score ${p.tags[i]}`;
  return `${s} · ${status(item, p, i)[0]}`;
}
