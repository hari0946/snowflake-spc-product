// What the viewer writes about a chart point, ported from the design reference. These describe flags that are ALREADY in the data (red, warn, cols);
// nothing here decides whether a point is a signal. When a page is connected, those flags must come from the backend.

// Export num, which writes a number as text with a given number of decimals.
export function num(v, dp) {
  // Take the size of the number without its sign.
  const a = Math.abs(v);
  // Use the given decimals, or write whole numbers as they are, or use 1 decimal for 100 and above and 2 decimals for the rest.
  const s = dp ? v.toFixed(dp) : Number.isInteger(v) && a >= 1 ? String(v) : v.toFixed(a >= 100 ? 1 : 2);
  // Return the text with a proper minus sign.
  return s.replace('-', '−');
}

// Export when(), which gives the time text of point i: the stamp if it exists, or the date and time of the sample panel.
export const when = (panel, i) => panel.stamps?.[i] ?? `${panel.at[i][0]} 2026, ${panel.at[i][1]}`;      // sample panels are of 2026

// Remember that chart number 53 is the run chart, whose points are described against the median.
const MEDIAN_CHART = 53;                            // the run chart of the design: points are described against the median

/** [text, is it a signal] for point i of a panel. */
// Export status(), which gives [text, is it a signal] for point i of a panel.
export function status(item, p, i) {
  // If the panel comes from the backend, use the ready-made wording for that point.
  if (p.state) return p.state[i];                  // a connected panel: the backend's flags, already worded
  // If the point has no value, return a dash and "not a signal".
  if (p.y[i] === null) return ['—', false];
  // If the panel uses colours (pre-control), return Green, Yellow or Red; only Red counts as a signal.
  if (p.cols) return { g: ['Green', false], y: ['Yellow', false], r: ['Red', true] }[p.cols[i]];
  // If the point is in the list of red points, return "Signal" (or "Rule warns here") and mark it as a signal.
  if (p.red.includes(i)) return [p.rule ? 'Rule warns here' : 'Signal', true];
  // Define against(), which says whether the point is above, below or on a middle value.
  const against = (middle) => (p.y[i] > middle ? 'Above median' : p.y[i] < middle ? 'Below median' : 'On median');
  // If this is a rule picture of runs, describe the point against the median.
  if (p.rule && p.runs) return [against(p.lines[0].v[i]), false];
  // If this is a rule picture, say whether the point is part of the pattern.
  if (p.rule) return [(p.warn || []).includes(i) ? 'Part of the pattern' : 'No warning', false];
  // If the point is in the warning list, return "Warning".
  if ((p.warn || []).includes(i)) return ['Warning', false];
  // If this is the run chart, describe the point against the median.
  if (item.num === MEDIAN_CHART) return [against(p.lines[0].v[i]), false];
  // Otherwise return "No signal".
  return ['No signal', false];
}

// Define isFlat(), which says whether all values in a list are equal.
const isFlat = (values) => values.every((v) => v === values[0]);
// Define namedLine(), which says whether a line should get its own summary tile (not zone lines or the arm line).
const namedLine = (l) => l.k !== 'zone' && l.n !== 'Arm';

/** The summary boxes above a chart in its detail view: [label, value, is bad]. */
// Export tiles(), which builds the summary boxes shown above a chart: [label, value, is bad].
export function tiles(item, p) {
  // If the panel brings its own list of tiles, use it.
  if (p.tileList) return p.tileList;
  // If the panel has its own kind of tiles, use them and make sure the third value is true or false.
  if (p.kind) return p.tiles.map(([label, value, bad]) => [label, value, Boolean(bad)]);
  // Build one tile for each named line: its value if it is constant, or "changes by point".
  const out = p.lines.filter(namedLine).map((l) => [l.n || 'Line', isFlat(l.v) ? num(l.v[0], p.dp) : 'changes by point', false]);
  // If this is not the run chart or a rule picture...
  if (item.num !== MEDIAN_CHART && !p.runs) {
    // ...build a text of the places where the signals are.
    const at = p.red.map((i) => `${p.at[i][0]} ${p.at[i][1]}`);
    // ...add a tile that lists the signals (or says "none") and is marked bad when there are some.
    out.push([p.rule ? 'Rule warns at' : 'Signals at', at.length ? at.join(', ') : 'none', at.length > 0]);
  }
  // Add any extra tiles the panel asks for.
  for (const [label, value] of p.more || []) out.push([label, value, false]);
  // Return the tiles.
  return out;
}

/** The sentence shown when a point is chosen. */
// Export describe(), which writes the sentence shown when a point is chosen.
export function describe(item, p, i) {
  // Start the sentence with the point number, its time and its value (or "no value").
  let s = p.y[i] === null ? `Point ${i + 1} · no value` : `Point ${i + 1} · ${when(p, i)} · Value ${num(p.y[i], p.dp)}`;
  // Add the value of each named line at this point.
  for (const l of p.lines) if (l.k !== 'zone' && l.n && l.n !== 'Arm' && l.v[i] !== null) s += ` · ${l.n} ${num(l.v[i], p.dp)}`;
  // If the point has a score, add it.
  if (p.tags) s += ` · score ${p.tags[i]}`;
  // Finish with the status of the point and return the sentence.
  return `${s} · ${status(item, p, i)[0]}`;
}
