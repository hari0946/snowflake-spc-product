// The chart drawings of the design reference, ported to React elements (never HTML strings: names will come from the database). Colours are the
// reference's literal values; the other two themes recolour them in index.css, as the reference does.
// Bring in the helpers that write numbers and dates as readable text.
import { num, when } from './words.js';

// The red colour used for signals and specification limits.
const RED = '#c9302a';
// The dark ink colour used for the readings line.
const INK = '#2c2e2d';
// The grey colour used for labels and the centre line.
const GREY = '#6d6764';
// The orange colour used for limits and highlights.
const ORANGE = '#f58220';

// Helper that makes one small text label inside the drawing at a position, with an anchor and colour.
const text = (key, x, y, s, anchor = 'middle', fill = GREY) => <text key={key} x={x} y={y} fontSize="9.5" textAnchor={anchor} fill={fill}>{s}</text>;
// Helper that makes one straight line between two points inside the drawing.
const seg = (key, x1, y1, x2, y2, style) => <line key={key} x1={x1} y1={y1} x2={x2} y2={y2} {...style} />;

/** Histogram, box plot, Pareto and x-y panels. */
// Start the component that draws the special charts (histogram, box plot, Pareto and x-y plots).
function Special({ p, W, h, big, label, onPick }) {
  // Set the empty space left around the drawing (left, right, top and bottom).
  const L = 34; const R = p.kind === 'pareto' ? 36 : 14; const T = 14; const B = big || p.curveonly ? 34 : 22;
  // Work out the width and height of the area left for the drawing itself.
  const pw = W - L - R; const ph = h - T - B;
  // Helper that makes a part of the drawing clickable and gives it hover text, only in the big view.
  const tip = (s) => (big ? { className: 'mk cursor-pointer', 'data-t': s, onClick: () => onPick?.(s) } : {});
  // Start the list of drawn parts with the base line at the bottom.
  const out = [seg('base', L, h - B, W - R, h - B, { stroke: '#d9d0ca' })];

  // If the drawing is a histogram, draw it.
  if (p.kind === 'hist') {
    // Take the bar edges.
    const e = p.edges;
    // Find the top of the drawing, a little above the tallest bar or curve.
    const top = Math.max(...p.counts, ...(p.curve || []).map((c) => c[1])) * 1.08;
    // Helper that turns a reading value into a horizontal position.
    const X = (v) => L + ((v - e[0]) * pw) / (e[e.length - 1] - e[0]);
    // Helper that turns a count into a vertical position.
    const Y = (v) => T + ph - (v * ph) / top;
    // Draw one bar for each count.
    p.counts.forEach((c, i) => out.push(
      // Each bar is a rectangle placed by its edges, with hover text and a title.
      <rect key={`c${i}`} x={X(e[i]) + 1} y={Y(c)} width={X(e[i + 1]) - X(e[i]) - 2} height={h - B - Y(c)} fill="#4a4c4b" {...tip(`Bar ${i + 1}: ${num(e[i])} to ${num(e[i + 1])}, ${c} readings`)}><title>{`${c} readings`}</title></rect>));
    // If a normal curve exists, draw it as an orange line.
    if (p.curve) out.push(<path key="curve" d={p.curve.map((c, i) => `${i ? 'L' : 'M'}${X(c[0]).toFixed(1)} ${Y(c[1]).toFixed(1)}`).join('')} fill="none" stroke={ORANGE} strokeWidth="2.4" />);
    // Write the edge values under the bars, every bar in the big view or every second bar in the small view.
    e.forEach((v, i) => { if (i % (big ? 1 : 2) === 0) out.push(text(`e${i}`, X(v), h - B + 13, num(v))); });
    // Write the top value and the zero on the left side.
    out.push(text('top', L - 6, Y(top / 1.08) + 3, Math.round(top / 1.08), 'end'), text('zero', L - 6, h - B + 3, '0', 'end'));
  // Otherwise, if the drawing is a box plot, draw it.
  } else if (p.kind === 'box') {
    // Collect every value that must fit in the drawing.
    const all = [...p.outs, ...p.fence, ...p.wh];
    // Find the lowest and highest values and add a little space on both sides.
    let lo = Math.min(...all); let hi = Math.max(...all); const pad = (hi - lo) * 0.07; lo -= pad; hi += pad;
    // Helper that turns a reading value into a horizontal position.
    const X = (v) => L + ((v - lo) * pw) / (hi - lo);
    // Find the middle height of the plot and the height of the box.
    const cy = T + ph / 2; const bh = Math.min(64, ph * 0.5);
    // Draw a dashed fence line and its label for each fence.
    p.fence.forEach((v, i) => out.push(seg(`f${i}`, X(v), T, X(v), h - B, { stroke: ORANGE, strokeWidth: 1.6, strokeDasharray: '5 4' }), text(`ft${i}`, X(v), h - B + 13, `Fence ${num(v)}`, 'middle', '#9c4a06')));
    // Draw the lines (whiskers) from the box to each end.
    out.push(seg('wl', X(p.wh[0]), cy, X(p.q[0]), cy, { stroke: INK }), seg('wr', X(p.q[2]), cy, X(p.wh[1]), cy, { stroke: INK }));
    // Draw a short end mark at each whisker end.
    p.wh.forEach((v, i) => out.push(seg(`w${i}`, X(v), cy - bh / 4, X(v), cy + bh / 4, { stroke: INK })));
    // Draw the box from the first to the third quartile, with hover text.
    out.push(<rect key="box" x={X(p.q[0])} y={cy - bh / 2} width={X(p.q[2]) - X(p.q[0])} height={bh} fill="#f6f1ed" stroke={INK} {...tip(`Box: Q1 ${num(p.q[0])} to Q3 ${num(p.q[2])}, median ${num(p.q[1])}`)} />,
      // Draw the median line in the middle of the box and write its label.
      seg('med', X(p.q[1]), cy - bh / 2, X(p.q[1]), cy + bh / 2, { stroke: INK, strokeWidth: 3 }), text('medt', X(p.q[1]), cy - bh / 2 - 6, `Median ${num(p.q[1])}`));
    // Draw a red diamond for each outlier.
    p.outs.forEach((v, i) => out.push(<path key={`o${i}`} d={`M${X(v)} ${cy - 6}l6 6-6 6-6-6z`} fill={RED} {...tip(`Outlier: ${num(v)}`)}><title>{`Outlier ${num(v)}`}</title></path>));
  // Otherwise, if the drawing is a Pareto chart, draw it.
  } else if (p.kind === 'pareto') {
    // Add up all the counts and work out the width of each bar slot.
    const total = p.cats.reduce((a, c) => a + c[1], 0); const sw = pw / p.cats.length;
    // Helper that turns a percentage into a vertical position.
    const Y = (v) => T + ph - (v * ph) / 108;
    // Go through each defect class with its count.
    p.cats.forEach(([name, count], i) => {
      // Work out this class as a percentage of the total.
      const v = (100 * count) / total;
      // Draw the bar, in red for the vital few and grey for the others.
      out.push(<rect key={`b${i}`} x={L + i * sw + sw * 0.12} y={Y(v)} width={sw * 0.76} height={h - B - Y(v)} fill={i < p.vital ? RED : '#8a8480'} {...tip(`${name}: ${count} defects, running total ${p.cum[i]} %`)}><title>{`${name} ${count}`}</title></rect>,
        // Write the name of the class under the bar.
        text(`bt${i}`, L + (i + 0.5) * sw, h - B + 13, name));
    });
    // Draw the dashed 80 percent line and its label.
    out.push(seg('80', L, Y(80), W - R, Y(80), { stroke: ORANGE, strokeWidth: 1.4, strokeDasharray: '5 4' }), text('80t', W - R + 4, Y(80) + 3, '80%', 'start', '#9c4a06'),
      // Draw the line of running totals.
      <path key="cum" d={p.cum.map((v, i) => `${i ? 'L' : 'M'}${L + (i + 0.5) * sw} ${Y(v)}`).join('')} fill="none" stroke={INK} strokeWidth="1.8" />);
    // Draw a dot and a percentage label for each running total.
    p.cum.forEach((v, i) => out.push(<circle key={`k${i}`} cx={L + (i + 0.5) * sw} cy={Y(v)} r="3" fill={INK} />, text(`kt${i}`, L + (i + 0.5) * sw, Y(v) - 7, `${v}%`)));
  // For every other kind, draw an x-y plot.
  } else {
    // Find the lowest and highest x values.
    let xl = Math.min(...p.xs); let xh = Math.max(...p.xs);
    // Find the lowest and highest y values; a curve-only drawing runs from zero to its own top.
    let yl = p.curveonly ? 0 : Math.min(...p.ys); let yh = p.curveonly ? (p.ymax ?? 100) : Math.max(...p.ys);     // a curve-only panel runs from 0 to its own top (100 unless it says otherwise)
    // Work out the extra space to add around the values.
    const px = p.curveonly ? 0 : (xh - xl) * 0.04; const py = p.curveonly ? 0 : (yh - yl) * 0.07;
    // Widen the x and y ranges by that space.
    xl -= px; xh += px; yl -= py; yh += py;
    // Helper that turns an x value into a horizontal position.
    const X = (v) => +(L + ((v - xl) * pw) / (xh - xl)).toFixed(1);
    // Helper that turns a y value into a vertical position.
    const Y = (v) => +(T + ((yh - v) * ph) / (yh - yl)).toFixed(1);
    // Go through five steps to draw the axis numbers.
    for (let k = 0; k <= 4; k += 1) {
      // Work out the y and x values for this step.
      const yv = yl + ((yh - yl) * k) / 4; const xv = xl + ((xh - xl) * k) / 4;
      // Write the y and x axis numbers.
      out.push(text(`y${k}`, L - 5, Y(yv) + 3, String(+yv.toFixed(p.dp ?? 1)), 'end'), text(`x${k}`, X(xv), h - B + 13, String(+xv.toFixed(p.dp ?? 1))));
    }
    // If a fitted line exists, draw it across the plot.
    if (p.line) out.push(seg('fit', X(xl), Y(p.line[0] + p.line[1] * xl), X(xh), Y(p.line[0] + p.line[1] * xh), { stroke: ORANGE, strokeWidth: 1.8 }));
    // If this is a curve-only drawing, draw the curve as a line.
    if (p.curveonly) out.push(<path key="curve" d={p.xs.map((v, i) => `${i ? 'L' : 'M'}${X(v)} ${Y(p.ys[i])}`).join('')} fill="none" stroke={INK} strokeWidth="2.2" />);
    // Go through every x value.
    p.xs.forEach((v, i) => {
      // Draw a small dot for each point unless it is a curve-only drawing.
      if (!p.curveonly) out.push(<circle key={`d${i}`} cx={X(v)} cy={Y(p.ys[i])} r="3" fill={INK} />);
      // Draw an invisible larger circle on top that shows the hover text and can be clicked.
      out.push(<circle key={`t${i}`} cx={X(v)} cy={Y(p.ys[i])} r={big ? 7 : 4} fill="transparent" {...tip(p.tips[i])}><title>{p.tips[i]}</title></circle>);
    });
  }
  // In the big view, write the x-axis name and the y-axis name under the drawing.
  if ((big || p.curveonly) && p.xlab) out.push(text('xlab', L + pw / 2, h - 5, p.xlab + (p.ylab ? `  (up: ${p.ylab})` : '')));
  // Return the drawing as an SVG picture with a description for screen readers.
  return <svg viewBox={`0 0 ${W} ${h}`} role="img" aria-label={label}>{out}</svg>;
}

// Start the table of line styles.
const LINE_STYLE = {
  // The style of limit lines (orange dashed) and centre lines (grey).
  lim: { stroke: ORANGE, strokeWidth: 1.6, strokeDasharray: '5 4' }, cl: { stroke: '#8a8480', strokeWidth: 1.1 },
  // The style of zone lines and specification limit lines.
  zone: { stroke: '#d9d0ca', strokeWidth: 1 }, spec: { stroke: RED, strokeWidth: 1.3 },
};

// Start the component that draws one reading mark: diamond, square or circle.
function Mark({ shape, x, y, fill, title }) {
  // Make the hover title shared by every shape.
  const inner = <title>{title}</title>;
  // If the shape is a diamond, draw it.
  if (shape === 'd') return <path d={`M${x} ${y - 5.5}l5.5 5.5-5.5 5.5-5.5-5.5z`} fill={fill}>{inner}</path>;
  // If the shape is a square, draw it.
  if (shape === 's') return <rect x={x - 3.6} y={y - 3.6} width="7.2" height="7.2" fill={fill}>{inner}</rect>;
  // Otherwise draw a circle.
  return <circle cx={x} cy={y} r="2.8" fill={fill}>{inner}</circle>;
}

/** A series over time with its lines. `big` is the detail view: every time label, and a target to press on each point. */
// Start the component that draws a normal control chart with readings and limit lines.
function Series({ p, W, h, big, label, onPick }) {
  // Set the empty space around the drawing; the right side is wider for the line names.
  const L = 6; const R = big ? 96 : 76; const T = 14; const B = (p.parts ? 20 : 9) + (big ? 28 : 13);
  // Count the points.
  const n = p.y.length;
  // Gather every value that must fit in the drawing.
  const all = [...p.y, ...p.lines.flatMap((l) => l.v)].filter((v) => v !== null);
  // Find the lowest and highest values and add a little space.
  let lo = Math.min(...all); let hi = Math.max(...all); const pad = (hi - lo) * 0.06 || 1; lo -= pad; hi += pad;
  // If the chart uses a log scale, use the logarithm of the limits.
  if (p.log) { lo = Math.log10(Math.min(...all)) - 0.15; hi = Math.log10(Math.max(...all)) + 0.15; }
  // Helper that turns a point number into a horizontal position.
  const X = (i) => +(n > 1 ? L + 4 + (i * (W - L - R - 8)) / (n - 1) : (L + W - R) / 2).toFixed(1);
  // Helper that turns a value into a vertical position.
  const Y = (v) => +(T + ((hi - (p.log ? Math.log10(v) : v)) * (h - T - B)) / (hi - lo)).toFixed(1);
  // Helper that writes a value as readable text.
  const F = (v) => num(v, p.dp);
  // Start the list of drawn parts.
  const out = [];

  // Draw any coloured bands (green and yellow areas for the pre-control chart).
  (p.bands || []).forEach((b, i) => out.push(<rect key={`band${i}`} x={L} y={Y(b[1])} width={W - L - R} height={(Y(b[0]) - Y(b[1])).toFixed(1)} fill={b[2] === 'g' ? '#2e7d4f' : '#e6b422'} opacity={b[2] === 'g' ? '.10' : '.18'} />));
  // Go through each limit line.
  p.lines.forEach((l, k) => {
    // Start the text that describes the line path.
    let d = '';
    // If the line has the same value everywhere, draw one straight line.
    if (l.v.every((v) => v === l.v[0])) d = `M${L} ${Y(l.v[0])}H${W - R}`;
    // Otherwise build the path point by point, lifting the pen at gaps.
    else { let on = false; l.v.forEach((v, i) => { if (v === null) { on = false; return; } d += `${on ? 'L' : 'M'}${X(i)} ${Y(v)}`; on = true; }); }
    // Add the line to the drawing with its style.
    out.push(<path key={`line${k}`} d={d} fill="none" {...LINE_STYLE[l.k]} />);
  });
  // Line names at the right edge: moved apart when two would overlap; zone names give way first.
  // Start a list of heights already used by line names.
  const used = [];
  // Go through the lines again, drawing zone lines last.
  [...p.lines].sort((a, b) => (a.k === 'zone') - (b.k === 'zone')).forEach((l, k) => {
    // the line is named at its last value: a line may end without one (points the backend does not judge carry no limits)
    // Take the last real value of the line.
    const end = [...l.v].reverse().find((v) => v !== null && v !== undefined);
    // If there is none, skip this line.
    if (end === undefined) return;
    // Work out the height of the line name.
    let yy = Y(end);
    // Check whether another name is already too close.
    const hit = used.find((u) => Math.abs(u - yy) < 9.5);
    // If so, skip zone names, or move this name up or down.
    if (hit !== undefined) { if (l.k === 'zone') return; yy = yy <= hit ? hit - 10 : hit + 10; }
    // Remember this height.
    used.push(yy);
    // Decide whether to write only the name or the name and its value.
    const bare = l.k === 'zone' || l.n === 'Arm' || (p.rule && /[0-9]/.test(l.n));
    // Write the name (and value) of the line at the right side.
    out.push(<text key={`name${k}`} x={W - R + 5} y={yy + 3.4} fontSize="9.5" fontFamily="JetBrains Mono,monospace" fill={l.k === 'lim' ? '#9c4a06' : l.k === 'spec' ? RED : GREY}>{bare ? l.n : `${l.n} ${F(end)}`}</text>);
  });
  // Go through the parts of the data (for example before and after the baseline).
  (p.parts || []).forEach((q, k) => {
    // Work out where this part starts on the horizontal axis.
    const x = q[0] ? (X(q[0]) + X(q[0] - 1)) / 2 : L;
    // Draw a faint dashed divider between the parts.
    if (q[0]) out.push(<path key={`split${k}`} d={`M${x} ${T}V${h - B + 3}`} stroke="#b9afa8" strokeDasharray="2 3" />);
    // Write the name of the part at the bottom.
    out.push(<text key={`part${k}`} x={x + 4} y={h - 6} fontSize="9.5" fill={GREY}>{q[1]}</text>);
  });
  // Start the text that describes the data line path, with the pen up.
  let d = ''; let pen = false;
  // Build the data line point by point, lifting the pen where a value is missing.
  p.y.forEach((v, i) => { if (v === null) { pen = false; return; } d += `${pen ? 'L' : 'M'}${X(i)} ${Y(v)}`; pen = true; });
  // Draw the data line.
  out.push(<path key="data" d={d} fill="none" stroke={INK} strokeWidth="1.4" strokeLinejoin="round" />);
  // Go through every reading to draw its mark.
  p.y.forEach((v, i) => {
    // Skip missing readings.
    if (v === null) return;
    // Find out if the point is a signal (red) or a warning.
    const red = p.red.includes(i); const warn = (p.warn || []).includes(i);
    // Pick the shape and colour of the mark from that.
    let shape = red ? 'd' : warn ? 's' : 'c'; let fill = red ? RED : warn ? ORANGE : INK;
    // For charts with colour codes, use the colour code instead.
    if (p.cols) { const c = p.cols[i]; shape = c === 'r' ? 'd' : c === 'y' ? 's' : 'c'; fill = c === 'r' ? RED : c === 'y' ? '#c99400' : '#2e7d4f'; }
    // Draw the mark with its hover text.
    out.push(<Mark key={`m${i}`} shape={shape} x={X(i)} y={Y(v)} fill={fill} title={`${when(p, i)}: ${F(v)}${red ? ' (signal)' : warn ? ' (warning)' : ''}`} />);
    // If the chart has labels (zone scores), write one above the point.
    if (p.tags) out.push(<text key={`tag${i}`} x={X(i)} y={Y(v) - 7} fontSize="9" textAnchor="middle" fill={red ? RED : GREY} fontWeight={red ? 700 : 400}>{p.tags[i]}</text>);
  });
  // Work out the height of the date labels.
  const base = h - (p.parts ? 19 : 3);
  // Take the date texts of the points.
  const AT = p.at;
  // Check if all points fall on the same day.
  const daily = n > 1 && AT[0][1] === AT[1][1];
  // If this is the small view, show only the first and last dates.
  if (!big) {
    // Choose the first and last point (or only the first) and write their dates.
    (n > 1 ? [[0, 'start', L], [n - 1, 'end', W - R]] : [[0, 'start', L]]).forEach(([i, anchor, x]) => out.push(
      // Write each date label at the bottom.
      <text key={`at${i}`} x={x} y={h - (p.parts ? 19 : 2)} fontSize="9" textAnchor={anchor} fill={GREY}>{AT[i][0] + (daily ? '' : ` ${AT[i][1]}`)}</text>));
  // Otherwise this is the big view, so draw date labels along the bottom.
  } else {
    // Work out how many points to skip between labels so they do not touch.
    const step = Math.max(1, Math.ceil(50 / ((W - L - R - 8) / (n - 1))));
    // Remember which day was written last.
    let day = '';
    // Go through the points in steps.
    for (let i = 0; i < n; i += step) {
      // Check if this is a new day, and remember it.
      const isNew = AT[i][0] !== day; day = AT[i][0];
      // Write the time label (or the date if all points are on one day).
      out.push(<text key={`tick${i}`} x={X(i)} y={base - 11} fontSize="9" textAnchor={i ? 'middle' : 'start'} fill="#4a4745">{daily ? AT[i][0] : AT[i][1]}</text>);
      // When a new day starts, write the date in bold below.
      if (!daily && isNew) out.push(<text key={`day${i}`} x={X(i)} y={base} fontSize="9" fontWeight="700" textAnchor={i ? 'middle' : 'start'} fill={GREY}>{day}</text>);
    }
    // Add an invisible larger circle on each point that can be clicked.
    p.y.forEach((v, i) => { if (v !== null) out.push(<circle key={`hit${i}`} className="hit" cx={X(i)} cy={Y(v)} r="9" data-i={i} onClick={() => onPick?.(i)}><title>{`${when(p, i)}: ${F(v)}`}</title></circle>); });
  }
  // Return the chart as an SVG picture with a description for screen readers.
  return <svg viewBox={`0 0 ${W} ${h}`} role="img" aria-label={label}>{out}</svg>;
}

// Export the Draw component, which picks the right drawing method and sets default size.
export default function Draw({ panel, width = 460, height, big = false, label, onPick }) {
  // Choose Special for special charts, otherwise Series.
  const Kind = panel.kind ? Special : Series;
  // Draw the chosen kind with all the details.
  return <Kind p={panel} W={width} h={height} big={big} label={label} onPick={onPick} />;
}
