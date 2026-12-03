// The chart drawings of the design reference, ported to React elements (never HTML strings: names will come from the database). Colours are the
// reference's literal values; the other two themes recolour them in index.css, as the reference does.
import { num, when } from './words.js';

const RED = '#c9302a';
const INK = '#2c2e2d';
const GREY = '#6d6764';
const ORANGE = '#f58220';

const text = (key, x, y, s, anchor = 'middle', fill = GREY) => <text key={key} x={x} y={y} fontSize="9.5" textAnchor={anchor} fill={fill}>{s}</text>;
const seg = (key, x1, y1, x2, y2, style) => <line key={key} x1={x1} y1={y1} x2={x2} y2={y2} {...style} />;

/** Histogram, box plot, Pareto and x-y panels. */
function Special({ p, W, h, big, label, onPick }) {
  const L = 34; const R = p.kind === 'pareto' ? 36 : 14; const T = 14; const B = big || p.curveonly ? 34 : 22;
  const pw = W - L - R; const ph = h - T - B;
  const tip = (s) => (big ? { className: 'mk cursor-pointer', 'data-t': s, onClick: () => onPick?.(s) } : {});
  const out = [seg('base', L, h - B, W - R, h - B, { stroke: '#d9d0ca' })];

  if (p.kind === 'hist') {
    const e = p.edges;
    const top = Math.max(...p.counts, ...(p.curve || []).map((c) => c[1])) * 1.08;
    const X = (v) => L + ((v - e[0]) * pw) / (e[e.length - 1] - e[0]);
    const Y = (v) => T + ph - (v * ph) / top;
    p.counts.forEach((c, i) => out.push(
      <rect key={`c${i}`} x={X(e[i]) + 1} y={Y(c)} width={X(e[i + 1]) - X(e[i]) - 2} height={h - B - Y(c)} fill="#4a4c4b" {...tip(`Bar ${i + 1}: ${num(e[i])} to ${num(e[i + 1])}, ${c} readings`)}><title>{`${c} readings`}</title></rect>));
    if (p.curve) out.push(<path key="curve" d={p.curve.map((c, i) => `${i ? 'L' : 'M'}${X(c[0]).toFixed(1)} ${Y(c[1]).toFixed(1)}`).join('')} fill="none" stroke={ORANGE} strokeWidth="2.4" />);
    e.forEach((v, i) => { if (i % (big ? 1 : 2) === 0) out.push(text(`e${i}`, X(v), h - B + 13, num(v))); });
    out.push(text('top', L - 6, Y(top / 1.08) + 3, Math.round(top / 1.08), 'end'), text('zero', L - 6, h - B + 3, '0', 'end'));
  } else if (p.kind === 'box') {
    const all = [...p.outs, ...p.fence, ...p.wh];
    let lo = Math.min(...all); let hi = Math.max(...all); const pad = (hi - lo) * 0.07; lo -= pad; hi += pad;
    const X = (v) => L + ((v - lo) * pw) / (hi - lo);
    const cy = T + ph / 2; const bh = Math.min(64, ph * 0.5);
    p.fence.forEach((v, i) => out.push(seg(`f${i}`, X(v), T, X(v), h - B, { stroke: ORANGE, strokeWidth: 1.6, strokeDasharray: '5 4' }), text(`ft${i}`, X(v), h - B + 13, `Fence ${num(v)}`, 'middle', '#9c4a06')));
    out.push(seg('wl', X(p.wh[0]), cy, X(p.q[0]), cy, { stroke: INK }), seg('wr', X(p.q[2]), cy, X(p.wh[1]), cy, { stroke: INK }));
    p.wh.forEach((v, i) => out.push(seg(`w${i}`, X(v), cy - bh / 4, X(v), cy + bh / 4, { stroke: INK })));
    out.push(<rect key="box" x={X(p.q[0])} y={cy - bh / 2} width={X(p.q[2]) - X(p.q[0])} height={bh} fill="#f6f1ed" stroke={INK} {...tip(`Box: Q1 ${num(p.q[0])} to Q3 ${num(p.q[2])}, median ${num(p.q[1])}`)} />,
      seg('med', X(p.q[1]), cy - bh / 2, X(p.q[1]), cy + bh / 2, { stroke: INK, strokeWidth: 3 }), text('medt', X(p.q[1]), cy - bh / 2 - 6, `Median ${num(p.q[1])}`));
    p.outs.forEach((v, i) => out.push(<path key={`o${i}`} d={`M${X(v)} ${cy - 6}l6 6-6 6-6-6z`} fill={RED} {...tip(`Outlier: ${num(v)}`)}><title>{`Outlier ${num(v)}`}</title></path>));
  } else if (p.kind === 'pareto') {
    const total = p.cats.reduce((a, c) => a + c[1], 0); const sw = pw / p.cats.length;
    const Y = (v) => T + ph - (v * ph) / 108;
    p.cats.forEach(([name, count], i) => {
      const v = (100 * count) / total;
      out.push(<rect key={`b${i}`} x={L + i * sw + sw * 0.12} y={Y(v)} width={sw * 0.76} height={h - B - Y(v)} fill={i < p.vital ? RED : '#8a8480'} {...tip(`${name}: ${count} defects, running total ${p.cum[i]} %`)}><title>{`${name} ${count}`}</title></rect>,
        text(`bt${i}`, L + (i + 0.5) * sw, h - B + 13, name));
    });
    out.push(seg('80', L, Y(80), W - R, Y(80), { stroke: ORANGE, strokeWidth: 1.4, strokeDasharray: '5 4' }), text('80t', W - R + 4, Y(80) + 3, '80%', 'start', '#9c4a06'),
      <path key="cum" d={p.cum.map((v, i) => `${i ? 'L' : 'M'}${L + (i + 0.5) * sw} ${Y(v)}`).join('')} fill="none" stroke={INK} strokeWidth="1.8" />);
    p.cum.forEach((v, i) => out.push(<circle key={`k${i}`} cx={L + (i + 0.5) * sw} cy={Y(v)} r="3" fill={INK} />, text(`kt${i}`, L + (i + 0.5) * sw, Y(v) - 7, `${v}%`)));
  } else {
    let xl = Math.min(...p.xs); let xh = Math.max(...p.xs);
    let yl = p.curveonly ? 0 : Math.min(...p.ys); let yh = p.curveonly ? (p.ymax ?? 100) : Math.max(...p.ys);     // a curve-only panel runs from 0 to its own top (100 unless it says otherwise)
    const px = p.curveonly ? 0 : (xh - xl) * 0.04; const py = p.curveonly ? 0 : (yh - yl) * 0.07;
    xl -= px; xh += px; yl -= py; yh += py;
    const X = (v) => +(L + ((v - xl) * pw) / (xh - xl)).toFixed(1);
    const Y = (v) => +(T + ((yh - v) * ph) / (yh - yl)).toFixed(1);
    for (let k = 0; k <= 4; k += 1) {
      const yv = yl + ((yh - yl) * k) / 4; const xv = xl + ((xh - xl) * k) / 4;
      out.push(text(`y${k}`, L - 5, Y(yv) + 3, String(+yv.toFixed(p.dp ?? 1)), 'end'), text(`x${k}`, X(xv), h - B + 13, String(+xv.toFixed(p.dp ?? 1))));
    }
    if (p.line) out.push(seg('fit', X(xl), Y(p.line[0] + p.line[1] * xl), X(xh), Y(p.line[0] + p.line[1] * xh), { stroke: ORANGE, strokeWidth: 1.8 }));
    if (p.curveonly) out.push(<path key="curve" d={p.xs.map((v, i) => `${i ? 'L' : 'M'}${X(v)} ${Y(p.ys[i])}`).join('')} fill="none" stroke={INK} strokeWidth="2.2" />);
    p.xs.forEach((v, i) => {
      if (!p.curveonly) out.push(<circle key={`d${i}`} cx={X(v)} cy={Y(p.ys[i])} r="3" fill={INK} />);
      out.push(<circle key={`t${i}`} cx={X(v)} cy={Y(p.ys[i])} r={big ? 7 : 4} fill="transparent" {...tip(p.tips[i])}><title>{p.tips[i]}</title></circle>);
    });
  }
  if ((big || p.curveonly) && p.xlab) out.push(text('xlab', L + pw / 2, h - 5, p.xlab + (p.ylab ? `  (up: ${p.ylab})` : '')));
  return <svg viewBox={`0 0 ${W} ${h}`} role="img" aria-label={label}>{out}</svg>;
}

const LINE_STYLE = {
  lim: { stroke: ORANGE, strokeWidth: 1.6, strokeDasharray: '5 4' }, cl: { stroke: '#8a8480', strokeWidth: 1.1 },
  zone: { stroke: '#d9d0ca', strokeWidth: 1 }, spec: { stroke: RED, strokeWidth: 1.3 },
};

function Mark({ shape, x, y, fill, title }) {
  const inner = <title>{title}</title>;
  if (shape === 'd') return <path d={`M${x} ${y - 5.5}l5.5 5.5-5.5 5.5-5.5-5.5z`} fill={fill}>{inner}</path>;
  if (shape === 's') return <rect x={x - 3.6} y={y - 3.6} width="7.2" height="7.2" fill={fill}>{inner}</rect>;
  return <circle cx={x} cy={y} r="2.8" fill={fill}>{inner}</circle>;
}

/** A series over time with its lines. `big` is the detail view: every time label, and a target to press on each point. */
function Series({ p, W, h, big, label, onPick }) {
  const L = 6; const R = big ? 96 : 76; const T = 14; const B = (p.parts ? 20 : 9) + (big ? 28 : 13);
  const n = p.y.length;
  const all = [...p.y, ...p.lines.flatMap((l) => l.v)].filter((v) => v !== null);
  let lo = Math.min(...all); let hi = Math.max(...all); const pad = (hi - lo) * 0.06 || 1; lo -= pad; hi += pad;
  if (p.log) { lo = Math.log10(Math.min(...all)) - 0.15; hi = Math.log10(Math.max(...all)) + 0.15; }
  const X = (i) => +(n > 1 ? L + 4 + (i * (W - L - R - 8)) / (n - 1) : (L + W - R) / 2).toFixed(1);
  const Y = (v) => +(T + ((hi - (p.log ? Math.log10(v) : v)) * (h - T - B)) / (hi - lo)).toFixed(1);
  const F = (v) => num(v, p.dp);
  const out = [];

  (p.bands || []).forEach((b, i) => out.push(<rect key={`band${i}`} x={L} y={Y(b[1])} width={W - L - R} height={(Y(b[0]) - Y(b[1])).toFixed(1)} fill={b[2] === 'g' ? '#2e7d4f' : '#e6b422'} opacity={b[2] === 'g' ? '.10' : '.18'} />));
  p.lines.forEach((l, k) => {
    let d = '';
    if (l.v.every((v) => v === l.v[0])) d = `M${L} ${Y(l.v[0])}H${W - R}`;
    else { let on = false; l.v.forEach((v, i) => { if (v === null) { on = false; return; } d += `${on ? 'L' : 'M'}${X(i)} ${Y(v)}`; on = true; }); }
    out.push(<path key={`line${k}`} d={d} fill="none" {...LINE_STYLE[l.k]} />);
  });
  // Line names at the right edge: moved apart when two would overlap; zone names give way first.
  const used = [];
  [...p.lines].sort((a, b) => (a.k === 'zone') - (b.k === 'zone')).forEach((l, k) => {
    // the line is named at its last value: a line may end without one (points the backend does not judge carry no limits)
    const end = [...l.v].reverse().find((v) => v !== null && v !== undefined);
    if (end === undefined) return;
    let yy = Y(end);
    const hit = used.find((u) => Math.abs(u - yy) < 9.5);
    if (hit !== undefined) { if (l.k === 'zone') return; yy = yy <= hit ? hit - 10 : hit + 10; }
    used.push(yy);
    const bare = l.k === 'zone' || l.n === 'Arm' || (p.rule && /[0-9]/.test(l.n));
    out.push(<text key={`name${k}`} x={W - R + 5} y={yy + 3.4} fontSize="9.5" fontFamily="JetBrains Mono,monospace" fill={l.k === 'lim' ? '#9c4a06' : l.k === 'spec' ? RED : GREY}>{bare ? l.n : `${l.n} ${F(end)}`}</text>);
  });
  (p.parts || []).forEach((q, k) => {
    const x = q[0] ? (X(q[0]) + X(q[0] - 1)) / 2 : L;
    if (q[0]) out.push(<path key={`split${k}`} d={`M${x} ${T}V${h - B + 3}`} stroke="#b9afa8" strokeDasharray="2 3" />);
    out.push(<text key={`part${k}`} x={x + 4} y={h - 6} fontSize="9.5" fill={GREY}>{q[1]}</text>);
  });
  let d = ''; let pen = false;
  p.y.forEach((v, i) => { if (v === null) { pen = false; return; } d += `${pen ? 'L' : 'M'}${X(i)} ${Y(v)}`; pen = true; });
  out.push(<path key="data" d={d} fill="none" stroke={INK} strokeWidth="1.4" strokeLinejoin="round" />);
  p.y.forEach((v, i) => {
    if (v === null) return;
    const red = p.red.includes(i); const warn = (p.warn || []).includes(i);
    let shape = red ? 'd' : warn ? 's' : 'c'; let fill = red ? RED : warn ? ORANGE : INK;
    if (p.cols) { const c = p.cols[i]; shape = c === 'r' ? 'd' : c === 'y' ? 's' : 'c'; fill = c === 'r' ? RED : c === 'y' ? '#c99400' : '#2e7d4f'; }
    out.push(<Mark key={`m${i}`} shape={shape} x={X(i)} y={Y(v)} fill={fill} title={`${when(p, i)}: ${F(v)}${red ? ' (signal)' : warn ? ' (warning)' : ''}`} />);
    if (p.tags) out.push(<text key={`tag${i}`} x={X(i)} y={Y(v) - 7} fontSize="9" textAnchor="middle" fill={red ? RED : GREY} fontWeight={red ? 700 : 400}>{p.tags[i]}</text>);
  });
  const base = h - (p.parts ? 19 : 3);
  const AT = p.at;
  const daily = n > 1 && AT[0][1] === AT[1][1];
  if (!big) {
    (n > 1 ? [[0, 'start', L], [n - 1, 'end', W - R]] : [[0, 'start', L]]).forEach(([i, anchor, x]) => out.push(
      <text key={`at${i}`} x={x} y={h - (p.parts ? 19 : 2)} fontSize="9" textAnchor={anchor} fill={GREY}>{AT[i][0] + (daily ? '' : ` ${AT[i][1]}`)}</text>));
  } else {
    const step = Math.max(1, Math.ceil(50 / ((W - L - R - 8) / (n - 1))));
    let day = '';
    for (let i = 0; i < n; i += step) {
      const isNew = AT[i][0] !== day; day = AT[i][0];
      out.push(<text key={`tick${i}`} x={X(i)} y={base - 11} fontSize="9" textAnchor={i ? 'middle' : 'start'} fill="#4a4745">{daily ? AT[i][0] : AT[i][1]}</text>);
      if (!daily && isNew) out.push(<text key={`day${i}`} x={X(i)} y={base} fontSize="9" fontWeight="700" textAnchor={i ? 'middle' : 'start'} fill={GREY}>{day}</text>);
    }
    p.y.forEach((v, i) => { if (v !== null) out.push(<circle key={`hit${i}`} className="hit" cx={X(i)} cy={Y(v)} r="9" data-i={i} onClick={() => onPick?.(i)}><title>{`${when(p, i)}: ${F(v)}`}</title></circle>); });
  }
  return <svg viewBox={`0 0 ${W} ${h}`} role="img" aria-label={label}>{out}</svg>;
}

export default function Draw({ panel, width = 460, height, big = false, label, onPick }) {
  const Kind = panel.kind ? Special : Series;
  return <Kind p={panel} W={width} h={height} big={big} label={label} onPick={onPick} />;
}
