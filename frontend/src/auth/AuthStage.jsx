// The left side of the front page: the brand, the headline and a moving 3D picture of control charts (design: home-3d.html).
// The picture is an illustration, not data. Without WebGL, or if the 3D code cannot be loaded, a flat drawing of a control chart is shown instead.
import { useEffect, useRef, useState } from 'react';
import baseLogo from '../assets/base-logo.png';
import BrandMark from '../components/BrandMark.jsx';

const LANES = [['M01', 'Mixing'], ['M03', 'Filling line'], ['M05', 'Packing line'], ['M07', 'Cutting cell']];
const POINTS = ['Know which machine needs attention first', 'Control charts and warning rules on every reading', 'Plain-word explanations your whole team can act on'];

export default function AuthStage() {
  const [flat, setFlat] = useState(() => !(window.WebGL2RenderingContext || window.WebGLRenderingContext));
  const stage = useRef(null);
  const canvas = useRef(null);
  const callout = useRef(null);
  const labels = useRef([]);

  useEffect(() => {
    if (flat) return undefined;
    let stop = null;
    let gone = false;
    import('./stage3d.js')
      .then(({ startStage }) => {
        if (!gone) stop = startStage({ stage: stage.current, canvas: canvas.current, labels: labels.current, callout: callout.current });
      })
      .catch(() => { if (!gone) setFlat(true); });                 // the log-in form works either way
    return () => { gone = true; stop?.(); };
  }, [flat]);

  return (
    <section ref={stage} aria-label="About ordyn" className="stage">
      {!flat && (
        <canvas ref={canvas} role="img" aria-label="Animated illustration: control charts for four machines. Lines of readings stay inside a normal range until one reading jumps above the upper limit and is flagged." />
      )}
      {flat && (
        <div className="stage-flat">
          <svg viewBox="0 0 600 300" role="img" aria-label="Illustration of a control chart with one reading above the upper limit">
            <path d="M20 60H580M20 240H580" stroke="#f58220" strokeWidth="2" strokeDasharray="8 6" fill="none" />
            <path d="M20 150H580" stroke="#8b969d" fill="none" />
            <path d="M20 160L70 130L120 175L170 140L220 165L270 120L320 155L370 130L420 20L470 150L520 125L580 145" stroke="#eef2f4" strokeWidth="3" fill="none" strokeLinejoin="round" />
            <circle cx="420" cy="20" r="9" fill="#e0382f" />
          </svg>
        </div>
      )}
      <div className="stage-scrim" />
      <div className="stage-top">
        <div className="stage-brand">
          <span className="stage-tile"><BrandMark /></span>
          <span><b>ordyn</b><small>Order in a moving process</small></span>
        </div>
        <div className="stage-plate">
          <img src={baseLogo} width="640" height="239" alt="BASE Automation Technologies, Concept to Reality. CSIA Certified" />
        </div>
      </div>
      {!flat && (
        <>
          <div className="stage-legend" aria-hidden="true">
            <span><i className="limit" />Normal range (control limits)</span>
            <span><i />Readings over time</span>
            <span><i className="dot" />Shift detected</span>
          </div>
          {LANES.map(([id, name], k) => (
            <div key={id} ref={(el) => { labels.current[k] = el; }} className="stage-lane" aria-hidden="true">{id}<em>{name}</em></div>
          ))}
          <div ref={callout} className="stage-callout" aria-hidden="true">
            <div><b>M03 · Shift detected</b><span>A reading went above the upper limit. Check what changed.</span></div>
          </div>
        </>
      )}
      <div className="stage-copy">
        <span className="stage-pill">Statistical process control powered by Snowflake</span>
        <h2>Spot the <em>shift</em> before it becomes scrap.</h2>
        <p>Every process varies. ordyn learns what normal looks like, separates everyday variation from real shifts, and tells your team what to check first.</p>
        <ul>{POINTS.map((t) => <li key={t}>{t}</li>)}</ul>
      </div>
    </section>
  );
}
