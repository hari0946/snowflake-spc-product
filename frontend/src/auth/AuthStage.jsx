// The left side of the front page: the brand, the headline and a moving 3D picture of control charts (design: home-3d.html).
// The picture is an illustration, not data. Without WebGL, or if the 3D code cannot be loaded, a flat drawing of a control chart is shown instead.
// Import React tools for effects, references and state.
import { useEffect, useRef, useState } from 'react';
// Import the BASE company logo picture.
import baseLogo from '../assets/base-logo.png';
// Import the ordyn logo component.
import BrandMark from '../components/BrandMark.jsx';

// List the four machine labels (id and name) that are written on the 3D picture.
const LANES = [['M01', 'Mixing'], ['M03', 'Filling line'], ['M05', 'Packing line'], ['M07', 'Cutting cell']];
// List the three selling points shown under the headline.
const POINTS = ['Know which machine needs attention first', 'Control charts and warning rules on every reading', 'Plain-word explanations your whole team can act on'];

// Define AuthStage, the left side of the front page with the 3D picture and the headline.
export default function AuthStage() {
  // Store whether to show the flat drawing instead of 3D; it starts true when the browser has no WebGL support.
  const [flat, setFlat] = useState(() => !(window.WebGL2RenderingContext || window.WebGLRenderingContext));
  // Create a reference to the whole picture area.
  const stage = useRef(null);
  // Create a reference to the drawing surface (canvas) used for 3D.
  const canvas = useRef(null);
  // Create a reference to the callout box that points at the problem reading.
  const callout = useRef(null);
  // Create a reference to the list of machine labels.
  const labels = useRef([]);

  // Run the code inside when the page first loads, and again if the flat setting changes.
  useEffect(() => {
    // If we are showing the flat drawing, do nothing and return nothing to clean up.
    if (flat) return undefined;
    // Prepare a variable that will later hold the function that stops the animation.
    let stop = null;
    // Prepare a flag that becomes true if the page leaves before the 3D code has loaded.
    let gone = false;
    // Load the 3D code only now, so people who never see this page do not download it.
    import('./stage3d.js')
      // When the 3D code has loaded, take out its startStage function.
      .then(({ startStage }) => {
        // If the page is still here, start the animation and keep the function that stops it.
        if (!gone) stop = startStage({ stage: stage.current, canvas: canvas.current, labels: labels.current, callout: callout.current });
      })
      // If the 3D code cannot load, show the flat drawing instead; the log-in form works either way.
      .catch(() => { if (!gone) setFlat(true); });                 // the log-in form works either way
    // When the page leaves, set the flag and stop the animation.
    return () => { gone = true; stop?.(); };
  // Close the effect and run it again only when the flat setting changes.
  }, [flat]);

  // Return the picture area.
  return (
    // Draw the main section, named "About ordyn" for screen readers.
    <section ref={stage} aria-label="About ordyn" className="stage">
      {/* If 3D is allowed... */}
      {!flat && (
        // ...draw the canvas that the 3D animation paints on, with a text description for screen readers.
        <canvas ref={canvas} role="img" aria-label="Animated illustration: control charts for four machines. Lines of readings stay inside a normal range until one reading jumps above the upper limit and is flagged." />
      )}
      {/* If the flat drawing is needed... */}
      {flat && (
        // ...draw a box that holds it.
        <div className="stage-flat">
          {/* Draw the flat control chart as a picture (SVG). */}
          <svg viewBox="0 0 600 300" role="img" aria-label="Illustration of a control chart with one reading above the upper limit">
            {/* Draw the two dashed orange limit lines. */}
            <path d="M20 60H580M20 240H580" stroke="#f58220" strokeWidth="2" strokeDasharray="8 6" fill="none" />
            {/* Draw the grey centre line. */}
            <path d="M20 150H580" stroke="#8b969d" fill="none" />
            {/* Draw the white line of readings that jumps up at one point. */}
            <path d="M20 160L70 130L120 175L170 140L220 165L270 120L320 155L370 130L420 20L470 150L520 125L580 145" stroke="#eef2f4" strokeWidth="3" fill="none" strokeLinejoin="round" />
            {/* Draw the red dot on the reading that went out of range. */}
            <circle cx="420" cy="20" r="9" fill="#e0382f" />
          </svg>
        </div>
      )}
      {/* Draw a dark fade at the bottom so the text stays readable over the picture. */}
      <div className="stage-scrim" />
      {/* Draw the top bar that holds the brand and the logo plate. */}
      <div className="stage-top">
        {/* Draw the brand area. */}
        <div className="stage-brand">
          {/* Show the logo tile with the ordyn logo. */}
          <span className="stage-tile"><BrandMark /></span>
          {/* Show the name "ordyn" and the tagline. */}
          <span><b>ordyn</b><small>Order in a moving process</small></span>
        </div>
        {/* Draw the white plate that holds the BASE logo. */}
        <div className="stage-plate">
          {/* Show the BASE logo with its description for screen readers. */}
          <img src={baseLogo} width="640" height="239" alt="BASE Automation Technologies, Concept to Reality. CSIA Certified" />
        </div>
      </div>
      {/* If 3D is allowed, also draw the extra labels that belong to the animation. */}
      {!flat && (
        // Open an empty wrapper so several elements can be returned.
        <>
          {/* Draw the legend box (hidden from screen readers because it only explains the picture). */}
          <div className="stage-legend" aria-hidden="true">
            {/* Legend line: the dashed orange line is the normal range, the control limits. */}
            <span><i className="limit" />Normal range (control limits)</span>
            {/* Legend line: the white line is the readings over time. */}
            <span><i />Readings over time</span>
            {/* Legend line: the red dot is a shift that was detected. */}
            <span><i className="dot" />Shift detected</span>
          </div>
          {/* Go through the machine list and draw one label for each machine. */}
          {LANES.map(([id, name], k) => (
            // Draw one machine label and save it in the labels list so the animation can move it.
            <div key={id} ref={(el) => { labels.current[k] = el; }} className="stage-lane" aria-hidden="true">{id}<em>{name}</em></div>
          ))}
          {/* Draw the callout box that the animation moves next to the problem reading. */}
          <div ref={callout} className="stage-callout" aria-hidden="true">
            {/* Write the callout text: a reading went above the upper limit, check what changed. */}
            <div><b>M03 · Shift detected</b><span>A reading went above the upper limit. Check what changed.</span></div>
          </div>
        </>
      )}
      {/* Draw the text block at the bottom left. */}
      <div className="stage-copy">
        {/* Show the small pill "Statistical process control powered by Snowflake". */}
        <span className="stage-pill">Statistical process control powered by Snowflake</span>
        {/* Show the big headline with the word "shift" highlighted. */}
        <h2>Spot the <em>shift</em> before it becomes scrap.</h2>
        {/* Show the short explanation paragraph. */}
        <p>Every process varies. ordyn learns what normal looks like, separates everyday variation from real shifts, and tells your team what to check first.</p>
        {/* Show the three selling points as a list, one item for each text in POINTS. */}
        <ul>{POINTS.map((t) => <li key={t}>{t}</li>)}</ul>
      </div>
    </section>
  );
}
