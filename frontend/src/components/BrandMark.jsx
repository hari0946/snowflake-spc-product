// Define the ordyn logo as a component that accepts an optional CSS class.
export default function BrandMark({ className }) {
  // Return the picture of the logo.
  return (
    // Start a 32 by 32 drawing (SVG) that screen readers skip because it is only decoration.
    <svg viewBox="0 0 32 32" aria-hidden="true" className={className}>
      {/* Draw the two orange dashed-style limit lines, one at the top and one at the bottom. */}
      <path d="M3 6H29M3 26H29" fill="none" stroke="#f58220" strokeWidth="2.6" strokeLinecap="round" />
      {/* Draw the dark line that zig-zags like a chart reading. */}
      <path d="M5 19L12 13L19 18L27 12" fill="none" stroke="#2c2e2e" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
      {/* Draw three dark dots on that line. */}
      <circle cx="5" cy="19" r="3" fill="#2c2e2e" /><circle cx="12" cy="13" r="3" fill="#2c2e2e" /><circle cx="19" cy="18" r="3" fill="#2c2e2e" />
      {/* Draw the red dot that marks the reading that went out of range. */}
      <circle cx="27" cy="12" r="3.6" fill="#c9302a" />
    </svg>
  );
}
