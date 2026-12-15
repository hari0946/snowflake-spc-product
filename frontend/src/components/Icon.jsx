// Import ICONS, the table that holds the drawing path of every icon.
import { ICONS } from './iconPaths.js';

// Define Icon, which draws one icon chosen by name, with an optional CSS class.
export default function Icon({ name, className = '' }) {
  // Return the picture of the icon.
  return (
    // Start a 24 by 24 drawing with round line ends; its colour follows the text colour and screen readers skip it.
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" className={className}>
      {/* Draw the shape of the chosen icon using its path from the table. */}
      <path d={ICONS[name]} />
    </svg>
  );
}
