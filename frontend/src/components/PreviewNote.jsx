/** Shown on every screen that is built but not yet connected to the backend. */
// Define PreviewNote, a small dashed note shown on screens that are not yet connected to the backend.
export default function PreviewNote({ children, className = '' }) {
  // Return the note.
  return (
    // Draw the note as a paragraph with the "note" role and the orange dashed style, plus any extra CSS class.
    <p role="note" className={`m-0 rounded-[12px] border border-dashed border-orange bg-card px-3.5 py-2 text-[12.5px] font-semibold text-orange-ink ${className}`}>
      {/* Show whatever text was placed inside the component. */}
      {children}
    </p>
  );
}
