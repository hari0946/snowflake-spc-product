// Define Toast, the small pop-up message that appears at the bottom of the screen.
export default function Toast({ message }) {
  // Return the pop-up.
  return (
    // Draw a box that screen readers announce politely when its text changes.
    <div role="status" aria-live="polite"
      // Fix the box at the bottom centre; slide it into view when there is a message and hide it when there is none.
      className={`fixed bottom-[calc(24px+env(safe-area-inset-bottom,0px))] left-1/2 z-20 max-w-[calc(100%-32px)] -translate-x-1/2 rounded-xl bg-solid px-5 py-3 font-bold text-white transition-[translate,visibility] duration-300 ${message ? 'visible translate-y-0' : 'invisible translate-y-40'}`}>
      {/* Show the message text. */}
      {message}
    </div>
  );
}
