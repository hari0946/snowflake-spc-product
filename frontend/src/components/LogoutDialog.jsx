// Import the React tools for effects and references.
import { useEffect, useRef } from 'react';
// Import the Icon component to draw the log-out icon.
import Icon from './Icon.jsx';

/** "Log out of ordyn?" from the design reference. Focus stays inside it; Escape and "Stay logged in" close it. */
// Define LogoutDialog; it receives what to do on "stay" and on "log out".
export default function LogoutDialog({ onStay, onLogOut }) {
  // Create a reference to the dialog box so the code can look inside it.
  const box = useRef(null);
  // Run the code inside once, when the dialog appears.
  useEffect(() => {
    // Remember which element had the keyboard focus before the dialog opened.
    const before = document.activeElement;
    // Move the keyboard focus to the first button in the dialog.
    box.current.querySelector('button').focus();
    // When the dialog closes, give the focus back to the element that had it before.
    return () => before?.focus?.();
  // Close the effect; the empty list means it runs only once.
  }, []);
  // Define keys(), which handles key presses inside the dialog.
  const keys = (e) => {
    // If the Escape key is pressed, close the dialog by calling onStay and stop.
    if (e.key === 'Escape') { onStay(); return; }
    // Ignore every key except Tab.
    if (e.key !== 'Tab') return;
    // Collect all buttons in the dialog.
    const items = [...box.current.querySelectorAll('button')];
    // Find the button at the edge where Tab would leave the dialog (the last button, or the first when Shift is held).
    const edge = e.shiftKey ? items[0] : items[items.length - 1];
    // If the focus is on that edge button, stop the normal Tab and wrap the focus to the other end, so focus never leaves the dialog.
    if (document.activeElement === edge) { e.preventDefault(); (e.shiftKey ? items[items.length - 1] : items[0]).focus(); }
  };
  // Return the dialog.
  return (
    // Draw a full-screen dark, blurred background that centres its content.
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-[rgba(30,31,30,.55)] p-5 backdrop-blur-[5px]">
      {/* Draw the dialog box itself, marked as a modal dialog for screen readers and wired to the key handler. */}
      <div ref={box} role="dialog" aria-modal="true" aria-labelledby="logout-title" aria-describedby="logout-text" onKeyDown={keys}
        // Style the dialog box.
        className="auth-card w-full max-w-[390px] rounded-[26px_10px] border border-line bg-card px-7 py-[26px] text-center shadow-[0_40px_70px_-30px_rgba(0,0,0,.6)]">
        {/* Draw the round icon area with the log-out icon. */}
        <div className="mx-auto mb-3.5 grid size-[58px] place-items-center rounded-[18px] bg-panel2 text-brand"><Icon name="logout" className="size-7" /></div>
        {/* Show the question "Log out of ordyn?" as the dialog title. */}
        <h2 id="logout-title" className="m-0 mb-1.5 text-xl font-bold">Log out of ordyn?</h2>
        {/* Explain that the person must log in again to see their plant. */}
        <p id="logout-text" className="m-0 mb-5 text-[13.5px] leading-relaxed text-mut">You will need to log in again to see your plant.</p>
        {/* Draw a two-column row for the buttons. */}
        <div className="grid grid-cols-2 gap-2.5">
          {/* Draw the "Stay logged in" button, which calls onStay. */}
          <button type="button" onClick={onStay} className="min-h-11 rounded-full border border-line bg-card text-[13px] text-fg">Stay logged in</button>
          {/* Draw the red "Log out" button, which calls onLogOut. */}
          <button type="button" onClick={onLogOut} className="min-h-11 rounded-full border border-[#c9302a] bg-[#c9302a] text-[13px] text-white">Log out</button>
        </div>
      </div>
    </div>
  );
}
