// Define Notice, a box that shows a message; tone can be "info" or "error", and it can have a title, text and an action button.
export default function Notice({ tone = 'info', title, children, action }) {
  // Work out whether this notice is an error.
  const error = tone === 'error';
  // Return the box.
  return (
    // Draw the box; errors are announced as alerts and other notices as polite status messages.
    <div role={error ? 'alert' : 'status'}
      // Style the box: a red border for an error, a dashed border for information.
      className={`flex flex-wrap items-center justify-between gap-3 rounded-[14px] border px-[18px] py-3.5 ${error ? 'border-bad bg-card' : 'border-dashed border-line bg-card'}`}>
      {/* Draw the area that holds the text. */}
      <div className="min-w-0">
        {/* Show the title in bold, in red if it is an error. */}
        <b className={`block font-display text-[14px] font-semibold ${error ? 'text-bad' : ''}`}>{title}</b>
        {/* If there is text, show it under the title and let long words wrap. */}
        {children && <span className="block text-[13px] text-mut [overflow-wrap:anywhere]">{children}</span>}
      </div>
      {/* Show the action (for example a button) after the text, if one was given. */}
      {action}
    </div>
  );
}
