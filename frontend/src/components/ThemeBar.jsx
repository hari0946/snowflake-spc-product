// Export THEMES, the three colour themes as pairs of an internal name and the label shown to people.
export const THEMES = [['light', 'Light'], ['room', 'Control room'], ['contrast', 'High contrast']];

// Define ThemeBar, the switch that lets a person pick a theme; it receives the current theme and a function to change it.
export default function ThemeBar({ theme, onTheme }) {
  // Return the switch.
  return (
    // Draw an outer row that is full width on small screens and right-aligned on wider ones.
    <div className="flex justify-stretch min-[521px]:justify-end">
      {/* Draw the rounded box that holds the label and the buttons. */}
      <div className="inline-flex w-full flex-wrap items-center justify-center gap-2.5 rounded-[18px] border border-line bg-card p-2 text-[12.5px] text-mut shadow-[0_12px_24px_-20px_rgba(44,46,45,.6)] min-[521px]:w-auto min-[521px]:rounded-full min-[521px]:py-1.5 min-[521px]:pr-1.5 min-[521px]:pl-4">
        {/* Show the word "Theme" as the label of the group. */}
        <span id="themelbl">Theme</span>
        {/* Draw the group of buttons and link it to the label for screen readers. */}
        <div className="flex overflow-hidden rounded-full border border-line" role="group" aria-labelledby="themelbl">
          {/* Go through the list of themes and draw one button for each. */}
          {THEMES.map(([key, label], i) => (
            // Mark the button as pressed when it is the current theme, and call onTheme with its name when clicked.
            <button key={key} type="button" aria-pressed={theme === key} onClick={() => onTheme(key)}
              // Style the button; the chosen theme is red with white bold text.
              className={`px-2.5 py-2 text-[12.5px] min-[521px]:px-[15px] ${i ? 'border-l border-line' : ''} ${theme === key ? 'bg-[#c9302a] !font-bold text-white' : 'bg-transparent !font-semibold text-fg'}`}>
              {/* Show the theme label inside the button. */}
              {label}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
