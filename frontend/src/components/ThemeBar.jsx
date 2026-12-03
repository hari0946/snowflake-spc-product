export const THEMES = [['light', 'Light'], ['room', 'Control room'], ['contrast', 'High contrast']];

export default function ThemeBar({ theme, onTheme }) {
  return (
    <div className="flex justify-stretch min-[521px]:justify-end">
      <div className="inline-flex w-full flex-wrap items-center justify-center gap-2.5 rounded-[18px] border border-line bg-card p-2 text-[12.5px] text-mut shadow-[0_12px_24px_-20px_rgba(44,46,45,.6)] min-[521px]:w-auto min-[521px]:rounded-full min-[521px]:py-1.5 min-[521px]:pr-1.5 min-[521px]:pl-4">
        <span id="themelbl">Theme</span>
        <div className="flex overflow-hidden rounded-full border border-line" role="group" aria-labelledby="themelbl">
          {THEMES.map(([key, label], i) => (
            <button key={key} type="button" aria-pressed={theme === key} onClick={() => onTheme(key)}
              className={`px-2.5 py-2 text-[12.5px] min-[521px]:px-[15px] ${i ? 'border-l border-line' : ''} ${theme === key ? 'bg-[#c9302a] !font-bold text-white' : 'bg-transparent !font-semibold text-fg'}`}>
              {label}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
