// Import GROUP_COLOUR so each card can take the colour of its group.
import { GROUP_COLOUR } from './menu.js';

// Define StatCard, one card of the Statistics page; it receives the card, its current state and its position.
export default function StatCard({ card, state, index }) {
  // Look up the colour of this card's group.
  const colour = GROUP_COLOUR[card.g];
  // Work out whether the shown value is long (more than 9 characters) so it can be drawn in a smaller font.
  const long = state.kind === 'value' && state.value.length > 9;
  // Return the card.
  return (
    // Draw the card as an article; mark it busy while loading and record its name and state for testing.
    <article aria-busy={state.kind === 'loading'} data-card={card.name} data-state={state.kind}
      // Style the card: rounded box, coloured left border, a rising animation and a lift effect on hover.
      className="stat-card flex min-w-0 animate-rise flex-col justify-between gap-1.5 rounded-[18px_8px] border border-l-4 border-line bg-card px-3.5 py-[11px] shadow-[0_20px_44px_-34px_rgba(44,46,45,.5)] transition-[transform,box-shadow] duration-200 hover:-translate-y-[5px] hover:shadow-[0_30px_50px_-30px_rgba(44,46,45,.5)]"
      // Set the left border colour from the group and delay the rise animation by the card's position, up to 400 ms.
      style={{ borderLeftColor: colour, animationDelay: `${Math.min(index * 20, 400)}ms` }}>
      {/* Show the card's name as its heading. */}
      <h3 className="m-0 text-[13px] font-semibold leading-[1.35]">{card.name}</h3>
      {/* While the card is loading... */}
      {state.kind === 'loading' && (
        // ...show a pulsing grey bar and a hidden "Calculating" label for screen readers.
        <div className="py-1" role="status"><span className="block h-4 w-2/3 animate-pulse rounded bg-soft" /><span className="sr-only">Calculating</span></div>
      )}
      {/* When the card has a value... */}
      {state.kind === 'value' && (
        // ...open a box for it.
        <div>
          {/* Show the value in a monospace font; use a smaller size when it is long and a grey colour when it is a dimmed value. */}
          <div className={`font-mono font-semibold leading-tight tabular-nums [overflow-wrap:anywhere] ${long ? 'text-[15px]' : 'text-xl'} ${state.dim ? 'text-mut' : ''}`}>{state.value}</div>
        </div>
      )}
      {/* When the card has no single number... */}
      {state.kind === 'none' && (
        // ...open a box for it.
        <div>
          {/* Show a dash, with a label that says there is no single number. */}
          <div className="font-mono text-xl font-semibold leading-tight text-mut" aria-label="no single number">{'—'}</div>
          {/* Show the reason in small text (red if the calculation failed) and put the error code and reason in the hover tooltip. */}
          <p className={`m-0 mt-1 text-[11.5px] leading-snug ${state.failed ? 'text-bad' : 'text-mut'}`} title={state.code ? `${state.code}: ${state.reason}` : state.reason}>{state.reason}</p>
        </div>
      )}
    </article>
  );
}
