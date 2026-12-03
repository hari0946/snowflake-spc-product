import { GROUP_COLOUR } from './menu.js';

export default function StatCard({ card, state, index }) {
  const colour = GROUP_COLOUR[card.g];
  const long = state.kind === 'value' && state.value.length > 9;
  return (
    <article aria-busy={state.kind === 'loading'} data-card={card.name} data-state={state.kind}
      className="stat-card flex min-w-0 animate-rise flex-col justify-between gap-1.5 rounded-[18px_8px] border border-l-4 border-line bg-card px-3.5 py-[11px] shadow-[0_20px_44px_-34px_rgba(44,46,45,.5)] transition-[transform,box-shadow] duration-200 hover:-translate-y-[5px] hover:shadow-[0_30px_50px_-30px_rgba(44,46,45,.5)]"
      style={{ borderLeftColor: colour, animationDelay: `${Math.min(index * 20, 400)}ms` }}>
      <h3 className="m-0 text-[13px] font-semibold leading-[1.35]">{card.name}</h3>
      {state.kind === 'loading' && (
        <div className="py-1" role="status"><span className="block h-4 w-2/3 animate-pulse rounded bg-soft" /><span className="sr-only">Calculating</span></div>
      )}
      {state.kind === 'value' && (
        <div>
          <div className={`font-mono font-semibold leading-tight tabular-nums [overflow-wrap:anywhere] ${long ? 'text-[15px]' : 'text-xl'} ${state.dim ? 'text-mut' : ''}`}>{state.value}</div>
        </div>
      )}
      {state.kind === 'none' && (
        <div>
          <div className="font-mono text-xl font-semibold leading-tight text-mut" aria-label="no single number">{'—'}</div>
          <p className={`m-0 mt-1 text-[11.5px] leading-snug ${state.failed ? 'text-bad' : 'text-mut'}`} title={state.code ? `${state.code}: ${state.reason}` : state.reason}>{state.reason}</p>
        </div>
      )}
    </article>
  );
}
