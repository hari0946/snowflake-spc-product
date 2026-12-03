import baseLogo from '../assets/base-logo.png';
import BrandMark from './BrandMark.jsx';
import Icon from './Icon.jsx';
import { LATER, LATER_TOP, STAT_GROUPS } from './menu.js';

function SectionTitle({ children }) {
  return (
    <p className="m-0 mx-0.5 flex shrink-0 items-center gap-2.5 whitespace-nowrap px-1.5 text-[10px] font-bold uppercase tracking-[.18em] text-mut nav:mx-0 nav:mt-4 nav:mb-1.5 nav:after:h-px nav:after:flex-1 nav:after:bg-gradient-to-r nav:after:from-side-edge nav:after:to-transparent">
      {children}
    </p>
  );
}

function Item({ icon, label, count, current, onClick }) {
  return (
    <button type="button" onClick={onClick} aria-current={current ? 'page' : undefined}
      className={`group flex min-h-[42px] shrink-0 items-center gap-[11px] whitespace-nowrap rounded-[13px] py-[5px] pr-2.5 pl-1.5 text-left text-[13px] leading-snug !font-semibold transition-colors nav:w-full nav:whitespace-normal ${current
        ? 'bg-solid text-white shadow-[0_12px_22px_-14px_rgba(44,46,45,.85)]' : 'text-fg hover:bg-panel2'}`}>
      <span className={`grid size-[30px] shrink-0 place-items-center rounded-[10px] ${current ? 'bg-[#c9302a] text-white' : 'bg-soft text-mut group-hover:text-brand'}`}>
        <Icon name={icon} className="size-4" />
      </span>
      <span className="min-w-0 flex-1">{label}</span>
      {count !== null && count !== undefined && (
        <em className={`min-w-[18px] rounded-full px-[7px] py-0.5 text-center font-mono text-[10.5px] font-semibold not-italic ${current ? 'bg-orange text-[#111]' : 'bg-soft text-mut'}`}>{count}</em>
      )}
    </button>
  );
}

function LaterSections({ sections, onLater, current }) {
  return sections.map((section) => (
    <div key={section.title} className="contents">
      <SectionTitle>{section.title}</SectionTitle>
      {section.items.map(([label, count, icon]) => (
        <Item key={label} icon={icon} label={label} count={count} current={current === label} onClick={() => onLater(label)} />
      ))}
    </div>
  ));
}

export default function Sidebar({ group, current, total, onGroup, onLater, user }) {
  return (
    <nav aria-label="Main"
      className="flex items-center gap-2.5 overflow-x-auto border-b border-side-edge [background:var(--side-bg)] px-3 py-2.5 nav:sticky nav:top-0 nav:h-screen nav:flex-col nav:items-stretch nav:gap-0 nav:self-start nav:overflow-hidden nav:border-r nav:border-b-0 nav:px-0 nav:pt-3.5 nav:pb-0 nav:shadow-[12px_0_34px_-28px_rgba(44,46,45,.35)]">
      <div className="flex shrink-0 items-center overflow-hidden rounded-[14px_6px] border border-side-edge bg-panel shadow-[0_16px_30px_-22px_rgba(44,46,45,.55)] nav:mx-3.5 nav:mb-2.5 nav:block nav:rounded-[22px_8px]">
        <div className="flex items-center gap-2 px-3 py-2 text-white nav:gap-3 nav:px-4 nav:py-[15px] [background:linear-gradient(115deg,#2c2e2d_0_87%,#c9302a_87%_97%,#f58220_97%)]">
          <BrandMark className="size-[30px] rounded-[9px] bg-white p-1 nav:size-10 nav:rounded-xl nav:p-1.5" />
          <span className="flex flex-col gap-px">
            <b className="font-display text-lg leading-[1.1] tracking-[.035em] nav:text-2xl">ordyn</b>
            <small className="hidden whitespace-nowrap text-[9px] font-semibold uppercase leading-[1.4] tracking-[.07em] text-[#e9e2dc] nav:block">Order in moving process</small>
          </span>
        </div>
        <div className="bg-white px-2.5 py-1 nav:px-4 nav:pt-[11px] nav:pb-2.5">
          <img src={baseLogo} width="640" height="239" alt="BASE Automation Technologies, Concept to Reality. CSIA Certified" className="h-[34px] w-auto max-w-none nav:h-auto nav:w-full" />
        </div>
      </div>

      <div className="flex shrink-0 items-center gap-0.5 nav:min-h-0 nav:flex-1 nav:shrink nav:flex-col nav:items-stretch nav:overflow-y-auto nav:px-3.5 nav:pt-0.5 nav:pb-[22px] [scrollbar-width:thin]">
        <LaterSections sections={LATER_TOP} onLater={onLater} current={current} />
        <SectionTitle>Statistics</SectionTitle>
        <Item icon="all" label="All statistics" count={total} current={group === 'all'} onClick={() => onGroup('all')} />
        {STAT_GROUPS.map(([key, name, count]) => (
          <Item key={key} icon={key} label={name} count={count} current={group === key} onClick={() => onGroup(key)} />
        ))}
        <LaterSections sections={LATER} onLater={onLater} current={current} />
      </div>

      {/* The account that is logged in, as the backend named it. */}
      <div data-account className="flex shrink-0 items-center gap-2.5 nav:mx-3.5 nav:border-t nav:border-side-edge nav:pt-[11px] nav:pb-[13px]">
        <span aria-hidden="true" className="hidden size-9 shrink-0 place-items-center rounded-[12px_5px] bg-solid font-display text-[13px] font-bold uppercase text-white nav:grid">{(user?.name ?? '?').trim().charAt(0) || '?'}</span>
        <span className="hidden min-w-0 flex-1 text-[11.5px] leading-snug text-mut nav:block"><b className="block truncate text-[13px] text-fg">{user ? user.name : 'No one signed in'}</b><span className="block truncate">{user ? user.email : ''}</span></span>
        {user && <button type="button" onClick={() => onLater('Log out')} className="min-h-[34px] shrink-0 whitespace-nowrap rounded-full border border-line bg-card px-3 text-[11.5px] text-brand">Log out</button>}
      </div>
    </nav>
  );
}
