// Import the BASE company logo picture.
import baseLogo from '../assets/base-logo.png';
// Import the ordyn logo component.
import BrandMark from './BrandMark.jsx';
// Import the Icon component.
import Icon from './Icon.jsx';
// Import the menu lists.
import { LATER, LATER_TOP, STAT_GROUPS } from './menu.js';

// Define SectionTitle, the small heading above a group of menu entries.
function SectionTitle({ children }) {
  // Return the heading.
  return (
    // Draw the heading paragraph with its small capital style and a fading line after it.
    <p className="m-0 mx-0.5 flex shrink-0 items-center gap-2.5 whitespace-nowrap px-1.5 text-[10px] font-bold uppercase tracking-[.18em] text-mut nav:mx-0 nav:mt-4 nav:mb-1.5 nav:after:h-px nav:after:flex-1 nav:after:bg-gradient-to-r nav:after:from-side-edge nav:after:to-transparent">
      {/* Show the title text. */}
      {children}
    </p>
  );
}

// Define Item, one clickable menu entry with an icon, a label and an optional count.
function Item({ icon, label, count, current, onClick }) {
  // Return the entry.
  return (
    // Draw a button that is marked as the current page when it is chosen.
    <button type="button" onClick={onClick} aria-current={current ? 'page' : undefined}
      // Style the button; it looks different when it is the current entry.
      className={`group flex min-h-[42px] shrink-0 items-center gap-[11px] whitespace-nowrap rounded-[13px] py-[5px] pr-2.5 pl-1.5 text-left text-[13px] leading-snug !font-semibold transition-colors nav:w-full nav:whitespace-normal ${current
        ? 'bg-solid text-white shadow-[0_12px_22px_-14px_rgba(44,46,45,.85)]' : 'text-fg hover:bg-panel2'}`}>
      {/* Draw the small icon tile, coloured red when current. */}
      <span className={`grid size-[30px] shrink-0 place-items-center rounded-[10px] ${current ? 'bg-[#c9302a] text-white' : 'bg-soft text-mut group-hover:text-brand'}`}>
        {/* Draw the icon inside the tile. */}
        <Icon name={icon} className="size-4" />
      </span>
      {/* Show the label text. */}
      <span className="min-w-0 flex-1">{label}</span>
      {/* If there is a count... */}
      {count !== null && count !== undefined && (
        // ...show it in a small rounded badge.
        <em className={`min-w-[18px] rounded-full px-[7px] py-0.5 text-center font-mono text-[10.5px] font-semibold not-italic ${current ? 'bg-orange text-[#111]' : 'bg-soft text-mut'}`}>{count}</em>
      )}
    </button>
  );
}

// Define LaterSections, which draws menu sections for the pages beyond Statistics.
function LaterSections({ sections, onLater, current }) {
  // Go through the sections and draw one block for each.
  return sections.map((section) => (
    // Draw the block for one section, using its title as the key.
    <div key={section.title} className="contents">
      {/* Show the section title. */}
      <SectionTitle>{section.title}</SectionTitle>
      {/* Go through the entries of this section. */}
      {section.items.map(([label, count, icon]) => (
        // Draw each entry; clicking it calls onLater with its label.
        <Item key={label} icon={icon} label={label} count={count} current={current === label} onClick={() => onLater(label)} />
      ))}
    </div>
  ));
}

// Define Sidebar, the left-hand menu; it receives the open group, current entry, total, callbacks and the user.
export default function Sidebar({ group, current, total, onGroup, onLater, user }) {
  // Return the menu.
  return (
    // Draw the navigation area, named "Main" for screen readers.
    <nav aria-label="Main"
      // Style it: a top bar on small screens and a tall side column on wide screens.
      className="flex items-center gap-2.5 overflow-x-auto border-b border-side-edge [background:var(--side-bg)] px-3 py-2.5 nav:sticky nav:top-0 nav:h-screen nav:flex-col nav:items-stretch nav:gap-0 nav:self-start nav:overflow-hidden nav:border-r nav:border-b-0 nav:px-0 nav:pt-3.5 nav:pb-0 nav:shadow-[12px_0_34px_-28px_rgba(44,46,45,.35)]">
      {/* Draw the box that holds the logos. */}
      <div className="flex shrink-0 items-center overflow-hidden rounded-[14px_6px] border border-side-edge bg-panel shadow-[0_16px_30px_-22px_rgba(44,46,45,.55)] nav:mx-3.5 nav:mb-2.5 nav:block nav:rounded-[22px_8px]">
        {/* Draw the dark banner with the ordyn name. */}
        <div className="flex items-center gap-2 px-3 py-2 text-white nav:gap-3 nav:px-4 nav:py-[15px] [background:linear-gradient(115deg,#2c2e2d_0_87%,#c9302a_87%_97%,#f58220_97%)]">
          {/* Show the ordyn logo. */}
          <BrandMark className="size-[30px] rounded-[9px] bg-white p-1 nav:size-10 nav:rounded-xl nav:p-1.5" />
          {/* Draw a column for the name and tagline. */}
          <span className="flex flex-col gap-px">
            {/* Show the name "ordyn". */}
            <b className="font-display text-lg leading-[1.1] tracking-[.035em] nav:text-2xl">ordyn</b>
            {/* Show the tagline "Order in moving process" (wide screens only). */}
            <small className="hidden whitespace-nowrap text-[9px] font-semibold uppercase leading-[1.4] tracking-[.07em] text-[#e9e2dc] nav:block">Order in moving process</small>
          </span>
        </div>
        {/* Draw the white box for the BASE logo. */}
        <div className="bg-white px-2.5 py-1 nav:px-4 nav:pt-[11px] nav:pb-2.5">
          {/* Show the BASE logo with its description for screen readers. */}
          <img src={baseLogo} width="640" height="239" alt="BASE Automation Technologies, Concept to Reality. CSIA Certified" className="h-[34px] w-auto max-w-none nav:h-auto nav:w-full" />
        </div>
      </div>

      {/* Draw the scrollable list of menu entries. */}
      <div className="flex shrink-0 items-center gap-0.5 nav:min-h-0 nav:flex-1 nav:shrink nav:flex-col nav:items-stretch nav:overflow-y-auto nav:px-3.5 nav:pt-0.5 nav:pb-[22px] [scrollbar-width:thin]">
        {/* Draw the entries for the top sections (Overview and Data). */}
        <LaterSections sections={LATER_TOP} onLater={onLater} current={current} />
        {/* Show the heading "Statistics". */}
        <SectionTitle>Statistics</SectionTitle>
        {/* Draw the "All statistics" entry with the total count. */}
        <Item icon="all" label="All statistics" count={total} current={group === 'all'} onClick={() => onGroup('all')} />
        {/* Go through the statistics groups. */}
        {STAT_GROUPS.map(([key, name, count]) => (
          // Draw one entry for each group; clicking it chooses that group.
          <Item key={key} icon={key} label={name} count={count} current={group === key} onClick={() => onGroup(key)} />
        ))}
        {/* Draw the sections below the statistics (charts, warnings, account, more). */}
        <LaterSections sections={LATER} onLater={onLater} current={current} />
      </div>

      {/* The account that is logged in, as the backend named it. */}
      {/* Draw the account box at the bottom. */}
      <div data-account className="flex shrink-0 items-center gap-2.5 nav:mx-3.5 nav:border-t nav:border-side-edge nav:pt-[11px] nav:pb-[13px]">
        {/* Draw a round badge with the first letter of the user's name (or a question mark). */}
        <span aria-hidden="true" className="hidden size-9 shrink-0 place-items-center rounded-[12px_5px] bg-solid font-display text-[13px] font-bold uppercase text-white nav:grid">{(user?.name ?? '?').trim().charAt(0) || '?'}</span>
        {/* Show the user's name and email, or "No one signed in". */}
        <span className="hidden min-w-0 flex-1 text-[11.5px] leading-snug text-mut nav:block"><b className="block truncate text-[13px] text-fg">{user ? user.name : 'No one signed in'}</b><span className="block truncate">{user ? user.email : ''}</span></span>
        {/* If someone is logged in, show a "Log out" button. */}
        {user && <button type="button" onClick={() => onLater('Log out')} className="min-h-[34px] shrink-0 whitespace-nowrap rounded-full border border-line bg-card px-3 text-[11.5px] text-brand">Log out</button>}
      </div>
    </nav>
  );
}
