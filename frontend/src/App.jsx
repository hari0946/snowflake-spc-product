// Import the React tools used here: lazy loading, state, effects, callbacks and refs.
import { Suspense, lazy, useCallback, useEffect, useRef, useState } from 'react';
// Import the dialog that asks "Do you want to log out?".
import LogoutDialog from './components/LogoutDialog.jsx';
// Import the left-hand menu.
import Sidebar from './components/Sidebar.jsx';
// Import the theme switch component and the list of available themes.
import ThemeBar, { THEMES } from './components/ThemeBar.jsx';
// Import the small message that pops up at the bottom of the screen.
import Toast from './components/Toast.jsx';
// Import the Statistics page.
import Statistics from './pages/Statistics.jsx';
// Import the Upload page.
import Upload from './pages/Upload.jsx';
// Import the menu lists for chart groups and rule groups.
import { CHART_GROUPS, RULE_GROUPS } from './components/menu.js';
// Import CARDS, the list of statistic cards, which is only used to count them.
import { CARDS } from './stats/cards.js';

// Define the Charts page so it is downloaded only when someone opens it, which makes the first load faster.
const Charts = lazy(() => import('./pages/Charts.jsx'));                 // sample drawings are loaded only when their page is opened
// Define the Warnings page so it is downloaded only when it is opened.
const Warnings = lazy(() => import('./pages/Warnings.jsx'));
// Define the Plant health page so it is downloaded only when it is opened.
const PlantHealth = lazy(() => import('./pages/PlantHealth.jsx'));

// The theme is a per-viewer convenience: a blocked or empty storage must not break the page.

/** The built pages: banner title and the line under the page. */
// Create PAGES, a lookup table that gives each page its banner title and footer text.
const PAGES = {
  // The statistics page only needs a title.
  stats: { title: 'Statistics' },
  // The plant health page only needs a title.
  plant: { title: 'Plant health' },
  // The upload page has a title and no footer text.
  upload: { title: 'Upload CSV', foot: null },
  // The charts page has a title and a footer that says where the data comes from and that times are UTC.
  charts: { title: 'Charts', foot: 'Charts come from the SPC backend and your stored readings. Times are UTC.' },
  // The warnings page has a title and a footer that says where the warnings come from.
  rules: { title: 'Warnings', foot: 'Stored warnings come from the SPC backend. The rule pictures are sample data from the design.' },
};
/** Menu entry -> [the page it opens, the group it shows]. */
// Create ENTRIES, a lookup table that links each menu entry to the page it opens and the group it shows.
const ENTRIES = {
  // Add the Plant health, Upload and All charts entries, and one entry per chart group built from the CHART_GROUPS list.
  'Plant health': ['plant', 'all'], 'Upload CSV': ['upload', 'all'], 'All charts': ['charts', 'all'], ...Object.fromEntries(CHART_GROUPS.map(([key, name]) => [name, ['charts', key]])),
  // Add the All rules entry, and one entry per rule group built from the RULE_GROUPS list.
  'All rules': ['rules', 'all'], ...Object.fromEntries(RULE_GROUPS.map(([key, name]) => [name, ['rules', key]])),
};

// Define a function that reads the theme the person chose last time.
const savedTheme = () => {
  // Try to read the saved theme from the browser; use it if it is a known theme, otherwise (or if reading fails) use "light".
  try { const t = localStorage.getItem('ordyn-theme'); return THEMES.some(([k]) => k === t) ? t : 'light'; } catch { return 'light'; }
};

// Define the App component, which receives the logged-in user and a function to call on log out (with safe defaults).
export default function App({ user = null, onLogOut = () => {} }) {
  // Store the current theme in state, starting from the saved theme.
  const [theme, setTheme] = useState(savedTheme);
  // Store a counter that goes up after an upload so the Statistics page loads the parameter list again.
  const [dataVersion, setDataVersion] = useState(0);     // raised after an upload: Statistics reads the parameter list again
  // Store which page is open, starting with "stats".
  const [page, setPage] = useState('stats');
  // Store which group is shown on pages other than Statistics.
  const [sub, setSub] = useState('all');                  // the group shown on a page other than Statistics
  // Store the text typed in the search box of those other pages.
  const [subSearch, setSubSearch] = useState('');
  // Store the title of the chart that is open, so the banner can show it.
  const [openTitle, setOpenTitle] = useState(null);       // the banner names the chart that is open
  // Store a counter that goes up each time a menu entry is chosen, so an open chart closes.
  const [visit, setVisit] = useState(0);                  // choosing a menu entry again closes an open chart
  // Store the group currently chosen on the Statistics page.
  const [group, setGroup] = useState('all');
  // Store the text typed in the Statistics search box.
  const [search, setSearch] = useState('');
  // Store the text of the pop-up message, or null when none is shown.
  const [toast, setToast] = useState(null);
  // Create a reference to hold the timer that hides the pop-up message.
  const timer = useRef(null);
  // Store whether the "Do you want to log out?" question is showing.
  const [asking, setAsking] = useState(false);            // the log-out question

  // Run the code inside whenever the theme changes.
  useEffect(() => {
    // If the theme is "light", remove the data-ui marker from the page so the default colours apply.
    if (theme === 'light') document.documentElement.removeAttribute('data-ui');
    // Otherwise write the theme name into the data-ui marker so the matching colours apply.
    else document.documentElement.setAttribute('data-ui', theme);
    // Remember the theme in the browser storage, and ignore any error if the storage is blocked.
    try { localStorage.setItem('ordyn-theme', theme); } catch { /* ignore */ }
  // Close the effect and tell React to run it again only when the theme changes.
  }, [theme]);

  // When the App is removed from the page, cancel any pending timer so it cannot fire later.
  useEffect(() => () => clearTimeout(timer.current), []);

  // Define say(), a function that shows a pop-up message.
  const say = useCallback((text) => {
    // Put the text into the message state so the pop-up appears.
    setToast(text);
    // Cancel the earlier hide timer so an older message cannot hide this new one too early.
    clearTimeout(timer.current);
    // Start a new timer that clears the message after 3.2 seconds.
    timer.current = setTimeout(() => setToast(null), 3200);
  // Close the function and tell React to keep the same function instance for the whole life of the page.
  }, []);

  /** A menu entry other than a statistics group: Log out asks first, the other pages that are not built yet say so. */
  // Define choose(), which runs when a menu entry other than a statistics group is clicked.
  const choose = useCallback((name) => {
    // If the entry opens a page, switch to that page and group, clear the search and open chart, count the visit, and scroll to the top.
    if (ENTRIES[name]) { const [to, key] = ENTRIES[name]; setPage(to); setSub(key); setSubSearch(''); setOpenTitle(null); setVisit((n) => n + 1); window.scrollTo(0, 0); }
    // Otherwise, if the entry is "Log out", show the question asking whether to log out.
    else if (name === 'Log out') setAsking(true);
    // Otherwise tell the person that the entry belongs to a page that is not built yet.
    else say(`${name} is a later page.`);
  // Close the function; React recreates it only if say changes.
  }, [say]);

  // Start the screen that the App returns.
  return (
    // Open an empty wrapper (a fragment) so several elements can be returned side by side.
    <>
    {/* The page stays loaded behind the log-out question, but cannot be used or reached while it is open. */}
    {/* Draw the main grid; it is made inert (cannot be clicked) while the log-out question is open. */}
    <div inert={asking} className="grid [&[hidden]]:hidden min-h-screen grid-cols-[minmax(0,1fr)] content-start nav:grid-cols-[278px_minmax(0,1fr)] nav:content-stretch">
      {/* Draw the left menu and tell it the user, the open group, the current entry, the card total and what to do for other entries. */}
      <Sidebar user={user} group={page === 'stats' ? group : null} current={Object.keys(ENTRIES).find((name) => ENTRIES[name][0] === page && ENTRIES[name][1] === sub) ?? null} total={CARDS.length} onLater={choose}
        // When a statistics group is chosen, show the Statistics page with that group, clear the search and scroll to the top.
        onGroup={(g) => { setPage('stats'); setGroup(g); setSearch(''); window.scrollTo(0, 0); }} />
      {/* Draw the main area that holds the theme bar, the banner and the pages. */}
      <main className="flex w-full min-w-0 max-w-[1500px] flex-col gap-[18px] px-4 pt-6 pb-12 nav:px-7">
        {/* Draw the theme switch with the current theme and the function that changes it. */}
        <ThemeBar theme={theme} onTheme={setTheme} />
        {/* Draw the banner at the top of the page. */}
        <header className="app-banner flex flex-wrap items-center justify-between gap-4 rounded-[44px_8px_44px_8px] px-[clamp(20px,3vw,38px)] pt-[30px] pb-16 text-white shadow-[0_26px_50px_-30px_rgba(44,46,45,.55)] nav:pb-[30px]">
          {/* Show the open chart's title in the banner, or else the title of the current page. */}
          <h1 className="m-0 text-[clamp(28px,3.6vw,42px)] font-bold leading-[1.55]">{openTitle ?? PAGES[page].title}</h1>
        </header>
        {/* Statistics stays loaded while another page is shown, so that coming back does not ask the backend again or lose the selection. */}
        {/* Draw the Statistics page (hidden when another page is open, so it keeps its state) and let it send the person to Upload. */}
        <div className="contents [&[hidden]]:hidden" hidden={page !== 'stats'}><Statistics onUpload={() => { setPage('upload'); window.scrollTo(0, 0); }} key={dataVersion} group={group} search={search} onSearch={setSearch} /></div>
        {/* Show the Plant health page only when that page is open. */}
        {page === 'plant' && (
          // While the Plant health code downloads, show a "Loading" message.
          <Suspense fallback={<p role="status" className="m-0 text-mut">Loading plant health…</p>}>
            {/* Draw the Plant health page; when it asks to open something, go to the rules or charts menu entry. */}
            <PlantHealth onOpen={(to) => choose(to === 'rules' ? 'All rules' : 'All charts')} />
          </Suspense>
        )}
        {/* Show the Upload page only when it is open; after an upload bump the counter, and on request go back to Statistics. */}
        {page === 'upload' && <Upload onUploaded={() => setDataVersion((n) => n + 1)} onSeeStatistics={() => { setPage('stats'); setGroup('all'); setSearch(''); window.scrollTo(0, 0); }} />}
        {/* Show the Charts page only when that page is open. */}
        {page === 'charts' && (
          // While the Charts code downloads, show a "Loading charts" message.
          <Suspense fallback={<p role="status" className="m-0 text-mut">Loading charts…</p>}>
            {/* Draw the Charts page for the chosen group, with its search box and a way to report the open chart's title. */}
            <Charts key={visit} group={sub} search={subSearch} onSearch={setSubSearch} onTitle={setOpenTitle} />
          </Suspense>
        )}
        {/* Show the Warnings page only when that page is open. */}
        {page === 'rules' && (
          // While the Warnings code downloads, show a "Loading warnings" message.
          <Suspense fallback={<p role="status" className="m-0 text-mut">Loading warnings…</p>}>
            {/* Draw the Warnings page for the chosen group, with its search box and a way to report the open chart's title. */}
            <Warnings key={visit} group={sub} search={subSearch} onSearch={setSubSearch} onTitle={setOpenTitle} />
          </Suspense>
        )}
        {/* Show the footer text of the current page, if it has one. */}
        {PAGES[page].foot && <p className="m-0 text-[12.5px] text-mut">{PAGES[page].foot}</p>}
      </main>
    </div>
    {/* While the log-out question is open, draw the dialog; "stay" closes it and "log out" closes it and calls onLogOut. */}
    {asking && <LogoutDialog onStay={() => setAsking(false)} onLogOut={() => { setAsking(false); onLogOut(); }} />}
    {/* Draw the pop-up message at the bottom of the screen. */}
    <Toast message={toast} />
    </>
  );
}
