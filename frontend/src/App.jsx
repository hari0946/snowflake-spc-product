import { Suspense, lazy, useCallback, useEffect, useRef, useState } from 'react';
import LogoutDialog from './components/LogoutDialog.jsx';
import Sidebar from './components/Sidebar.jsx';
import ThemeBar, { THEMES } from './components/ThemeBar.jsx';
import Toast from './components/Toast.jsx';
import Statistics from './pages/Statistics.jsx';
import Upload from './pages/Upload.jsx';
import { CHART_GROUPS, RULE_GROUPS } from './components/menu.js';
import { CARDS } from './stats/cards.js';

const Charts = lazy(() => import('./pages/Charts.jsx'));                 // sample drawings are loaded only when their page is opened
const Warnings = lazy(() => import('./pages/Warnings.jsx'));
const PlantHealth = lazy(() => import('./pages/PlantHealth.jsx'));

// The theme is a per-viewer convenience: a blocked or empty storage must not break the page.

/** The built pages: banner title and the line under the page. */
const PAGES = {
  stats: { title: 'Statistics' },
  plant: { title: 'Plant health' },
  upload: { title: 'Upload CSV', foot: null },
  charts: { title: 'Charts', foot: 'Charts come from the SPC backend and your stored readings. Times are UTC.' },
  rules: { title: 'Warnings', foot: 'Stored warnings come from the SPC backend. The rule pictures are sample data from the design.' },
};
/** Menu entry -> [the page it opens, the group it shows]. */
const ENTRIES = {
  'Plant health': ['plant', 'all'], 'Upload CSV': ['upload', 'all'], 'All charts': ['charts', 'all'], ...Object.fromEntries(CHART_GROUPS.map(([key, name]) => [name, ['charts', key]])),
  'All rules': ['rules', 'all'], ...Object.fromEntries(RULE_GROUPS.map(([key, name]) => [name, ['rules', key]])),
};

const savedTheme = () => {
  try { const t = localStorage.getItem('ordyn-theme'); return THEMES.some(([k]) => k === t) ? t : 'light'; } catch { return 'light'; }
};

export default function App({ user = null, onLogOut = () => {} }) {
  const [theme, setTheme] = useState(savedTheme);
  const [dataVersion, setDataVersion] = useState(0);     // raised after an upload: Statistics reads the parameter list again
  const [page, setPage] = useState('stats');
  const [sub, setSub] = useState('all');                  // the group shown on a page other than Statistics
  const [subSearch, setSubSearch] = useState('');
  const [openTitle, setOpenTitle] = useState(null);       // the banner names the chart that is open
  const [visit, setVisit] = useState(0);                  // choosing a menu entry again closes an open chart
  const [group, setGroup] = useState('all');
  const [search, setSearch] = useState('');
  const [toast, setToast] = useState(null);
  const timer = useRef(null);
  const [asking, setAsking] = useState(false);            // the log-out question

  useEffect(() => {
    if (theme === 'light') document.documentElement.removeAttribute('data-ui');
    else document.documentElement.setAttribute('data-ui', theme);
    try { localStorage.setItem('ordyn-theme', theme); } catch { /* ignore */ }
  }, [theme]);

  useEffect(() => () => clearTimeout(timer.current), []);

  const say = useCallback((text) => {
    setToast(text);
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setToast(null), 3200);
  }, []);

  /** A menu entry other than a statistics group: Log out asks first, the other pages that are not built yet say so. */
  const choose = useCallback((name) => {
    if (ENTRIES[name]) { const [to, key] = ENTRIES[name]; setPage(to); setSub(key); setSubSearch(''); setOpenTitle(null); setVisit((n) => n + 1); window.scrollTo(0, 0); }
    else if (name === 'Log out') setAsking(true);
    else say(`${name} is a later page.`);
  }, [say]);

  return (
    <>
    {/* The page stays loaded behind the log-out question, but cannot be used or reached while it is open. */}
    <div inert={asking} className="grid [&[hidden]]:hidden min-h-screen grid-cols-[minmax(0,1fr)] content-start nav:grid-cols-[278px_minmax(0,1fr)] nav:content-stretch">
      <Sidebar user={user} group={page === 'stats' ? group : null} current={Object.keys(ENTRIES).find((name) => ENTRIES[name][0] === page && ENTRIES[name][1] === sub) ?? null} total={CARDS.length} onLater={choose}
        onGroup={(g) => { setPage('stats'); setGroup(g); setSearch(''); window.scrollTo(0, 0); }} />
      <main className="flex w-full min-w-0 max-w-[1500px] flex-col gap-[18px] px-4 pt-6 pb-12 nav:px-7">
        <ThemeBar theme={theme} onTheme={setTheme} />
        <header className="app-banner flex flex-wrap items-center justify-between gap-4 rounded-[44px_8px_44px_8px] px-[clamp(20px,3vw,38px)] pt-[30px] pb-16 text-white shadow-[0_26px_50px_-30px_rgba(44,46,45,.55)] nav:pb-[30px]">
          <h1 className="m-0 text-[clamp(28px,3.6vw,42px)] font-bold leading-[1.55]">{openTitle ?? PAGES[page].title}</h1>
        </header>
        {/* Statistics stays loaded while another page is shown, so that coming back does not ask the backend again or lose the selection. */}
        <div className="contents [&[hidden]]:hidden" hidden={page !== 'stats'}><Statistics onUpload={() => { setPage('upload'); window.scrollTo(0, 0); }} key={dataVersion} group={group} search={search} onSearch={setSearch} /></div>
        {page === 'plant' && (
          <Suspense fallback={<p role="status" className="m-0 text-mut">Loading plant health…</p>}>
            <PlantHealth onOpen={(to) => choose(to === 'rules' ? 'All rules' : 'All charts')} />
          </Suspense>
        )}
        {page === 'upload' && <Upload onUploaded={() => setDataVersion((n) => n + 1)} onSeeStatistics={() => { setPage('stats'); setGroup('all'); setSearch(''); window.scrollTo(0, 0); }} />}
        {page === 'charts' && (
          <Suspense fallback={<p role="status" className="m-0 text-mut">Loading charts…</p>}>
            <Charts key={visit} group={sub} search={subSearch} onSearch={setSubSearch} onTitle={setOpenTitle} />
          </Suspense>
        )}
        {page === 'rules' && (
          <Suspense fallback={<p role="status" className="m-0 text-mut">Loading warnings…</p>}>
            <Warnings key={visit} group={sub} search={subSearch} onSearch={setSubSearch} onTitle={setOpenTitle} />
          </Suspense>
        )}
        {PAGES[page].foot && <p className="m-0 text-[12.5px] text-mut">{PAGES[page].foot}</p>}
      </main>
    </div>
    {asking && <LogoutDialog onStay={() => setAsking(false)} onLogOut={() => { setAsking(false); onLogOut(); }} />}
    <Toast message={toast} />
    </>
  );
}
