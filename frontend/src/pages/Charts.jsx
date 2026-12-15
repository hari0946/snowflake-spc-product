// Charts. ONE form at the top (which measurement, product and time range), and under it every chart of those readings: first the saved charts that are
// checked for warnings (if the measurement has any), then the catalogue drawn from the readings as previews. Drawing saves nothing; only "Watch this chart" saves.
// Import React tools for callbacks and state.
import { useCallback, useState } from 'react';
// Import MyCharts, the list of saved charts.
import MyCharts from '../charts/MyCharts.jsx';
// Import Catalogue, the form and the chart previews.
import Catalogue from '../charts/Catalogue.jsx';

// Define the Charts page; it receives the chosen group, search text and callbacks.
export default function Charts({ group, search, onSearch, onTitle }) {
  // Store a counter that goes up when a chart is saved so the saved list reloads.
  const [version, setVersion] = useState(0);              // bumped when a chart is saved, so that the saved charts list it
  // Store which section has an open chart ("mine" or "catalogue"), because an open chart fills the page.
  const [open, setOpen] = useState(null);                  // 'mine' | 'catalogue': an open chart takes the whole page
  // Define what to do when a saved chart is opened or closed: remember it and tell the banner its title.
  const mine = useCallback((name) => { setOpen(name ? 'mine' : null); onTitle(name); }, [onTitle]);
  // Define the same for a catalogue chart.
  const catalogue = useCallback((name) => { setOpen(name ? 'catalogue' : null); onTitle(name); }, [onTitle]);
  // Define saved(), which draws the saved charts for the chosen readings, but only in the "all" group.
  const saved = (applied) => (group === 'all' ? <MyCharts paramId={applied.paramId} from={applied.from} to={applied.to} widen={applied.widen} reloadKey={version} onTitle={mine} /> : null);
  // Return the page.
  return (
    // Draw the wrapper that adds no extra box and can be hidden.
    <div className="contents [&[hidden]]:hidden">
      {/* Draw the catalogue (form and previews) and pass it what to do when a chart is opened, watched or saved. */}
      <Catalogue group={group} search={search} onSearch={onSearch} onTitle={catalogue} onWatched={() => setVersion((n) => n + 1)} saved={saved} />
    </div>
  );
}
