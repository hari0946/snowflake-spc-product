// Charts. ONE form at the top (which measurement, product and time range), and under it every chart of those readings: first the saved charts that are
// checked for warnings (if the measurement has any), then the catalogue drawn from the readings as previews. Drawing saves nothing; only "Watch this chart" saves.
import { useCallback, useState } from 'react';
import MyCharts from '../charts/MyCharts.jsx';
import Catalogue from '../charts/Catalogue.jsx';

export default function Charts({ group, search, onSearch, onTitle }) {
  const [version, setVersion] = useState(0);              // bumped when a chart is saved, so that the saved charts list it
  const [open, setOpen] = useState(null);                  // 'mine' | 'catalogue': an open chart takes the whole page
  const mine = useCallback((name) => { setOpen(name ? 'mine' : null); onTitle(name); }, [onTitle]);
  const catalogue = useCallback((name) => { setOpen(name ? 'catalogue' : null); onTitle(name); }, [onTitle]);
  const saved = (applied) => (group === 'all' ? <MyCharts paramId={applied.paramId} from={applied.from} to={applied.to} widen={applied.widen} reloadKey={version} onTitle={mine} /> : null);
  return (
    <div className="contents [&[hidden]]:hidden">
      <Catalogue group={group} search={search} onSearch={onSearch} onTitle={catalogue} onWatched={() => setVersion((n) => n + 1)} saved={saved} />
    </div>
  );
}
