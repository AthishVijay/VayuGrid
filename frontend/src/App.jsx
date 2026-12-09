import { BarChart3, Moon, Search as SearchIcon, Sun, WifiOff } from 'lucide-react';
import { useCallback, useEffect, useMemo, useState } from 'react';
import { SNAPSHOT, api } from './api';
import BenchmarkModal from './components/BenchmarkModal';
import Dashboard from './components/Dashboard';
import LiveOverlay from './components/LiveOverlay';
import MapView from './components/MapView';
import ModelGraphView from './components/ModelGraphView';
import RepositoryView from './components/RepositoryView';
import StationsView from './components/StationsView';
import { av, inkFor, naqiColor, setActiveScale, setLightInk } from './utils/naqi.jsx';

const NAV = [['dashboard', 'Dashboard'], ['map', 'Live Map'], ['stations', 'Stations'], ['model', 'Models & Accuracy'], ['repo', 'Repository']];
const DARK_THEMES = ['tokyo', 'mocha', 'onedark'];
const POLL_MS = 60_000;
const DEFAULT_LAYERS = { roads: true, wind: true, markers: true, dispersion: false, labels: true };

function useTheme() {
  const [theme, setTheme] = useState(() => {
    const t = typeof localStorage !== 'undefined' ? localStorage.getItem('vayu-theme') : null;
    return t === 'light' || DARK_THEMES.includes(t) ? t : 'light';
  });
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem('vayu-theme', theme); } catch { /* private mode */ }
  }, [theme]);
  setLightInk(theme === 'light'); // during render, like the scale, so band text colours match the page
  return [theme, setTheme];
}

function useScale() {
  const [scale, setScale] = useState(() => {
    const t = typeof localStorage !== 'undefined' ? localStorage.getItem('vayu-scale') : null;
    return t === 'us' ? 'us' : 'naqi';
  });
  useEffect(() => {
    try { localStorage.setItem('vayu-scale', scale); } catch { /* private mode */ }
  }, [scale]);
  setActiveScale(scale); // during render, so every child below reads the same scale
  return [scale, setScale];
}

function ScaleSwitcher({ scale, setScale }) {
  return (
    <label className="hidden flex-col text-[10px] font-semibold leading-tight text-faint md:flex"
      title="Indian NAQI (official CPCB scale) or US EPA AQI (the scale most apps such as Google, IQAir and Apple Weather use)">
      AQI Standard
      <select value={scale} onChange={(e) => setScale(e.target.value)} aria-label="AQI standard"
        className="mt-0.5 cursor-pointer bg-transparent text-sm font-bold text-fg outline-none">
        <option value="naqi">🇮🇳 NAQI</option>
        <option value="us">🇺🇸 US AQI</option>
      </select>
    </label>
  );
}

function LightsToggle({ theme, setTheme }) {
  const dark = theme !== 'light';
  return (
    <button type="button" onClick={() => setTheme(dark ? 'light' : 'tokyo')} aria-pressed={dark}
      className="hidden flex-col items-center text-[10px] font-semibold leading-tight text-faint sm:flex" title={dark ? 'Switch to light mode' : 'Switch to dark mode'}>
      {dark ? 'Lights On' : 'Lights Off'}
      <span className="mt-1 flex h-7 w-7 items-center justify-center rounded-full bg-surface text-fg shadow-inner">
        {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
      </span>
    </button>
  );
}

function StationSearch({ stations, onPick }) {
  const [q, setQ] = useState('');
  const [open, setOpen] = useState(false);
  const hits = useMemo(() => {
    const n = q.trim().toLowerCase();
    return (n ? stations.filter((s) => s.name.toLowerCase().includes(n) || (s.zone ?? '').toLowerCase().includes(n)) : stations).slice(0, 8);
  }, [q, stations]);
  const choose = (id) => { onPick(id); setQ(''); setOpen(false); };
  return (
    <div className="relative hidden w-full max-w-[13rem] lg:block xl:max-w-xs 2xl:max-w-sm">
      <SearchIcon className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-faint" />
      <input value={q} onChange={(e) => { setQ(e.target.value); setOpen(true); }} onFocus={() => setOpen(true)}
        onBlur={() => setTimeout(() => setOpen(false), 150)}
        onKeyDown={(e) => { if (e.key === 'Enter' && hits[0]) choose(hits[0].station_id); if (e.key === 'Escape') setOpen(false); }}
        placeholder="Search any station or area in Bengaluru" aria-label="Search stations"
        className="w-full rounded-xl border border-line bg-surface/60 py-2.5 pl-9 pr-3 text-sm text-fg outline-none placeholder:text-faint focus:border-accent" />
      {open && hits.length > 0 && (
        <ul className="absolute inset-x-0 top-full z-50 mt-1 overflow-hidden rounded-xl border border-line bg-[var(--th-base)] py-1 shadow-xl" role="listbox">
          {hits.map((s) => {
            const v = av(s) ?? av(s, 'predicted_aqi');
            return (
              <li key={s.station_id}>
                <button type="button" onMouseDown={(e) => e.preventDefault()} onClick={() => choose(s.station_id)}
                  className="flex w-full items-center justify-between gap-2 px-3 py-2 text-left text-sm hover:bg-surface">
                  <span className="min-w-0"><span className="block truncate font-semibold text-fg">{s.name}</span><span className="text-xs text-faint">{s.zone}</span></span>
                  {v != null && <span className="rounded-md px-2 py-0.5 text-xs font-bold" style={{ background: naqiColor(v), color: inkFor(v) }}>{v}</span>}
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}

export default function App() {
  const [theme, setTheme] = useTheme();
  const [scale, setScale] = useScale();
  const [view, setView] = useState('dashboard');
  const [dashId, setDashId] = useState(null);
  const [health, setHealth] = useState(null);
  const [geojson, setGeojson] = useState(null);
  const [wind, setWind] = useState(null);
  const [stations, setStations] = useState([]);
  const [benchmarks, setBenchmarks] = useState(null);
  const [offline, setOffline] = useState(false);
  const [selectedId, setSelectedId] = useState(null);
  const [point, setPoint] = useState(null);
  const [probe, setProbe] = useState(null);
  const [trajectory, setTrajectory] = useState(null);
  const [flyKey, setFlyKey] = useState(null);
  const [recenterKey, setRecenterKey] = useState(0);
  const [horizon, setHorizon] = useState(0);
  const [layers, setLayers] = useState(DEFAULT_LAYERS);
  const [basemap, setBasemap] = useState(() => (theme === 'light' ? 'road' : 'dark'));
  const [modal, setModal] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [refreshMsg, setRefreshMsg] = useState('');
  const [basemapMsg, setBasemapMsg] = useState('');

  const onBasemapFallback = useCallback((msg) => {
    setBasemapMsg(msg);
    setTimeout(() => setBasemapMsg(''), 9000);
  }, []);

  const loadAll = useCallback(async () => {
    try {
      const [h, g, s, w, b] = await Promise.all([api.health(), api.geojson(), api.stations(), api.wind(), api.benchmarks()]);
      setHealth(h); setGeojson(g); setStations(s); setWind(w); setBenchmarks(b); setOffline(false);
      setSelectedId((cur) => cur ?? s.find((x) => x.predicted_aqi != null)?.station_id ?? s[0]?.station_id ?? null);
    } catch {
      setOffline(true);
    }
  }, []);

  useEffect(() => {
    loadAll();
    const t = setInterval(loadAll, POLL_MS);
    return () => clearInterval(t);
  }, [loadAll]);

  const selected = useMemo(() => stations.find((s) => s.station_id === selectedId) ?? null, [stations, selectedId]);

  useEffect(() => {
    if (!selected) return undefined;
    let live = true;
    api.point(selected.lat, selected.lon).then((p) => live && setPoint(p)).catch(() => live && setPoint(null));
    api.trajectory(selected.station_id).then((t) => live && setTrajectory(t)).catch(() => live && setTrajectory(null));
    return () => { live = false; };
  }, [selected?.station_id, health?.last_rebuild]); // eslint-disable-line react-hooks/exhaustive-deps

  const onSelect = useCallback((id, fromMap) => {
    setSelectedId(id);
    setFlyKey({ id, popup: !!fromMap, t: Date.now() });
  }, []);

  const onProbe = useCallback(async (lat, lon) => {
    setProbe({ lat, lon, loading: true });
    try {
      const p = await api.point(lat, lon);
      setProbe({ lat, lon, ...p });
    } catch (e) {
      setProbe({ lat, lon, error: e.message });
    }
  }, []);

  const onRefresh = useCallback(async () => {
    setRefreshing(true);
    setRefreshMsg('');
    try {
      const r = await api.refresh();
      await loadAll();
      setRefreshMsg(`Rebuilt in ${r.elapsed_s.toFixed(1)} s`);
    } catch (e) {
      setRefreshMsg(e.retryAfter ? `Rate-limited, retry in ${e.retryAfter}s` : e.message);
    } finally {
      setRefreshing(false);
      setTimeout(() => setRefreshMsg(''), 8000);
    }
  }, [loadAll]);

  const onSearchPick = useCallback((id) => {
    setDashId(id);
    onSelect(id, view === 'map');
    if (view !== 'map') setView('dashboard');
  }, [onSelect, view]);

  return (
    <div className="relative h-screen w-screen overflow-hidden bg-crust text-fg">
      {/* top nav: white bar, like a classic AQI dashboard */}
      <header className="absolute inset-x-0 top-0 z-40 flex h-16 items-center gap-3 border-b border-line/60 bg-[var(--th-base)] px-3 shadow-[0_6px_24px_-18px_rgb(15_23_42/0.35)] sm:gap-5 sm:px-6">
        <button type="button" onClick={() => setView('dashboard')} className="flex shrink-0 items-center gap-2" aria-label="VayuGrid home">
          <span className="flex h-9 w-9 items-center justify-center rounded-xl text-sm font-extrabold text-white"
            style={{ background: 'linear-gradient(135deg, #22c55e, #0ea5e9 55%, #6366f1)' }}>VG</span>
          <span className="hidden text-xl font-extrabold tracking-tight text-fg sm:inline">Vayu<span className="text-accent">Grid</span></span>
        </button>
        <StationSearch stations={stations} onPick={onSearchPick} />
        <nav className="vayu-scroll flex min-w-0 flex-1 gap-1 overflow-x-auto whitespace-nowrap lg:justify-center-safe" aria-label="Primary">
          {NAV.map(([k, label]) => (
            <button key={k} type="button" onClick={() => setView(k)} aria-current={view === k ? 'page' : undefined}
              className={`rounded-lg px-3 py-2 text-sm font-semibold transition-colors ${view === k ? 'bg-accent/10 text-accent' : 'text-muted hover:text-fg'}`}>{label}</button>
          ))}
        </nav>
        <div className="flex shrink-0 items-center gap-4">
          <ScaleSwitcher scale={scale} setScale={setScale} />
          <LightsToggle theme={theme} setTheme={setTheme} />
          <button type="button" onClick={() => setModal(true)} className="btn-accent inline-flex items-center gap-1.5 !rounded-xl !px-4 !py-2.5 !text-sm" aria-label="Open benchmarks">
            <BarChart3 className="h-4 w-4" /><span className="hidden sm:inline">Benchmarks</span>
          </button>
        </div>
      </header>

      {/* full-bleed map under the header, mounted once so it keeps its state between views */}
      <div className={`absolute inset-x-0 bottom-0 top-16 z-0 ${view === 'map' ? '' : 'invisible'}`}>
        <MapView geojson={geojson} wind={wind} stations={stations} selectedId={selectedId} onSelect={onSelect} onProbe={onProbe} probe={probe}
          horizon={horizon} scale={scale} layers={layers} basemap={basemap} flyKey={flyKey} recenterKey={recenterKey}
          onBasemapFallback={onBasemapFallback} />
      </div>

      {offline && (
        <div className="glass absolute left-1/2 top-[4.75rem] z-50 flex -translate-x-1/2 items-center gap-3 px-4 py-2.5 text-sm text-bad">
          <WifiOff className="h-4 w-4" />
          <span>{SNAPSHOT ? 'Snapshot data failed to load. Try reloading the page.' : <>Backend unreachable at <span className="font-mono">:8000</span>. Start it with <code className="rounded bg-black/30 px-1.5 py-0.5 font-mono text-xs text-fg">./scripts/dev.sh</code>. Retrying every 60 s.</>}</span>
        </div>
      )}

      {basemapMsg && view === 'map' && (
        <div role="status" className="glass absolute bottom-28 left-1/2 z-40 w-max max-w-[calc(100vw-2rem)] -translate-x-1/2 px-4 py-2 text-xs text-warn">{basemapMsg}</div>
      )}

      {view === 'map' && (
        <LiveOverlay health={health} geojson={geojson} stations={stations} selected={selected} onSelect={onSelect} point={point}
          probe={probe} onCloseProbe={() => setProbe(null)} trajectory={trajectory} horizon={horizon} setHorizon={setHorizon}
          layers={layers} setLayers={setLayers} basemap={basemap} setBasemap={setBasemap} onRecenter={() => setRecenterKey((k) => k + 1)}
          onRefresh={onRefresh} refreshing={refreshing} refreshMsg={refreshMsg} />
      )}

      {view !== 'map' && (
        <main className="vayu-scroll absolute inset-x-0 bottom-0 top-16 z-20 overflow-y-auto bg-crust">
          {view === 'dashboard' ? (
            <Dashboard stations={stations} health={health} geojson={geojson} benchmarks={benchmarks} dashId={dashId} setDashId={setDashId}
              scale={scale} dark={theme !== 'light'} onOpenMap={() => { setView('map'); if (dashId) setTimeout(() => onSelect(dashId, true), 200); }}
              onOpenModels={() => setView('model')} />
          ) : (
            <div className="mx-auto max-w-7xl px-4 py-8 sm:px-8">
              <div className="dash-card p-6">
                {view === 'stations' && (
                  <StationsView stations={stations} selected={selected} trajectory={trajectory} onSelect={onSelect}
                    onOpenMap={(id) => { setView('map'); setTimeout(() => onSelect(id, true), 200); }} />
                )}
                {view === 'model' && <ModelGraphView benchmarks={benchmarks} health={health} onOpenModal={() => setModal(true)} />}
                {view === 'repo' && <RepositoryView />}
              </div>
            </div>
          )}
          <footer className="border-t border-line/60 bg-[var(--th-base)]">
            <div className="mx-auto flex max-w-7xl flex-wrap justify-between gap-3 px-4 py-6 text-xs text-faint sm:px-8">
              <span><b className="text-muted">VayuGrid</b> by Athish · CPCB &amp; KSPCB hyperlocal AQI prediction for Bengaluru</span>
              <span>Official CPCB NAQI colours (US EPA colours in US AQI mode) · GATv2 + Temporal Transformer (PyTorch Geometric)</span>
            </div>
          </footer>
        </main>
      )}

      <BenchmarkModal open={modal} onClose={() => setModal(false)} benchmarks={benchmarks} />
    </div>
  );
}
