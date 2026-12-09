import { Activity, ChevronLeft, ChevronRight, Crosshair, Gauge, Layers, LocateFixed, MapPin, Radio, RefreshCw, Search, Wind, X } from 'lucide-react';
import { useCallback, useEffect, useMemo, useState } from 'react';
import { SNAPSHOT, api } from '../api';
import { SourceBadge, activeBands, av, band, fmt, fmtTime, haversineKm, naqiColor, naqiInk, scaleName, scaleShort } from '../utils/naqi.jsx';
import ForecastChart from './ForecastChart';
import { OLA_AVAILABLE } from './MapView';
import TipsPanel, { TipsButton, tipsSubject } from './TipsPanel';
import WhyThisAqi from './WhyThisAqi';

// Narrow screens start with side panels collapsed so the map stays visible.
const WIDE = typeof window === 'undefined' || window.matchMedia('(min-width: 1024px)').matches;

export const HORIZON_LABELS = { 0: 'Now', 1: '+1h', 3: '+3h', 6: '+6h', 12: '+12h', 24: '+24h' };

export function Glyph({ source, operator, aqi, size = 10 }) {
  const diamond = (operator ?? source) !== 'CPCB';
  return (
    <span className="inline-block shrink-0 ring-1 ring-white/30"
      style={{ width: size, height: size, background: naqiColor(aqi), borderRadius: diamond ? 2 : 9999, transform: diamond ? 'rotate(45deg) scale(0.85)' : 'none' }} />
  );
}

// operating agency (CPCB / KSPCB), not the data source: a KSPCB station can arrive through the CPCB live feed
const agencyOf = (s) => s.operator ?? (s.source === 'CPCB' ? 'CPCB' : 'KSPCB');

export function useStationFilter(stations) {
  const [q, setQ] = useState('');
  const [agency, setAgency] = useState('All');
  const counts = useMemo(() => ({
    All: stations.length,
    KSPCB: stations.filter((s) => agencyOf(s) === 'KSPCB').length,
    CPCB: stations.filter((s) => agencyOf(s) === 'CPCB').length,
  }), [stations]);
  const filtered = useMemo(() => {
    const n = q.trim().toLowerCase();
    return stations.filter((s) => (agency === 'All' || agencyOf(s) === agency)
      && (!n || s.name.toLowerCase().includes(n) || (s.zone ?? '').toLowerCase().includes(n) || s.station_id.toLowerCase().includes(n)));
  }, [stations, q, agency]);
  return { q, setQ, agency, setAgency, counts, filtered };
}

export function AgencyFilter({ value, onChange, counts }) {
  return (
    <div className="seg w-full text-xs">
      {['All', 'KSPCB', 'CPCB'].map((k) => (
        <button key={k} type="button" aria-pressed={value === k} onClick={() => onChange(k)} className="flex-1">{k} <span className="font-mono opacity-70">{counts[k]}</span></button>
      ))}
    </div>
  );
}

function Kpi({ icon: Icon, label, children }) {
  return (
    <div className="glass flex min-w-0 items-center gap-2.5 !rounded-xl px-3 py-2">
      <Icon className="h-4 w-4 shrink-0 text-accent" />
      <div className="min-w-0">
        <div className="label">{label}</div>
        <div className="flex items-baseline gap-1.5 truncate">{children}</div>
      </div>
    </div>
  );
}

function StationRail({ stations, selectedId, onSelect, open, setOpen }) {
  const { q, setQ, agency, setAgency, counts, filtered } = useStationFilter(stations);
  if (!open) {
    return (
      <button type="button" onClick={() => setOpen(true)} className="glass pointer-events-auto absolute left-4 top-36 flex items-center gap-1 px-2 py-3 text-xs text-muted" aria-label="Open stations">
        <ChevronRight className="h-4 w-4" />
      </button>
    );
  }
  return (
    <aside className="glass pointer-events-auto absolute bottom-24 left-4 top-36 flex w-[min(300px,calc(100vw-2rem))] flex-col overflow-hidden" aria-label="Monitoring stations">
      <div className="space-y-2.5 border-b border-white/5 p-3.5">
        <div className="flex items-center justify-between">
          <h2 className="flex items-center gap-1.5 text-sm font-semibold text-fg"><Radio className="h-4 w-4 text-accent" />Monitoring Stations</h2>
          <div className="flex items-center gap-2">
            <span className="font-mono text-xs text-faint">{filtered.length}/{stations.length}</span>
            <button type="button" onClick={() => setOpen(false)} className="text-faint hover:text-fg" aria-label="Collapse stations"><ChevronLeft className="h-4 w-4" /></button>
          </div>
        </div>
        <label className="relative block">
          <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-faint" />
          <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Filter station or zone…" aria-label="Filter stations"
            className="w-full rounded-lg border border-white/10 bg-black/20 py-1.5 pl-8 pr-2 text-xs text-fg placeholder:text-faint focus:bg-black/30" />
        </label>
        <AgencyFilter value={agency} onChange={setAgency} counts={counts} />
      </div>
      <ul className="vayu-scroll flex-1 divide-y divide-white/5 overflow-y-auto">
        {filtered.length === 0 && (
          <li className="p-6 text-center text-xs text-muted">No stations match “{q}”. <button type="button" className="text-accent hover:underline" onClick={() => { setQ(''); setAgency('All'); }}>Clear</button></li>
        )}
        {filtered.map((s) => {
          const aqi = av(s);
          const b = band(aqi);
          const active = s.station_id === selectedId;
          return (
            <li key={s.station_id}>
              <button type="button" onClick={() => onSelect(s.station_id, false)}
                className={`flex w-full items-center gap-2.5 px-3.5 py-2.5 text-left transition-colors hover:bg-white/5 ${active ? 'bg-accent/10 shadow-[inset_3px_0_0_var(--th-accent)]' : ''}`}>
                <Glyph source={s.source} operator={s.operator} aqi={aqi} />
                <div className="min-w-0 flex-1">
                  <div className={`truncate text-xs font-semibold ${active ? 'text-accent' : 'text-fg'}`}>{s.name}</div>
                  <div className="mt-0.5 flex items-center gap-1.5 truncate text-[11px] text-faint"><SourceBadge source={s.source} /> {s.zone || '—'} · PM2.5 <span className="font-mono">{fmt(s.pm25)}</span></div>
                </div>
                <div className="text-right">
                  <div className="font-mono text-sm font-bold tabular-nums" style={{ color: naqiInk(aqi) }}>{aqi ?? '—'}</div>
                  <div className="max-w-[84px] truncate text-[10px] text-faint" title={b?.label}>{b?.short ?? (s.source === 'OFFLINE' ? 'offline' : 'n/a')}</div>
                </div>
              </button>
            </li>
          );
        })}
      </ul>
    </aside>
  );
}

function BigAqi({ value, label, accent }) {
  const b = band(value);
  return (
    <div>
      <div className="label">{label}</div>
      <div className="mt-0.5 flex items-baseline gap-2">
        <span className="font-mono text-3xl font-bold tabular-nums" style={{ color: accent ?? naqiInk(value) }}>{value ?? '—'}</span>
        <span className="text-xs font-medium" style={{ color: naqiInk(value) }}>{b?.label}</span>
      </div>
    </div>
  );
}

function nearestSegments(geojson, s, n = 4) {
  if (!geojson || !s) return [];
  const out = [];
  for (const f of geojson.features) {
    const c = f.geometry.coordinates;
    const m = c[Math.floor(c.length / 2)];
    const d = haversineKm(s.lat, s.lon, m[1], m[0]);
    if (d < 1.2) out.push({ ...f.properties, d });
  }
  out.sort((a, b) => a.d - b.d);
  const seen = new Set();
  return out.filter((p) => { const k = p.name || p.segment_id; if (seen.has(k)) return false; seen.add(k); return true; }).slice(0, n);
}

function Inspector({ station, point, probe, onCloseProbe, trajectory, geojson, open, setOpen, explainer }) {
  if (!open) {
    return (
      <button type="button" onClick={() => setOpen(true)} className="glass pointer-events-auto absolute right-4 top-36 px-2 py-3 text-muted" aria-label="Open inspector">
        <ChevronLeft className="h-4 w-4" />
      </button>
    );
  }
  const segs = nearestSegments(geojson, station);
  const model = av(station, 'predicted_aqi') ?? av(point) ?? null;
  const stAqi = av(station);
  const delta = stAqi != null && model != null && av(station, 'predicted_aqi') != null ? model - stAqi : null;
  return (
    <aside className="glass vayu-scroll pointer-events-auto absolute bottom-24 right-4 top-36 w-[min(380px,calc(100vw-2rem))] space-y-3 overflow-y-auto p-4" aria-label="Inspector">
      <div className="flex items-center justify-between">
        <span className="label uppercase tracking-wider">Inspector</span>
        <button type="button" onClick={() => setOpen(false)} className="text-faint hover:text-fg" aria-label="Collapse inspector"><ChevronRight className="h-4 w-4" /></button>
      </div>

      {probe && (
        <div className="glass-chip p-3">
          <div className="flex items-start justify-between">
            <div>
              <div className="flex items-center gap-1.5 text-xs font-semibold text-fg"><Crosshair className="h-3.5 w-3.5 text-accent" />Point probe · 250 m graph</div>
              <div className="font-mono text-[10px] text-faint">{probe.lat.toFixed(4)}°N, {probe.lon.toFixed(4)}°E</div>
            </div>
            <button type="button" aria-label="Close probe" className="text-faint hover:text-fg" onClick={onCloseProbe}><X className="h-3.5 w-3.5" /></button>
          </div>
          {probe.loading && <div className="mt-2 text-xs text-faint">Querying…</div>}
          {probe.error && <div className="mt-2 text-xs text-bad">{probe.error}</div>}
          {probe.aqi != null && (
            <>
              <div className="mt-2 flex items-end justify-between">
                <BigAqi value={av(probe)} label={`Predicted ${scaleShort()}`} />
                <span className="mb-1 font-mono text-[11px] text-muted">{Math.round(probe.confidence * 100)}% conf</span>
              </div>
              <div className="mt-2 grid grid-cols-3 gap-1 font-mono text-xs tabular-nums">
                {[['PM2.5', probe.pollutants.pm25], ['PM10', probe.pollutants.pm10], ['NO₂', probe.pollutants.no2]].map(([k, v]) => (
                  <div key={k}><div className="text-[10px] text-faint">{k}</div><div className="font-semibold text-fg">{fmt(v)}</div></div>
                ))}
              </div>
              {probe.forecast?.length > 1 && (
                <div className="mt-2 grid grid-cols-6 gap-1 text-center">
                  {probe.forecast.map((f) => (
                    <div key={f.horizon_h} className="rounded-md bg-black/20 py-1">
                      <div className="text-[9px] text-faint">{HORIZON_LABELS[f.horizon_h] ?? `+${f.horizon_h}h`}</div>
                      <div className="font-mono text-[11px] font-bold" style={{ color: naqiInk(av(f)) }}>{av(f) ?? '—'}</div>
                    </div>
                  ))}
                </div>
              )}
              {probe.nearest_station && (
                <div className="mt-2 text-[11px] text-muted">Nearest: <span className="font-semibold text-fg">{probe.nearest_station.name}</span> · <span className="font-mono">{probe.nearest_station.distance_km.toFixed(2)} km</span></div>
              )}
              {!probe.within_graph && <div className="mt-1 text-[10px] text-warn">Outside the road graph — station interpolation only.</div>}
              <p className="mt-2 border-t border-white/5 pt-2 text-[11px] leading-snug text-muted">{probe.advisory}</p>
              <WhyThisAqi probe={probe} explainer={explainer} />
            </>
          )}
        </div>
      )}

      {station ? (
        <div className="glass-chip space-y-3 p-3">
          <div className="flex items-start justify-between gap-2">
            <div className="min-w-0">
              <div className="flex items-center gap-1.5 text-[11px] text-faint"><SourceBadge source={station.source} /><span className="font-mono">{station.station_id}</span></div>
              <h3 className="mt-1 truncate text-base font-bold text-fg">{station.name}</h3>
            </div>
            <div className="text-right font-mono text-[10px] text-faint">{station.lat.toFixed(4)}°N<br />{station.lon.toFixed(4)}°E</div>
          </div>
          <div className="grid grid-cols-2 gap-3">
            <BigAqi value={stAqi} label={station.source === 'ESTIMATED' ? `Station estimate · ${scaleShort()}` : station.source === 'OFFLINE' ? 'Station offline' : `Station ${scaleShort()}`} />
            <BigAqi value={model} label="250 m GNN" accent="var(--th-accent)" />
          </div>
          <dl className="grid grid-cols-4 gap-2 text-xs">
            {[['PM2.5', fmt(station.pm25)], ['PM10', fmt(station.pm10)], ['NO₂', fmt(station.no2)], ['Δ model', delta == null ? '—' : `${delta > 0 ? '+' : ''}${delta}`]].map(([k, v]) => (
              <div key={k}><dt className="text-[10px] text-faint">{k}</dt><dd className="font-mono font-semibold tabular-nums text-fg">{v}</dd></div>
            ))}
          </dl>
          <div className="text-[10px] text-faint">
            {station.source === 'ESTIMATED' ? 'Not in the live feed right now: real 2-yr KSPCB monthly mean, adjusted to today\'s live readings'
              : station.source === 'OFFLINE' ? 'Not reporting to the CPCB live feed right now. The 250 m model value is shown instead.'
                : station.source === 'CPCB' ? `Live CPCB feed · 24-h rolling average · updated ${fmtTime(station.timestamp, false)}`
                  : `Reported ${fmtTime(station.timestamp, false)}`}
          </div>
          {segs.length > 0 && (
            <div className="border-t border-white/5 pt-2">
              <div className="mb-1 text-[11px] font-semibold text-muted">Nearest road segments</div>
              {segs.map((p) => (
                <div key={p.segment_id} className="flex justify-between text-[11px]">
                  <span className="truncate text-muted">{p.name || 'Unnamed road'} <span className="text-faint">· {p.road_class}</span></span>
                  <span className="font-mono font-semibold" style={{ color: naqiInk(av(p)) }}>{av(p)}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      ) : (
        <div className="glass-chip p-4 text-center text-xs text-faint">Select a station or click anywhere on the map.</div>
      )}
      <ForecastChart station={station} trajectory={trajectory} />
    </aside>
  );
}

const LAYER_DEFS = [['roads', 'AQI Roads'], ['wind', 'Wind'], ['markers', 'Stations'], ['dispersion', 'Dispersion'], ['labels', 'Labels']];

/** What each visible data layer is: observed, estimated or modelled, where it comes from, and when. */
function Provenance({ layers, horizon, meta, basemap, open }) {
  if (!open) return null;
  return (
    <ul id="layer-sources" className="mt-2 max-w-[22rem] space-y-0.5 border-t border-white/5 pt-1.5 text-[10px] leading-snug text-muted">
      {layers.markers && <li><span className="font-semibold text-fg">Markers</span> · <span className="text-ok">observed</span> CPCB live / KSPCB report; <span className="text-teal">EST</span> = estimate</li>}
      {layers.roads && <li><span className="font-semibold text-fg">Roads</span> · <span className="text-accent">modelled</span> by VayuGrid GNN, {horizon ? `forecast +${horizon} h` : 'nowcast'} · {fmtTime(meta?.rebuilt_at, false)}</li>}
      <li><span className="font-semibold text-fg">Basemap</span> · {basemap === 'satellite' ? 'Esri World Imagery + Esri labels' : OLA_AVAILABLE ? 'Ola Maps (Krutrim)' : 'OpenStreetMap (OpenFreeMap / Carto)'}; carries no AQI values</li>
    </ul>
  );
}

function BottomDock({ horizon, setHorizon, horizons, layers, setLayers, basemap, setBasemap, onRecenter, meta }) {
  const [srcOpen, setSrcOpen] = useState(false);
  const [toolsOpen, setToolsOpen] = useState(WIDE);
  return (
    <div className="dock-tight pointer-events-none absolute inset-x-4 bottom-4 flex flex-wrap items-end justify-between gap-2">
      <div className="glass pointer-events-auto px-3 py-2">
        <div className="mb-1.5 flex items-center justify-between gap-4">
          <span className="flex items-center gap-1 text-[11px] font-semibold text-fg"><Layers className="h-3 w-3 text-accent" />{scaleName()}</span>
          <span className="flex items-center gap-2">
            <span className="font-mono text-[10px] text-faint">● CPCB ◆ KSPCB</span>
            <button type="button" onClick={() => setSrcOpen((o) => !o)} aria-expanded={srcOpen} aria-controls="layer-sources"
              className="rounded-md border border-white/10 px-1.5 text-[10px] text-muted hover:text-fg">Sources</button>
          </span>
        </div>
        <ul className="flex gap-1" aria-label={`${scaleName()} categories`}>
          {activeBands().map((b) => (
            <li key={b.label} className="w-12 text-center" title={b.label}>
              <div className="h-2 rounded-full ring-1 ring-black/30" style={{ background: b.color }} />
              <div className="mt-0.5 truncate text-[9.5px] font-medium text-fg">{b.short}</div>
              <div className="font-mono text-[9px] text-muted">{b.range}</div>
            </li>
          ))}
        </ul>
        <Provenance layers={layers} horizon={horizon} meta={meta} basemap={basemap} open={srcOpen} />
      </div>
      <div className="glass pointer-events-auto flex items-center gap-2 px-2.5 py-2">
        <span className="label hidden pl-1 2xl:inline">Forecast</span>
        <div className="seg font-mono text-xs" role="group" aria-label="Forecast horizon">
          {horizons.map((h) => (
            <button key={h} type="button" aria-pressed={horizon === h} onClick={() => setHorizon(h)}>{HORIZON_LABELS[h] ?? `+${h}h`}</button>
          ))}
        </div>
      </div>
      <button type="button" onClick={() => setToolsOpen((o) => !o)} aria-expanded={toolsOpen} className="glass pointer-events-auto px-3 py-2 text-xs text-muted sm:hidden">
        <Layers className="mr-1 inline h-3.5 w-3.5 text-accent" />Map layers
      </button>
      <div className={`glass pointer-events-auto flex-wrap items-center gap-1.5 px-2.5 py-2 ${toolsOpen ? 'flex' : 'hidden sm:flex'}`}>
        <div className="seg text-xs">
          {(SNAPSHOT ? [['dark', 'Dark'], ['satellite', 'Satellite']] : [['dark', 'Dark'], ['road', 'Road'], ['satellite', 'Satellite']]).map(([k, label]) => (
            <button key={k} type="button" aria-pressed={basemap === k} onClick={() => setBasemap(k)}>{label}</button>
          ))}
        </div>
        {LAYER_DEFS.map(([k, label]) => (
          <button key={k} type="button" aria-pressed={layers[k]} onClick={() => setLayers((p) => ({ ...p, [k]: !p[k] }))} className="chip-toggle">{label}</button>
        ))}
        <button type="button" onClick={onRecenter} className="chip-toggle inline-flex items-center gap-1" aria-label="Recenter map"><LocateFixed className="h-3 w-3" /></button>
      </div>
    </div>
  );
}

export default function LiveOverlay(props) {
  const { health, geojson, stations, selected, onSelect, point, probe, onCloseProbe, trajectory, horizon, setHorizon,
    layers, setLayers, basemap, setBasemap, onRecenter, onRefresh, refreshing, refreshMsg } = props;
  const [railOpen, setRailOpen] = useState(WIDE);
  const [inspOpen, setInspOpen] = useState(WIDE);
  const [tipsOpen, setTipsOpen] = useState(false);
  const subject = tipsSubject({ probe, station: selected });
  const withAqi = stations.filter((s) => av(s) != null);
  const mean = withAqi.length ? Math.round(withAqi.reduce((a, s) => a + av(s), 0) / withAqi.length) : null;
  const pm = stations.filter((s) => s.pm25 != null);
  const meanPm = pm.length ? pm.reduce((a, s) => a + s.pm25, 0) / pm.length : null;
  const peak = withAqi.reduce((m, s) => (!m || av(s) > av(m) ? s : m), null);
  const meta = geojson?.metadata;
  const gnn = health?.model_mode === 'gnn';
  const fresh = health?.data_freshness === 'live';
  const horizons = meta?.horizons ?? health?.horizons ?? [0];
  return (
    <div className="pointer-events-none absolute inset-0">
      {/* status + KPI strip */}
      <div className="pointer-events-none absolute inset-x-4 top-[4.5rem] flex flex-wrap items-stretch gap-2">
        <div className="glass pointer-events-auto flex flex-wrap items-center gap-2 px-3 py-2 text-xs">
          <span className={`flex items-center gap-1.5 rounded-md px-2 py-0.5 font-semibold ${gnn ? 'bg-accent/15 text-accent' : 'bg-warn/15 text-warn'}`} title={health?.checkpoint_note}>
            <Activity className="h-3.5 w-3.5" />{gnn ? 'GNN live' : 'IDW fallback'}
          </span>
          <span className="flex items-center gap-1.5 text-muted"><span className={`h-2 w-2 rounded-full ${fresh ? 'bg-ok' : 'bg-warn'} shadow-[0_0_8px_currentColor]`} />
            {fresh ? `Live CPCB feed · ${health?.cpcb_station_count ?? 0} stations` : health?.estimated_station_count ? 'Real-data estimates' : 'Fallback data'}</span>
          <span className="font-mono text-faint">{fmtTime(health?.last_rebuild)}</span>
          <span className="font-mono text-faint">{(meta?.num_segments ?? 0).toLocaleString('en-IN')} segments</span>
          {SNAPSHOT ? (
            <span className="rounded-md bg-accent2/15 px-2 py-0.5 font-semibold text-accent2" title="Static, read-only copy of the live system">Snapshot · read-only</span>
          ) : (
            <button type="button" onClick={onRefresh} disabled={refreshing} className="btn-ghost inline-flex items-center gap-1.5 !py-1 disabled:opacity-60">
              <RefreshCw className={`h-3.5 w-3.5 ${refreshing ? 'animate-spin' : ''}`} />{refreshing ? 'Refreshing…' : 'Refresh'}
            </button>
          )}
          <TipsButton subject={subject} open={tipsOpen} onToggle={() => setTipsOpen((o) => !o)} />
          {refreshMsg && <span className="text-[11px] text-muted" role="status">{refreshMsg}</span>}
        </div>
        <div className="pointer-events-auto hidden flex-1 grid-cols-2 gap-2 sm:grid lg:grid-cols-4">
          <Kpi icon={Gauge} label={`City mean ${scaleShort()}`}><span className="font-mono text-lg font-bold" style={{ color: naqiInk(mean) }}>{mean ?? '—'}</span><span className="text-[11px] text-muted">{band(mean)?.label}</span></Kpi>
          <Kpi icon={Activity} label="City mean PM2.5"><span className="font-mono text-lg font-bold text-fg">{meanPm != null ? meanPm.toFixed(1) : '—'}</span><span className="font-mono text-[10px] text-faint">µg/m³</span></Kpi>
          <Kpi icon={MapPin} label="Peak hotspot"><span className="truncate text-sm font-semibold text-fg">{peak?.name ?? '—'}</span><span className="font-mono text-sm font-bold" style={{ color: naqiInk(av(peak)) }}>{av(peak) ?? ''}</span></Kpi>
          <Kpi icon={Wind} label="Wind"><span className="font-mono text-lg font-bold text-fg">{meta ? meta.wind_speed_ms.toFixed(1) : '—'}</span><span className="font-mono text-[11px] text-faint">m/s · {meta ? Math.round(meta.wind_from_deg) : '—'}°</span></Kpi>
        </div>
      </div>
      <StationRail stations={stations} selectedId={selected?.station_id} onSelect={onSelect} open={railOpen} setOpen={setRailOpen} />
      <Inspector station={selected} point={point} probe={probe} onCloseProbe={onCloseProbe} trajectory={trajectory} geojson={geojson} open={inspOpen} setOpen={setInspOpen} explainer={health?.explainer} />
      <BottomDock horizon={horizon} setHorizon={setHorizon} horizons={horizons} layers={layers} setLayers={setLayers} basemap={basemap} setBasemap={setBasemap} onRecenter={onRecenter}
        meta={meta} />
      {tipsOpen && <TipsPanel subject={subject} onClose={() => setTipsOpen(false)} />}
    </div>
  );
}
