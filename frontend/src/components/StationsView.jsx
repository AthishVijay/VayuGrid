import { Search } from 'lucide-react';
import { SourceBadge, av, band, fmt, naqiInk, scaleName, scaleShort } from '../utils/naqi.jsx';
import ForecastChart from './ForecastChart';
import { AgencyFilter, Glyph, useStationFilter } from './LiveOverlay';

export default function StationsView({ stations, selected, trajectory, onSelect, onOpenMap }) {
  const { q, setQ, agency, setAgency, counts, filtered } = useStationFilter(stations);
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-fg">Monitoring Stations</h1>
          <p className="mt-1 text-sm text-muted"><span className="font-mono">{stations.length}</span> CAAQMS stations across Greater Bengaluru · {scaleName()}</p>
        </div>
        <div className="flex items-center gap-2">
          <label className="relative block w-60">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-faint" />
            <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Filter station or code…" aria-label="Filter stations"
              className="w-full rounded-lg border border-white/10 bg-black/20 py-1.5 pl-8 pr-2 text-xs text-fg placeholder:text-faint" />
          </label>
          <div className="w-64"><AgencyFilter value={agency} onChange={setAgency} counts={counts} /></div>
        </div>
      </div>
      <div className="glass-chip vayu-scroll overflow-x-auto">
        <table className="w-full text-xs">
          <thead className="bg-black/20 text-[11px] font-semibold text-muted">
            <tr>
              <th className="px-4 py-2.5 text-left">Station</th>
              <th className="px-4 py-2.5 text-left">Source</th>
              <th className="px-4 py-2.5 text-right">PM2.5</th>
              <th className="px-4 py-2.5 text-right">PM10</th>
              <th className="px-4 py-2.5 text-right">NO₂</th>
              <th className="px-4 py-2.5 text-right">Model {scaleShort()}</th>
              <th className="px-4 py-2.5 text-right">Station {scaleShort()}</th>
              <th className="px-4 py-2.5 text-left">Category</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-white/5">
            {filtered.map((s) => (
              <tr key={s.station_id} onClick={() => onSelect(s.station_id, false)} onDoubleClick={() => onOpenMap(s.station_id)}
                className={`cursor-pointer hover:bg-white/[0.04] ${selected?.station_id === s.station_id ? 'bg-accent/10' : ''}`}>
                <td className="px-4 py-2.5">
                  <div className="flex items-center gap-2"><Glyph source={s.source} operator={s.operator} aqi={av(s)} /><span className="font-semibold text-fg">{s.name}</span></div>
                  <div className="pl-4 font-mono text-[10px] text-faint">{s.operator ?? '—'} · {s.station_id} · {s.lat.toFixed(4)}°N, {s.lon.toFixed(4)}°E</div>
                </td>
                <td className="px-4 py-2.5"><SourceBadge source={s.source} /></td>
                <td className="px-4 py-2.5 text-right font-mono tabular-nums text-muted">{fmt(s.pm25)}</td>
                <td className="px-4 py-2.5 text-right font-mono tabular-nums text-muted">{fmt(s.pm10)}</td>
                <td className="px-4 py-2.5 text-right font-mono tabular-nums text-muted">{fmt(s.no2)}</td>
                <td className="px-4 py-2.5 text-right font-mono tabular-nums text-accent">{av(s, 'predicted_aqi') ?? '—'}</td>
                <td className="px-4 py-2.5 text-right font-mono font-bold tabular-nums" style={{ color: naqiInk(av(s)) }}>{av(s) ?? '—'}</td>
                <td className="px-4 py-2.5" style={{ color: naqiInk(av(s)) }}>{band(av(s))?.label ?? (s.source === 'OFFLINE' ? 'Not reporting' : 'n/a')}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="border-t border-white/5 px-4 py-2 text-[10px] text-faint">Click to select · double-click to open on the map · LIVE = CPCB real-time feed (hourly, 24-h rolling) · EST = station missing from the live feed, real 2-yr monthly mean adjusted to today · OFFLINE = not reporting.</p>
      </div>
      <div className="max-w-3xl"><ForecastChart station={selected} trajectory={trajectory} height={220} /></div>
    </div>
  );
}
