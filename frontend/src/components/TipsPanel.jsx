import { HeartPulse, Info, X } from 'lucide-react';
import { useEffect, useRef } from 'react';
import { TIPS_DISCLAIMER, tipLevel, tipsFor } from '../utils/healthTips';
import { av, naqiColor, naqiInk, scaleShort } from '../utils/naqi.jsx';
const HORIZON_LABELS = { 1: '+1h', 3: '+3h', 6: '+6h', 12: '+12h', 24: '+24h' };

/** Pick the area the tips describe: the clicked point (GNN), else the selected station (observed / estimate / GNN). */
export function tipsSubject({ probe, station }) {
  if (probe && av(probe) != null) {
    return { name: `Clicked point · ${probe.lat.toFixed(3)}°N ${probe.lon.toFixed(3)}°E`, aqi: av(probe),
      kind: 'GNN prediction (modelled)', forecast: probe.forecast };
  }
  if (!station) return null;
  const obs = av(station);
  if (obs != null && station.source !== 'OFFLINE') {
    const kind = station.source === 'ESTIMATED' ? 'Station estimate (climatology-based)' : 'Station reading (observed)';
    return { name: station.name, aqi: obs, kind };
  }
  const pred = av(station, 'predicted_aqi');
  return pred != null ? { name: station.name, aqi: pred, kind: 'GNN prediction (modelled)' } : null;
}

export function TipsButton({ subject, open, onToggle }) {
  const aqi = subject?.aqi;
  return (
    <button type="button" onClick={onToggle} aria-expanded={open} aria-controls="tips-panel"
      className="btn-ghost inline-flex items-center gap-1.5 !py-1" title="Health tips for the selected area">
      <HeartPulse className="h-3.5 w-3.5 text-accent" />Tips
      {aqi != null && <span className="h-2 w-2 rounded-full ring-1 ring-white/40" style={{ background: naqiColor(aqi) }} aria-hidden="true" />}
    </button>
  );
}

export default function TipsPanel({ subject, onClose }) {
  const ref = useRef(null);
  useEffect(() => {
    const onKey = (e) => { if (e.key === 'Escape') onClose(); };
    window.addEventListener('keydown', onKey);
    ref.current?.focus();
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);

  const t = subject ? tipsFor(subject.aqi) : null;
  // a lower category later in the forecast is a practical hint for timing outdoor plans
  const better = t && subject.forecast?.filter((f) => f.horizon_h > 0 && av(f) != null && tipLevel(av(f)) < t.level)
    .sort((a, b) => a.horizon_h - b.horizon_h)[0];

  return (
    <section id="tips-panel" ref={ref} tabIndex={-1} role="dialog" aria-label="Health tips"
      className="glass vayu-scroll pointer-events-auto absolute left-1/2 top-[8.5rem] z-30 max-h-[calc(100vh-15rem)] w-[min(400px,calc(100vw-2rem))] -translate-x-1/2 overflow-y-auto p-4 outline-none">
      <div className="flex items-start justify-between gap-3">
        <h2 className="flex items-center gap-1.5 text-sm font-semibold text-fg"><HeartPulse className="h-4 w-4 text-accent" />Health tips</h2>
        <button type="button" onClick={onClose} aria-label="Close tips" className="text-faint hover:text-fg"><X className="h-4 w-4" /></button>
      </div>
      {!t ? (
        <p className="mt-3 text-xs text-muted">Select a station or click a point on the map to see tips for that area.</p>
      ) : (
        <>
          <div className="mt-3 flex items-center gap-3 rounded-xl border border-white/10 bg-black/20 p-3">
            <span className="flex h-11 w-11 shrink-0 items-center justify-center rounded-lg font-mono text-sm font-bold"
              style={{ background: naqiColor(subject.aqi), color: t.level >= 1 && t.level <= 3 ? '#111827' : '#fff' }}>{Math.round(subject.aqi)}</span>
            <div className="min-w-0">
              <div className="truncate text-xs font-semibold text-fg">{subject.name}</div>
              <div className="text-[11px]" style={{ color: naqiInk(subject.aqi) }}>{t.band.label} · {scaleShort()}</div>
              <div className="text-[10px] text-faint">{subject.kind}</div>
            </div>
          </div>
          <h3 className="mt-3 text-[13px] font-semibold text-fg">{t.headline}</h3>
          <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs leading-relaxed text-muted">
            {t.tips.map((tip) => <li key={tip}>{tip}</li>)}
          </ul>
          {better && (
            <p className="mt-2 text-xs text-muted">The model forecasts <span style={{ color: naqiInk(av(better)) }}>lower levels</span> by{' '}
              <span className="font-mono text-fg">{HORIZON_LABELS[better.horizon_h] ?? `+${better.horizon_h}h`}</span>. Forecasts are uncertain.</p>
          )}
          {t.official && (
            <p className="mt-2 border-l-2 border-white/15 pl-2 text-[11px] italic text-faint">CPCB health statement: “{t.official}”</p>
          )}
        </>
      )}
      <p className="mt-3 flex gap-1.5 border-t border-white/5 pt-2 text-[10.5px] leading-snug text-faint">
        <Info className="mt-0.5 h-3 w-3 shrink-0" />{TIPS_DISCLAIMER}
      </p>
    </section>
  );
}
