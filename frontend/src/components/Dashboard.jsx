import {
  ArrowDown, ArrowUp, ArrowUpRight, BarChart3, Brain, ChevronRight, Cigarette, Clock, Compass, Gauge, HeartPulse, Home,
  Info, LineChart, LocateFixed, MapPin, Network, Share2, Wind,
} from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api } from '../api';
import { TIPS_DISCLAIMER, tipsFor } from '../utils/healthTips';
import {
  NAQI_BANDS, SourceBadge, activeBands, av, band, fmt, fmtDate, fmtTime, haversineKm, inkFor, isUs, naqiColor, naqiInk, scaleName, scaleShort,
} from '../utils/naqi.jsx';
import MiniMap from './MiniMap';
import DataSources from './DataSources';

const HL = { 0: 'Now', 1: '+1h', 3: '+3h', 6: '+6h', 12: '+12h', 24: '+24h' };
const POLLUTANTS = [
  ['pm25', <>PM<sub>2.5</sub></>, 'Particulate Matter', true],
  ['pm10', <>PM<sub>10</sub></>, 'Particulate Matter', true],
  ['no2', <>NO<sub>2</sub></>, 'Nitrogen Dioxide', true],
  ['so2', <>SO<sub>2</sub></>, 'Sulphur Dioxide', false],
  ['co', 'CO', 'Carbon Monoxide', false],
  ['o3', <>O<sub>3</sub></>, 'Ozone', false],
  ['nh3', <>NH<sub>3</sub></>, 'Ammonia', false],
];
const SECTIONS = [['overview', 'AQI'], ['forecast', 'Forecast'], ['pollutants', 'Pollutants'], ['locations', 'Locations'], ['health', 'Health'], ['sources', 'Sources']];
const COMPASS = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW'];
const compass = (deg) => (deg == null ? '—' : COMPASS[Math.round(((deg % 360) / 22.5)) % 16]);

const median = (xs) => {
  const v = xs.filter((x) => x != null && !Number.isNaN(x)).sort((a, b) => a - b);
  if (!v.length) return null;
  const m = Math.floor(v.length / 2);
  return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
};
// Pollutant sub-indices are always on the Indian NAQI scale, whatever the display scale.
const naqiBandOf = (v) => (v == null ? null : NAQI_BANDS.find((b) => Math.round(v) <= b.max) ?? NAQI_BANDS[NAQI_BANDS.length - 1]);
const reporting = (s) => s.source !== 'OFFLINE' && av(s) != null;
const tint = (c, pct) => `color-mix(in oklab, ${c} ${pct}%, var(--th-base))`;

function scrollToId(id) {
  document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

/** City summary (median of reporting stations) or one station. */
function useSubject(stations, dashId) {
  return useMemo(() => {
    const st = dashId ? stations.find((s) => s.station_id === dashId) : null;
    if (st) {
      const obs = reporting(st) ? av(st) : null;
      return {
        kind: 'station', id: st.station_id, name: st.name, zone: st.zone, station: st, lat: st.lat, lon: st.lon,
        aqi: obs ?? av(st, 'predicted_aqi'), modelled: obs == null, timestamp: st.timestamp,
        pm25: st.pm25, pm10: st.pm10, no2: st.no2, sub: st.sub_indices ?? {},
      };
    }
    const live = stations.filter(reporting);
    const sub = {};
    POLLUTANTS.forEach(([k]) => { sub[k] = median(live.map((s) => s.sub_indices?.[k])); });
    return {
      kind: 'city', id: null, name: 'Bengaluru', station: null, aqi: median(live.map((s) => av(s))), count: live.length,
      pm25: median(live.map((s) => s.pm25)), pm10: median(live.map((s) => s.pm10)), no2: median(live.map((s) => s.no2)), sub,
      timestamp: live.map((s) => s.timestamp).filter(Boolean).sort().at(-1),
    };
  }, [stations, dashId]);
}

function ScaleBar({ aqi }) {
  const bands = activeBands();
  let pos = null;
  if (aqi != null) {
    const i = bands.findIndex((b) => Math.round(aqi) <= b.max);
    const lo = i > 0 ? bands[i - 1].max : 0;
    const hi = Number.isFinite(bands[i].max) ? bands[i].max : lo + 100;
    pos = ((i + Math.min(1, (aqi - lo) / (hi - lo))) / bands.length) * 100;
  }
  return (
    <div className="mt-5 max-w-md">
      <div className="grid text-center text-[11px] font-semibold text-muted" style={{ gridTemplateColumns: `repeat(${bands.length}, 1fr)` }}>
        {bands.map((b) => <span key={b.label} className="truncate px-0.5" title={b.label}>{b.short}</span>)}
      </div>
      <div className="relative mt-1 flex h-1.5 overflow-visible rounded-full">
        {bands.map((b, i) => <span key={b.label} className={`flex-1 ${i === 0 ? 'rounded-l-full' : ''} ${i === bands.length - 1 ? 'rounded-r-full' : ''}`} style={{ background: b.color }} />)}
        {pos != null && (
          <span className="absolute top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-[3px] border-white shadow"
            style={{ left: `${pos}%`, background: naqiColor(aqi) }} aria-hidden="true" />
        )}
      </div>
      <div className="mt-1 grid text-[11px] text-faint" style={{ gridTemplateColumns: `repeat(${bands.length}, 1fr)` }}>
        {bands.map((b, i) => <span key={b.label}>{i === 0 ? 0 : bands[i - 1].max}</span>)}
      </div>
    </div>
  );
}

function Hero({ subject, meta, health, forecast, onLocate, locateMsg }) {
  const b = band(subject.aqi);
  const c = b?.color ?? '#94a3b8';
  const windKmh = meta?.wind_speed_ms != null ? meta.wind_speed_ms * 3.6 : null;
  const next = forecast.find((f) => f.h === 24) ?? forecast.at(-1);
  const trend = next && subject.aqi != null ? next.v - subject.aqi : null;
  const [copied, setCopied] = useState(false);
  const share = async () => {
    const text = `${subject.name} air quality: ${subject.aqi ?? '—'} ${scaleShort()} (${b?.label ?? 'n/a'}) · VayuGrid`;
    try {
      if (navigator.share) await navigator.share({ title: 'VayuGrid', text, url: location.href });
      else { await navigator.clipboard.writeText(`${text} ${location.href}`); setCopied(true); setTimeout(() => setCopied(false), 2000); }
    } catch { /* dismissed */ }
  };
  return (
    <>
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="min-w-0">
          <span className="inline-flex items-center gap-1.5 rounded bg-red-600 px-2 py-0.5 text-xs font-bold uppercase text-white">
            <span className="live-dot h-2 w-2 rounded-full bg-white" />Live
          </span>
          <h1 className="mt-3 text-2xl font-extrabold tracking-tight text-fg sm:text-[1.7rem]">
            {subject.name} Air Quality Index (AQI) <span className="font-semibold text-muted">| Air Pollution</span>
          </h1>
          <p className="mt-1.5 text-lg text-muted">
            {subject.kind === 'city'
              ? <>Real-time PM2.5, PM10 air pollution level in Bengaluru, from {subject.count} reporting stations</>
              : <>Real-time air pollution level at {subject.name}{subject.zone ? `, ${subject.zone}` : ''}</>}
          </p>
          <p className="mt-2 text-sm italic text-faint">
            Last updated: <span className="font-bold not-italic text-muted">{fmtDate(health?.last_rebuild ?? subject.timestamp)}</span> (IST)
          </p>
        </div>
        <div className="flex items-center gap-3">
          <button type="button" onClick={onLocate} className="dash-outline"><LocateFixed className="h-4 w-4" />Locate me</button>
          <button type="button" onClick={share} aria-label="Share" title={copied ? 'Link copied' : 'Share'}
            className="flex h-9 w-9 items-center justify-center rounded-full border border-line text-muted hover:text-accent">
            <Share2 className="h-4 w-4" />
          </button>
        </div>
      </div>
      {locateMsg && <p role="status" className="mt-2 text-right text-xs text-faint">{locateMsg}</p>}
      {copied && <p role="status" className="mt-2 text-right text-xs text-ok">Link copied</p>}

      <div className="relative mt-6 overflow-hidden rounded-[1.6rem] p-6 sm:p-8"
        style={{ background: `linear-gradient(115deg, ${tint(c, 8)} 0%, ${tint(c, 22)} 45%, ${tint(c, 48)} 100%)` }}>
        {/* soft decorative haze */}
        <div className="pointer-events-none absolute -right-20 -top-24 h-72 w-72 rounded-full opacity-40 blur-3xl" style={{ background: c }} />
        <div className="relative grid gap-8 lg:grid-cols-[1.25fr_1fr] lg:items-center">
          <div>
            <div className="flex flex-wrap items-start gap-x-10 gap-y-4">
              <div>
                <div className="flex items-center gap-2 text-sm font-bold text-fg">
                  <span className="live-dot h-2.5 w-2.5 rounded-full" style={{ background: naqiColor(subject.aqi) }} />
                  {subject.modelled ? 'Model estimate' : 'Live AQI'}
                </div>
                <div className="mt-1 flex items-end gap-2">
                  <span className="font-extrabold leading-none tabular-nums" style={{ fontSize: 'clamp(4rem, 9vw, 6rem)', color: naqiInk(subject.aqi) }}>
                    {subject.aqi != null ? Math.round(subject.aqi) : '—'}
                  </span>
                  <span className="mb-2 text-xs font-semibold text-muted">{scaleShort()}</span>
                </div>
              </div>
              <div className="pt-1 text-center">
                <div className="text-sm font-bold text-fg">Air quality is</div>
                <div className="mt-2 rounded-xl px-6 py-2.5 text-2xl font-extrabold"
                  style={{ background: tint(c, 30), color: naqiInk(subject.aqi), boxShadow: `inset 0 0 0 1px ${tint(c, 55)}` }}>
                  {b?.label ?? 'No data'}
                </div>
              </div>
            </div>
            <div className="mt-5 flex flex-wrap gap-x-10 gap-y-1 text-lg font-bold text-muted">
              <span>PM2.5 : <span className="text-fg tabular-nums">{fmt(subject.pm25)}</span> <span className="text-xs font-semibold">µg/m³</span></span>
              <span>PM10 : <span className="text-fg tabular-nums">{fmt(subject.pm10)}</span> <span className="text-xs font-semibold">µg/m³</span></span>
            </div>
            <ScaleBar aqi={subject.aqi} />
          </div>

          <div className="rounded-2xl border border-white/60 bg-white/55 backdrop-blur-md dark-glass">
            <div className="flex items-center gap-4 p-5">
              <span className="flex h-14 w-14 items-center justify-center rounded-2xl bg-sky-500/15 text-sky-600"><Wind className="h-8 w-8" /></span>
              <div>
                <div className="text-3xl font-extrabold text-fg tabular-nums">{windKmh != null ? windKmh.toFixed(1) : '—'}<span className="ml-1 text-base font-bold text-muted">km/h</span></div>
                <div className="text-sm font-semibold text-muted">Wind from {compass(meta?.wind_from_deg)} {meta?.wind_from_deg != null && <span className="text-faint">({Math.round(meta.wind_from_deg)}°)</span>}</div>
              </div>
            </div>
            <div className="grid grid-cols-3 divide-x divide-slate-900/10 border-t border-slate-900/10 text-center text-xs">
              <div className="p-3">
                <div className="flex items-center justify-center gap-1 font-semibold text-muted"><Compass className="h-3.5 w-3.5" />Air moves to</div>
                <div className="mt-1 font-bold text-fg">{compass(meta?.wind_from_deg != null ? meta.wind_from_deg + 180 : null)}</div>
              </div>
              <div className="p-3">
                <div className="flex items-center justify-center gap-1 font-semibold text-muted"><Clock className="h-3.5 w-3.5" />In 24 h</div>
                <div className="mt-1 font-bold" style={{ color: next ? naqiInk(next.v) : undefined }}>
                  {next?.v ?? '—'} {trend != null && (trend > 0 ? <ArrowUp className="inline h-3 w-3" /> : <ArrowDown className="inline h-3 w-3" />)}
                </div>
              </div>
              <div className="p-3">
                <div className="flex items-center justify-center gap-1 font-semibold text-muted"><Gauge className="h-3.5 w-3.5" />Data</div>
                <div className="mt-1 font-bold capitalize text-fg">{meta?.data_freshness ?? health?.data_freshness ?? '—'}</div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </>
  );
}

function SectionHead({ kicker, title, sub, right }) {
  return (
    <div className="dash-rule mb-6 flex flex-wrap items-end justify-between gap-4 pb-4">
      <div>
        {kicker && <div className="text-sm text-muted">{kicker}</div>}
        <h2 className="dash-h2">{title}</h2>
        {sub && <div className="dash-sub mt-0.5">{sub}</div>}
      </div>
      {right}
    </div>
  );
}

function Pollutants({ subject }) {
  return (
    <section id="pollutants" className="scroll-mt-32">
      <SectionHead title="Major Air Pollutants" sub={subject.name}
        right={<span className="text-xs text-faint">Card colour = Indian NAQI sub-index band</span>} />
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
        {POLLUTANTS.map(([k, sym, name, conc]) => {
          const si = subject.sub?.[k];
          const b = naqiBandOf(si);
          const val = conc ? subject[k] : null;
          return (
            <div key={k} className="dash-card flex items-center gap-4 overflow-hidden !rounded-2xl border-l-[5px] p-4"
              style={{ borderLeftColor: b?.color ?? 'var(--th-line)' }}>
              <span className="flex h-12 w-12 shrink-0 items-center justify-center rounded-full text-[13px] font-extrabold text-muted"
                style={{ background: b ? tint(b.color, 18) : 'var(--th-surface)' }}>{sym}</span>
              <div className="min-w-0 flex-1">
                <div className="text-[15px] font-bold leading-tight text-fg">{name}</div>
                <div className="text-sm font-semibold text-muted">({sym})</div>
              </div>
              <div className="text-right">
                {val != null ? (
                  <><div className="text-2xl font-extrabold tabular-nums text-fg">{fmt(val)}</div><div className="text-xs font-semibold text-muted">µg/m³</div></>
                ) : (
                  <><div className="text-2xl font-extrabold tabular-nums text-fg">{fmt(si)}</div><div className="text-xs font-semibold text-muted">sub-index</div></>
                )}
                {val != null && si != null && <div className="mt-0.5 text-[11px] font-semibold" style={{ color: b?.inkLight }}>sub-index {fmt(si)}</div>}
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}

function ForecastGraph({ subject, forecast, cityForecast }) {
  const [mode, setMode] = useState('bar');
  const data = forecast.map((f) => ({ ...f, city: cityForecast.find((c) => c.h === f.h)?.v ?? null }));
  const vals = data.filter((d) => d.v != null);
  const min = vals.reduce((m, d) => (!m || d.v < m.v ? d : m), null);
  const max = vals.reduce((m, d) => (!m || d.v > m.v ? d : m), null);
  const tick = { fontSize: 12, fill: 'var(--th-faint)', fontFamily: 'Nunito, sans-serif' };
  const tip = { borderRadius: 12, border: '1px solid rgb(15 23 42 / .1)', fontSize: 12, background: 'var(--th-base)', color: 'var(--th-fg)', boxShadow: '0 10px 30px rgb(15 23 42 / .15)' };
  const fmtTip = (v, n) => [`${v} ${scaleShort()}`, n === 'city' ? 'Bengaluru median' : subject.name];
  return (
    <section id="forecast" className="scroll-mt-32">
      <SectionHead kicker="AQI Graph" title="24-Hour Air Quality Forecast" sub={subject.name}
        right={(
          <div className="flex items-center gap-2" role="group" aria-label="Chart type">
            <button type="button" aria-pressed={mode === 'line'} onClick={() => setMode('line')} aria-label="Line chart"
              className={`flex h-9 w-9 items-center justify-center rounded-lg border ${mode === 'line' ? 'border-accent bg-accent/10 text-accent' : 'border-line text-muted'}`}><LineChart className="h-4 w-4" /></button>
            <button type="button" aria-pressed={mode === 'bar'} onClick={() => setMode('bar')} aria-label="Bar chart"
              className={`flex h-9 w-9 items-center justify-center rounded-lg border ${mode === 'bar' ? 'border-accent bg-accent/10 text-accent' : 'border-line text-muted'}`}><BarChart3 className="h-4 w-4" /></button>
            <span className="ml-2 rounded-xl border border-line px-4 py-2 text-sm font-semibold text-muted">{scaleShort()}</span>
          </div>
        )} />
      <div className="dash-card p-5 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <span className="inline-flex items-center gap-2 rounded-xl border border-line px-3 py-2 text-sm font-bold text-muted">
            <span className="h-3 w-3 rounded-full bg-slate-500" />{subject.name}
            {subject.kind === 'station' && <span className="ml-2 inline-flex items-center gap-1 text-xs font-semibold text-faint"><span className="w-4 border-t-2 border-dashed border-faint" />city median</span>}
          </span>
          <div className="flex gap-3">
            {[[min, 'Min.', ArrowDown, 'text-ok'], [max, 'Max.', ArrowUp, 'text-bad']].map(([d, lab, Icon, cls]) => d && (
              <div key={lab} className="flex items-center gap-2.5 rounded-xl border border-line p-1.5 pr-3">
                <span className="flex h-9 min-w-11 items-center justify-center rounded-lg px-2 text-base font-extrabold" style={{ background: naqiColor(d.v), color: inkFor(d.v) }}>{d.v}</span>
                <div className="text-[11px] leading-tight">
                  <div className={`flex items-center gap-0.5 font-bold ${cls}`}><Icon className="h-3 w-3" />{lab} {scaleShort()}</div>
                  <div className="flex items-center gap-1 text-faint"><Clock className="h-3 w-3" />{d.label}</div>
                </div>
              </div>
            ))}
          </div>
        </div>
        <div className="mt-5 h-72">
          {data.length === 0 ? (
            <div className="flex h-full items-center justify-center text-sm text-faint">Forecast loading…</div>
          ) : (
            <ResponsiveContainer width="100%" height="100%">
              {mode === 'bar' ? (
                <BarChart data={data} margin={{ top: 10, right: 8, left: -10, bottom: 0 }} barCategoryGap="22%">
                  <CartesianGrid stroke="rgb(100 116 139 / .18)" vertical={false} />
                  <XAxis dataKey="label" tick={tick} tickLine={false} axisLine={{ stroke: 'rgb(100 116 139 / .3)' }} />
                  <YAxis tick={tick} tickLine={false} axisLine={false} />
                  <Tooltip contentStyle={tip} cursor={{ fill: 'rgb(100 116 139 / .08)' }} formatter={fmtTip} />
                  <Bar dataKey="v" radius={[6, 6, 0, 0]} isAnimationActive={false}>
                    {data.map((d) => <Cell key={d.h} fill={naqiColor(d.v)} />)}
                  </Bar>
                </BarChart>
              ) : (
                <AreaChart data={data} margin={{ top: 10, right: 8, left: -10, bottom: 0 }}>
                  <defs><linearGradient id="dashFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="var(--th-accent)" stopOpacity={0.3} /><stop offset="100%" stopColor="var(--th-accent)" stopOpacity={0.02} /></linearGradient></defs>
                  <CartesianGrid stroke="rgb(100 116 139 / .18)" vertical={false} />
                  <XAxis dataKey="label" tick={tick} tickLine={false} axisLine={{ stroke: 'rgb(100 116 139 / .3)' }} />
                  <YAxis tick={tick} tickLine={false} axisLine={false} />
                  <Tooltip contentStyle={tip} formatter={fmtTip} />
                  {subject.kind === 'station' && <Area dataKey="city" stroke="var(--th-faint)" strokeDasharray="5 4" fill="none" isAnimationActive={false} />}
                  <Area dataKey="v" stroke="var(--th-accent)" strokeWidth={2.5} fill="url(#dashFill)" dot={{ r: 4, fill: 'var(--th-accent)' }} isAnimationActive={false} />
                </AreaChart>
              )}
            </ResponsiveContainer>
          )}
        </div>
        <p className="mt-3 text-xs text-faint">Predicted by VayuGrid&apos;s wind-aware GATv2 + Temporal Transformer (one trained head per horizon). Forecasts are uncertain, especially at +24 h.</p>
      </div>
    </section>
  );
}

function StatusPill({ aqi }) {
  const b = band(aqi);
  if (!b) return <span className="text-xs text-faint">No data</span>;
  return <span className="inline-block min-w-24 rounded-md px-2.5 py-1 text-center text-xs font-bold" style={{ background: b.color, color: inkFor(aqi) }}>{b.short === b.label ? b.label : b.short}</span>;
}

function Locations({ stations, dashId, onPick }) {
  const rows = [...stations].sort((a, b) => (av(b) ?? av(b, 'predicted_aqi') ?? -1) - (av(a) ?? av(a, 'predicted_aqi') ?? -1));
  return (
    <section id="locations" className="scroll-mt-32">
      <SectionHead title="Bengaluru's Locations" sub="Real-time Air Pollution Level"
        right={<span className="text-xs text-faint">{stations.length} CAAQMS stations · click a row to focus it</span>} />
      <div className="dash-card overflow-x-auto p-2 sm:p-4">
        <table className="w-full min-w-[760px] text-sm">
          <thead className="text-[13px] font-semibold text-muted">
            <tr>
              <th className="px-4 py-3 text-left">Location</th>
              <th className="px-4 py-3 text-center">Status</th>
              <th className="px-4 py-3 text-right">{scaleShort()}</th>
              <th className="px-4 py-3 text-right">PM<sub>2.5</sub> <span className="text-[11px] text-faint">(µg/m³)</span></th>
              <th className="px-4 py-3 text-right">PM<sub>10</sub> <span className="text-[11px] text-faint">(µg/m³)</span></th>
              <th className="px-4 py-3 text-right">NO<sub>2</sub> <span className="text-[11px] text-faint">(µg/m³)</span></th>
              <th className="px-4 py-3 text-right">Model</th>
              <th className="px-4 py-3 text-left">Source</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((s) => {
              const v = reporting(s) ? av(s) : null;
              const active = s.station_id === dashId;
              return (
                <tr key={s.station_id} onClick={() => onPick(s.station_id)} tabIndex={0}
                  onKeyDown={(e) => { if (e.key === 'Enter') onPick(s.station_id); }}
                  className={`cursor-pointer rounded-xl transition-colors odd:bg-slate-500/[0.045] hover:bg-accent/10 ${active ? '!bg-accent/15' : ''}`}>
                  <td className="rounded-l-xl px-4 py-3">
                    <div className="font-bold text-fg">{s.name}</div>
                    <div className="text-xs text-faint">{s.zone ?? '—'} · {s.operator ?? s.source}</div>
                  </td>
                  <td className="px-4 py-3 text-center"><StatusPill aqi={v} /></td>
                  <td className="px-4 py-3 text-right text-base font-extrabold tabular-nums" style={{ color: naqiInk(v) }}>{v ?? '—'}</td>
                  <td className="px-4 py-3 text-right font-semibold tabular-nums text-muted">{fmt(s.pm25)}</td>
                  <td className="px-4 py-3 text-right font-semibold tabular-nums text-muted">{fmt(s.pm10)}</td>
                  <td className="px-4 py-3 text-right font-semibold tabular-nums text-muted">{fmt(s.no2)}</td>
                  <td className="px-4 py-3 text-right font-semibold tabular-nums text-accent">{av(s, 'predicted_aqi') ?? '—'}</td>
                  <td className="rounded-r-xl px-4 py-3"><SourceBadge source={s.source} /></td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function Zones({ stations, onPick }) {
  const zones = useMemo(() => {
    const g = new Map();
    stations.forEach((s) => { const z = s.zone ?? 'Other'; g.set(z, [...(g.get(z) ?? []), s]); });
    return [...g.entries()].map(([zone, list]) => {
      const live = list.filter(reporting);
      return { zone, list, aqi: median(live.map((s) => av(s))), pm25: median(live.map((s) => s.pm25)), worst: [...live].sort((a, b) => av(b) - av(a))[0] ?? list[0] };
    }).sort((a, b) => (b.aqi ?? -1) - (a.aqi ?? -1));
  }, [stations]);
  const live = stations.filter(reporting).sort((a, b) => av(b) - av(a));
  const most = live[0], least = live.at(-1);
  return (
    <section className="scroll-mt-32">
      <SectionHead title="Bengaluru's Zones" sub="Air Quality Index" />
      <div className="grid gap-6 lg:grid-cols-[1fr_300px]">
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
          {zones.map((z) => (
            <button key={z.zone} type="button" onClick={() => onPick(z.worst.station_id)}
              className="dash-card group relative flex items-center gap-4 !rounded-2xl p-4 text-left hover:border-accent">
              <ArrowUpRight className="absolute right-3 top-3 h-5 w-5 rounded-full bg-fg/80 p-0.5 text-[var(--th-base)] opacity-70 group-hover:opacity-100" />
              <span className="flex h-14 w-14 shrink-0 items-center justify-center rounded-2xl" style={{ background: tint(naqiColor(z.aqi), 20) }}>
                <MapPin className="h-7 w-7" style={{ color: naqiInk(z.aqi) }} />
              </span>
              <div className="min-w-0">
                <div className="truncate text-base font-bold text-fg">{z.zone}</div>
                <div className="text-2xl font-extrabold tabular-nums" style={{ color: naqiInk(z.aqi) }}>{z.aqi != null ? Math.round(z.aqi) : '—'}</div>
                <div className="flex gap-4 text-xs text-faint">
                  <span>Stations<br /><b className="text-sm text-muted">{z.list.length}</b></span>
                  <span>PM2.5<br /><b className="text-sm text-muted">{fmt(z.pm25)}</b></span>
                </div>
              </div>
            </button>
          ))}
        </div>
        <div className="dash-card p-5">
          <h3 className="flex items-center gap-1.5 font-bold text-fg">Most &amp; Least Polluted <Info className="h-4 w-4 text-faint" /></h3>
          {[[most, 'Most polluted', 'text-bad'], [least, 'Least polluted', 'text-ok']].map(([s, lab, cls]) => s && (
            <button key={lab} type="button" onClick={() => onPick(s.station_id)} className="mt-4 flex w-full items-center justify-between gap-3 rounded-xl border border-line p-3 text-left hover:border-accent">
              <div className="min-w-0"><div className={`text-sm font-semibold ${cls}`}>{lab}</div><div className="truncate font-bold text-fg">{s.name}</div></div>
              <span className="rounded-lg px-4 py-2 text-lg font-extrabold" style={{ background: naqiColor(av(s)), color: inkFor(av(s)) }}>{av(s)}</span>
            </button>
          ))}
          <p className="mt-3 text-xs text-faint">* Among stations reporting right now ({scaleName()}).</p>
        </div>
      </div>
    </section>
  );
}

const CONDITIONS = [
  ['Asthma', 'Wheezing, chest tightness and coughing can worsen when particulate levels rise.'],
  ['Heart issues', 'Fine particles are linked to extra strain on the heart and blood vessels.'],
  ['Allergies', 'Pollutants can irritate the nose, eyes and throat and add to allergy symptoms.'],
  ['COPD', 'Polluted air can make breathlessness and coughing worse for people with COPD.'],
];
const RISK = [['Low', 0], ['Low', 0], ['Mild', 1], ['Moderate', 2], ['High', 3], ['Very high', 3]];

function Health({ subject }) {
  const [cond, setCond] = useState(0);
  const t = subject.aqi != null ? tipsFor(subject.aqi) : null;
  const cigs = subject.pm25 != null ? subject.pm25 / 22 : null;
  const [risk, riskLevel] = t ? RISK[Math.min(t.level, 5)] : ['—', 0];
  const riskColor = ['var(--th-green)', 'var(--th-yellow)', 'var(--th-orange)', 'var(--th-red)'][riskLevel];
  return (
    <section id="health" className="scroll-mt-32">
      <SectionHead title="Health Advice For People Living In" sub={subject.name} />
      <div className="grid gap-6 lg:grid-cols-[1fr_1.4fr]">
        <div className="dash-card relative overflow-hidden p-6">
          <div className="flex items-start gap-4">
            <div>
              <div className="text-5xl font-extrabold text-red-600 tabular-nums">{cigs != null ? cigs.toFixed(1) : '—'}</div>
              <div className="mt-1 text-lg font-bold text-red-600">Cigarettes per day</div>
            </div>
            <Cigarette className="ml-auto h-16 w-16 text-faint/60" aria-hidden="true" />
          </div>
          <p className="mt-4 text-[15px] text-muted">Breathing the air here is roughly as harmful as smoking <b className="text-fg">{cigs != null ? cigs.toFixed(1) : '—'}</b> cigarettes a day
            {cigs != null && <> (about <b className="text-fg">{Math.round(cigs * 30)}</b> a month)</>}.</p>
          <p className="mt-3 text-[11px] italic text-faint">Rule of thumb from Berkeley Earth: 22 µg/m³ of PM2.5 over a day ≈ 1 cigarette. A rough comparison, not a medical measure.</p>
        </div>
        <div className="dash-card p-6">
          <h3 className="text-lg font-bold text-fg">Prevent Health Problems: Understand Your Risks</h3>
          <div className="mt-4 flex flex-wrap gap-2" role="tablist">
            {CONDITIONS.map(([name], i) => (
              <button key={name} type="button" role="tab" aria-selected={cond === i} aria-pressed={cond === i} onClick={() => setCond(i)} className="dash-pill">{name}</button>
            ))}
          </div>
          <div className="mt-5 grid gap-5 sm:grid-cols-[180px_1fr]">
            <div className="flex flex-col items-center justify-center rounded-2xl p-4 text-center" style={{ background: tint(riskColor, 14) }}>
              <HeartPulse className="h-10 w-10" style={{ color: riskColor }} />
              <div className="mt-2 text-sm font-semibold text-muted">{CONDITIONS[cond][0]} risk</div>
              <div className="text-xl font-extrabold" style={{ color: riskColor }}>{risk}</div>
            </div>
            <div>
              <p className="text-sm text-muted">{CONDITIONS[cond][1]}</p>
              {t && (
                <>
                  <h4 className="mt-3 font-bold text-fg">{t.headline}</h4>
                  <ul className="mt-1.5 list-disc space-y-1 pl-5 text-sm text-muted">{t.tips.map((x) => <li key={x}>{x}</li>)}</ul>
                  {t.official && <p className="mt-3 border-l-2 border-line pl-3 text-xs italic text-faint">CPCB health statement: “{t.official}”</p>}
                </>
              )}
            </div>
          </div>
          <p className="mt-4 flex gap-1.5 text-[11px] italic leading-snug text-faint"><Info className="mt-0.5 h-3 w-3 shrink-0" />{TIPS_DISCLAIMER}</p>
        </div>
      </div>
    </section>
  );
}

function ModelTeaser({ health, benchmarks, onOpenModels }) {
  const stats = [
    [Network, 'Road segments', health?.num_segments?.toLocaleString('en-IN')],
    [Brain, 'Graph nodes', health?.num_nodes?.toLocaleString('en-IN')],
    [MapPin, 'Live stations', health?.active_station_count],
    [Clock, 'Inference', health?.last_inference_s != null ? `${health.last_inference_s.toFixed(1)} s` : null],
  ];
  return (
    <section className="dash-card overflow-hidden p-6 sm:p-8" style={{ background: 'linear-gradient(120deg, rgb(var(--th-glow) / .08), var(--th-base) 60%)' }}>
      <div className="flex flex-wrap items-center justify-between gap-6">
        <div className="max-w-xl">
          <div className="text-sm font-semibold text-accent">How VayuGrid predicts</div>
          <h2 className="dash-h2 mt-1">Hyperlocal AQI for every road, not just every station</h2>
          <p className="mt-2 text-sm text-muted">A wind-aware graph neural network (GATv2 message passing along wind direction plus a per-node Temporal Transformer) spreads {health?.active_station_count ?? 'the'} station readings across Bengaluru&apos;s OSM road graph, every 15 minutes.
            {benchmarks ? ' Accuracy is checked with leave-one-station-out validation.' : ''}</p>
          <button type="button" onClick={onOpenModels} className="btn-accent mt-4 inline-flex items-center gap-1.5 !px-4 !py-2 !text-sm">Models &amp; accuracy <ChevronRight className="h-4 w-4" /></button>
        </div>
        <div className="grid grid-cols-2 gap-3">
          {stats.map(([Icon, lab, v]) => (
            <div key={lab} className="rounded-2xl border border-line bg-[var(--th-base)] px-5 py-4">
              <Icon className="h-5 w-5 text-accent" />
              <div className="mt-2 text-xl font-extrabold tabular-nums text-fg">{v ?? '—'}</div>
              <div className="text-xs font-semibold text-faint">{lab}</div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}

export default function Dashboard({ stations, health, geojson, benchmarks, dashId, setDashId, scale, dark, onOpenMap, onOpenModels }) {
  const subject = useSubject(stations, dashId);
  const [traj, setTraj] = useState(null);
  const [active, setActive] = useState('overview');
  const [locateMsg, setLocateMsg] = useState('');
  const trajId = dashId ?? stations.find((s) => s.predicted_aqi != null)?.station_id ?? stations[0]?.station_id;

  useEffect(() => {
    if (!trajId) return undefined;
    let live = true;
    api.trajectory(trajId).then((t) => live && setTraj(t)).catch(() => live && setTraj(null));
    return () => { live = false; };
  }, [trajId, health?.last_rebuild]);

  useEffect(() => {
    const obs = new IntersectionObserver((es) => {
      const vis = es.filter((e) => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top)[0];
      if (vis) setActive(vis.target.id);
    }, { rootMargin: '-140px 0px -55% 0px' });
    SECTIONS.forEach(([id]) => { const el = document.getElementById(id); if (el) obs.observe(el); });
    return () => obs.disconnect();
  }, []);

  const cityForecast = useMemo(() => {
    const arr = traj?.[isUs() ? 'city_median_us' : 'city_median'] ?? [];
    return (traj?.horizons ?? []).map((h, i) => ({ h, label: HL[h] ?? `+${h}h`, v: arr[i] ?? null }));
  }, [traj, scale]); // eslint-disable-line react-hooks/exhaustive-deps
  const forecast = useMemo(() => {
    if (subject.kind === 'city') return cityForecast;
    return (traj?.series ?? []).filter((p) => av(p, 'gnn') != null).map((p) => ({ h: p.horizon_h, label: p.label ?? HL[p.horizon_h], v: av(p, 'gnn') }));
  }, [subject.kind, traj, cityForecast, scale]); // eslint-disable-line react-hooks/exhaustive-deps

  const pick = (id) => { setDashId(id); window.requestAnimationFrame(() => document.getElementById('dash-top')?.scrollIntoView({ behavior: 'smooth' })); };

  const locate = () => {
    if (!navigator.geolocation) { setLocateMsg('Location is not available in this browser.'); return; }
    setLocateMsg('Finding your location…');
    navigator.geolocation.getCurrentPosition((p) => {
      const { latitude: la, longitude: lo } = p.coords;
      const near = stations.reduce((m, s) => { const d = haversineKm(la, lo, s.lat, s.lon); return !m || d < m.d ? { s, d } : m; }, null);
      if (!near || near.d > 60) { setLocateMsg('You seem to be outside Bengaluru. Showing the city summary.'); setDashId(null); return; }
      setDashId(near.s.station_id);
      setLocateMsg(`Nearest station: ${near.s.name} (${near.d.toFixed(1)} km away)`);
    }, () => setLocateMsg('Location permission was denied.'), { timeout: 10000 });
  };

  return (
    <div id="dash-top" className="pb-16">
      {/* sticky location bar with section pills */}
      <div className="sticky top-0 z-20 border-b border-line/60 bg-[var(--th-base)]/95 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-8">
          <div className="flex min-w-0 items-center gap-2 text-lg font-semibold text-fg">
            <MapPin className="h-5 w-5 shrink-0 text-muted" /><span className="truncate">{subject.name}</span>
            {subject.aqi != null && <span className="rounded-md px-2 py-0.5 text-sm font-extrabold" style={{ background: naqiColor(subject.aqi), color: inkFor(subject.aqi) }}>{Math.round(subject.aqi)}</span>}
          </div>
          <nav className="vayu-scroll flex gap-2 overflow-x-auto" aria-label="Sections">
            {SECTIONS.map(([id, lab]) => (
              <button key={id} type="button" className="dash-pill shrink-0" aria-pressed={active === id} onClick={() => scrollToId(id)}>{lab}</button>
            ))}
          </nav>
        </div>
      </div>

      <div className="mx-auto max-w-7xl space-y-16 px-4 pt-6 sm:px-8">
        <div id="overview" className="scroll-mt-32">
          <nav aria-label="Breadcrumb" className="mb-5 flex flex-wrap items-center gap-1.5 text-sm">
            <Home className="h-4 w-4 text-accent" />
            {['India', 'Karnataka'].map((x) => <span key={x} className="inline-flex items-center gap-1.5 text-accent">{x}<ChevronRight className="h-3.5 w-3.5 text-faint" /></span>)}
            {subject.kind === 'station' ? (
              <>
                <button type="button" onClick={() => setDashId(null)} className="inline-flex items-center gap-1.5 text-accent hover:underline">Bengaluru<ChevronRight className="h-3.5 w-3.5 text-faint" /></button>
                <span className="text-muted">{subject.name}</span>
              </>
            ) : <span className="text-muted">Bengaluru</span>}
          </nav>
          <div className="grid gap-6 xl:grid-cols-[1fr_280px]">
            <div className="min-w-0">
              <Hero subject={subject} meta={geojson?.metadata} health={health} forecast={forecast} onLocate={locate} locateMsg={locateMsg} />
            </div>
            <div className="xl:pt-[9.5rem]">
              <MiniMap stations={stations} dark={dark} scale={scale} subjectName={subject.name} onOpenMap={onOpenMap} onPick={pick} />
            </div>
          </div>
          {subject.kind === 'station' && subject.modelled && (
            <p className="mt-3 text-sm text-faint">This station is not reporting right now, so the value shown is VayuGrid&apos;s GNN estimate at its location.</p>
          )}
          {subject.kind === 'station' && subject.timestamp && (
            <p className="mt-3 text-xs text-faint">Station reading at {fmtTime(subject.timestamp, false)} · {subject.station.value_type === 'naqi_subindex' ? 'CPCB feed (NAQI sub-indices, 24-h rolling)' : 'concentration feed'}</p>
          )}
        </div>
        <Pollutants subject={subject} />
        <ForecastGraph subject={subject} forecast={forecast} cityForecast={cityForecast} />
        <Locations stations={stations} dashId={dashId} onPick={pick} />
        <Zones stations={stations} onPick={pick} />
        <Health subject={subject} />
        <ModelTeaser health={health} benchmarks={benchmarks} onOpenModels={onOpenModels} />
        <DataSources health={health} stations={stations} />
      </div>
    </div>
  );
}
