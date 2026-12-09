import { Car, CloudSun, Database, Landmark, Satellite, Sparkles } from 'lucide-react';
import { fmtTime } from '../utils/naqi.jsx';

// Live status of every input feeding the model, straight from /health — including the inputs that are NOT measured,
// so nobody mistakes a proxy for live data.
const SOURCES = {
  KSPCB: { icon: Landmark, name: 'KSPCB CAAQMS', role: 'Karnataka State Pollution Control Board stations: the ground-truth anchors (concentrations, converted with CPCB NAQI breakpoints).', url: 'https://kspcb.karnataka.gov.in' },
  CPCB: { icon: Database, name: 'CPCB via data.gov.in', role: 'Central Pollution Control Board real-time feed (NAQI sub-indices, 24-h rolling), used as reported without re-converting.', url: 'https://data.gov.in' },
  OPEN_METEO: { icon: CloudSun, name: 'Open-Meteo weather', role: 'Wind speed and direction for the wind-aligned graph edges.', url: 'https://open-meteo.com' },
};
const MODE = {
  live: ['Live', 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-400'],
  cache: ['Cached', 'bg-sky-500/15 text-sky-600'],
  fallback: ['Fallback', 'bg-amber-500/15 text-amber-600'],
  disabled: ['Off', 'bg-slate-500/15 text-muted'],
  error: ['Error', 'bg-red-500/15 text-red-600'],
  assumed: ['Assumed', 'bg-amber-500/15 text-amber-600'],
};

function ModeBadge({ mode }) {
  const [label, cls] = MODE[mode] ?? [mode ?? 'unknown', 'bg-slate-500/15 text-muted'];
  return <span className={`rounded-md px-2 py-0.5 text-xs font-bold ${cls}`}>{label}</span>;
}

function Card({ icon: Icon, name, role, url, mode, children }) {
  return (
    <div className="flex flex-col rounded-2xl border border-line bg-[var(--th-base)] p-5">
      <div className="flex items-start justify-between gap-2">
        <div className="flex items-center gap-2">
          <Icon className="h-5 w-5 text-accent" />
          <span className="font-semibold text-fg">{name}</span>
        </div>
        {mode && <ModeBadge mode={mode} />}
      </div>
      <p className="mt-2 flex-1 text-sm text-muted">{role}</p>
      <div className="mt-3 space-y-0.5 border-t border-line/60 pt-2 text-xs text-faint">{children}</div>
      {url && <a href={url} target="_blank" rel="noreferrer" className="mt-2 text-xs font-semibold text-accent hover:underline">{url.replace('https://', '')} ↗</a>}
    </div>
  );
}

export default function DataSources({ health, stations }) {
  if (!health?.sources) return null;
  const live = stations.filter((s) => s.is_live && s.source !== 'ESTIMATED').length;
  const est = stations.filter((s) => s.source === 'ESTIMATED').length;
  const t = health.traffic_input ?? {};
  return (
    <section id="sources" className="scroll-mt-32">
      <div className="dash-rule mb-6 flex flex-wrap items-end justify-between gap-4 pb-4">
        <div>
          <div className="text-sm text-muted">Where the numbers come from</div>
          <h2 className="dash-h2">Data sources</h2>
          <div className="dash-sub mt-0.5">
            {live} stations reporting{est ? `, ${est} estimated` : ''} · data {health.data_freshness} · last rebuild {health.last_rebuild ? fmtTime(health.last_rebuild, false) : '—'}
          </div>
        </div>
      </div>
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {Object.entries(health.sources).map(([k, s]) => {
          const meta = SOURCES[k] ?? { icon: Database, name: k, role: '' };
          return (
            <Card key={k} {...meta} mode={s.mode}>
              <div>{s.records?.toLocaleString('en-IN') ?? 0} records · fetched {s.fetched_at ? fmtTime(s.fetched_at, false) : '—'}</div>
              {s.error && <div className="text-red-600">{s.error}</div>}
            </Card>
          );
        })}
        <Card icon={Satellite} name="CAMS background" mode={health.cams_mode === 'disabled' ? 'disabled' : health.cams_mode}
          role="Copernicus atmosphere model values that fill gaps between stations as a regional background.">
          <div>Mode: {health.cams_mode}</div>
        </Card>
        <Card icon={Car} name="Traffic (assumed)" mode="assumed"
          role={t.description ?? 'Time-of-day congestion profile by road class.'}>
          <div className="font-semibold text-amber-600">Not measured traffic: an assumed profile the model was trained with.</div>
        </Card>
        <Card icon={Sparkles} name="Plain-language explanations" mode={health.explainer === 'gemini' ? 'live' : 'disabled'}
          role={health.explainer === 'gemini'
            ? 'Gemini rewrites the map’s “Why this AQI?” facts in plain words. It is given only those facts and adds no data of its own.'
            : 'Rule-based summaries of the map’s “Why this AQI?” facts. Set GEMINI_API_KEY on the server for AI-written text.'}>
          <div>Explainer: {health.explainer === 'gemini' ? 'Gemini (server-side)' : 'rules'}</div>
        </Card>
      </div>
    </section>
  );
}
