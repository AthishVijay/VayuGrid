// Official CPCB Indian NAQI bands. Map data (roads, markers, legend) uses the official hex values;
// `ink` is a legibility-tuned text colour for dark glass panels (official maroon is unreadable on dark).
export const NAQI_BANDS = [
  { max: 50, label: 'Good', short: 'Good', range: '0–50', color: '#00B050', ink: '#3ddc84', inkLight: '#0a7f39' },
  { max: 100, label: 'Satisfactory', short: 'Sat.', range: '51–100', color: '#92D050', ink: '#b5e46b', inkLight: '#4d7c0f' },
  { max: 200, label: 'Moderate', short: 'Mod.', range: '101–200', color: '#FFFF00', ink: '#f5e94f', inkLight: '#946200' },
  { max: 300, label: 'Poor', short: 'Poor', range: '201–300', color: '#FF9900', ink: '#ffae3d', inkLight: '#c2410c' },
  { max: 400, label: 'Very Poor', short: 'V.Poor', range: '301–400', color: '#FF0000', ink: '#ff5a5a', inkLight: '#d42020' },
  { max: Infinity, label: 'Severe', short: 'Severe', range: '401+', color: '#800000', ink: '#e07a7a', inkLight: '#800000' },
];

// US EPA AQI bands: for the NAQI / US AQI switch (most consumer apps such as Google, IQAir and Apple Weather show US AQI).
export const US_BANDS = [
  { max: 50, label: 'Good', short: 'Good', range: '0–50', color: '#00E400', ink: '#3ddc84', inkLight: '#0a7f39' },
  { max: 100, label: 'Moderate', short: 'Mod.', range: '51–100', color: '#FFFF00', ink: '#f5e94f', inkLight: '#946200' },
  { max: 150, label: 'Unhealthy for Sensitive Groups', short: 'USG', range: '101–150', color: '#FF7E00', ink: '#ff9d3d', inkLight: '#c2410c' },
  { max: 200, label: 'Unhealthy', short: 'Unhealthy', range: '151–200', color: '#FF0000', ink: '#ff5a5a', inkLight: '#d42020' },
  { max: 300, label: 'Very Unhealthy', short: 'V.Unh.', range: '201–300', color: '#8F3F97', ink: '#c58bd0', inkLight: '#7e3a87' },
  { max: Infinity, label: 'Hazardous', short: 'Hazard', range: '301+', color: '#7E0023', ink: '#e07a8f', inkLight: '#7e0023' },
];

// Active display scale. App sets it during render (before children render), so every helper below follows the
// switch without threading a prop through each component. NAQI remains the official value everywhere else.
let SCALE = 'naqi';
export const setActiveScale = (s) => { SCALE = s === 'us' ? 'us' : 'naqi'; };
export const activeScale = () => SCALE;
// Light page background: band text uses the darker `inkLight` so yellow / light-green stay readable on white.
let LIGHT = true;
export const setLightInk = (on) => { LIGHT = !!on; };
export const isUs = () => SCALE === 'us';
export const scaleName = () => (SCALE === 'us' ? 'US AQI' : 'Indian NAQI');
export const scaleShort = () => (SCALE === 'us' ? 'US AQI' : 'NAQI');
export const activeBands = () => (SCALE === 'us' ? US_BANDS : NAQI_BANDS);

// API field for the active scale: aqi → us_aqi, aqi_h3 → us_aqi_h3, predicted_aqi → predicted_us_aqi, gnn → gnn_us.
const US_KEYS = { aqi: 'us_aqi', predicted_aqi: 'predicted_us_aqi', gnn: 'gnn_us', persistence: 'persistence_us', city_median: 'city_median_us' };
export function aqiKey(base = 'aqi') {
  if (SCALE !== 'us') return base;
  if (US_KEYS[base]) return US_KEYS[base];
  return base.startsWith('aqi_h') ? `us_${base}` : base;
}
export const av = (obj, base = 'aqi') => (obj ? obj[aqiKey(base)] ?? null : null);

export function band(aqi) {
  if (aqi === null || aqi === undefined || Number.isNaN(aqi)) return null;
  const bands = activeBands();
  return bands.find((b) => Math.round(aqi) <= b.max) ?? bands[bands.length - 1];
}

export const naqiColor = (aqi) => band(aqi)?.color ?? '#6b7280';
export const naqiInk = (aqi) => { const b = band(aqi); return b ? (LIGHT ? b.inkLight : b.ink) : 'var(--th-faint)'; };
export const naqiLabel = (aqi) => band(aqi)?.label ?? '—';
// numerals on yellow / light-green / orange fills need dark ink
export function inkFor(aqi) {
  if (aqi === null || aqi === undefined) return '#ffffff';
  return (SCALE === 'us' ? aqi <= 150 : aqi > 50 && aqi <= 200) ? '#111827' : '#ffffff';
}

export const naqiStep = (aqiExpr) => (SCALE === 'us'
  ? ['step', aqiExpr, '#00E400', 51, '#FFFF00', 101, '#FF7E00', 151, '#FF0000', 201, '#8F3F97', 301, '#7E0023']
  : ['step', aqiExpr, '#00B050', 51, '#92D050', 101, '#FFFF00', 201, '#FF9900', 301, '#FF0000', 401, '#800000']);

export function fmtTime(iso, withSeconds = true) {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return `${d.toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit', ...(withSeconds ? { second: '2-digit' } : {}), hour12: false, timeZone: 'Asia/Kolkata' })} IST`;
}

export function fmtDate(iso) {
  if (!iso) return '—';
  return new Date(iso).toLocaleString('en-IN', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit', hour12: false, timeZone: 'Asia/Kolkata' });
}

export function haversineKm(lat1, lon1, lat2, lon2) {
  const r = 6371, p1 = (lat1 * Math.PI) / 180, p2 = (lat2 * Math.PI) / 180;
  const dp = p2 - p1, dl = ((lon2 - lon1) * Math.PI) / 180;
  const a = Math.sin(dp / 2) ** 2 + Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2) ** 2;
  return 2 * r * Math.asin(Math.sqrt(a));
}

export const SOURCE_STYLE = {
  KSPCB: { color: 'var(--th-accent3)', label: 'KSPCB' },
  CPCB: { color: 'var(--th-green)', label: 'LIVE' },
  ESTIMATED: { color: 'var(--th-teal)', label: 'EST' },
  SYNTHETIC: { color: 'var(--th-yellow)', label: 'SYN' },
  OFFLINE: { color: 'var(--th-faint)', label: 'OFFLINE' },
};
const SOURCE_TITLE = {
  CPCB: 'Live hourly reading from the CPCB real-time feed (data.gov.in), 24-h rolling NAQI',
  KSPCB: 'Latest KSPCB monthly CAAQMS report (not live)',
  ESTIMATED: 'Not in the live feed right now: real 2-yr KSPCB monthly mean, adjusted to today\'s live readings / CAMS hourly pattern',
  OFFLINE: 'Station is not reporting to the live feed right now',
  SYNTHETIC: 'Synthetic fallback',
};

export function SourceBadge({ source }) {
  const s = SOURCE_STYLE[source] ?? SOURCE_STYLE.SYNTHETIC;
  return (
    <span className="rounded-md px-1.5 py-0.5 font-mono text-[10px] font-semibold"
      style={{ color: s.color, background: `color-mix(in oklab, ${s.color} 14%, transparent)`, boxShadow: `inset 0 0 0 1px color-mix(in oklab, ${s.color} 35%, transparent)` }}
      title={SOURCE_TITLE[source] ?? source}>
      {s.label}
    </span>
  );
}

export const fmt = (v, nd = 0) => (v === null || v === undefined || Number.isNaN(v) ? '—' : Number(v).toFixed(nd));
