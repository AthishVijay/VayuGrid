const BASE = import.meta.env.VITE_API_BASE_URL || '';
export const SNAPSHOT = !!import.meta.env.VITE_SNAPSHOT;

async function getJson(path) {
  const res = await fetch(`${BASE}${path}`);
  if (!res.ok) throw new Error(`${path} → HTTP ${res.status}`);
  return res.json();
}

// ------------------------------------------------------------------ static snapshot mode (shareable, read-only)
// Data is bundled beside the page as ./data/*.json; the point probe is answered from the bundled road segments.
const ADVISORY = [
  [50, 'Minimal impact.'],
  [100, 'Minor breathing discomfort to sensitive people.'],
  [200, 'Breathing discomfort to people with lung disease such as asthma, and discomfort to people with heart disease, children and older adults.'],
  [300, 'Breathing discomfort to most people on prolonged exposure.'],
  [400, 'Respiratory illness on prolonged exposure.'],
  [Infinity, 'Affects healthy people and seriously impacts those with existing diseases.'],
];
const snapCache = {};
function snap(name) {
  snapCache[name] ??= fetch(`./data/${name}.json`).then((r) => {
    if (!r.ok) throw new Error(`snapshot ${name} → HTTP ${r.status}`);
    return r.json();
  });
  return snapCache[name];
}
const km = (a, b, c, d) => {
  const r = Math.PI / 180, x = (d - b) * r * Math.cos(((a + c) / 2) * r), y = (c - a) * r;
  return 6371 * Math.hypot(x, y);
};
async function snapPoint(lat, lon) {
  const [g, stations] = await Promise.all([snap('geojson'), snap('stations')]);
  let best = null, bd = Infinity;
  for (const f of g.features) {
    for (const [x, y] of f.geometry.coordinates) {
      const d = km(lat, lon, y, x);
      if (d < bd) { bd = d; best = f.properties; }
    }
  }
  const near = stations.reduce((m, s) => { const d = km(lat, lon, s.lat, s.lon); return !m || d < m.distance_km ? { ...s, distance_km: d } : m; }, null);
  const within = bd <= 0.5;
  const aqi = best?.aqi ?? null;
  const horizons = g.metadata?.horizons ?? [0];
  return {
    lat, lon, aqi, us_aqi: best?.us_aqi ?? null, within_graph: within, confidence: best?.confidence ?? 0,
    pollutants: { pm25: best?.pm25, pm10: best?.pm10, no2: best?.no2 },
    advisory: (ADVISORY.find(([m]) => (aqi ?? 0) <= m) ?? ADVISORY[0])[1] + (within ? '' : ' (nearest road segment is over 500 m away)'),
    nearest_station: near && { station_id: near.station_id, name: near.name, distance_km: near.distance_km },
    forecast: horizons.map((h) => ({
      horizon_h: h, aqi: h === 0 ? aqi : (best?.[`aqi_h${h}`] ?? aqi),
      us_aqi: h === 0 ? best?.us_aqi ?? null : (best?.[`us_aqi_h${h}`] ?? best?.us_aqi ?? null),
    })),
  };
}
const snapshotApi = {
  health: () => snap('health'),
  geojson: () => snap('geojson'),
  stations: () => snap('stations'),
  wind: () => snap('wind'),
  benchmarks: () => snap('benchmarks'),
  point: snapPoint,
  trajectory: async (sid) => (await snap('trajectory'))[sid] ?? null,
  explain: async () => { throw new Error('Read-only snapshot: explanations need the live server'); },
  refresh: async () => { throw new Error('Read-only snapshot: live refresh is off'); },
};

// ------------------------------------------------------------------ live API
const liveApi = {
  health: () => getJson('/health'),
  geojson: () => getJson('/api/v1/aqi/geojson'),
  stations: () => getJson('/api/v1/stations'),
  wind: () => getJson('/api/v1/wind/geojson'),
  benchmarks: () => getJson('/api/v1/benchmarks'),
  point: (lat, lon) => getJson(`/api/v1/aqi/point?lat=${encodeURIComponent(lat)}&lon=${encodeURIComponent(lon)}`),
  explain: (lat, lon) => getJson(`/api/v1/aqi/explain?lat=${encodeURIComponent(lat)}&lon=${encodeURIComponent(lon)}`),
  trajectory: (stationId) => getJson(`/api/v1/aqi/trajectory${stationId ? `?station_id=${encodeURIComponent(stationId)}` : ''}`),
  async refresh() {
    const res = await fetch(`${BASE}/api/v1/refresh`, { method: 'POST' });
    const body = await res.json().catch(() => ({}));
    if (res.status === 429) {
      const err = new Error(body.detail || 'Rate limited');
      err.retryAfter = Number(res.headers.get('Retry-After') || 60);
      throw err;
    }
    if (!res.ok) throw new Error(`refresh → HTTP ${res.status}`);
    return body;
  },
};

export const api = SNAPSHOT ? snapshotApi : liveApi;
