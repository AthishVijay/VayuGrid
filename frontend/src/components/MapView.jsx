import maplibregl from 'maplibre-gl';
import { useCallback, useEffect, useRef, useState } from 'react';
import { SNAPSHOT } from '../api';
import { aqiKey, av, band, fmtDate, inkFor, naqiColor, naqiStep, scaleShort } from '../utils/naqi.jsx';

export const CENTER = [77.5946, 12.9716];
const OFM_DARK = 'https://tiles.openfreemap.org/styles/dark';
const OFM_ROAD = 'https://tiles.openfreemap.org/styles/liberty';
const CARTO_DARK = 'https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json';
const CARTO_LIGHT = 'https://basemaps.cartocdn.com/gl/positron-gl-style/style.json';
const MAPBOX_TOKEN = import.meta.env.VITE_MAPBOX_TOKEN;
// Ola Maps (Krutrim) vector styles. The style JSON's own tile/sprite/glyph URLs carry no key, so
// `olaTransformRequest` appends `api_key` to every api.olamaps.io request MapLibre makes.
const OLA_KEY = import.meta.env.VITE_OLA_MAPS_API_KEY;
export const OLA_AVAILABLE = !!OLA_KEY && !SNAPSHOT;
const OLA_HOST = 'https://api.olamaps.io/';
export const olaStyle = (name) => `${OLA_HOST}tiles/vector/v1/styles/${name}/style.json`;
export const OLA_DARK = olaStyle('default-dark-standard');
export const OLA_LIGHT = olaStyle('default-light-standard');
export const OLA_ATTRIBUTION = '© <a href="https://maps.olakrutrim.com" target="_blank" rel="noopener">Ola Maps</a> © OpenStreetMap contributors';
export function olaTransformRequest(url) {
  if (!OLA_KEY || !url?.startsWith(OLA_HOST) || url.includes('api_key=')) return { url };
  return { url: `${url}${url.includes('?') ? '&' : '?'}api_key=${encodeURIComponent(OLA_KEY)}` };
}
const withKey = (url) => olaTransformRequest(url).url;
// Fetch Ola's style once and trim it before MapLibre sees it:
// - `3d_model` is referenced by the style but absent from the tiles (MapLibre logs an error on every load);
// - `hyperchargers` (Ola's own branded pins), `poi` (shops) and `road_furniture` (signals, crossings) bury the
//   AQI road colours, and 3D buildings hide them when the map is pitched. Road, area, metro and rail names stay.
const OLA_DROP_SOURCE_LAYERS = new Set(['3d_model', 'hyperchargers', 'poi', 'road_furniture']);
const OLA_DROP_LAYERS = new Set(['building-3d']);
const olaCache = {};
export function loadOlaStyle(url) {
  olaCache[url] ??= (async () => {
    const ctl = new AbortController();
    const t = setTimeout(() => ctl.abort(), 6000);
    try {
      const r = await fetch(withKey(url), { signal: ctl.signal });
      if (!r.ok) throw new Error(`Ola Maps style → HTTP ${r.status}`);
      const style = await r.json();
      style.layers = style.layers.filter((l) => !OLA_DROP_SOURCE_LAYERS.has(l['source-layer']) && !OLA_DROP_LAYERS.has(l.id));
      return style;
    } finally {
      clearTimeout(t);
    }
  })().catch((e) => { delete olaCache[url]; throw e; });
  return olaCache[url];
}
const rasterStyle = (tiles, attribution, tileSize = 256) => ({
  version: 8,
  glyphs: 'https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf',
  sources: { base: { type: 'raster', tiles: [tiles], tileSize, attribution } },
  layers: [{ id: 'base', type: 'raster', source: 'base' }],
});
const ESRI = 'https://server.arcgisonline.com/ArcGIS/rest/services';
// Satellite = Esri World Imagery + Esri's transparent road and place-name overlays (a key-free "hybrid" map).
// The overlays are raster layers tagged `labels-raster`, so the Labels toggle can hide them like vector labels.
const SATELLITE = {
  version: 8,
  glyphs: 'https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf',
  sources: {
    base: { type: 'raster', tiles: [`${ESRI}/World_Imagery/MapServer/tile/{z}/{y}/{x}`], tileSize: 256, maxzoom: 19,
      attribution: 'Imagery © Esri, Maxar, Earthstar Geographics' },
    'esri-roads': { type: 'raster', tiles: [`${ESRI}/Reference/World_Transportation/MapServer/tile/{z}/{y}/{x}`], tileSize: 256, maxzoom: 19 },
    'esri-places': { type: 'raster', tiles: [`${ESRI}/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}`], tileSize: 256, maxzoom: 19,
      attribution: 'Labels © Esri' },
  },
  layers: [
    { id: 'base', type: 'raster', source: 'base', paint: { 'raster-brightness-max': 0.9 } },
    { id: 'sat-roads', type: 'raster', source: 'esri-roads', metadata: { 'labels-raster': true }, paint: { 'raster-opacity': 0.55 } },
    { id: 'sat-places', type: 'raster', source: 'esri-places', metadata: { 'labels-raster': true } },
  ],
};

const styleCache = {};
async function reachable(url) {
  if (url in styleCache) return styleCache[url];
  try {
    const ctl = new AbortController();
    const t = setTimeout(() => ctl.abort(), 4000);
    const r = await fetch(url, { signal: ctl.signal });
    clearTimeout(t);
    styleCache[url] = r.ok;
  } catch {
    styleCache[url] = false;
  }
  return styleCache[url];
}

// Shared snapshots run under a strict CSP (no remote tiles/glyphs): an empty, transparent style lets the
// themed page background show through and the 22k AQI road segments draw the city on their own.
const BLANK = { version: 8, sources: {}, layers: [] };

// Bundled Sentinel-2 tiles (data/satellite.json), served to MapLibre through a custom "pack://" protocol.
let packPromise = null;
function loadPack() {
  packPromise ??= fetch('./data/satellite.json').then((r) => {
    if (!r.ok) throw new Error(`satellite pack → HTTP ${r.status}`);
    return r.json();
  });
  return packPromise;
}
let packRegistered = false;
function registerPack() {
  if (packRegistered) return;
  packRegistered = true;
  maplibregl.addProtocol('pack', async (params) => {
    const pack = await loadPack();
    const b64 = pack.tiles[params.url.replace('pack://', '')];
    if (!b64) throw new Error('tile outside bundled area');
    const bin = atob(b64);
    const buf = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i += 1) buf[i] = bin.charCodeAt(i);
    return { data: buf.buffer };
  });
}
async function snapshotSatellite() {
  registerPack();
  const pack = await loadPack();
  return {
    version: 8,
    sources: { base: { type: 'raster', tiles: ['pack://{z}/{x}/{y}'], tileSize: 256, minzoom: pack.minzoom, maxzoom: pack.maxzoom,
      bounds: pack.bounds, attribution: pack.attribution } },
    layers: [{ id: 'base', type: 'raster', source: 'base', paint: { 'raster-brightness-max': 0.85, 'raster-saturation': -0.1 } }],
  };
}

/** Dark: Ola Maps dark (VITE_OLA_MAPS_API_KEY) → Mapbox dark-v11 (VITE_MAPBOX_TOKEN) → OpenFreeMap dark → Carto Dark Matter.
 *  Road: Ola Maps light → OpenFreeMap liberty → Carto Positron.
 *  Satellite: Esri imagery + road/place overlays. All key-free except the optional Mapbox token. */
async function resolveStyle(basemap, onFallback) {
  if (SNAPSHOT) {
    if (basemap === 'satellite') {
      try { return await snapshotSatellite(); } catch { return BLANK; }
    }
    return BLANK;
  }
  if (basemap === 'satellite') return SATELLITE;
  if (OLA_AVAILABLE) {
    try {
      return await loadOlaStyle(basemap === 'dark' ? OLA_DARK : OLA_LIGHT);
    } catch (e) {
      onFallback?.(`Ola Maps unavailable (${e.message}; check VITE_OLA_MAPS_API_KEY and its domain whitelist). Showing the open basemap.`);
    }
  }
  if (basemap === 'dark') {
    if (MAPBOX_TOKEN) {
      return rasterStyle(`https://api.mapbox.com/styles/v1/mapbox/dark-v11/tiles/512/{z}/{x}/{y}@2x?access_token=${MAPBOX_TOKEN}`,
        '© Mapbox © OpenStreetMap', 512);
    }
    if (await reachable(OFM_DARK)) return OFM_DARK;
    onFallback?.('OpenFreeMap is unreachable. Showing the Carto dark basemap.');
    return CARTO_DARK;
  }
  if (await reachable(OFM_ROAD)) return OFM_ROAD;
  onFallback?.('OpenFreeMap is unreachable. Showing the Carto light basemap.');
  return CARTO_LIGHT;
}

function arrowImage() {
  const s = 48;
  const c = document.createElement('canvas');
  c.width = c.height = s;
  const g = c.getContext('2d');
  g.strokeStyle = '#a5d8ff';
  g.fillStyle = '#a5d8ff';
  g.lineWidth = 4;
  g.lineCap = 'round';
  g.beginPath(); g.moveTo(s / 2, s - 6); g.lineTo(s / 2, 12); g.stroke();
  g.beginPath(); g.moveTo(s / 2, 4); g.lineTo(s / 2 - 10, 18); g.lineTo(s / 2 + 10, 18); g.closePath(); g.fill();
  return g.getImageData(0, 0, s, s);
}

const roadColor = (horizon) => naqiStep(horizon ? ['coalesce', ['get', aqiKey(`aqi_h${horizon}`)], ['get', aqiKey('aqi')]] : ['get', aqiKey('aqi')]);
const vis = (on) => (on ? 'visible' : 'none');

function popupHtml(s) {
  const aqi = av(s);
  const pred = av(s, 'predicted_aqi');
  const b = band(aqi);
  const mb = band(pred);
  const f = (v) => (v == null ? '—' : Math.round(v));
  const d = aqi != null && pred != null ? pred - aqi : null;
  const delta = d == null ? '—' : `${d > 0 ? '+' : ''}${d}`;
  const mono = "font-family:'JetBrains Mono',monospace";
  return `<div style="min-width:230px;font-size:12px">
    <div style="font-size:10px;color:var(--th-faint);text-transform:uppercase;letter-spacing:.05em">${s.operator ?? ''} station · ${s.source === 'CPCB' ? 'live feed' : s.source.toLowerCase()}</div>
    <div style="font-weight:700;font-size:13px;margin:2px 0 8px;color:var(--th-fg)">${s.name}</div>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;border-top:1px solid rgba(255,255,255,.08);padding-top:8px">
      <div><div style="font-size:10px;color:var(--th-faint)">Station ${scaleShort()}</div><div style="${mono};font-weight:700;font-size:18px;color:${b?.ink ?? 'inherit'}">${f(aqi)}</div><div style="font-size:10px;color:var(--th-muted)">${b?.label ?? (s.source === 'OFFLINE' ? 'not reporting' : 'n/a')}</div></div>
      <div><div style="font-size:10px;color:var(--th-faint)">250 m model</div><div style="${mono};font-weight:700;font-size:18px;color:var(--th-accent)">${f(pred)}</div><div style="font-size:10px;color:var(--th-muted)">${mb?.label ?? 'outside graph'}</div></div>
    </div>
    <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin-top:8px;${mono};font-size:11px;color:var(--th-fg)">
      <div><span style="color:var(--th-faint)">PM2.5</span><br>${f(s.pm25)}</div><div><span style="color:var(--th-faint)">PM10</span><br>${f(s.pm10)}</div><div><span style="color:var(--th-faint)">NO₂</span><br>${f(s.no2)}</div>
    </div>
    <div style="display:flex;justify-content:space-between;margin-top:8px;padding-top:8px;border-top:1px solid rgba(255,255,255,.08);font-size:10px;color:var(--th-faint);${mono}">
      <span>${fmtDate(s.timestamp)}</span><span>Δ model−station ${delta}</span>
    </div></div>`;
}

const stationFc = (list) => ({
  type: 'FeatureCollection',
  features: (list ?? []).filter((s) => av(s) != null).map((s) => ({ type: 'Feature', geometry: { type: 'Point', coordinates: [s.lon, s.lat] }, properties: { aqi: av(s) } })),
});

function setLabels(map, on) {
  for (const l of map.getStyle()?.layers ?? []) {
    const textLabel = l.type === 'symbol' && l.layout?.['text-field'] && l.id !== 'wind-arrows';
    if (textLabel || l.metadata?.['labels-raster']) map.setLayoutProperty(l.id, 'visibility', vis(on));
  }
}

export default function MapView({ geojson, wind, stations, selectedId, onSelect, onProbe, probe, horizon = 0, scale = 'naqi', layers, basemap, flyKey, recenterKey,
  onBasemapFallback }) {
  const box = useRef(null);
  const mapRef = useRef(null);
  const markers = useRef(new Map());
  const probeMarker = useRef(null);
  const popup = useRef(null);
  const data = useRef({});
  const [ready, setReady] = useState(false);
  const onSelectRef = useRef(onSelect);
  const onProbeRef = useRef(onProbe);
  onSelectRef.current = onSelect;
  onProbeRef.current = onProbe;
  const cb = useRef({});
  cb.current = { onBasemapFallback, basemap };
  data.current = { geojson, wind, stations, horizon, layers };

  const addDataLayers = useCallback((map) => {
    const d = data.current;
    const L = d.layers;
    const empty = { type: 'FeatureCollection', features: [] };
    if (!map.hasImage('wind-arrow')) map.addImage('wind-arrow', arrowImage(), { pixelRatio: 2 });
    if (!map.getSource('roads')) map.addSource('roads', { type: 'geojson', data: d.geojson ?? empty });
    if (!map.getSource('wind')) map.addSource('wind', { type: 'geojson', data: d.wind ?? empty });
    if (!map.getSource('stations-pt')) map.addSource('stations-pt', { type: 'geojson', data: stationFc(d.stations) });
    if (!map.getLayer('dispersion')) {
      map.addLayer({
        id: 'dispersion', type: 'circle', source: 'stations-pt', layout: { visibility: vis(L.dispersion) },
        paint: {
          'circle-color': naqiStep(['get', 'aqi']), 'circle-opacity': 0.16, 'circle-blur': 0.7,
          'circle-radius': ['interpolate', ['exponential', 2], ['zoom'], 10, ['*', 0.3, ['get', 'aqi']], 15, ['*', 4, ['get', 'aqi']]],
        },
      });
    }
    if (!map.getLayer('roads-glow')) {
      map.addLayer({
        id: 'roads-glow', type: 'line', source: 'roads', layout: { 'line-cap': 'round', 'line-join': 'round', visibility: vis(L.roads) },
        paint: { 'line-color': roadColor(d.horizon), 'line-opacity': 0.22, 'line-blur': 4, 'line-width': ['interpolate', ['linear'], ['zoom'], 10, 3, 16, 14] },
      });
    }
    if (!map.getLayer('roads-250m')) {
      map.addLayer({
        id: 'roads-250m', type: 'line', source: 'roads', layout: { 'line-cap': 'round', 'line-join': 'round', visibility: vis(L.roads) },
        paint: {
          'line-color': roadColor(d.horizon), 'line-opacity': 0.92,
          'line-width': ['interpolate', ['linear'], ['zoom'], 10, ['match', ['get', 'road_class'], ['trunk', 'primary'], 1.8, 0.9],
            16, ['match', ['get', 'road_class'], ['trunk', 'primary'], 7, ['secondary'], 5.5, 4]],
        },
      });
    }
    if (!map.getLayer('wind-arrows')) {
      map.addLayer({
        id: 'wind-arrows', type: 'symbol', source: 'wind',
        layout: { visibility: vis(L.wind), 'icon-image': 'wind-arrow', 'icon-rotate': ['get', 'to_deg'], 'icon-rotation-alignment': 'map',
          'icon-allow-overlap': true, 'icon-size': ['interpolate', ['linear'], ['get', 'speed_ms'], 0, 0.45, 6, 1.1] },
        paint: { 'icon-opacity': 0.8 },
      });
    }
  }, []);

  // ---------------------------------------------------------------- init
  useEffect(() => {
    let disposed = false;
    (async () => {
      const style = await resolveStyle(basemap, (m) => cb.current.onBasemapFallback?.(m));
      if (disposed) return;
      const map = new maplibregl.Map({ container: box.current, style, center: CENTER, zoom: 11.3, transformRequest: olaTransformRequest,
        attributionControl: { compact: true, ...(OLA_AVAILABLE ? { customAttribution: OLA_ATTRIBUTION } : {}) } });
      mapRef.current = map;
      map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), 'bottom-right');
      map.addControl(new maplibregl.FullscreenControl(), 'bottom-right');
      map.on('styleimagemissing', (e) => {
        if (!map.hasImage(e.id)) map.addImage(e.id, { width: 1, height: 1, data: new Uint8Array(4) });
      });
      map.on('style.load', () => {
        addDataLayers(map);
        setLabels(map, data.current.layers.labels);
        setReady(true);
      });
      map.on('mouseenter', 'roads-250m', () => { map.getCanvas().style.cursor = 'crosshair'; });
      map.on('mouseleave', 'roads-250m', () => { map.getCanvas().style.cursor = ''; });
      map.on('click', (e) => onProbeRef.current?.(e.lngLat.lat, e.lngLat.lng));
    })();
    return () => {
      disposed = true;
      mapRef.current?.remove();
      mapRef.current = null;
    };
  }, [addDataLayers]); // eslint-disable-line react-hooks/exhaustive-deps

  // ---------------------------------------------------------------- basemap switch
  const firstStyle = useRef(true);
  useEffect(() => {
    if (firstStyle.current) { firstStyle.current = false; return; }
    const map = mapRef.current;
    if (!map) return;
    resolveStyle(basemap, (m) => cb.current.onBasemapFallback?.(m)).then((st) => map.setStyle(st, { diff: false }));
  }, [basemap]);

  // ---------------------------------------------------------------- data, horizon, layers
  useEffect(() => {
    const map = mapRef.current;
    if (!ready || !map) return;
    if (geojson) map.getSource('roads')?.setData(geojson);
    if (wind) map.getSource('wind')?.setData(wind);
    map.getSource('stations-pt')?.setData(stationFc(stations));
  }, [geojson, wind, stations, scale, ready]);

  useEffect(() => {
    const map = mapRef.current;
    if (!ready || !map) return;
    for (const id of ['roads-250m', 'roads-glow']) if (map.getLayer(id)) map.setPaintProperty(id, 'line-color', roadColor(horizon));
    if (map.getLayer('dispersion')) map.setPaintProperty('dispersion', 'circle-color', naqiStep(['get', 'aqi']));
  }, [horizon, scale, ready]);

  useEffect(() => {
    const map = mapRef.current;
    if (!ready || !map) return;
    const set = (id, on) => map.getLayer(id) && map.setLayoutProperty(id, 'visibility', vis(on));
    set('roads-250m', layers.roads);
    set('roads-glow', layers.roads);
    set('wind-arrows', layers.wind);
    set('dispersion', layers.dispersion);
    setLabels(map, layers.labels);
  }, [layers, ready]);

  useEffect(() => {
    if (recenterKey) mapRef.current?.flyTo({ center: CENTER, zoom: 11.3, duration: 900 });
  }, [recenterKey]);

  // ---------------------------------------------------------------- probe crosshair
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (!probe) { probeMarker.current?.remove(); return; }
    if (!probeMarker.current) {
      const el = document.createElement('div');
      el.style.cssText = 'width:26px;height:26px;border-radius:9999px;display:flex;align-items:center;justify-content:center;'
        + 'background:rgba(10,12,20,.75);backdrop-filter:blur(6px);box-shadow:0 0 0 2px var(--th-accent),0 0 18px rgb(var(--th-glow)/.7)';
      el.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" style="color:var(--th-accent)"><circle cx="12" cy="12" r="8"/><line x1="12" y1="1" x2="12" y2="6"/><line x1="12" y1="18" x2="12" y2="23"/><line x1="1" y1="12" x2="6" y2="12"/><line x1="18" y1="12" x2="23" y2="12"/></svg>';
      probeMarker.current = new maplibregl.Marker({ element: el });
    }
    probeMarker.current.setLngLat([probe.lon, probe.lat]).addTo(map);
  }, [probe?.lat, probe?.lon, ready]); // eslint-disable-line react-hooks/exhaustive-deps

  // ---------------------------------------------------------------- HTML station markers (CPCB ● / KSPCB ◆)
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    const seen = new Set();
    for (const s of stations ?? []) {
      seen.add(s.station_id);
      const selected = s.station_id === selectedId;
      const diamond = (s.operator ?? s.source) !== 'CPCB';
      const aqi = av(s);
      let entry = markers.current.get(s.station_id);
      if (!entry) {
        const el = document.createElement('button');
        el.type = 'button';
        el.setAttribute('aria-label', `${s.name} station`);
        el.style.cssText = 'display:flex;flex-direction:column;align-items:center;background:none;border:0;padding:0;cursor:pointer';
        el.innerHTML = '<div data-g></div><div data-l></div>';
        el.addEventListener('click', (ev) => { ev.stopPropagation(); onSelectRef.current?.(el.dataset.sid, true); });
        const marker = new maplibregl.Marker({ element: el, anchor: 'top', offset: [0, -16] }).setLngLat([s.lon, s.lat]).addTo(map);
        entry = { el, marker };
        markers.current.set(s.station_id, entry);
      }
      entry.el.dataset.sid = s.station_id;
      entry.marker.setLngLat([s.lon, s.lat]);
      const size = diamond ? 26 : 32;
      const g = entry.el.querySelector('[data-g]');
      g.style.cssText = `width:${size}px;height:${size}px;background:${naqiColor(aqi)};border:2px ${s.source === 'OFFLINE' ? 'dashed rgba(255,255,255,.6)' : 'solid rgba(255,255,255,.9)'};display:flex;align-items:center;justify-content:center;`
        + `box-shadow:0 4px 14px rgba(0,0,0,.5)${selected ? ',0 0 0 3px var(--th-accent),0 0 22px rgb(var(--th-glow)/.8)' : ''};border-radius:${diamond ? '5px' : '9999px'};`
        + `transform:${diamond ? 'rotate(45deg)' : 'none'};margin-top:${diamond ? 3 : 0}px`;
      g.innerHTML = `<span style="font:700 11px 'JetBrains Mono',monospace;color:${inkFor(aqi)};transform:${diamond ? 'rotate(-45deg)' : 'none'}">${aqi ?? '–'}</span>`;
      const l = entry.el.querySelector('[data-l]');
      l.textContent = s.name.length > 22 ? `${s.name.slice(0, 21)}…` : s.name;
      l.style.cssText = `margin-top:${diamond ? 7 : 4}px;padding:1px 7px;border-radius:6px;font:600 10px 'Plus Jakarta Sans',sans-serif;white-space:nowrap;`
        + `background:${selected ? 'var(--th-accent)' : 'rgba(15,17,26,.72)'};color:${selected ? 'var(--th-crust)' : '#f1f5f9'};backdrop-filter:blur(6px);`
        + `border:1px solid rgba(255,255,255,.1);display:${layers.labels ? 'block' : 'none'}`;
      entry.el.style.display = layers.markers ? 'flex' : 'none';
      entry.el.style.zIndex = selected ? '5' : '1';
    }
    for (const [id, entry] of markers.current) {
      if (!seen.has(id)) { entry.marker.remove(); markers.current.delete(id); }
    }
  }, [stations, selectedId, layers.markers, layers.labels, scale, ready]);

  // ---------------------------------------------------------------- fly + popup on selection
  useEffect(() => {
    const map = mapRef.current;
    const s = (stations ?? []).find((x) => x.station_id === flyKey?.id);
    if (!map || !s) return;
    map.flyTo({ center: [s.lon, s.lat], zoom: Math.max(map.getZoom(), 13), duration: 900, padding: { left: 340, right: 400, top: 0, bottom: 0 } });
    popup.current?.remove();
    if (flyKey.popup) {
      popup.current = new maplibregl.Popup({ className: 'vayu-popup', offset: 22, maxWidth: '280px' }).setLngLat([s.lon, s.lat]).setHTML(popupHtml(s)).addTo(map);
    }
  }, [flyKey]); // eslint-disable-line react-hooks/exhaustive-deps

  return <div ref={box} className="h-full w-full" data-testid="map" />;
}
