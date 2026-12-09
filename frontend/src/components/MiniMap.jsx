import maplibregl from 'maplibre-gl';
import { Maximize2, MapPin } from 'lucide-react';
import { useEffect, useRef } from 'react';
import { av, inkFor, naqiColor } from '../utils/naqi.jsx';
import { OLA_AVAILABLE, OLA_DARK, OLA_LIGHT, loadOlaStyle, olaTransformRequest } from './MapView';

const CARTO_LIGHT = 'https://basemaps.cartocdn.com/gl/positron-gl-style/style.json';
const CARTO_DARK = 'https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json';

/** Small station-bubble map for the dashboard hero. The full GNN road map lives in the Live Map view. */
export default function MiniMap({ stations, dark, subjectName, onOpenMap, onPick, scale }) {
  const box = useRef(null);
  const map = useRef(null);
  const markers = useRef([]);

  useEffect(() => {
    const carto = dark ? CARTO_DARK : CARTO_LIGHT;
    const m = new maplibregl.Map({
      container: box.current, style: OLA_AVAILABLE ? { version: 8, sources: {}, layers: [] } : carto, center: [77.5946, 12.9716], zoom: 9.6,
      transformRequest: olaTransformRequest, attributionControl: false, interactive: true, dragRotate: false, pitchWithRotate: false,
    });
    m.scrollZoom.disable();
    map.current = m;
    // Ola Maps (Krutrim) when VITE_OLA_MAPS_API_KEY is set; Carto if Ola fails. Markers are HTML, so they survive setStyle.
    if (OLA_AVAILABLE) {
      loadOlaStyle(dark ? OLA_DARK : OLA_LIGHT)
        .then((st) => { if (map.current === m) m.setStyle(st); })
        .catch(() => { if (map.current === m) m.setStyle(carto); });
    }
    return () => { m.remove(); map.current = null; };
  }, [dark]);

  useEffect(() => {
    const m = map.current;
    if (!m) return;
    markers.current.forEach((mk) => mk.remove());
    markers.current = stations.filter((s) => av(s) != null || av(s, 'predicted_aqi') != null).map((s) => {
      const v = av(s) ?? av(s, 'predicted_aqi');
      const el = document.createElement('button');
      el.type = 'button';
      el.title = `${s.name}: ${v}`;
      el.textContent = String(v);
      el.style.cssText = `width:30px;height:30px;border-radius:9999px;font:700 11px Nunito,sans-serif;cursor:pointer;
        background:${naqiColor(v)};color:${inkFor(v)};border:2px solid rgba(255,255,255,.9);box-shadow:0 2px 8px rgba(0,0,0,.25)`;
      el.addEventListener('click', (e) => { e.stopPropagation(); onPick?.(s.station_id); });
      return new maplibregl.Marker({ element: el }).setLngLat([s.lon, s.lat]).addTo(m);
    });
  }, [stations, dark, scale, onPick]);

  return (
    <div className="dash-card relative h-full min-h-[260px] overflow-hidden !p-0">
      <div className="absolute inset-0"><div ref={box} className="h-full w-full" /></div>
      <div className="pointer-events-none absolute inset-x-0 top-0 flex justify-center p-3">
        <button type="button" onClick={onOpenMap}
          className="pointer-events-auto inline-flex items-center gap-2 rounded-xl bg-white/90 px-3 py-1.5 text-sm font-bold text-slate-800 shadow-md backdrop-blur hover:bg-white">
          Live Map <Maximize2 className="h-4 w-4" aria-hidden="true" />
        </button>
      </div>
      <div className="pointer-events-none absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/55 to-transparent p-3 pt-10">
        <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-white"><MapPin className="h-4 w-4" />{subjectName}</span>
      </div>
    </div>
  );
}
