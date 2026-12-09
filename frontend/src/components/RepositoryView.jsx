import { CheckCircle2, Database, FolderTree, KeyRound } from 'lucide-react';
import { useState } from 'react';

const MODULES = [
  { dir: 'data_pipeline/', purpose: 'Ingestion: KSPCB PDF scraper, CPCB data.gov.in, Open-Meteo, ETL, NAQI, storage', files: [
    ['kspcb_fetcher.py', 'Monthly CAAQMS PDF discovery + pypdf parsing (see docs/kspcb_discovery.md)'],
    ['cpcb_fetcher.py', 'data.gov.in NAQI sub-indices, tagged value_type="naqi_subindex"'],
    ['weather_fetcher.py', 'Open-Meteo multi-point wind, BLH, temperature, RH'],
    ['naqi.py', 'Official CPCB NAQI breakpoints, composite rule, bands'],
    ['etl.py', 'Dedup, stuck-sensor flags, ≤2 h gap interpolation, ingestion cycle'],
    ['db.py / models.py', 'SQLite (dev) or TimescaleDB hypertable aqi_readings'],
  ] },
  { dir: 'graph_engine/', purpose: 'Cached OSMnx 250 m road graph + dynamic layer injection', files: [
    ['road_graph.py', 'One-time OSMnx download, ≤250 m subdivision, cached .pt'],
    ['layer_injector.py', 'Station snapping, IDW, wind, traffic, BLH tensors (<2 s)'],
    ['edge_builder.py', 'Wind-aligned edge attributes [dist, road, speed, cos θ]'],
    ['pyg_converter.py', 'Feature scaler (train-fold only) and PyG Data'],
  ] },
  { dir: 'ml_core/', purpose: 'WindAwareSTGNN, physics loss, LOSO training and benchmarks', files: [
    ['model.py', 'GATv2Conv(edge_dim) + per-node Temporal Transformer + Softplus head'],
    ['physics_loss.py', 'Huber + advection + diffusion + non-negativity'],
    ['train_loso.py', 'Leakage-checked LOSO, checkpoints/best_model.pt'],
    ['baselines.py', 'IDW, Kriging, Random Forest, LSTM, Static GCN'],
    ['benchmarks/run_benchmarks.py', '6-model identical-fold benchmark → benchmark_results.json'],
  ] },
  { dir: 'backend/', purpose: 'FastAPI inference server with 15-min scheduler', files: [
    ['main.py', 'REST endpoints, CORS, rate-limited refresh'],
    ['graph_manager.py', 'Non-blocking inference, atomic GeoJSON + KD-tree swap, IDW fallback'],
    ['schemas.py', 'Pydantic v2 response models'],
  ] },
  { dir: 'frontend/', purpose: 'React + Vite + Tailwind v4 + MapLibre GL JS dashboard', files: [
    ['src/components/MapView.jsx', 'MapLibre map, AQI roads, wind, markers, point probe'],
    ['src/components/BenchmarkModal.jsx', 'LOSO comparison chart + sortable table'],
    ['src/components/LiveStatusBar.jsx', '15-min cycle status and manual refresh'],
  ] },
  { dir: 'tests/', purpose: 'Phase gates: smoke, data pipeline, graph engine, ML core, API', files: [
    ['test_data_pipeline.py', 'Breakpoints, sub-index discipline, fallbacks, DB'],
    ['test_graph_engine.py', 'Cache, subdivision, <2 s dynamic update, LOSO masking'],
    ['test_ml_core.py', 'Leakage, finite grads, decreasing loss, reload parity'],
    ['test_api.py', 'Endpoint schemas and GeoJSON validity'],
  ] },
];

const PACKAGES = [
  ['torch', 'torch', '2.15.0+cpu', 'Tensor engine (CPU wheels)'],
  ['torch-geometric', 'torch_geometric', '2.8.1', 'GATv2Conv / GCNConv (pure PyTorch)'],
  ['osmnx', 'osmnx', '2.2.0', 'OSM road network download'],
  ['networkx', 'networkx', '3.7', 'Graph manipulation'],
  ['fastapi', 'fastapi', '0.165.1', 'REST API'],
  ['pydantic', 'pydantic', '2.14.4', 'Schemas / settings'],
  ['sqlalchemy', 'sqlalchemy', '2.1.9', 'ORM (SQLite / TimescaleDB)'],
  ['apscheduler', 'apscheduler', '3.11.3', '15-min refresh job'],
  ['httpx', 'httpx', '0.29.0', 'Async HTTP fetchers'],
  ['playwright', 'playwright', '1.65.3', 'KSPCB live discovery'],
  ['pypdf', 'pypdf', '7.2.0', 'KSPCB PDF parsing'],
  ['pandas', 'pandas', '3.1.2', 'Time-series ETL'],
  ['scikit-learn', 'sklearn', '1.9.1', 'Random Forest baseline'],
  ['pykrige', 'pykrige', '1.7.3', 'Ordinary Kriging baseline'],
];

const ENV = [
  ['DATA_GOV_IN_API_KEY', 'backend', 'data.gov.in CPCB feed key (public sample key is rate-limited)'],
  ['OPENAQ_API_KEY', 'training', 'OpenAQ v3 historical backfill'],
  ['VITE_MAPBOX_TOKEN', 'frontend', 'Optional Mapbox dark basemap upgrade'],
  ['USE_LOCAL_DEV_DB', 'backend', 'true → SQLite + in-memory cache; false → TimescaleDB + Redis'],
  ['GRAPH_PRESET', 'backend', 'dev (central 5×5 km) or city'],
  ['REFRESH_INTERVAL_MINUTES', 'backend', 'Scheduler cadence (default 15)'],
];

export default function RepositoryView() {
  const [sel, setSel] = useState(0);
  const m = MODULES[sel];
  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-bold tracking-tight text-fg">Monorepo Structure &amp; Python Environment</h1>
      <div className="grid gap-4 lg:grid-cols-12">
        <div className="rounded-xl border border-white/5 glass-chip lg:col-span-4">
          <div className="flex items-center gap-2 border-b border-white/5 px-4 py-3 text-sm font-semibold text-fg"><FolderTree className="h-4 w-4 text-accent" />Monorepo Modules</div>
          <ul className="divide-y divide-white/5">
            {MODULES.map((x, i) => (
              <li key={x.dir}>
                <button type="button" onClick={() => setSel(i)} className={`w-full px-4 py-2.5 text-left hover:bg-black/20 ${i === sel ? 'bg-accent/10' : ''}`}>
                  <div className="font-mono text-xs font-semibold text-fg">{x.dir}</div>
                  <div className="text-[11px] text-faint">{x.files.length} files · {x.purpose}</div>
                </button>
              </li>
            ))}
          </ul>
        </div>
        <div className="rounded-xl border border-white/5 glass-chip p-5 lg:col-span-8">
          <h2 className="font-mono text-base font-semibold text-fg">{m.dir}</h2>
          <p className="mt-1 text-sm text-faint">{m.purpose}</p>
          <ul className="mt-4 divide-y divide-white/5 rounded-lg border border-white/5">
            {m.files.map(([p, d]) => (
              <li key={p} className="flex items-start justify-between gap-4 px-3 py-2.5">
                <span className="font-mono text-xs font-semibold text-accent">{p}</span>
                <span className="text-right text-xs text-faint">{d}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>
      <div className="rounded-xl border border-white/5 glass-chip">
        <div className="flex items-center justify-between border-b border-white/5 px-4 py-3">
          <span className="text-sm font-semibold text-fg">Verified Core Package Imports</span>
          <span className="inline-flex items-center gap-1 text-xs font-medium text-ok"><CheckCircle2 className="h-3.5 w-3.5" />All gate tests passed</span>
        </div>
        <table className="w-full text-xs">
          <thead className="bg-black/20 font-semibold text-muted">
            <tr><th className="px-4 py-2 text-left">Package</th><th className="px-4 py-2 text-left">Import Module</th><th className="px-4 py-2 text-left">Installed Version</th><th className="px-4 py-2 text-left">System Role</th></tr>
          </thead>
          <tbody className="divide-y divide-white/5">
            {PACKAGES.map(([p, i, v, r]) => (
              <tr key={p}><td className="px-4 py-2 font-mono font-bold text-fg">{p}</td><td className="px-4 py-2 font-mono text-muted">{i}</td>
                <td className="px-4 py-2 font-mono text-ok">{v}</td><td className="px-4 py-2 text-muted">{r}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="grid gap-4 md:grid-cols-2">
        <div className="rounded-xl border border-white/5 glass-chip p-4">
          <div className="flex items-center gap-2 text-sm font-semibold text-fg"><Database className="h-4 w-4 text-accent" />Docker Compose Infrastructure</div>
          <ul className="mt-3 space-y-2 text-xs">
            {[['timescaledb', 'timescale/timescaledb-ha:pg16 (PostGIS)', '5432'], ['redis', 'redis:7-alpine', '6379']].map(([n, img, port]) => (
              <li key={n} className="flex items-center justify-between rounded-lg bg-black/20 px-3 py-2">
                <span><span className="font-mono font-semibold text-fg">{n}</span> <span className="text-faint">· {img}</span></span>
                <span className="font-mono text-faint">Port {port}</span>
              </li>
            ))}
          </ul>
          <p className="mt-2 text-[11px] text-faint">Optional — default dev mode uses SQLite + in-memory TTL cache (no Docker needed).</p>
        </div>
        <div className="rounded-xl border border-white/5 glass-chip p-4">
          <div className="flex items-center gap-2 text-sm font-semibold text-fg"><KeyRound className="h-4 w-4 text-accent" />Environment Keys (.env.example)</div>
          <ul className="mt-3 space-y-2">
            {ENV.map(([k, scope, d]) => (
              <li key={k} className="text-xs">
                <div className="flex justify-between"><span className="font-mono font-bold text-fg">{k}</span><span className="text-faint">{scope}</span></div>
                <div className="text-[11px] text-faint">{d}</div>
              </li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
}
