import { BarChart3, Car, Cpu, Database, GitBranch, Sigma, TrendingUp } from 'lucide-react';
import { useState } from 'react';
import { BenchmarkBars, BenchmarkTable, EmptyState, FamilyLegend, ForecastHorizonChart, InterimBanner, METRICS, ModeToggle, hasScores } from './BenchmarkChart';

function Card({ icon: Icon, title, children }) {
  return (
    <div className="glass-chip p-4">
      <div className="flex items-center gap-2 text-sm font-semibold text-fg"><Icon className="h-4 w-4 text-accent" />{title}</div>
      <div className="mt-3">{children}</div>
    </div>
  );
}

const Row = ({ k, v }) => (
  <div className="flex justify-between gap-3 text-xs"><dt className="text-faint">{k}</dt><dd className="text-right font-mono text-fg">{v ?? '—'}</dd></div>
);

function OursProgress({ progress }) {
  if (!progress) {
    return (
      <>
        <div className="mt-1 text-lg font-bold text-accent3">Training…</div>
        <div className="text-xs text-muted">Added by the full LOSO run</div>
      </>
    );
  }
  const pct = progress.total ? Math.round((100 * progress.done) / progress.total) : 0;
  return (
    <>
      <div className="mt-1 flex items-baseline gap-2">
        <span className="text-lg font-bold text-accent3">RMSE {progress.mean_daily_rmse?.toFixed(2) ?? '—'}</span>
        <span className="text-[10px] text-faint">mean daily, {progress.done}/{progress.total} stations so far</span>
      </div>
      <div className="mt-1.5 h-1 overflow-hidden rounded-full bg-white/10"><div className="h-full rounded-full bg-accent3" style={{ width: `${pct}%` }} /></div>
      <table className="mt-2 w-full font-mono text-[10px]">
        <thead className="text-faint"><tr><th className="text-left font-normal">held-out station</th><th className="text-right font-normal">Ours</th><th className="text-right font-normal">IDW</th></tr></thead>
        <tbody>
          {progress.folds.map((f) => (
            <tr key={f.station} className="text-muted">
              <td className="truncate pr-2">{f.station.replace('blr_', '')}</td>
              <td className={`text-right ${f.idw_daily_rmse != null && f.daily_rmse != null && f.daily_rmse < f.idw_daily_rmse ? 'text-ok' : 'text-fg'}`}>
                {f.daily_rmse?.toFixed(1) ?? 'no PM2.5'}
              </td>
              <td className="text-right text-faint">{f.idw_daily_rmse != null ? f.idw_daily_rmse.toFixed(1) : '·'}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="mt-1 text-[10px] text-faint">Live from the running LOSO training · joins the full table when it finishes</div>
    </>
  );
}

/** Experimental LOSO ablation: do traffic-exposure PROXIES help? Shows ΔRMSE with a station-bootstrap 95 % CI. */
function TrafficExperiment({ exp, trafficInput }) {
  return (
    <div className="glass-chip space-y-3 p-5">
      <div>
        <h2 className="flex items-center gap-2 text-base font-semibold text-fg"><Car className="h-4 w-4 text-accent" />Experiment: traffic-exposure proxies
          <span className="rounded-md bg-warn/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-warn">EXPERIMENTAL · NOT MEASURED TRAFFIC</span></h2>
        <p className="mt-1 max-w-4xl text-xs text-muted">
          Does distance to trunk/primary roads, plus assumed weekday rush hours (IST 08:30–11:00, 17:30–21:00), improve estimates at unseen stations?
          LightGBM on the same LOSO folds, scored by daily AQI vs real KSPCB values, averaged over {exp?.seeds ?? '—'} seeds.
          The served GNN is unchanged.
        </p>
      </div>
      {!exp ? (
        <p className="text-xs text-faint">Not run yet. Run <code className="rounded bg-black/30 px-1 font-mono">.venv/bin/python -m ml_core.traffic_experiment --preset bengaluru</code></p>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full min-w-[520px] text-xs">
            <caption className="sr-only">Traffic proxy ablation results</caption>
            <thead className="text-left text-faint"><tr>
              <th className="py-1 font-medium">Features</th><th className="text-right font-medium">RMSE</th><th className="text-right font-medium">ΔRMSE</th>
              <th className="text-right font-medium">95 % CI</th><th className="text-right font-medium">Stations improved</th><th className="pl-3 font-medium">Verdict</th>
            </tr></thead>
            <tbody className="font-mono text-fg">
              {exp.configs.map((c) => (
                <tr key={c.id} className="border-t border-white/5">
                  <td className="py-1.5 font-sans text-muted">{c.name}</td>
                  <td className="text-right">{c.rmse.toFixed(2)}</td>
                  <td className={`text-right ${c.delta_rmse == null ? '' : c.delta_rmse < 0 ? 'text-ok' : 'text-bad'}`}>{c.delta_rmse == null ? '—' : `${c.delta_rmse > 0 ? '+' : ''}${c.delta_rmse.toFixed(2)}`}</td>
                  <td className="text-right text-muted">{c.ci95 ? `[${c.ci95[0].toFixed(2)}, ${c.ci95[1].toFixed(2)}]` : '—'}</td>
                  <td className="text-right text-muted">{c.folds ? `${c.folds_improved}/${c.folds}` : '—'}</td>
                  <td className="pl-3 font-sans text-muted">{c.verdict ?? 'reference'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <ul className="list-disc space-y-0.5 pl-4 text-[11px] text-faint">
        {(exp?.assumptions?.notes ?? []).map((n) => <li key={n}>{n}</li>)}
        {trafficInput?.description && <li>GNN `traffic` input today: {trafficInput.description}</li>}
      </ul>
    </div>
  );
}

export default function ModelGraphView({ benchmarks, health, onOpenModal }) {
  const [mode, setMode] = useState('rmse');
  const [fcMetric, setFcMetric] = useState('rmse');
  const rows = benchmarks?.baseline_comparison ?? [];
  const scored = hasScores(rows);
  const daily = benchmarks?.primary_metric === 'daily_real';
  const ours = rows.find((r) => r.id === 'ours');
  const best = [...rows].filter((r) => r.rmse != null).sort((a, b) => a.rmse - b.rmse)[0];
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-fg">Models, Accuracy &amp; Forecasting</h1>
          <p className="mt-1 max-w-3xl text-sm text-muted">
            {rows.length} prediction algorithms compared on identical leave-one-station-out folds over 2 years of real KSPCB data.
            {daily && ' The headline score compares each model’s predicted daily average at a station it never saw with that station’s real measurement.'}
          </p>
        </div>
        <button type="button" onClick={onOpenModal} className="btn-accent inline-flex items-center gap-1.5"><BarChart3 className="h-3.5 w-3.5" />Open benchmark modal</button>
      </div>

      <InterimBanner benchmarks={benchmarks} />

      {scored && (
        <div className="grid gap-3 md:grid-cols-3">
          <div className="glass-chip p-4">
            <div className="label">Best model (RMSE)</div>
            <div className="mt-1 text-lg font-bold text-ok">{best?.model}</div>
            <div className="font-mono text-xs text-muted">RMSE {best?.rmse?.toFixed(2)} · R² {best?.r2?.toFixed(3)}</div>
          </div>
          <div className="glass-chip p-4">
            <div className="label">Ours (WindAwareSTGNN)</div>
            {ours?.rmse != null ? (
              <>
                <div className="mt-1 text-lg font-bold text-accent3">RMSE {ours.rmse.toFixed(2)}</div>
                <div className="font-mono text-xs text-muted">MAE {ours.mae?.toFixed(2) ?? '—'} · category {ours.category_acc != null ? (ours.category_acc * 100).toFixed(1) : '—'}%</div>
              </>
            ) : (
              <OursProgress progress={benchmarks?.ours_progress} />
            )}
          </div>
          <div className="glass-chip p-4">
            <div className="label">Evaluation</div>
            <div className="mt-1 text-lg font-bold text-fg">{benchmarks?.num_folds} folds · {benchmarks?.eval_hours ?? '—'} h</div>
            <div className="text-xs text-muted">{daily ? 'vs real KSPCB daily means' : 'hourly'}</div>
          </div>
        </div>
      )}

      <div className="glass-chip space-y-4 p-5">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-fg">Nowcast at unseen stations — all models</h2>
            <p className="text-xs text-faint">Click a column to sort. Green = best per metric. Hover headers for definitions.</p>
          </div>
          <ModeToggle mode={mode} setMode={setMode} />
        </div>
        {scored ? (
          <>
            <BenchmarkBars rows={rows} mode={mode} height={280} />
            <FamilyLegend />
            <BenchmarkTable rows={rows.filter((r) => r.rmse != null)} />
          </>
        ) : (
          <EmptyState title="No accuracy scores yet">
            The benchmark has not produced AQI scores yet{rows.length ? ' (the last run only covered stations without a PM2.5 sensor, so NAQI could not be computed)' : ''}.
            Results appear here automatically once a run finishes — no reload needed.
          </EmptyState>
        )}
      </div>

      {(
        <div className="glass-chip space-y-3 p-5">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div>
              <h2 className="flex items-center gap-2 text-base font-semibold text-fg"><TrendingUp className="h-4 w-4 text-accent" />Forecasting: error vs. horizon</h2>
              <p className="text-xs text-faint">Direct multi-horizon forecasts (+1 h … +24 h) at held-out stations, AQI.</p>
            </div>
            <ModeToggle mode={fcMetric} setMode={setFcMetric} options={[['rmse', 'RMSE'], ['mae', 'MAE'], ['category_acc', 'Category %']]} />
          </div>
          <ForecastHorizonChart forecast={benchmarks?.forecast} metric={fcMetric} />
        </div>
      )}

      <TrafficExperiment exp={benchmarks?.traffic_experiment} trafficInput={health?.traffic_input} />

      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
        <Card icon={GitBranch} title="Road graph">
          <dl className="space-y-1.5">
            <Row k="Preset" v={health?.graph_preset} />
            <Row k="Nodes (≤250 m)" v={health?.num_nodes?.toLocaleString('en-IN')} />
            <Row k="Road segments" v={health?.num_segments?.toLocaleString('en-IN')} />
            <Row k="Edge features" v="dist · road · wind · cos θ" />
          </dl>
        </Card>
        <Card icon={Cpu} title="Model runtime">
          <dl className="space-y-1.5">
            <Row k="Mode" v={health?.model_mode === 'gnn' ? 'GNN checkpoint' : 'IDW fallback'} />
            <Row k="Last inference" v={health?.last_inference_s != null ? `${health.last_inference_s.toFixed(2)} s` : null} />
            <Row k="Horizons" v={(health?.horizons ?? []).map((h) => (h ? `+${h}` : 'now')).join(' ')} />
            <Row k="Head" v="Softplus residual over IDW" />
          </dl>
        </Card>
        <Card icon={Sigma} title="Physics-informed loss">
          <p className="rounded-lg bg-black/25 px-3 py-2 font-mono text-xs text-fg">L = L<sub>Huber</sub> + λ₁L<sub>adv</sub> + λ₂L<sub>diff</sub> + λ₃L<sub>≥0</sub></p>
          <ul className="mt-2 space-y-1 text-[11px] text-faint">
            <li>Advection along downwind edges (cos θ &gt; 0.5)</li>
            <li>1/d diffusion over road edges</li>
            <li>Held-out station masked from inputs and loss</li>
          </ul>
        </Card>
        <Card icon={Database} title="Training data">
          <ul className="space-y-1 text-[11px] text-muted">
            <li><span className="text-fg">Real:</span> 2 yr KSPCB daily PM2.5/PM10/NO₂ at 11 stations</li>
            <li><span className="text-fg">Hourly shape:</span> Open-Meteo CAMS</li>
            <li><span className="text-fg">Weather:</span> ERA5 archive (wind, BLH, T, RH)</li>
            <li className="text-faint">{benchmarks?.data_source}</li>
          </ul>
        </Card>
      </div>
      <p className="text-[11px] text-faint">Metrics: {Object.values(METRICS).map((m) => m.label).join(' · ')}.</p>
    </div>
  );
}
