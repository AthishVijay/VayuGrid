import { ArrowDown, ArrowUp } from 'lucide-react';
import { useMemo, useState } from 'react';
import { Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { tooltipStyle } from './ForecastChart';

const SHORT = {
  persistence: 'Persist.', idw: 'IDW', kriging: 'Kriging', rf: 'RF', xgb: 'XGBoost', lgbm: 'LightGBM', lstm: 'LSTM', gru: 'GRU',
  transformer: 'Transf.', gcn: 'GCN', stgcn: 'ST-GCN', ours: 'Ours', ensemble: 'Ensemble',
};
const FAMILY_COLOR = {
  Reference: 'var(--th-faint)', 'Spatial interpolation': 'var(--th-accent2)', 'Machine learning': 'var(--th-green)',
  'Deep learning': 'var(--th-yellow)', 'Graph neural network': 'var(--th-accent3)', Ensemble: 'var(--th-orange)',
};
const tick = { fontSize: 10, fill: 'var(--th-faint)', fontFamily: 'JetBrains Mono, monospace' };

export const METRICS = {
  rmse: { label: 'RMSE', better: 'low', nd: 2, hint: 'Root-mean-square error (AQI points) — penalises big misses' },
  mae: { label: 'MAE', better: 'low', nd: 2, hint: 'Mean absolute error (AQI points)' },
  r2: { label: 'R²', better: 'high', nd: 3, hint: 'Share of variance explained (1 = perfect, <0 = worse than the mean)' },
  mape: { label: 'MAPE %', better: 'low', nd: 1, hint: 'Mean absolute percentage error' },
  bias: { label: 'Bias', better: 'zero', nd: 2, hint: 'Mean error: + over-predicts, − under-predicts' },
  pearson_r: { label: 'Pearson r', better: 'high', nd: 3, hint: 'Correlation with the truth (ups and downs captured)' },
  category_acc: { label: 'NAQI cat. %', better: 'high', nd: 1, pct: true, hint: 'Share of days in the correct NAQI category' },
  hourly_rmse: { label: 'Hourly RMSE', better: 'low', nd: 2, hint: 'RMSE vs the calibrated hourly series (indicative only)' },
};

export const hasScores = (rows) => (rows ?? []).some((r) => r.rmse != null);
export const hasForecast = (fc) => !!fc?.models?.some((m) => Object.values(m.by_horizon ?? {}).some((v) => v?.rmse != null));

export function EmptyState({ title, children }) {
  return (
    <div className="flex min-h-[160px] flex-col items-center justify-center gap-1.5 rounded-xl border border-dashed border-white/10 bg-black/15 p-6 text-center">
      <div className="text-sm font-semibold text-fg">{title}</div>
      <div className="max-w-xl text-xs leading-relaxed text-muted">{children}</div>
    </div>
  );
}

export function InterimBanner({ benchmarks }) {
  if (!benchmarks?.interim) return null;
  const n = benchmarks.held_out_stations?.length ?? benchmarks.num_folds;
  return (
    <div className="rounded-xl border border-warn/30 bg-warn/10 px-4 py-2.5 text-xs text-warn">
      <span className="font-semibold">Provisional results</span> — baselines scored on {n} held-out station{n === 1 ? '' : 's'}
      {benchmarks.held_out_stations?.length ? ` (${benchmarks.held_out_stations.map((s) => s.replace('blr_', '')).join(', ')})` : ''}.
      The full 11-station run including <span className="font-semibold">Ours</span> and the Ensemble replaces this automatically when training finishes.
    </div>
  );
}

export function shortName(row) {
  return SHORT[row.id] ?? row.model;
}

export function ModeToggle({ mode, setMode, options = [['rmse', 'RMSE & MAE'], ['r2', 'R²'], ['category_acc', 'Category']] }) {
  return (
    <div className="seg text-xs">
      {options.map(([k, label]) => (
        <button key={k} type="button" onClick={() => setMode(k)} aria-pressed={mode === k}>{label}</button>
      ))}
    </div>
  );
}

export function BenchmarkBars({ rows, mode, height = 260 }) {
  const data = rows.filter((r) => r.rmse != null).map((r) => ({
    name: shortName(r), model: r.model, family: r.family, RMSE: r.rmse, MAE: r.mae, R2: r.r2, CAT: r.category_acc != null ? r.category_acc * 100 : null, id: r.id,
  }));
  return (
    <div className="rounded-xl border border-white/5 bg-black/15 p-3" style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 8, right: 8, left: -14, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,.07)" vertical={false} />
          <XAxis dataKey="name" tick={tick} interval={0} tickLine={false} axisLine={{ stroke: 'rgba(255,255,255,.12)' }} />
          <YAxis tick={tick} tickLine={false} axisLine={false} domain={mode === 'r2' ? ['auto', 1] : mode === 'category_acc' ? [0, 100] : [0, 'auto']} />
          <Tooltip cursor={{ fill: 'rgba(255,255,255,.04)' }} contentStyle={tooltipStyle} labelStyle={{ color: 'var(--th-muted)' }}
            labelFormatter={(_, p) => p?.[0]?.payload?.model ?? ''}
            formatter={(v, n) => [v == null ? '—' : Number(v).toFixed(n === 'R2' ? 3 : 1), n === 'R2' ? 'R²' : n === 'CAT' ? 'NAQI category %' : n]} />
          {/* Recharts only discovers direct children — no fragments around <Bar>/<Legend> */}
          {mode === 'rmse' && <Legend wrapperStyle={{ fontSize: 11, color: 'var(--th-muted)' }} iconType="circle" />}
          {mode === 'rmse' && (
            <Bar dataKey="RMSE" fill="var(--th-accent)" radius={[5, 5, 0, 0]} maxBarSize={22} isAnimationActive={false}>
              {data.map((d) => <Cell key={d.id} fill={d.id === 'ours' ? 'var(--th-accent3)' : 'var(--th-accent)'} />)}
            </Bar>
          )}
          {mode === 'rmse' && <Bar dataKey="MAE" fill="var(--th-faint)" radius={[5, 5, 0, 0]} maxBarSize={22} isAnimationActive={false} />}
          {mode !== 'rmse' && (
            <Bar dataKey={mode === 'r2' ? 'R2' : 'CAT'} radius={[5, 5, 0, 0]} maxBarSize={30} isAnimationActive={false}>
              {data.map((d) => <Cell key={d.id} fill={FAMILY_COLOR[d.family] ?? 'var(--th-accent)'} />)}
            </Bar>
          )}
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

const fmtMetric = (k, v) => {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  const m = METRICS[k];
  return m.pct ? (v * 100).toFixed(m.nd) : Number(v).toFixed(m.nd);
};

export function BenchmarkTable({ rows, columns = ['rmse', 'mae', 'r2', 'mape', 'bias', 'pearson_r', 'category_acc', 'hourly_rmse'], compact = false }) {
  const [sort, setSort] = useState({ key: 'rmse', dir: 'asc' });
  const cols = columns.filter((c) => rows.some((r) => r[c] !== undefined));
  const sorted = useMemo(() => {
    const val = (r) => {
      const v = r[sort.key];
      if (v == null) return Infinity;
      return sort.key === 'bias' ? Math.abs(v) : v;
    };
    return [...rows].sort((a, b) => (val(a) - val(b)) * (sort.dir === 'asc' ? 1 : -1));
  }, [rows, sort]);
  const best = useMemo(() => Object.fromEntries(cols.map((c) => {
    const vals = rows.map((r) => r[c]).filter((v) => v != null);
    if (!vals.length) return [c, null];
    const b = METRICS[c].better;
    return [c, b === 'low' ? Math.min(...vals) : b === 'high' ? Math.max(...vals) : vals.reduce((m, v) => (Math.abs(v) < Math.abs(m) ? v : m))];
  })), [rows, cols]);
  return (
    <div className="vayu-scroll overflow-x-auto rounded-xl border border-white/5">
      <table className={`w-full ${compact ? 'text-[11px]' : 'text-xs'}`}>
        <thead className="bg-black/20 text-[11px] font-semibold text-muted">
          <tr>
            <th className="px-3 py-2.5 text-left">Model</th>
            {cols.map((c) => (
              <th key={c} className="whitespace-nowrap px-3 py-2.5 text-right" title={METRICS[c].hint}>
                <button type="button" className="inline-flex items-center gap-1 hover:text-fg"
                  onClick={() => setSort((s) => ({ key: c, dir: s.key === c ? (s.dir === 'asc' ? 'desc' : 'asc') : (METRICS[c].better === 'high' ? 'desc' : 'asc') }))}>
                  {METRICS[c].label}
                  {sort.key === c && (sort.dir === 'asc' ? <ArrowUp className="h-3 w-3" /> : <ArrowDown className="h-3 w-3" />)}
                </button>
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-white/5">
          {sorted.map((r) => (
            <tr key={r.id} className={r.id === 'ours' ? 'bg-accent3/10' : 'hover:bg-white/[0.03]'}>
              <td className="px-3 py-2">
                <div className="flex items-center gap-2">
                  <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: FAMILY_COLOR[r.family] ?? 'var(--th-accent)' }} title={r.family} />
                  <span className={`font-semibold ${r.id === 'ours' ? 'text-accent3' : 'text-fg'}`}>{r.model}</span>
                </div>
                {!compact && r.notes && <div className="ml-4 mt-0.5 text-[10px] text-faint">{r.notes}</div>}
              </td>
              {cols.map((c) => (
                <td key={c} className={`px-3 py-2 text-right font-mono tabular-nums ${r[c] != null && r[c] === best[c] ? 'font-bold text-ok' : 'text-muted'}`}>{fmtMetric(c, r[c])}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const FC_COLORS = { climatology: 'var(--th-faint)', idw_persist: 'var(--th-accent2)', lgbm_direct: 'var(--th-green)', ours: 'var(--th-accent3)' };

export function ForecastHorizonChart({ forecast, metric = 'rmse', height = 240 }) {
  if (!hasForecast(forecast)) {
    return (
      <EmptyState title="No forecast scores yet">
        Forecast errors per horizon (+1 h … +24 h) appear here once the benchmark has scored at least one held-out station that measures PM2.5.
      </EmptyState>
    );
  }
  const data = forecast.horizons.map((h) => {
    const row = { h: h === 0 ? 'Now' : `+${h}h` };
    for (const m of forecast.models) {
      const v = m.by_horizon[String(h)]?.[metric];
      row[m.id] = v == null ? null : metric === 'category_acc' ? v * 100 : v;
    }
    return row;
  });
  return (
    <div className="rounded-xl border border-white/5 bg-black/15 p-3" style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 8, right: 12, left: -14, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,.07)" vertical={false} />
          <XAxis dataKey="h" tick={tick} tickLine={false} axisLine={{ stroke: 'rgba(255,255,255,.12)' }} />
          <YAxis tick={tick} tickLine={false} axisLine={false} domain={['auto', 'auto']} />
          <Tooltip contentStyle={tooltipStyle} labelStyle={{ color: 'var(--th-muted)' }} formatter={(v, n) => [v == null ? '—' : Number(v).toFixed(2),
            forecast.models.find((m) => m.id === n)?.model ?? n]} />
          <Legend wrapperStyle={{ fontSize: 11 }} formatter={(v) => <span style={{ color: 'var(--th-muted)' }}>{forecast.models.find((m) => m.id === v)?.model ?? v}</span>} />
          {forecast.models.map((m) => (
            <Line key={m.id} type="monotone" dataKey={m.id} stroke={FC_COLORS[m.id] ?? 'var(--th-accent)'} strokeWidth={m.id === 'ours' ? 2.75 : 1.75}
              strokeDasharray={m.id === 'climatology' ? '5 4' : undefined} dot={{ r: 3 }} isAnimationActive={false} />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export function FamilyLegend() {
  return (
    <div className="flex flex-wrap gap-3 text-[10px] text-faint">
      {Object.entries(FAMILY_COLOR).map(([k, c]) => (
        <span key={k} className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-full" style={{ background: c }} />{k}</span>
      ))}
    </div>
  );
}
