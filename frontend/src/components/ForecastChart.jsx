import { aqiKey, av, scaleShort } from '../utils/naqi.jsx';
import { Area, CartesianGrid, ComposedChart, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';

const tick = { fontSize: 10, fill: 'var(--th-faint)', fontFamily: 'JetBrains Mono, monospace' };
export const tooltipStyle = {
  borderRadius: 10, border: '1px solid rgba(255,255,255,.12)', fontSize: 12, color: 'var(--th-fg)',
  background: 'color-mix(in oklab, var(--th-mantle) 88%, transparent)', backdropFilter: 'blur(12px)', boxShadow: '0 10px 30px rgba(0,0,0,.5)',
};

export default function ForecastChart({ station, trajectory, height = 190 }) {
  const gk = aqiKey('gnn');
  const pk = aqiKey('persistence');
  const series = (trajectory?.series ?? []).filter((p) => p[gk] != null || p[pk] != null);
  const now = series[0];
  const peak = series.reduce((m, p) => (p[gk] != null && (m == null || p[gk] > m[gk]) ? p : m), null);
  return (
    <div className="glass-chip p-3">
      <div className="flex items-start justify-between gap-2">
        <div>
          <h3 className="text-xs font-semibold text-fg">24-hour {scaleShort()} forecast</h3>
          <p className="text-[10px] text-faint">{station?.name ?? 'Select a station'} · trained multi-horizon GNN</p>
        </div>
        {now && (
          <div className="text-right font-mono text-[10px] text-muted">
            <div><span className="inline-block h-0.5 w-3 bg-accent align-middle" /> GNN {av(now, 'gnn') ?? '—'}</div>
            <div><span className="inline-block w-3 border-t border-dashed border-faint align-middle" /> station {av(now, 'persistence') ?? '—'}</div>
            {peak && <div className="text-faint">peak {peak[gk]} ({peak.label})</div>}
          </div>
        )}
      </div>
      <div className="mt-2" style={{ height }}>
        {series.length === 0 ? (
          <div className="flex h-full items-center justify-center text-xs text-faint">{station ? 'Station outside the road graph' : 'No station selected'}</div>
        ) : (
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={series} margin={{ top: 6, right: 6, left: -20, bottom: 0 }}>
              <defs>
                <linearGradient id="gnnFill" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="var(--th-accent)" stopOpacity={0.35} />
                  <stop offset="100%" stopColor="var(--th-accent)" stopOpacity={0.02} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,.07)" vertical={false} />
              <XAxis dataKey="label" tick={tick} tickLine={false} axisLine={{ stroke: 'rgba(255,255,255,.12)' }} />
              <YAxis tick={tick} tickLine={false} axisLine={false} domain={['auto', 'auto']} />
              <Tooltip contentStyle={tooltipStyle} labelStyle={{ color: 'var(--th-muted)' }}
                formatter={(v, n) => [`${v} ${scaleShort()}`, n === gk ? 'GNN forecast' : 'Station (persistence)']} />
              <Area type="monotone" dataKey={gk} stroke="var(--th-accent)" strokeWidth={2.25} fill="url(#gnnFill)"
                activeDot={{ r: 4, stroke: 'var(--th-crust)', strokeWidth: 2 }} isAnimationActive={false} />
              <Line type="monotone" dataKey={pk} stroke="var(--th-faint)" strokeDasharray="5 4" strokeWidth={1.5} dot={false} isAnimationActive={false} />
            </ComposedChart>
          </ResponsiveContainer>
        )}
      </div>
    </div>
  );
}
