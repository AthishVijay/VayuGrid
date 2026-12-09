import { Building2, Car, CircleGauge, FlaskConical, GitCompareArrows, Radio, Sparkles, Wind } from 'lucide-react';
import { useEffect, useState } from 'react';
import { api } from '../api';

// "Why this AQI?" for a probed point: GNN vs plain IDW, the facts behind the prediction, and an on-demand
// plain-language explanation (Gemini on the server when configured, otherwise the rule-based summary).
const ICON = { station: Radio, wind: Wind, road: Building2, traffic: Car, pollutant: FlaskConical, model: GitCompareArrows, confidence: CircleGauge };

function Compare({ gnn, idw, mode }) {
  const max = Math.max(gnn, idw, 1) * 1.15;
  const rows = [[mode === 'gnn' ? 'GNN' : 'Model', gnn, 'bg-accent'], ['IDW', idw, 'bg-slate-400/60']];
  return (
    <div className="space-y-1" title="Indian NAQI. IDW = inverse-distance average of station readings only (no wind, no road graph).">
      {rows.map(([k, v, cls]) => (
        <div key={k} className="flex items-center gap-2 text-[10px]">
          <span className="w-9 shrink-0 font-semibold text-muted">{k}</span>
          <div className="h-2 flex-1 overflow-hidden rounded-full bg-black/20">
            <div className={`h-full rounded-full ${cls}`} style={{ width: `${(v / max) * 100}%` }} />
          </div>
          <span className="w-8 text-right font-mono font-bold tabular-nums text-fg">{v}</span>
        </div>
      ))}
    </div>
  );
}

export default function WhyThisAqi({ probe, explainer }) {
  const [ai, setAi] = useState(null);
  const key = `${probe.lat},${probe.lon},${probe.rebuilt_at}`;
  useEffect(() => setAi(null), [key]);
  if (!probe.drivers?.length) return null;

  const ask = async () => {
    setAi({ loading: true });
    try {
      setAi(await api.explain(probe.lat, probe.lon));
    } catch (e) {
      setAi({ error: e.message });
    }
  };
  const showCompare = probe.within_graph && probe.idw_baseline_aqi != null;

  return (
    <div className="mt-2 space-y-2 border-t border-white/5 pt-2">
      <div className="text-[11px] font-semibold text-fg">Why this AQI?</div>
      {showCompare && <Compare gnn={probe.aqi} idw={probe.idw_baseline_aqi} mode={probe.model_mode} />}
      <ul className="space-y-1">
        {probe.drivers.map((d) => {
          const Icon = ICON[d.kind] ?? Sparkles;
          return (
            <li key={d.kind + d.label} className="flex gap-1.5 text-[11px] leading-snug text-muted">
              <Icon className="mt-0.5 h-3 w-3 shrink-0 text-accent" aria-hidden />
              <span><span className="font-semibold text-fg">{d.label}:</span> {d.detail}</span>
            </li>
          );
        })}
      </ul>
      {!ai && (
        <button type="button" onClick={ask}
          className="flex w-full items-center justify-center gap-1.5 rounded-lg bg-accent/10 px-2 py-1.5 text-[11px] font-semibold text-accent hover:bg-accent/20">
          <Sparkles className="h-3.5 w-3.5" />Explain in plain words{explainer === 'gemini' ? ' (AI)' : ''}
        </button>
      )}
      {ai?.loading && <div className="text-[11px] text-faint">Writing explanation…</div>}
      {ai?.error && <div className="text-[11px] text-bad">{ai.error}</div>}
      {ai?.text && (
        <div className="rounded-lg bg-accent/5 p-2">
          <p className="text-[11px] leading-snug text-fg">{ai.text}</p>
          <div className="mt-1 text-[9px] uppercase tracking-wider text-faint">
            {ai.provider === 'gemini' ? 'Written by Gemini from the facts above' : 'Rule-based summary of the facts above'}
          </div>
        </div>
      )}
    </div>
  );
}
