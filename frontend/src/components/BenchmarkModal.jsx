import { X } from 'lucide-react';
import { useEffect, useState } from 'react';
import { BenchmarkBars, BenchmarkTable, EmptyState, FamilyLegend, ForecastHorizonChart, InterimBanner, ModeToggle, hasScores } from './BenchmarkChart';

export default function BenchmarkModal({ open, onClose, benchmarks }) {
  const [mode, setMode] = useState('rmse');
  useEffect(() => {
    if (!open) return undefined;
    const onKey = (e) => e.key === 'Escape' && onClose();
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);
  if (!open) return null;
  const rows = benchmarks?.baseline_comparison ?? [];
  const daily = benchmarks?.primary_metric === 'daily_real';
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4 backdrop-blur-sm" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div role="dialog" aria-modal="true" aria-labelledby="bm-title" className="glass-strong vayu-scroll max-h-[90vh] w-full max-w-5xl overflow-y-auto">
        <div className="sticky top-0 z-10 flex items-start justify-between border-b border-white/5 bg-base/60 px-6 py-4 backdrop-blur-xl">
          <div>
            <h2 id="bm-title" className="text-lg font-bold tracking-tight text-fg">Leave-One-Station-Out Model Benchmarks</h2>
            <p className="mt-0.5 text-xs text-muted">
              <span className="font-mono">{benchmarks?.num_folds ?? 0}</span> real KSPCB stations held out in turn · {rows.length} models on identical folds ·{' '}
              {daily ? 'scored against REAL daily measurements' : 'hourly scores'}
            </p>
          </div>
          <button type="button" onClick={onClose} aria-label="Close" className="rounded-lg p-1.5 text-faint hover:bg-white/5 hover:text-fg"><X className="h-5 w-5" /></button>
        </div>
        <div className="space-y-5 p-6">
          <InterimBanner benchmarks={benchmarks} />
          {!hasScores(rows) ? (
            <EmptyState title="No accuracy scores yet">
              Results appear here automatically when the benchmark run finishes (<code className="font-mono">python -m ml_core.benchmarks.run_benchmarks</code>).
            </EmptyState>
          ) : (
            <>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-fg">Nowcast accuracy at unseen stations (AQI)</h3>
                <ModeToggle mode={mode} setMode={setMode} />
              </div>
              <BenchmarkBars rows={rows} mode={mode} />
              <FamilyLegend />
              <BenchmarkTable rows={rows.filter((r) => r.rmse != null)} compact />
              <h3 className="pt-2 text-sm font-semibold text-fg">Forecast error by horizon (AQI RMSE, lower is better)</h3>
              <ForecastHorizonChart forecast={benchmarks?.forecast} />
              <p className="text-[11px] leading-relaxed text-faint">{benchmarks?.protocol}</p>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
