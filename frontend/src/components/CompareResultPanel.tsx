import { TrendingUp } from 'lucide-react';

export function CompareResultPanel({ result, theme, onClose }: { result: any, theme: string, onClose: () => void }) {
  if (!result) return null;
  const statusStyle = (s: string) =>
    s === 'WORSENED' ? (theme === 'dark' ? 'bg-rose-950 text-rose-400 border-rose-800' : 'bg-rose-50 text-rose-700 border-rose-200') :
    s === 'IMPROVED' ? (theme === 'dark' ? 'bg-emerald-950 text-emerald-400 border-emerald-800' : 'bg-emerald-50 text-emerald-700 border-emerald-200') :
    s === 'NEW' || s === 'REMOVED' ? (theme === 'dark' ? 'bg-amber-950 text-amber-400 border-amber-800' : 'bg-amber-50 text-amber-700 border-amber-200') :
    (theme === 'dark' ? 'bg-slate-800 text-slate-400 border-slate-700' : 'bg-slate-100 text-slate-600 border-slate-200');

  const flagStyle = (f: string) =>
    f === 'CRITICAL_LOW' || f === 'CRITICAL_HIGH' ? 'bg-rose-600 text-white' :
    f === 'LOW' || f === 'HIGH' ? 'bg-amber-600 text-white' :
    f === 'NORMAL' ? 'bg-emerald-600 text-white' : 'bg-slate-600 text-white';

  const order: Record<string, number> = { WORSENED: 0, NEW: 1, REMOVED: 1, IMPROVED: 2, STABLE: 3 };
  const rows = [...(result.rows || [])].sort((a: any, b: any) => (order[a.status] ?? 4) - (order[b.status] ?? 4));

  const dir = result.risk_direction;
  const dirStyle = dir === 'WORSENED' ? 'bg-rose-600 text-white' : dir === 'IMPROVED' ? 'bg-emerald-600 text-white' : 'bg-slate-600 text-white';

  const fmt = (v: any) => (v === null || v === undefined ? '--' : v);
  const fmtDelta = (row: any) => {
    if (row.delta === null || row.delta === undefined) return '--';
    const sign = row.delta > 0 ? '+' : '';
    const pct = row.delta_pct !== null && row.delta_pct !== undefined ? ` (${sign}${row.delta_pct}%)` : '';
    return `${sign}${row.delta}${pct}`;
  };

  return (
    <div className={`lg:col-span-2 p-5 rounded-xl border space-y-4 shadow-sm ${
      theme === 'dark' ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200'
    }`}>
      <div className="flex items-center justify-between">
        <div>
          <h3 className={`text-sm font-bold flex items-center gap-2 ${theme === 'dark' ? 'text-slate-200' : 'text-slate-800'}`}>
            <TrendingUp className="w-4 h-4 text-cyan-500" /> Report Comparison
          </h3>
          <p className={`text-[11px] ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
            Baseline {new Date(result.baseline.date).toLocaleDateString()} ({result.baseline.filename}) vs
            Current {new Date(result.current.date).toLocaleDateString()} ({result.current.filename})
          </p>
        </div>
        <div className="flex items-center gap-2">
          {dir && (
            <span className={`text-[10px] px-2 py-1 rounded-full font-bold uppercase ${dirStyle}`}>
              Risk {dir}{result.risk_delta !== null && result.risk_delta !== undefined ? ` (${result.risk_delta > 0 ? '+' : ''}${result.risk_delta})` : ''}
            </span>
          )}
          <button onClick={onClose} className="px-2.5 py-1 text-xs rounded-lg border border-slate-600 hover:bg-slate-800/40 transition">Close</button>
        </div>
      </div>

      <div className={`grid grid-cols-2 gap-3 text-xs ${theme === 'dark' ? 'text-slate-300' : 'text-slate-700'}`}>
        <div className={`p-3 rounded-lg border ${theme === 'dark' ? 'bg-slate-950 border-slate-800' : 'bg-slate-50 border-slate-200'}`}>
          Baseline rule index: <strong>{fmt(result.baseline.triage_index ?? result.baseline.composite_score)}</strong> / 100 (not a probability) · {fmt(result.baseline.risk_tier)}
        </div>
        <div className={`p-3 rounded-lg border ${theme === 'dark' ? 'bg-slate-950 border-slate-800' : 'bg-slate-50 border-slate-200'}`}>
          Current rule index: <strong>{fmt(result.current.triage_index ?? result.current.composite_score)}</strong> / 100 (not a probability) · {fmt(result.current.risk_tier)}
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-[11px]">
          <thead>
            <tr className={`text-left uppercase tracking-wider ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
              <th className="py-2 pr-2">Marker</th>
              <th className="py-2 pr-2">Baseline</th>
              <th className="py-2 pr-2">Current</th>
              <th className="py-2 pr-2">Delta</th>
              <th className="py-2">Status</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row: any) => (
              <tr key={row.parameter_name} className={`border-t ${theme === 'dark' ? 'border-slate-800' : 'border-slate-200'}`}>
                <td className="py-2 pr-2 font-semibold">{row.parameter_name} <span className="opacity-60">{row.unit}</span></td>
                <td className="py-2 pr-2">
                  {fmt(row.baseline_value)} {row.baseline_flag && <span className={`ml-1 px-1.5 py-0.5 rounded text-[9px] font-bold ${flagStyle(row.baseline_flag)}`}>{row.baseline_flag}</span>}
                </td>
                <td className="py-2 pr-2">
                  {fmt(row.current_value)} {row.current_flag && <span className={`ml-1 px-1.5 py-0.5 rounded text-[9px] font-bold ${flagStyle(row.current_flag)}`}>{row.current_flag}</span>}
                </td>
                <td className={`py-2 pr-2 font-mono ${row.delta > 0 ? 'text-amber-500' : row.delta < 0 ? 'text-cyan-500' : ''}`}>{fmtDelta(row)}</td>
                <td className="py-2"><span className={`px-2 py-0.5 rounded-full border text-[9px] font-bold ${statusStyle(row.status)}`}>{row.status}</span></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

