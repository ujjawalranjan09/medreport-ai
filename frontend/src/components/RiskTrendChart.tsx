import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, ReferenceLine } from 'recharts';

export function RiskTrendChart({ points, theme }: { points: any[], theme: string }) {
  if (!points || points.length === 0) return null;
  // Unknown (partial/abstained) is grey, never green — an incomplete panel is not low risk.
  const tierColor = (tier: string) =>
    tier === 'Critical' ? '#e11d48' : tier === 'High' ? '#f59e0b' : tier === 'Moderate' ? '#3b82f6' : tier === 'Low' ? '#10b981' : '#64748b';

  return (
    <div className={`p-4 rounded-xl border mb-4 ${
      theme === 'dark' ? 'bg-slate-950 border-slate-800' : 'bg-slate-50 border-slate-200'
    }`}>
      <div className="flex items-center justify-between mb-2">
        <span className={`text-xs font-semibold ${theme === 'dark' ? 'text-slate-200' : 'text-slate-800'}`}>
          Risk Score History
        </span>
        <span className={`text-[10px] ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
          Rule triage index per completed report (not a probability)
        </span>
      </div>
      <div className="h-44 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={points} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
            <CartesianGrid strokeDasharray="3 3" stroke={theme === 'dark' ? '#1e293b' : '#e2e8f0'} />
            <XAxis dataKey="date" stroke={theme === 'dark' ? '#64748b' : '#94a3b8'} tick={{ fontSize: 10 }} />
            <YAxis domain={[0, 100]} stroke={theme === 'dark' ? '#64748b' : '#94a3b8'} tick={{ fontSize: 10 }} />
            <Tooltip contentStyle={{
              backgroundColor: theme === 'dark' ? '#0f172a' : '#ffffff',
              borderColor: theme === 'dark' ? '#334155' : '#cbd5e1',
              color: theme === 'dark' ? '#ffffff' : '#000000'
            }} formatter={(value: any, _name: any, entry: any) => [`${value ?? '—'} / 100 (not a probability) · ${entry?.payload?.risk_tier ?? ''}`, 'Rule index']} />
            <ReferenceLine y={76} stroke="#e11d48" strokeDasharray="4 4" label={{ value: 'Critical', fontSize: 9, fill: '#e11d48', position: 'insideTopRight' }} />
            <Line type="monotone" dataKey="triage_index" stroke="#06b6d4" strokeWidth={2}
              dot={(props: any) => {
                const { cx, cy, payload, index } = props;
                return <circle key={index} cx={cx} cy={cy} r={4} fill={tierColor(payload?.risk_tier)} stroke="none" />;
              }} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

