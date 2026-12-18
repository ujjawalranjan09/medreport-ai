import React from 'react';
import {
  Activity, ShieldCheck, FileText, AlertTriangle, CheckCircle,
  UploadCloud, TrendingUp, Cpu, Lock, User, LogOut, Download, RefreshCw, Sparkles,
  Sun, Moon, UserPlus, Eye, LayoutDashboard
} from 'lucide-react';
import { apiFetch } from '../api/client';

export default function AuditDashboard(props: any) {
  const {
  theme, auditVerify,
} = props;
  return (
    <div className="mr-panel space-y-6">
      <RegulatoryMatrix theme={theme} />
      <DriftSummaryPanel theme={theme} />
    <div className={`p-6 rounded-xl border space-y-4 shadow-sm ${
      theme === 'dark' ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200'
    }`}>
      <div className="flex items-center justify-between">
        <div>
          <h3 className={`font-semibold text-base flex items-center gap-2 ${
            theme === 'dark' ? 'text-slate-200' : 'text-slate-800'
          }`}>
            <Lock className="w-5 h-5 text-amber-500" />
            Cryptographic SHA-256 Hash Chain Integrity Verification
          </h3>
          <p className={`text-xs ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
            Append-only tamper-proof audit trail compliant with DPDP Act 2023. Every operation is cryptographically linked via <code>record_hash = SHA256(prev_hash || payload)</code>.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <span className={`px-3 py-1 rounded-full text-xs font-bold ${
            auditVerify?.is_valid ? 'bg-emerald-950 text-emerald-400 border border-emerald-800' : 'bg-rose-950 text-rose-400 border border-rose-800'
          }`}>
            {auditVerify?.is_valid ? '✓ HASH CHAIN VERIFIED INTACT' : 'TAMPER DETECTED'}
          </span>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2">
        <div className={`p-3 rounded-lg border ${
          theme === 'dark' ? 'bg-slate-950 border-slate-800' : 'bg-slate-50 border-slate-200'
        }`}>
          <div className={`text-[10px] uppercase ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>Total Sealed Records</div>
          <div className={`text-xl font-bold ${theme === 'dark' ? 'text-slate-200' : 'text-slate-800'}`}>{auditVerify?.total_records ?? 0}</div>
        </div>
        <div className={`p-3 rounded-lg border md:col-span-2 ${
          theme === 'dark' ? 'bg-slate-950 border-slate-800' : 'bg-slate-50 border-slate-200'
        }`}>
          <div className={`text-[10px] uppercase ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>Current Tip Hash (SHA-256)</div>
          <div className="text-xs font-mono text-cyan-500 truncate">{auditVerify?.latest_hash || '--'}</div>
        </div>
      </div>
    </div>
  </div>
  );
}


function RegulatoryMatrix({ theme }: { theme: string }) {
  const [data, setData] = React.useState<any>(null);
  React.useEffect(() => {
    (async () => { try { setData(await apiFetch('/api/v1/ml/regulatory-status')); } catch { setData(null); } })();
  }, []);
  if (!data) return null;
  return (
    <div className={`p-6 rounded-xl border space-y-3 shadow-sm ${theme === 'dark' ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200'}`}>
      <h3 className={`font-semibold text-base flex items-center gap-2 ${theme === 'dark' ? 'text-slate-200' : 'text-slate-800'}`}>
        <ShieldCheck className="w-5 h-5 text-amber-500" /> CDSCO Regulatory Matrix (MDR 2017)
      </h3>
      <p className="text-[11px] text-slate-400">{data.intended_use}</p>
      <div className="flex flex-wrap gap-1.5">
        {(data.components || []).map((c: any) => (
          <span key={c.component} className={`px-2 py-0.5 rounded-full border text-[10px] ${theme === 'dark' ? 'border-slate-700 bg-slate-950 text-slate-300' : 'border-slate-300 bg-slate-50 text-slate-700'}`}>
            {c.component}: {c.classification} · {c.mode}
          </span>
        ))}
      </div>
    </div>
  );
}

function DriftSummaryPanel({ theme }: { theme: string }) {
  const [data, setData] = React.useState<any>(null);
  React.useEffect(() => {
    (async () => { try { setData(await apiFetch('/api/v1/ml/drift-summary')); } catch { setData(null); } })();
  }, []);
  if (!data) return null;
  return (
    <div className={`p-6 rounded-xl border space-y-2 shadow-sm ${theme === 'dark' ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200'}`}>
      <h3 className={`font-semibold text-base flex items-center gap-2 ${theme === 'dark' ? 'text-slate-200' : 'text-slate-800'}`}>
        <Activity className="w-5 h-5 text-cyan-500" /> Drift Summary (PSI)
      </h3>
      <div className={`text-xs ${theme === 'dark' ? 'text-slate-300' : 'text-slate-700'}`}>
        Assessments: {data.assessment_count ?? 0} · Abstention {(data.abstention_rate ?? 0).toFixed?.(3) ?? data.abstention_rate} · Overrides {data.override_count ?? 0} ({(data.override_rate ?? 0).toFixed?.(3) ?? data.override_rate})
      </div>
      <div className="flex flex-wrap gap-1.5">
        {Object.entries(data.analytes || {}).map(([k, v]: any) => (
          <span key={k} className="px-2 py-0.5 rounded-full border text-[10px] border-slate-600 text-slate-300">
            {k}: {v.level}{v.psi !== undefined ? ` PSI ${v.psi}` : ''}
          </span>
        ))}
      </div>
    </div>
  );
}
