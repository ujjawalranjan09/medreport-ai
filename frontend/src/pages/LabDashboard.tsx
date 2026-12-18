import React from 'react';
import {
  Activity, ShieldCheck, FileText, AlertTriangle, CheckCircle,
  UploadCloud, TrendingUp, Cpu, Lock, User, LogOut, Download, RefreshCw, Sparkles,
  Sun, Moon, UserPlus, Eye, LayoutDashboard
} from 'lucide-react';
import { apiFetch } from '../api/client';

export default function LabDashboard(props: any) {
  const [qcReportId, setQcReportId] = React.useState<string | null>(null);
  const {
  theme, reports, patients, loading, uploadPatientId, setUploadPatientId, uploadFile, setUploadFile,
  handleUpload, onQCFinalized, setShowAddPatientModal,
} = props;
  return (
  <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
    <div className={`p-6 rounded-xl border space-y-4 shadow-sm ${
      theme === 'dark' ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200'
    }`}>
      <h3 className={`font-semibold text-base flex items-center gap-2 ${
        theme === 'dark' ? 'text-slate-200' : 'text-slate-800'
      }`}>
        <UploadCloud className="w-5 h-5 text-indigo-500" />
        Upload Laboratory Report (JPG, PNG, PDF, Scanned)
      </h3>
      <p className={`text-xs ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
        Supports PDF, Images (JPG, PNG, TIFF, WEBP, Scanned documents up to 50MB). Encrypted with AES-256 before disk persistence with DPDP consent compliance.
      </p>

      {/* End-to-End Workflow Pipeline Indicator */}
      <div className={`p-3 rounded-lg border text-xs space-y-1.5 ${
        theme === 'dark' ? 'bg-slate-950/70 border-indigo-900/50' : 'bg-indigo-50/70 border-indigo-200'
      }`}>
        <div className="font-bold text-[11px] text-indigo-400 uppercase tracking-wider flex items-center gap-1.5">
          <Sparkles className="w-3.5 h-3.5 text-purple-400" /> End-to-End Intelligent Clinical Pipeline
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-4 gap-2 text-[10px] pt-1">
          <div className={`p-1.5 rounded border ${theme === 'dark' ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200'}`}>
            <strong className="text-cyan-400">1. Upload File</strong>
            <p className="text-slate-400">JPG, PNG, PDF or Scanned</p>
          </div>
          <div className={`p-1.5 rounded border ${theme === 'dark' ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200'}`}>
            <strong className="text-purple-400">2. Gemini 2.5 Flash</strong>
            <p className="text-slate-400">Multimodal Lab Extraction</p>
          </div>
          <div className={`p-1.5 rounded border ${theme === 'dark' ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200'}`}>
            <strong className="text-emerald-400">3. DengueNet v5</strong>
            <p className="text-slate-400">Calibrated Penta-Ensemble</p>
          </div>
          <div className={`p-1.5 rounded border ${theme === 'dark' ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200'}`}>
            <strong className="text-amber-400">4. Live Prediction</strong>
            <p className="text-slate-400">WHO Grade, Ratios & Alerts</p>
          </div>
        </div>
      </div>

      <form onSubmit={handleUpload} className="space-y-4">
        <div>
          <div className="flex items-center justify-between mb-1">
            <label className={`block text-xs font-medium ${theme === 'dark' ? 'text-slate-300' : 'text-slate-700'}`}>
              Select Patient
            </label>
            <button 
              type="button"
              onClick={() => setShowAddPatientModal(true)}
              className="text-xs text-indigo-400 hover:text-indigo-300 font-semibold flex items-center gap-1 transition">
              <UserPlus className="w-3.5 h-3.5" /> + Register New Patient
            </button>
          </div>
          <select 
            value={uploadPatientId} 
            onChange={(e) => setUploadPatientId(e.target.value)}
            className={`mr-field text-xs focus:border-indigo-500 ${
              theme === 'dark' 
                ? 'bg-slate-950 border-slate-800 text-slate-200' 
                : 'bg-slate-50 border-slate-300 text-slate-800'
            }`}>
            {patients.map(p => (
              <option key={p.patient_id} value={p.patient_id}>
                {p.full_name} ({p.hospital_mrn}) - ABHA: {p.abha_token}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className={`block text-xs font-medium mb-1 ${theme === 'dark' ? 'text-slate-300' : 'text-slate-700'}`}>
            OCR Language Configuration
          </label>
          <input 
            type="text" 
            readOnly 
            value="eng+hin (Bilingual Hindi + English Tesseract 5.4)" 
            className={`w-full border rounded-lg p-2.5 text-xs ${
              theme === 'dark' 
                ? 'bg-slate-950 border-slate-800 text-slate-400' 
                : 'bg-slate-100 border-slate-300 text-slate-600'
            }`}
          />
        </div>

        <div>
          <label className={`block text-xs font-medium mb-1 ${theme === 'dark' ? 'text-slate-300' : 'text-slate-700'}`}>
            Choose Medical Report (Any Format)
          </label>
          <input 
            type="file" 
            accept="*/*"
            onChange={(e) => setUploadFile(e.target.files ? e.target.files[0] : null)}
            className={`w-full border rounded-lg p-2 text-xs file:mr-4 file:py-1.5 file:px-3 file:rounded file:border-0 file:text-xs file:font-semibold file:bg-indigo-600 file:text-white hover:file:bg-indigo-500 ${
              theme === 'dark' 
                ? 'bg-slate-950 border-slate-800 text-slate-400' 
                : 'bg-slate-50 border-slate-300 text-slate-700'
            }`}
          />
          <p className={`text-[10px] mt-1 ${theme === 'dark' ? 'text-slate-500' : 'text-slate-400'}`}>
            Accepts PDF, PNG, JPG, DOCX, XLSX, CSV, TXT, etc.
          </p>
        </div>

        <button 
          type="submit" 
          disabled={loading}
          className="w-full py-2.5 bg-indigo-600 hover:bg-indigo-500 text-white rounded-lg text-xs font-semibold flex items-center justify-center gap-2 transition disabled:opacity-50 shadow">
          <UploadCloud className="w-4 h-4" />
          {loading ? 'Processing Async Pipeline...' : 'Upload & Run Pipeline'}
        </button>
      </form>
    </div>

    {/* Quality Control & Latency Benchmarks (FR-9, FR-31) */}
    <div className={`p-6 rounded-xl border space-y-4 shadow-sm ${
      theme === 'dark' ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200'
    }`}>
      <h3 className={`font-semibold text-base flex items-center gap-2 ${
        theme === 'dark' ? 'text-slate-200' : 'text-slate-800'
      }`}>
        <ShieldCheck className="w-5 h-5 text-emerald-500" />
        OCR Quality Control & Latency SLAs
      </h3>
      <p className={`text-xs ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
        Reports with OCR confidence below 75% are automatically held in the QC queue for manual review. Target end-to-end latency: &lt; 15 seconds p95.
      </p>

      <div className="space-y-3">
        {reports.map(r => (
          <div key={r.report_id} className={`p-3 rounded-lg border flex items-center justify-between text-xs ${
            theme === 'dark' ? 'bg-slate-950 border-slate-800' : 'bg-slate-50 border-slate-200'
          }`}>
            <div>
              <div className={`font-medium ${theme === 'dark' ? 'text-slate-200' : 'text-slate-800'}`}>{r.original_filename}</div>
              <div className={`text-[11px] ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>{r.patient_name}</div>
            </div>
            <div className="text-right">
              <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                r.qc_flagged ? 'bg-amber-950 text-amber-400' : 'bg-emerald-950 text-emerald-400'
              }`}>
                {r.qc_flagged ? 'QC Flagged' : 'Passed OCR QC'}
                {r.qc_flagged && (
                  <button onClick={() => setQcReportId(qcReportId === r.report_id ? null : r.report_id)}
                    className="ml-2 px-2 py-0.5 rounded bg-indigo-600 text-white text-[10px] font-bold">QC Review</button>
                )}
                {qcReportId === r.report_id && <QCEditor reportId={r.report_id} theme={theme} onDone={() => onQCFinalized?.()} />}

              </span>
              <div className={`text-[10px] mt-1 ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>{r.status}</div>
            </div>
          </div>
        ))}
      </div>
    </div>
  </div>
  );
}


function QCEditor({ reportId, theme, onDone }: { reportId: string; theme: string; onDone?: () => void }) {
  const [rows, setRows] = React.useState<any[]>([]);
  const [loaded, setLoaded] = React.useState(false);
  const [busy, setBusy] = React.useState(false);
  const [msg, setMsg] = React.useState('');
  React.useEffect(() => {
    (async () => {
      try {
        const { getReport } = await import('../api/reports');
        const r: any = await getReport(reportId);
        const ents = (r.entities || []).filter((e: any) => e.confidence == null || e.confidence < 75 || e.qc_verified === false);
        setRows(ents.map((e: any) => ({ ...e, edit_value: String(e.numeric_value ?? e.raw_value ?? '') })));
      } catch { setRows([]); }
      setLoaded(true);
    })();
  }, [reportId]);
  const save = async () => {
    setBusy(true);
    try {
      const { patchQCEntities } = await import('../api/reports');
      const edits = rows.map((r: any) => ({
        entity_id: r.entity_id, parameter_name: r.parameter_name,
        numeric_value: Number(r.edit_value), unit: r.unit,
      }));
      const res: any = await patchQCEntities(reportId, edits);
      setMsg(`Saved. Status: ${res.status}${res.rescored ? ' · re-scored' : ''}`); onDone?.();
    } catch (e: any) { setMsg(`Failed: ${e?.message || e}`); }
    finally { setBusy(false); }
  };
  if (!loaded) return null;
  if (!rows.length) return null;
  return (
    <div className={`mt-3 p-3 rounded-lg border space-y-2 ${theme === 'dark' ? 'border-indigo-800 bg-indigo-950/40' : 'border-indigo-200 bg-indigo-50'}`}>
      <div className="text-[11px] font-semibold text-indigo-400">OCR QC — verify/correct flagged cells (auto re-scores)</div>
      {rows.map((r: any, i: number) => (
        <div key={r.entity_id} className="flex items-center gap-2 text-xs">
          <span className="w-36 truncate">{r.parameter_name}</span>
          <span className="text-slate-400 w-16">conf {r.confidence ?? '—'}</span>
          <input value={r.edit_value} onChange={(e) => setRows(rows.map((x: any, j: number) => j === i ? { ...x, edit_value: e.target.value } : x))}
            className="px-2 py-1 rounded border border-slate-600 bg-transparent w-28" />
          <span>{r.unit || ''}</span>
          {r.qc_verified && <span className="text-emerald-400">verified</span>}
        </div>
      ))}
      <button onClick={save} disabled={busy} className="mr-btn text-xs px-3 py-1.5 disabled:opacity-50">{busy ? 'Saving…' : 'Verify & Re-score'}</button>
      {msg && <span className="text-[11px] text-slate-300 ml-2">{msg}</span>}
    </div>
  );
}
