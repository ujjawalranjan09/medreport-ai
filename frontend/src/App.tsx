import React, { useState, useEffect } from 'react';
import { 
  Activity, ShieldCheck, FileText, AlertTriangle, CheckCircle, 
  UploadCloud, TrendingUp, Cpu, Lock, User, LogOut, Download, RefreshCw, Sparkles,
  Sun, Moon, UserPlus, Eye
} from 'lucide-react';
import { 
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, 
  LineChart, Line, CartesianGrid, ReferenceLine, Cell 
} from 'recharts';

function DengueNetV5Card({ dengueData, theme }: { dengueData: any, theme: string }) {
  if (!dengueData) return null;

  const d = dengueData.dengue || dengueData;
  const grade = d.predicted_grade ?? dengueData.predicted_grade ?? 0;
  const severityLabel = d.severity_label || dengueData.severity_label || "No Dengue Detected";
  const confidence = d.confidence ?? dengueData.confidence ?? 0;
  const activeExpert = d.active_expert || dengueData.active_expert || "Expert B (Rapid CBC Triage)";
  const panicAlerts = d.panic_alerts || dengueData.panic_alerts || [];
  const ratios = d.clinical_ratios || dengueData.clinical_ratios || {};
  const shapList = d.shap_explanations || dengueData.shap_explanations || [];
  const classProbs = d.class_probabilities || {};

  const gradeConfigs: Record<number, { bg: string, text: string, border: string, badge: string, label: string }> = {
    0: { 
      bg: theme === 'dark' ? 'bg-emerald-950/40' : 'bg-emerald-50', 
      text: 'text-emerald-500', 
      border: 'border-emerald-500/40', 
      badge: 'bg-emerald-600 text-white',
      label: 'WHO Grade 0: Negative / No Dengue' 
    },
    1: { 
      bg: theme === 'dark' ? 'bg-blue-950/40' : 'bg-blue-50', 
      text: 'text-blue-500', 
      border: 'border-blue-500/40', 
      badge: 'bg-blue-600 text-white',
      label: 'WHO Grade 1: Dengue Without Warning Signs' 
    },
    2: { 
      bg: theme === 'dark' ? 'bg-amber-950/40' : 'bg-amber-50', 
      text: 'text-amber-500', 
      border: 'border-amber-500/40', 
      badge: 'bg-amber-600 text-white',
      label: 'WHO Grade 2: Dengue With Warning Signs' 
    },
    3: { 
      bg: theme === 'dark' ? 'bg-rose-950/50' : 'bg-rose-50', 
      text: 'text-rose-500', 
      border: 'border-rose-500/60', 
      badge: 'bg-rose-600 text-white',
      label: 'WHO Grade 3: Severe Dengue / Dengue Shock Syndrome (DSS)' 
    },
  };

  const currentGrade = gradeConfigs[grade] || gradeConfigs[0];

  return (
    <div className={`rounded-xl border p-5 space-y-4 shadow-sm transition ${
      theme === 'dark' 
        ? 'bg-gradient-to-br from-slate-900 via-slate-900 to-indigo-950/50 border-indigo-900/60' 
        : 'bg-gradient-to-br from-white via-indigo-50/30 to-purple-50/40 border-indigo-200'
    }`}>
      {/* Header with Model Badge & Active Expert Router */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b pb-3 border-slate-800/40">
        <div className="flex items-center gap-2.5">
          <div className="w-9 h-9 rounded-lg bg-indigo-600 flex items-center justify-center text-white font-black text-sm shadow-md">
            v5
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h4 className={`text-sm font-bold flex items-center gap-1.5 ${theme === 'dark' ? 'text-white' : 'text-slate-900'}`}>
                🦟 DengueNet v5
              </h4>
              <span className="text-[10px] px-2 py-0.5 rounded-full font-mono font-semibold bg-indigo-900/60 text-indigo-200 border border-indigo-700/60">
                Calibrated Dual-Expert Penta-Ensemble
              </span>
            </div>
            <p className={`text-[11px] ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
              XGBoost + LightGBM + CatBoost + Random Forest + Gradient Boosting | Platt Sigmoid Calibrated
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <span className={`text-xs px-2.5 py-1 rounded-lg font-mono font-medium border ${
            String(activeExpert).includes('Full') 
              ? 'bg-purple-950/50 border-purple-800 text-purple-300' 
              : 'bg-cyan-950/50 border-cyan-800 text-cyan-300'
          }`}>
            🎯 Active Router: {activeExpert}
          </span>
        </div>
      </div>

      {/* Panic Alerts Banner if any */}
      {panicAlerts.length > 0 && (
        <div className="space-y-2">
          {panicAlerts.map((msg: string, idx: number) => (
            <div key={idx} className="p-3 rounded-lg bg-rose-600 text-white flex items-center gap-2 text-xs font-bold animate-pulse shadow-md">
              <AlertTriangle className="w-4 h-4 flex-shrink-0" />
              <span>{msg}</span>
            </div>
          ))}
        </div>
      )}

      {/* WHO Grade & Prediction Banner */}
      <div className={`p-4 rounded-xl border ${currentGrade.bg} ${currentGrade.border}`}>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="text-[10px] uppercase font-bold tracking-wider text-slate-400 mb-1">
              Predicted Clinical Status & WHO Classification
            </div>
            <div className={`text-lg font-black ${currentGrade.text}`}>
              {currentGrade.label}
            </div>
            <div className={`text-xs mt-0.5 ${theme === 'dark' ? 'text-slate-300' : 'text-slate-700'}`}>
              Clinical Assessment: <strong>{severityLabel}</strong>
            </div>
          </div>

          <div className="text-right">
            <div className="text-[10px] uppercase font-bold tracking-wider text-slate-400 mb-1">
              Calibrated Confidence (Platt Sigmoid)
            </div>
            <div className={`text-2xl font-black ${currentGrade.text}`}>
              {confidence}%
            </div>
            <div className="w-32 bg-slate-800 rounded-full h-2 mt-1 overflow-hidden ml-auto">
              <div 
                className={`h-2 rounded-full ${grade >= 2 ? 'bg-rose-500' : grade === 1 ? 'bg-amber-500' : 'bg-emerald-500'}`}
                style={{ width: `${Math.min(100, Math.max(5, Number(confidence)))}%` }}
              />
            </div>
          </div>
        </div>
      </div>

      {/* Clinical Ratios Interaction Grid (7 WHO Ratios) */}
      <div>
        <div className={`text-xs font-bold uppercase tracking-wider mb-2 flex items-center gap-1.5 ${theme === 'dark' ? 'text-indigo-300' : 'text-indigo-800'}`}>
          <Activity className="w-3.5 h-3.5 text-indigo-500" />
          Clinical Interaction Biomarker Ratios (WHO Guideline Formulations)
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-7 gap-2">
          {[
            { key: 'PLI', label: 'PLI', name: 'Platelet-Lymphocyte', val: ratios.PLI, norm: '< 150', alert: ratios.PLI && ratios.PLI < 80 },
            { key: 'NLR', label: 'NLR', name: 'Neutrophil-Lymphocyte', val: ratios.NLR, norm: '1.0 - 3.0', alert: ratios.NLR && (ratios.NLR > 4.5 || ratios.NLR < 0.8) },
            { key: 'TLP', label: 'TLP', name: 'Total Leukocyte / PLT', val: ratios.TLP, norm: '< 0.05', alert: ratios.TLP && ratios.TLP > 0.08 },
            { key: 'SII', label: 'SII', name: 'Immune-Inflammation', val: ratios.SII, norm: '200 - 800', alert: ratios.SII && (ratios.SII < 150 || ratios.SII > 1200) },
            { key: 'De_Ritis_Ratio', label: 'De Ritis', name: 'AST / ALT (SGOT/SGPT)', val: ratios.De_Ritis_Ratio, norm: '< 1.0', alert: ratios.De_Ritis_Ratio && ratios.De_Ritis_Ratio > 1.8 },
            { key: 'PCT', label: 'PCT', name: 'Plateletcrit (%)', val: ratios.PCT, norm: '0.15 - 0.40', alert: ratios.PCT && ratios.PCT < 0.10 },
            { key: 'LHI', label: 'LHI', name: 'Leukocyte-HCT Index', val: ratios.LHI, norm: '4.0 - 10.0', alert: ratios.LHI && ratios.LHI > 12.0 },
          ].map((item) => (
            <div key={item.key} className={`p-2.5 rounded-lg border text-center transition ${
              item.alert 
                ? theme === 'dark' ? 'bg-rose-950/40 border-rose-800 text-rose-300' : 'bg-rose-50 border-rose-300 text-rose-900'
                : theme === 'dark' ? 'bg-slate-950 border-slate-800 text-slate-300' : 'bg-white border-slate-200 text-slate-700'
            }`}>
              <div className="text-[10px] font-bold text-slate-400">{item.label}</div>
              <div className={`text-sm font-extrabold my-0.5 ${item.alert ? 'text-rose-500' : 'text-indigo-400'}`}>
                {item.val !== undefined && item.val !== null ? item.val : '--'}
              </div>
              <div className="text-[9px] text-slate-500 truncate" title={item.name}>{item.name}</div>
              <div className="text-[8px] text-slate-400 mt-0.5">Ref: {item.norm}</div>
            </div>
          ))}
        </div>
      </div>

      {/* SHAP Drivers & Class Probabilities Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-1">
        {/* SHAP Driver Features */}
        <div className={`p-3 rounded-lg border ${theme === 'dark' ? 'bg-slate-950 border-slate-800' : 'bg-white border-slate-200'}`}>
          <div className="text-xs font-semibold mb-2 flex items-center justify-between">
            <span className={theme === 'dark' ? 'text-slate-300' : 'text-slate-700'}>
              Top Biomarker Drivers (TreeExplainer)
            </span>
            <span className="text-[10px] text-slate-500">Margin contribution</span>
          </div>
          {shapList.length > 0 ? (
            <div className="space-y-1.5">
              {shapList.slice(0, 5).map((s: any, idx: number) => {
                const isRisk = s.direction === 'increases_risk' || s.shap_value > 0;
                return (
                  <div key={idx} className="flex items-center justify-between text-xs">
                    <span className={`truncate max-w-[150px] ${theme === 'dark' ? 'text-slate-300' : 'text-slate-700'}`}>
                      {s.feature} <span className="text-[10px] text-slate-500">({s.value})</span>
                    </span>
                    <span className={`font-mono text-[11px] font-bold ${isRisk ? 'text-rose-500' : 'text-emerald-500'}`}>
                      {isRisk ? '+' : ''}{s.shap_value} ({isRisk ? 'Risk ↑' : 'Protective ↓'})
                    </span>
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="text-[11px] text-slate-500 italic py-2">
              Biomarker vector processed via calibrated rapid triage pipeline.
            </div>
          )}
        </div>

        {/* Probability Breakdown */}
        <div className={`p-3 rounded-lg border ${theme === 'dark' ? 'bg-slate-950 border-slate-800' : 'bg-white border-slate-200'}`}>
          <div className="text-xs font-semibold mb-2 flex items-center justify-between">
            <span className={theme === 'dark' ? 'text-slate-300' : 'text-slate-700'}>
              Ensemble Class Probability Distribution
            </span>
            <span className="text-[10px] text-slate-500">Penta-Ensemble</span>
          </div>
          <div className="space-y-2 text-xs">
            {Object.keys(classProbs).length > 0 ? (
              Object.entries(classProbs).map(([k, prob]: [string, any]) => (
                <div key={k}>
                  <div className="flex justify-between text-[11px] mb-0.5">
                    <span className={theme === 'dark' ? 'text-slate-300' : 'text-slate-700'}>{k}</span>
                    <span className="font-mono font-bold text-indigo-400">{prob}%</span>
                  </div>
                  <div className="w-full bg-slate-800 rounded-full h-1.5 overflow-hidden">
                    <div 
                      className="bg-indigo-500 h-1.5 rounded-full"
                      style={{ width: `${Math.min(100, Math.max(0, Number(prob)))}%` }}
                    />
                  </div>
                </div>
              ))
            ) : (
              <div className="text-[11px] text-slate-500 italic py-2">
                Active Probability: {confidence}% for {severityLabel}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

function MalariaNetV2Card({ malariaData, theme }: { malariaData: any, theme: string }) {
  if (!malariaData) return null;

  const m = malariaData.malaria || malariaData;
  if (!m || m.error) return null;

  const grade = m.predicted_grade ?? 0;
  const confidence = m.confidence ?? 0;
  const detectionProbability = m.detection_probability ?? 0;
  const severityLabel = m.severity_label || 'No Malaria';
  const flags: string[] = m.who_severe_criteria_met || [];
  const clinicalFlags: string[] = m.clinical_flags || [];
  const shapList: any[] = m.shap_explanations || [];
  const classProbs: Record<string, number> = m.class_probabilities || {};
  const modelInfo = m.model_info || {};
  const screeningState: string =
    m.screening_state || (m.screening_equivocal ? 'equivocal' : 'negative');
  const completeness = m.input_completeness || {};
  const missingFeatures: string[] = completeness.missing || [];
  const externalSummary: Record<string, any> = modelInfo.external_validation_summary || {};

  const gradeConfigs: Record<number, { bg: string, text: string, border: string, badge: string, label: string }> = {
    0: {
      bg: theme === 'dark' ? 'bg-emerald-950/40' : 'bg-emerald-50',
      text: 'text-emerald-500',
      border: 'border-emerald-500/40',
      badge: 'bg-emerald-600 text-white',
      label: 'Grade 0: No Malaria Detected',
    },
    1: {
      bg: theme === 'dark' ? 'bg-blue-950/40' : 'bg-blue-50',
      text: 'text-blue-500',
      border: 'border-blue-500/40',
      badge: 'bg-blue-600 text-white',
      label: 'Grade 1: Uncomplicated Malaria',
    },
    2: {
      bg: theme === 'dark' ? 'bg-amber-950/40' : 'bg-amber-50',
      text: 'text-amber-500',
      border: 'border-amber-500/40',
      badge: 'bg-amber-600 text-white',
      label: 'Grade 2: Malaria With Warning Signs',
    },
    3: {
      bg: theme === 'dark' ? 'bg-rose-950/50' : 'bg-rose-50',
      text: 'text-rose-500',
      border: 'border-rose-500/60',
      badge: 'bg-rose-600 text-white',
      label: 'Grade 3: Severe Malaria',
    },
  };

  const currentGrade = gradeConfigs[grade] || gradeConfigs[0];

  return (
    <div className={`rounded-xl border p-5 space-y-4 shadow-sm transition ${
      theme === 'dark'
        ? 'bg-gradient-to-br from-slate-900 via-slate-900 to-emerald-950/40 border-emerald-900/60'
        : 'bg-gradient-to-br from-white via-emerald-50/30 to-teal-50/40 border-emerald-200'
    }`}>
      <div className="flex flex-wrap items-center justify-between gap-3 border-b pb-3 border-slate-800/40">
        <div className="flex items-center gap-2.5">
          <div className="w-9 h-9 rounded-lg bg-emerald-600 flex items-center justify-center text-white font-black text-[11px] shadow-md">
            v2.2
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h4 className={`text-sm font-bold flex items-center gap-1.5 ${theme === 'dark' ? 'text-white' : 'text-slate-900'}`}>
                🦠 MalariaNet v2.2
              </h4>
              <span className="text-[10px] px-2 py-0.5 rounded-full font-mono font-semibold bg-emerald-900/60 text-emerald-200 border border-emerald-700/60">
                Multi-Cohort Dual-Stage Ensemble
              </span>
            </div>
            <p className={`text-[11px] ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
              CBC detection + severity staging | Logistic + ExtraTrees + XGBoost
            </p>
          </div>
        </div>
        <span className={`text-[10px] px-2 py-1 rounded-lg font-mono border ${
          theme === 'dark' ? 'bg-slate-800 border-slate-700 text-slate-300' : 'bg-slate-100 border-slate-200 text-slate-600'
        }`}>
          {modelInfo.n_detection_samples ? `${modelInfo.n_detection_samples.toLocaleString()} train / 4 external cohorts` : 'Real multi-cohort training'}
        </span>
      </div>

      <div className={`p-4 rounded-xl border ${currentGrade.bg} ${currentGrade.border}`}>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="text-[10px] uppercase font-bold tracking-wider text-slate-400 mb-1">
              Malaria Detection & WHO Severity Staging
            </div>
            <div className={`text-lg font-black ${currentGrade.text}`}>{currentGrade.label}</div>
            <div className={`text-xs mt-0.5 ${theme === 'dark' ? 'text-slate-300' : 'text-slate-700'}`}>
              Clinical assessment: <strong>{severityLabel}</strong>
            </div>
          </div>
          <div className="flex gap-5 text-right">
            <div>
              <div className="text-[10px] uppercase font-bold tracking-wider text-slate-400 mb-1">Confidence</div>
              <div className={`text-2xl font-black ${currentGrade.text}`}>{confidence}%</div>
            </div>
            <div>
              <div className="text-[10px] uppercase font-bold tracking-wider text-slate-400 mb-1">Malaria Prob.</div>
              <div className={`text-2xl font-black ${currentGrade.text}`}>{detectionProbability}%</div>
            </div>
          </div>
        </div>
      </div>

      {screeningState === 'equivocal' && (
        <div className={`rounded-lg border px-3 py-2 text-[11px] flex items-start gap-2 ${
          theme === 'dark'
            ? 'bg-amber-950/40 border-amber-800/70 text-amber-200'
            : 'bg-amber-50 border-amber-300 text-amber-900'
        }`}>
          <AlertTriangle className="w-3.5 h-3.5 flex-shrink-0 mt-0.5" />
          <span>
            <strong>Equivocal malaria screen</strong> ({detectionProbability}%): not called positive, but not
            a confident negative either. Confirm with RDT or microscopy before ruling out malaria.
          </span>
        </div>
      )}

      {missingFeatures.length > 0 && (
        <div className={`rounded-lg border px-3 py-2 text-[11px] ${
          m.reduced_cbc
            ? theme === 'dark' ? 'bg-slate-800/70 border-slate-600 text-slate-200' : 'bg-slate-100 border-slate-300 text-slate-700'
            : theme === 'dark' ? 'bg-slate-900/50 border-slate-800 text-slate-400' : 'bg-slate-50 border-slate-200 text-slate-500'
        }`}>
          {m.reduced_cbc ? 'Reduced-CBC mode: ' : 'Partial CBC: '}
          missing {missingFeatures.join(', ')}. Those values were not measured and are filled with reference
          values; detection is less reliable.
        </div>
      )}

      {(flags.length > 0 || clinicalFlags.length > 0) && (
        <div className="space-y-1.5">
          {[...clinicalFlags, ...flags].slice(0, 5).map((flag, idx) => (
            <div key={idx} className={`text-[11px] px-2.5 py-1.5 rounded-lg border flex items-start gap-1.5 ${
              theme === 'dark' ? 'bg-rose-950/30 border-rose-900/60 text-rose-200' : 'bg-rose-50 border-rose-200 text-rose-800'
            }`}>
              <AlertTriangle className="w-3.5 h-3.5 flex-shrink-0 mt-0.5" />
              <span>{flag}</span>
            </div>
          ))}
        </div>
      )}

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
        {Object.entries(classProbs).map(([label, value]) => (
          <div key={label} className={`p-2.5 rounded-lg border ${
            theme === 'dark' ? 'bg-slate-950/70 border-slate-800' : 'bg-white border-slate-200'
          }`}>
            <div className={`text-[10px] mb-1 leading-tight ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>{label}</div>
            <div className={`text-sm font-bold ${theme === 'dark' ? 'text-slate-200' : 'text-slate-800'}`}>{value}%</div>
          </div>
        ))}
      </div>

      {shapList.length > 0 && (
        <div>
          <div className={`text-[10px] uppercase font-bold tracking-wider mb-2 flex items-center gap-1.5 ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
            <Activity className="w-3 h-3 text-emerald-500" /> Top SHAP Contributions ({shapList[0]?.stage || 'model'})
          </div>
          <div className="space-y-1.5">
            {shapList.slice(0, 4).map((item: any, idx: number) => (
              <div key={idx} className="flex items-center gap-2 text-[11px]">
                <span className={`w-32 truncate ${theme === 'dark' ? 'text-slate-300' : 'text-slate-700'}`}>{item.feature}</span>
                <div className={`flex-1 h-1.5 rounded-full overflow-hidden ${theme === 'dark' ? 'bg-slate-800' : 'bg-slate-200'}`}>
                  <div
                    className={`h-full rounded-full ${item.shap_value >= 0 ? 'bg-rose-500' : 'bg-emerald-500'}`}
                    style={{ width: `${Math.min(100, Math.abs(item.shap_value) * 4)}%` }}
                  />
                </div>
                <span className={`w-14 text-right font-mono ${item.shap_value >= 0 ? 'text-rose-400' : 'text-emerald-400'}`}>
                  {item.shap_value > 0 ? '+' : ''}{item.shap_value}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {Object.keys(externalSummary).length > 0 && (
        <div>
          <div className={`text-[10px] uppercase font-bold tracking-wider mb-1.5 ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
            External validation — held-out cohorts
          </div>
          <div className="flex flex-wrap gap-1.5">
            {Object.entries(externalSummary).map(([name, s]: any) => (
              <span
                key={name}
                className={`text-[10px] font-mono px-2 py-1 rounded border ${
                  theme === 'dark' ? 'bg-slate-950/60 border-slate-800 text-slate-300' : 'bg-white border-slate-200 text-slate-600'
                }`}
              >
                {name.replace(/_/g, ' ')}: AUC {s.roc_auc ?? 'n/a'} · Sens{' '}
                {s.sensitivity != null ? `${Math.round(s.sensitivity * 100)}%` : 'n/a'} · Spec{' '}
                {s.specificity != null ? `${Math.round(s.specificity * 100)}%` : 'n/a'}
              </span>
            ))}
          </div>
        </div>
      )}

      {m.species_context && (
        <div className={`text-[11px] px-2.5 py-1.5 rounded-lg ${
          theme === 'dark' ? 'bg-emerald-950/30 text-emerald-200' : 'bg-emerald-50 text-emerald-800'
        }`}>
          {m.species_context}
        </div>
      )}

      <p className={`text-[10px] italic ${theme === 'dark' ? 'text-slate-500' : 'text-slate-400'}`}>
        Research decision-support only. Confirm with microscopy or RDT; not a substitute for clinical judgement.
      </p>
    </div>
  );
}

export default function App() {
  const [currentUser, setCurrentUser] = useState<any>(null);
  const [activeTab, setActiveTab] = useState<'doctor' | 'lab' | 'patient' | 'audit'>('doctor');
  const [reports, setReports] = useState<any[]>([]);
  const [selectedReport, setSelectedReport] = useState<any>(null);
  const [patients, setPatients] = useState<any[]>([]);
  const [trends, setTrends] = useState<any>(null);
  const [auditVerify, setAuditVerify] = useState<any>(null);
  const [alerts, setAlerts] = useState<any[]>([]);
  const [loading, setLoading] = useState(false);
  const [signOffNote, setSignOffNote] = useState('');
  const [uploadPatientId, setUploadPatientId] = useState('');
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [analyzingGemini, setAnalyzingGemini] = useState(false);
  const [showLoginModal, setShowLoginModal] = useState(false);
  const [loginEmail, setLoginEmail] = useState('');
  const [loginPassword, setLoginPassword] = useState('');
  const [loginError, setLoginError] = useState('');
  const [showAddPatientModal, setShowAddPatientModal] = useState(false);
  const [newPatientName, setNewPatientName] = useState('');
  const [newPatientEmail, setNewPatientEmail] = useState('');
  const [newPatientDob, setNewPatientDob] = useState('1992');
  const [newPatientSex, setNewPatientSex] = useState('Male');
  const [newPatientMrn, setNewPatientMrn] = useState('');
  const [addingPatient, setAddingPatient] = useState(false);
  const [theme, setTheme] = useState<'dark' | 'light'>(() => {
    return (localStorage.getItem('theme') as 'dark' | 'light') || 'dark';
  });

  const toggleTheme = () => {
    const nextTheme = theme === 'dark' ? 'light' : 'dark';
    setTheme(nextTheme);
    localStorage.setItem('theme', nextTheme);
  };

  // Initialize session from token or restore default physician
  useEffect(() => {
    const savedUser = localStorage.getItem('user');
    const token = localStorage.getItem('token');
    if (token && savedUser) {
      try {
        const parsed = JSON.parse(savedUser);
        setCurrentUser(parsed);
        if (parsed.role === 'doctor') setActiveTab('doctor');
        else if (parsed.role === 'lab_staff') setActiveTab('lab');
        else setActiveTab('patient');
        loadAllData(token, parsed);
        return;
      } catch (e) {}
    }
    // Default initial session
    loginAs('doctor@medreport.ai', 'doctor123');
  }, []);

  const loginAs = async (email: string, password: string) => {
    try {
      setLoading(true);
      setLoginError('');
      const res = await fetch('/api/v1/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email, password })
      });
      if (res.ok) {
        const data = await res.json();
        localStorage.setItem('token', data.access_token);
        localStorage.setItem('user', JSON.stringify(data.user));
        setCurrentUser(data.user);
        setShowLoginModal(false);
        if (data.user.role === 'doctor') setActiveTab('doctor');
        else if (data.user.role === 'lab_staff') setActiveTab('lab');
        else setActiveTab('patient');
        loadAllData(data.access_token, data.user);
      } else {
        const err = await res.json();
        setLoginError(err.detail || 'Login failed. Please check credentials.');
      }
    } catch (e: any) {
      setLoginError(e.message || 'Network error during login.');
      console.error(e);
    } finally {
      setLoading(false);
    }
  };

  const handleLogout = () => {
    localStorage.removeItem('token');
    localStorage.removeItem('user');
    setCurrentUser(null);
    setReports([]);
    setSelectedReport(null);
    setShowLoginModal(true);
  };

  const getAuthHeaders = () => {
    const token = localStorage.getItem('token');
    return {
      'Authorization': `Bearer ${token}`
    };
  };

  const loadAllData = async (token?: string, userObj?: any) => {
    const user = userObj || currentUser;
    const headers = token ? { 'Authorization': `Bearer ${token}` } : getAuthHeaders();
    
    // Fetch reports
    try {
      const repRes = await fetch('/api/v1/reports', { headers });
      if (repRes.ok) {
        const reps = await repRes.json();
        setReports(reps);
        if (reps.length > 0 && !selectedReport) {
          fetchReportDetails(reps[0].report_id, headers);
        }
      }
    } catch (e) { console.error(e); }

    // Fetch alerts if doctor or lab
    try {
      const alRes = await fetch('/api/v1/clinical/alerts', { headers });
      if (alRes.ok) {
        const alData = await alRes.json();
        setAlerts(alData);
      }
    } catch (e) { console.error(e); }

    // Fetch patients
    try {
      const pRes = await fetch('/api/v1/clinical/patients', { headers });
      if (pRes.ok) {
        const pData = await pRes.json();
        setPatients(pData);
        if (pData.length > 0) {
          setUploadPatientId(pData[0].patient_id);
          fetchTrends(pData[0].patient_id, headers);
        }
      }
    } catch (e) { console.error(e); }

    // Fetch audit verify
    try {
      const auRes = await fetch('/api/v1/clinical/audit/verify', { headers });
      if (auRes.ok) {
        const auData = await auRes.json();
        setAuditVerify(auData);
      }
    } catch (e) { console.error(e); }
  };

  const fetchReportDetails = async (id: string, customHeaders?: any) => {
    const headers = customHeaders || getAuthHeaders();
    try {
      const res = await fetch(`/api/v1/reports/${id}`, { headers });
      if (res.ok) {
        const data = await res.json();
        setSelectedReport(data);
      }
    } catch (e) { console.error(e); }
  };

  const fetchTrends = async (patientId: string, customHeaders?: any) => {
    const headers = customHeaders || getAuthHeaders();
    try {
      const res = await fetch(`/api/v1/clinical/trends/${patientId}`, { headers });
      if (res.ok) {
        const data = await res.json();
        setTrends(data.biomarker_trends);
      }
    } catch (e) { console.error(e); }
  };

  const handleSignOff = async () => {
    if (!selectedReport) return;
    try {
      const res = await fetch(`/api/v1/reports/${selectedReport.report_id}/signoff`, {
        method: 'POST',
        headers: {
          ...getAuthHeaders(),
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({ clinician_notes: signOffNote || "Clinical review complete. Treatment verified." })
      });
      if (res.ok) {
        alert("Report signed off successfully!");
        fetchReportDetails(selectedReport.report_id);
      }
    } catch (e) { console.error(e); }
  };

  const handleGeminiAnalyze = async () => {
    if (!selectedReport) return;
    try {
      setAnalyzingGemini(true);
      const res = await fetch(`/api/v1/reports/${selectedReport.report_id}/analyze-gemini`, {
        method: 'POST',
        headers: getAuthHeaders()
      });
      if (res.ok) {
        await fetchReportDetails(selectedReport.report_id);
      } else {
        const err = await res.json();
        alert(`Gemini analysis failed: ${err.detail || 'Unknown error'}`);
      }
    } catch (e: any) {
      alert(`Error calling Gemini API: ${e.message}`);
    } finally {
      setAnalyzingGemini(false);
    }
  };

  const handleDownloadFHIR = async (reportId: string) => {
    try {
      const res = await fetch(`/api/v1/reports/${reportId}/fhir`, {
        headers: getAuthHeaders()
      });
      if (res.ok) {
        const bundle = await res.json();
        const blob = new Blob([JSON.stringify(bundle, null, 2)], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `FHIR_R4_DiagnosticReport_${reportId.substring(0,8)}.json`;
        a.click();
      }
    } catch (e) { console.error(e); }
  };

  const handleCreatePatient = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newPatientName || !newPatientEmail) {
      alert("Please provide patient name and email.");
      return;
    }
    try {
      setAddingPatient(true);
      const res = await fetch('/api/v1/clinical/patients', {
        method: 'POST',
        headers: {
          ...getAuthHeaders(),
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({
          full_name: newPatientName,
          email: newPatientEmail,
          dob_year: parseInt(newPatientDob) || 1990,
          sex: newPatientSex,
          hospital_mrn: newPatientMrn || undefined
        })
      });
      if (res.ok) {
        const created = await res.json();
        alert(`Patient ${created.full_name} registered successfully with MRN ${created.hospital_mrn}`);
        setShowAddPatientModal(false);
        setNewPatientName('');
        setNewPatientEmail('');
        setNewPatientMrn('');
        // Refresh patient list
        const pRes = await fetch('/api/v1/clinical/patients', { headers: getAuthHeaders() });
        if (pRes.ok) {
          const pData = await pRes.json();
          setPatients(pData);
          setUploadPatientId(created.patient_id);
        }
      } else {
        const err = await res.json();
        alert(`Error adding patient: ${err.detail || 'Failed'}`);
      }
    } catch (e: any) {
      alert(`Error: ${e.message}`);
    } finally {
      setAddingPatient(false);
    }
  };

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!uploadFile || !uploadPatientId) {
      alert("Please choose a file and select patient.");
      return;
    }
    const formData = new FormData();
    formData.append('file', uploadFile);
    formData.append('patient_id', uploadPatientId);
    formData.append('ocr_lang', 'eng+hin');

    try {
      setLoading(true);
      const res = await fetch('/api/v1/reports/upload', {
        method: 'POST',
        headers: getAuthHeaders(),
        body: formData
      });
      if (res.ok) {
        alert("Report uploaded and analysis initiated!");
        setUploadFile(null);
        setTimeout(() => loadAllData(), 2000);
      } else {
        const err = await res.json();
        alert("Upload error: " + err.detail);
      }
    } catch (e) { console.error(e); }
    finally { setLoading(false); }
  };

  const handleAcknowledgeAlert = async (alertId: string) => {
    try {
      const res = await fetch('/api/v1/clinical/alerts/ack', {
        method: 'POST',
        headers: {
          ...getAuthHeaders(),
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({ alert_id: alertId })
      });
      if (res.ok) {
        loadAllData();
      }
    } catch (e) { console.error(e); }
  };

  return (
    <div className={`min-h-screen flex flex-col transition-colors duration-200 ${
      theme === 'dark' 
        ? 'bg-slate-950 text-slate-100' 
        : 'bg-slate-50 text-slate-800'
    }`}>
      {/* Header Bar */}
      <header className={`border-b px-6 py-3 flex items-center justify-between sticky top-0 z-50 backdrop-blur transition-colors ${
        theme === 'dark' 
          ? 'border-slate-800 bg-slate-900/90' 
          : 'border-slate-200 bg-white/95 shadow-sm'
      }`}>
        <div className="flex items-center gap-3">
          <div className="p-2 bg-gradient-to-tr from-cyan-500 to-blue-600 rounded-lg shadow-lg shadow-cyan-500/20">
            <Activity className="w-6 h-6 text-white" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className={`font-bold text-lg tracking-tight ${
                theme === 'dark' 
                  ? 'bg-gradient-to-r from-white via-slate-200 to-cyan-400 bg-clip-text text-transparent' 
                  : 'text-slate-900 font-extrabold'
              }`}>MedReport AI</span>
              <span className={`text-xs px-2 py-0.5 rounded-full font-medium ${
                theme === 'dark' 
                  ? 'bg-cyan-950 text-cyan-400 border border-cyan-800' 
                  : 'bg-cyan-50 text-cyan-700 border border-cyan-200'
              }`}>2026-27-AIML-25</span>
            </div>
            <p className={`text-xs ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
              DPDP Act 2023 Compliant • BioClinicalBERT NER • Hybrid XGBoost/SHAP • Gemini Insights
            </p>
          </div>
        </div>

        {/* Role Switcher Demo Buttons */}
        <div className={`flex items-center gap-2 p-1.5 rounded-xl border ${
          theme === 'dark' ? 'bg-slate-900 border-slate-800' : 'bg-slate-100 border-slate-200'
        }`}>
          <span className={`text-xs px-2 font-medium ${theme === 'dark' ? 'text-slate-400' : 'text-slate-600'}`}>
            Role:
          </span>
          <button 
            onClick={() => loginAs('doctor@medreport.ai', 'doctor123')}
            className={`px-3 py-1 text-xs font-medium rounded-lg transition ${
              currentUser?.role === 'doctor' 
                ? 'bg-cyan-600 text-white shadow' 
                : theme === 'dark' ? 'text-slate-300 hover:bg-slate-800' : 'text-slate-600 hover:bg-slate-200'
            }`}>
            Doctor
          </button>
          <button 
            onClick={() => loginAs('lab@medreport.ai', 'lab123')}
            className={`px-3 py-1 text-xs font-medium rounded-lg transition ${
              currentUser?.role === 'lab_staff' 
                ? 'bg-indigo-600 text-white shadow' 
                : theme === 'dark' ? 'text-slate-300 hover:bg-slate-800' : 'text-slate-600 hover:bg-slate-200'
            }`}>
            Lab Staff
          </button>
          <button 
            onClick={() => loginAs('ramesh.kumar@gmail.com', 'patient123')}
            className={`px-3 py-1 text-xs font-medium rounded-lg transition ${
              currentUser?.role === 'patient' 
                ? 'bg-emerald-600 text-white shadow' 
                : theme === 'dark' ? 'text-slate-300 hover:bg-slate-800' : 'text-slate-600 hover:bg-slate-200'
            }`}>
            Patient
          </button>
        </div>

        <div className="flex items-center gap-3 text-xs">
          <div className="text-right">
            <div className={`font-semibold ${theme === 'dark' ? 'text-slate-200' : 'text-slate-800'}`}>
              {currentUser?.full_name || 'Not signed in'}
            </div>
            <div className={`capitalize flex items-center justify-end gap-1 ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
              <span className={`w-2 h-2 rounded-full ${currentUser ? 'bg-emerald-500 animate-pulse' : 'bg-rose-500'}`}></span>
              {currentUser?.role?.replace('_', ' ') || 'Guest'}
            </div>
          </div>
          {currentUser && currentUser.role !== 'patient' && (
            <button 
              onClick={() => setShowAddPatientModal(true)} 
              title="Register a new patient record"
              className="px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-medium transition flex items-center gap-1.5 shadow">
              <UserPlus className="w-3.5 h-3.5" />
              <span>+ Add Patient</span>
            </button>
          )}

          {currentUser ? (
            <button 
              onClick={handleLogout} 
              title="Logout / Switch Account"
              className={`px-2.5 py-1.5 rounded-lg transition flex items-center gap-1 ${
                theme === 'dark' 
                  ? 'bg-slate-800 hover:bg-rose-900/60 text-slate-300 hover:text-rose-200' 
                  : 'bg-slate-200 hover:bg-rose-100 text-slate-700 hover:text-rose-700'
              }`}>
              <LogOut className="w-3.5 h-3.5" />
              <span>Logout</span>
            </button>
          ) : (
            <button 
              onClick={() => setShowLoginModal(true)} 
              className="px-3 py-1.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white font-medium transition flex items-center gap-1 shadow">
              <User className="w-3.5 h-3.5" />
              <span>Login</span>
            </button>
          )}
          <button 
            onClick={toggleTheme}
            className={`p-2 rounded-lg transition flex items-center gap-1.5 ${theme === 'dark' ? 'bg-slate-800 hover:bg-slate-700 text-amber-300' : 'bg-slate-200 hover:bg-slate-300 text-amber-600'}`}
            title={`Switch to ${theme === 'dark' ? 'Bright / Light' : 'Dark'} Mode`}>
            {theme === 'dark' ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            <span className="hidden sm:inline font-medium text-[11px]">{theme === 'dark' ? 'Bright' : 'Dark'}</span>
          </button>
          <button onClick={() => loadAllData()} className={`p-2 rounded-lg transition ${theme === 'dark' ? 'bg-slate-800 hover:bg-slate-700 text-slate-300' : 'bg-slate-200 hover:bg-slate-300 text-slate-700'}`} title="Refresh">
            <RefreshCw className="w-4 h-4" />
          </button>
        </div>
      </header>

      <div className="flex-1 p-6 max-w-7xl w-full mx-auto space-y-6">
        {/* Real-Time Critical Alerts Banner (FR-22) */}
        {alerts.filter(a => !a.ack_at).length > 0 && (
          <div className="p-4 rounded-xl bg-rose-950/60 border border-rose-800/80 shadow-lg flex items-start justify-between">
            <div className="flex items-start gap-3">
              <div className="p-2 bg-rose-600 rounded-lg text-white animate-bounce">
                <AlertTriangle className="w-5 h-5" />
              </div>
              <div>
                <h4 className="font-semibold text-rose-300 text-sm">Critical Clinical Alerts Requiring Physician Action</h4>
                <div className="space-y-1 mt-1 text-xs text-rose-200">
                  {alerts.filter(a => !a.ack_at).map(a => (
                    <div key={a.alert_id} className="flex items-center gap-2">
                      <span className="font-bold uppercase tracking-wider bg-rose-900 px-2 py-0.5 rounded text-[10px]">{a.severity}</span>
                      <span><strong>{a.patient_name}:</strong> {a.message}</span>
                      {currentUser?.role === 'doctor' && (
                        <button 
                          onClick={() => handleAcknowledgeAlert(a.alert_id)}
                          className="ml-2 underline text-white hover:text-cyan-300">
                          Acknowledge
                        </button>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Dashboard Navigation Tabs - Filtered by User Role */}
        <div className={`flex items-center border-b gap-4 text-sm font-medium ${
          theme === 'dark' ? 'border-slate-800' : 'border-slate-200'
        }`}>
          {/* Doctors and Compliance officers access CDS */}
          {(currentUser?.role === 'doctor' || currentUser?.role === 'compliance') && (
            <button 
              onClick={() => setActiveTab('doctor')}
              className={`pb-3 px-2 border-b-2 flex items-center gap-2 transition ${
                activeTab === 'doctor' 
                  ? 'border-cyan-500 text-cyan-500 font-semibold' 
                  : theme === 'dark' ? 'border-transparent text-slate-400 hover:text-slate-200' : 'border-transparent text-slate-500 hover:text-slate-800'
              }`}>
              <Activity className="w-4 h-4" />
              Clinician Decision Support
            </button>
          )}

          {/* Lab Staff and Doctors access Ingestion & QC */}
          {(currentUser?.role === 'lab_staff' || currentUser?.role === 'doctor') && (
            <button 
              onClick={() => setActiveTab('lab')}
              className={`pb-3 px-2 border-b-2 flex items-center gap-2 transition ${
                activeTab === 'lab' 
                  ? 'border-indigo-500 text-indigo-500 font-semibold' 
                  : theme === 'dark' ? 'border-transparent text-slate-400 hover:text-slate-200' : 'border-transparent text-slate-500 hover:text-slate-800'
              }`}>
              <UploadCloud className="w-4 h-4" />
              Laboratory Ingestion & QC
            </button>
          )}

          {/* Patients, Doctors, and Lab Staff can view Health & Trends */}
          <button 
            onClick={() => setActiveTab('patient')}
            className={`pb-3 px-2 border-b-2 flex items-center gap-2 transition ${
              activeTab === 'patient' 
                ? 'border-emerald-500 text-emerald-500 font-semibold' 
                : theme === 'dark' ? 'border-transparent text-slate-400 hover:text-slate-200' : 'border-transparent text-slate-500 hover:text-slate-800'
            }`}>
            <TrendingUp className="w-4 h-4" />
            {currentUser?.role === 'patient' ? 'My Health Records & Trends' : 'Patient Health & Trends'}
          </button>

          {/* Compliance, Doctors, and Staff audit access */}
          {(currentUser?.role === 'doctor' || currentUser?.role === 'compliance' || currentUser?.role === 'lab_staff') && (
            <button 
              onClick={() => setActiveTab('audit')}
              className={`pb-3 px-2 border-b-2 flex items-center gap-2 transition ${
                activeTab === 'audit' 
                  ? 'border-amber-500 text-amber-500 font-semibold' 
                  : theme === 'dark' ? 'border-transparent text-slate-400 hover:text-slate-200' : 'border-transparent text-slate-500 hover:text-slate-800'
              }`}>
              <Lock className="w-4 h-4" />
              DPDP & Cryptographic Audit Chain
            </button>
          )}
        </div>
        {/* Tab 1: Doctor Dashboard */}
        {activeTab === 'doctor' && (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            {/* Prioritized Patient Queue */}
            <div className={`lg:col-span-1 rounded-xl p-4 flex flex-col h-[750px] border shadow-sm ${
              theme === 'dark' ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200'
            }`}>
              <div className={`flex items-center justify-between pb-3 border-b ${
                theme === 'dark' ? 'border-slate-800' : 'border-slate-200'
              }`}>
                <h3 className={`font-semibold text-sm flex items-center gap-2 ${
                  theme === 'dark' ? 'text-slate-200' : 'text-slate-800'
                }`}>
                  <FileText className="w-4 h-4 text-cyan-500" />
                  Prioritized Patient Reports
                </h3>
                <div className="flex items-center gap-2">
                  <button 
                    onClick={() => setShowAddPatientModal(true)}
                    className="px-2.5 py-1 text-xs font-semibold rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white flex items-center gap-1 shadow-sm transition">
                    <UserPlus className="w-3 h-3" /> + Add Patient
                  </button>
                  <span className={`text-xs px-2 py-0.5 rounded ${
                    theme === 'dark' ? 'bg-slate-800 text-slate-400' : 'bg-slate-100 text-slate-600'
                  }`}>{reports.length} Reports</span>
                </div>
              </div>

              <div className="flex-1 overflow-y-auto space-y-2 mt-3 pr-1">
                {reports.map((r) => {
                  const isCritical = r.risk_tier === 'Critical';
                  const isHigh = r.risk_tier === 'High';
                  const isSelected = selectedReport?.report_id === r.report_id;

                  return (
                    <div 
                      key={r.report_id} 
                      onClick={() => fetchReportDetails(r.report_id)}
                      className={`p-3 rounded-lg border cursor-pointer transition ${
                        isSelected 
                          ? theme === 'dark' ? 'border-cyan-500 bg-cyan-950/30' : 'border-cyan-500 bg-cyan-50/80 ring-1 ring-cyan-500'
                          : theme === 'dark' ? 'border-slate-800 bg-slate-900/60 hover:bg-slate-800/80' : 'border-slate-200 bg-slate-50 hover:bg-slate-100'
                      }`}>
                      <div className="flex items-center justify-between">
                        <span className={`font-medium text-xs ${theme === 'dark' ? 'text-slate-200' : 'text-slate-800'}`}>{r.patient_name}</span>
                        <span className={`text-[10px] px-2 py-0.5 rounded-full font-bold uppercase ${
                          isCritical ? 'bg-rose-950 text-rose-400 border border-rose-800' :
                          isHigh ? 'bg-amber-950 text-amber-400 border border-amber-800' :
                          'bg-emerald-950 text-emerald-400 border border-emerald-800'
                        }`}>
                          {r.risk_tier || 'Pending'}
                        </span>
                      </div>
                      <div className={`mt-1 flex items-center justify-between text-[11px] ${
                        theme === 'dark' ? 'text-slate-400' : 'text-slate-500'
                      }`}>
                        <span>Score: <strong className={theme === 'dark' ? 'text-slate-200' : 'text-slate-800'}>{r.composite_score ?? '--'}</strong> / 100</span>
                        <span>{new Date(r.created_at).toLocaleDateString()}</span>
                      </div>
                      {r.clinician_signed_off && (
                        <div className="mt-2 text-[10px] text-cyan-500 flex items-center gap-1 font-medium">
                          <CheckCircle className="w-3 h-3" /> Signed off by Physician
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Detailed Clinical Assessment & SHAP Waterfall */}
            <div className="lg:col-span-2 space-y-6">
              {selectedReport ? (
                <>
                  {/* Risk Score Summary Banner */}
                  <div className={`p-5 rounded-xl border flex flex-wrap items-center justify-between gap-4 shadow-sm ${
                    theme === 'dark' ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200'
                  }`}>
                    <div>
                      <div className={`text-xs uppercase tracking-wider font-semibold ${
                        theme === 'dark' ? 'text-slate-400' : 'text-slate-500'
                      }`}>Patient Clinical Triage</div>
                      <h2 className={`text-xl font-bold flex items-center gap-2 ${
                        theme === 'dark' ? 'text-white' : 'text-slate-900'
                      }`}>
                        {selectedReport.patient_name}
                        <span className={`text-xs font-normal ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
                          MRN: {selectedReport.hospital_mrn || 'N/A'}
                        </span>
                      </h2>
                    </div>

                    <div className="flex items-center gap-6">
                      <div className="text-center">
                        <div className={`text-xs ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>Rule Severity</div>
                        <div className="text-lg font-bold text-amber-500">{selectedReport.risk_assessment?.rule_score ?? '--'}</div>
                      </div>
                      <div className="text-center">
                        <div className={`text-xs ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>XGBoost Prob</div>
                        <div className="text-lg font-bold text-indigo-500">{selectedReport.risk_assessment?.xgb_score ?? '--'}%</div>
                      </div>
                      <div className={`text-center p-3 rounded-lg border ${
                        theme === 'dark' ? 'bg-slate-950 border-slate-800' : 'bg-slate-50 border-slate-200'
                      }`}>
                        <div className={`text-xs ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>Composite Score</div>
                        <div className={`text-2xl font-black ${
                          selectedReport.risk_assessment?.risk_tier === 'Critical' ? 'text-rose-500' :
                          selectedReport.risk_assessment?.risk_tier === 'High' ? 'text-amber-500' : 'text-emerald-500'
                        }`}>
                          {selectedReport.risk_assessment?.composite_score ?? '--'} <span className="text-xs font-normal text-slate-400">/ 100</span>
                        </div>
                      </div>
                    </div>
                    <div className="flex items-center gap-2">
                      <button 
                        onClick={handleGeminiAnalyze}
                        disabled={analyzingGemini}
                        className="px-3 py-2 bg-gradient-to-r from-cyan-600 to-blue-600 hover:from-cyan-500 hover:to-blue-500 disabled:opacity-50 rounded-lg text-xs font-medium flex items-center gap-1.5 transition text-white shadow-md">
                        <Activity className={`w-3.5 h-3.5 ${analyzingGemini ? 'animate-spin' : ''}`} />
                        {analyzingGemini ? 'Evaluating Report...' : 'Re-Evaluate Report'}
                      </button>
                      <button 
                        onClick={() => handleDownloadFHIR(selectedReport.report_id)}
                        className="px-3 py-2 bg-indigo-600 hover:bg-indigo-500 rounded-lg text-xs font-medium flex items-center gap-1.5 transition">
                        <Download className="w-3.5 h-3.5" /> Export FHIR R4
                      </button>
                    </div>
                  </div>

                  {/* DengueNet v5 Calibrated Dual-Expert AI Prediction Card */}
                  <DengueNetV5Card 
                    dengueData={
                      selectedReport.dengue_prediction || 
                      selectedReport.risk_assessment?.dengue_prediction || 
                      selectedReport.risk_assessment?.gemini_insights?.disease_ml_results
                    } 
                    theme={theme} 
                  />

                  {/* MalariaNet v2.2 Dual-Stage AI Prediction Card */}
                  <MalariaNetV2Card 
                    malariaData={
                      selectedReport.malaria_prediction ||
                      selectedReport.risk_assessment?.malaria_prediction ||
                      selectedReport.dengue_prediction?.malaria ||
                      selectedReport.risk_assessment?.gemini_insights?.disease_ml_results?.malaria
                    }
                    theme={theme}
                  />

                  {/* SHAP TreeExplainer Waterfall Attribution Chart (FR-21) */}
                  <div className={`p-5 rounded-xl border shadow-sm ${
                    theme === 'dark' ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200'
                  }`}>
                    <div className="flex items-center justify-between mb-3">
                      <div>
                        <h4 className={`font-semibold text-sm flex items-center gap-2 ${
                          theme === 'dark' ? 'text-slate-200' : 'text-slate-800'
                        }`}>
                          <Cpu className="w-4 h-4 text-cyan-500" />
                          SHAP TreeExplainer: Biomarker Risk Contributions
                        </h4>
                        <p className={`text-xs ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
                          Exact marginal contributions driving the XGBoost risk prediction for this patient.
                        </p>
                      </div>
                      <span className={`text-[10px] px-2 py-1 rounded font-mono ${
                        theme === 'dark' ? 'bg-slate-800 text-cyan-300' : 'bg-slate-100 text-cyan-700'
                      }`}>TreeExplainer v0.54</span>
                    </div>

                    <div className="h-56 w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart 
                          data={selectedReport.risk_assessment?.shap_explanations || []} 
                          layout="vertical"
                          margin={{ top: 5, right: 30, left: 100, bottom: 5 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke={theme === 'dark' ? '#334155' : '#e2e8f0'} />
                          <XAxis type="number" stroke={theme === 'dark' ? '#94a3b8' : '#64748b'} />
                          <YAxis dataKey="feature_name" type="category" stroke={theme === 'dark' ? '#cbd5e1' : '#334155'} width={110} tick={{ fontSize: 11 }} />
                          <Tooltip 
                            contentStyle={{ 
                              backgroundColor: theme === 'dark' ? '#0f172a' : '#ffffff', 
                              borderColor: theme === 'dark' ? '#334155' : '#cbd5e1', 
                              borderRadius: '8px',
                              color: theme === 'dark' ? '#ffffff' : '#000000'
                            }}
                            formatter={(val: any) => [val, 'SHAP Value (Risk Contribution)']}
                          />
                          <ReferenceLine x={0} stroke={theme === 'dark' ? '#64748b' : '#94a3b8'} />
                          <Bar dataKey="shap_value">
                            {(selectedReport.risk_assessment?.shap_explanations || []).map((entry: any, idx: number) => (
                              <Cell key={`cell-${idx}`} fill={entry.shap_value > 0 ? '#ef4444' : '#10b981'} />
                            ))}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  {/* Normalized Clinical Entities Table (FR-14 to FR-17) */}
                  <div className={`p-5 rounded-xl border shadow-sm ${
                    theme === 'dark' ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200'
                  }`}>
                    <h4 className={`font-semibold text-sm mb-3 flex items-center gap-2 ${
                      theme === 'dark' ? 'text-slate-200' : 'text-slate-800'
                    }`}>
                      <FileText className="w-4 h-4 text-cyan-500" />
                      Extracted Laboratory Parameters & Normalized Terminologies
                    </h4>
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead className={`uppercase text-[10px] tracking-wider ${
                          theme === 'dark' ? 'bg-slate-950/60 text-slate-400' : 'bg-slate-100 text-slate-600'
                        }`}>
                          <tr>
                            <th className="p-2.5">Parameter</th>
                            <th className="p-2.5">Observed Value</th>
                            <th className="p-2.5">Reference Range</th>
                            <th className="p-2.5">Status Flag</th>
                            <th className="p-2.5">ICD-10 Code</th>
                            <th className="p-2.5">SNOMED / LOINC</th>
                          </tr>
                        </thead>
                        <tbody className={`divide-y ${theme === 'dark' ? 'divide-slate-800/60' : 'divide-slate-200'}`}>
                          {selectedReport.entities.map((e: any) => (
                            <tr key={e.entity_id} className={theme === 'dark' ? 'hover:bg-slate-800/40' : 'hover:bg-slate-50'}>
                              <td className={`p-2.5 font-medium ${theme === 'dark' ? 'text-slate-200' : 'text-slate-800'}`}>{e.parameter_name}</td>
                              <td className={`p-2.5 font-mono font-bold ${theme === 'dark' ? 'text-white' : 'text-slate-900'}`}>
                                {e.numeric_value !== null ? `${e.numeric_value} ${e.unit || ''}` : e.raw_value}
                              </td>
                              <td className={`p-2.5 ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
                                {e.reference_low ? `${e.reference_low} - ${e.reference_high} ${e.unit}` : '--'}
                              </td>
                              <td className="p-2.5">
                                <span className={`px-2 py-0.5 rounded font-bold uppercase text-[10px] ${
                                  e.flag?.includes('CRITICAL') ? 'bg-rose-950 text-rose-400 border border-rose-800' :
                                  e.flag?.includes('HIGH') || e.flag?.includes('LOW') ? 'bg-amber-950 text-amber-400 border border-amber-800' :
                                  'bg-emerald-950 text-emerald-400 border border-emerald-800'
                                }`}>
                                  {e.flag}
                                </span>
                              </td>
                              <td className="p-2.5 font-mono text-cyan-500 font-semibold">{e.icd10_code || '--'}</td>
                              <td className="p-2.5 font-mono text-indigo-500 font-semibold">{e.snomed_rxnorm || '--'}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                  {/* Gemini AI Clinical & Patient Insights */}
                  {selectedReport.risk_assessment?.gemini_insights && (
                    <div className={`p-5 rounded-xl border space-y-4 shadow-sm ${
                      theme === 'dark' 
                        ? 'bg-gradient-to-br from-indigo-950/40 via-slate-900 to-purple-950/40 border-indigo-800/50' 
                        : 'bg-gradient-to-br from-indigo-50/80 via-white to-purple-50/80 border-indigo-200'
                    }`}>
                      <div className={`flex items-center justify-between border-b pb-3 ${
                        theme === 'dark' ? 'border-indigo-900/60' : 'border-indigo-100'
                      }`}>
                        <h4 className={`font-semibold text-sm flex items-center gap-2 ${
                          theme === 'dark' ? 'text-indigo-200' : 'text-indigo-900'
                        }`}>
                          <Sparkles className="w-4 h-4 text-purple-500" />
                          Gemini 2.5 Flash Clinical & Patient Insights
                        </h4>
                        <span className={`text-[10px] px-2 py-0.5 rounded font-mono font-medium ${
                          theme === 'dark' 
                            ? 'bg-purple-900/60 text-purple-200 border border-purple-700/60' 
                            : 'bg-purple-100 text-purple-800 border border-purple-200'
                        }`}>
                          Urgency: {selectedReport.risk_assessment.gemini_insights.urgency_level || 'Evaluated'}
                        </span>
                      </div>

                      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                        <div className={`p-3 rounded-lg border ${
                          theme === 'dark' ? 'bg-slate-950/80 border-slate-800' : 'bg-white border-slate-200 shadow-xs'
                        }`}>
                          <div className={`text-xs font-semibold mb-1 flex items-center gap-1.5 ${
                            theme === 'dark' ? 'text-indigo-300' : 'text-indigo-700'
                          }`}>
                            <Activity className="w-3.5 h-3.5 text-indigo-500" /> Clinical Summary (For Clinicians)
                          </div>
                          <p className={`text-xs leading-relaxed ${
                            theme === 'dark' ? 'text-slate-300' : 'text-slate-700'
                          }`}>
                            {selectedReport.risk_assessment.gemini_insights.clinical_summary}
                          </p>
                        </div>

                        <div className={`p-3 rounded-lg border ${
                          theme === 'dark' ? 'bg-slate-950/80 border-slate-800' : 'bg-white border-slate-200 shadow-xs'
                        }`}>
                          <div className={`text-xs font-semibold mb-1 flex items-center gap-1.5 ${
                            theme === 'dark' ? 'text-emerald-300' : 'text-emerald-700'
                          }`}>
                            <User className="w-3.5 h-3.5 text-emerald-500" /> Patient-Friendly Explanation
                          </div>
                          <p className={`text-xs leading-relaxed ${
                            theme === 'dark' ? 'text-slate-300' : 'text-slate-700'
                          }`}>
                            {selectedReport.risk_assessment.gemini_insights.patient_friendly_explanation}
                          </p>
                        </div>
                      </div>

                      {selectedReport.risk_assessment.gemini_insights.key_abnormalities?.length > 0 && (
                        <div className={`p-3 rounded-lg border ${
                          theme === 'dark' ? 'bg-slate-950/80 border-slate-800' : 'bg-white border-slate-200'
                        }`}>
                          <div className={`text-xs font-semibold mb-1 ${
                            theme === 'dark' ? 'text-rose-300' : 'text-rose-700'
                          }`}>Key Clinical Abnormalities:</div>
                          <ul className={`list-disc list-inside text-xs space-y-1 ${
                            theme === 'dark' ? 'text-slate-300' : 'text-slate-700'
                          }`}>
                            {selectedReport.risk_assessment.gemini_insights.key_abnormalities.map((item: string, idx: number) => (
                              <li key={idx}>{item}</li>
                            ))}
                          </ul>
                        </div>
                      )}

                      {selectedReport.risk_assessment.gemini_insights.recommended_next_steps?.length > 0 && (
                        <div className={`p-3 rounded-lg border ${
                          theme === 'dark' ? 'bg-slate-950/80 border-slate-800' : 'bg-white border-slate-200'
                        }`}>
                          <div className={`text-xs font-semibold mb-1 ${
                            theme === 'dark' ? 'text-amber-300' : 'text-amber-700'
                          }`}>Recommended Next Steps:</div>
                          <ul className={`list-disc list-inside text-xs space-y-1 ${
                            theme === 'dark' ? 'text-slate-300' : 'text-slate-700'
                          }`}>
                            {selectedReport.risk_assessment.gemini_insights.recommended_next_steps.map((item: string, idx: number) => (
                              <li key={idx}>{item}</li>
                            ))}
                          </ul>
                        </div>
                      )}
                    </div>
                  )}

                  {/* Clinician Sign-Off & Verification (FR-23) */}
                  <div className={`p-5 rounded-xl border space-y-3 shadow-sm ${
                    theme === 'dark' ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200'
                  }`}>
                    <h4 className={`font-semibold text-sm flex items-center gap-2 ${
                      theme === 'dark' ? 'text-slate-200' : 'text-slate-800'
                    }`}>
                      <ShieldCheck className="w-4 h-4 text-emerald-500" />
                      Clinician Sign-off & Clinical Verification Note
                    </h4>
                    <p className={`text-xs ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
                      Mandated by CDS supplementary requirements: AI triage is an advisory aid; licensed physician verification is recorded with audit trail.
                    </p>
                    <textarea 
                      rows={2}
                      value={signOffNote}
                      onChange={(e) => setSignOffNote(e.target.value)}
                      placeholder="Add physician review comments, clinical recommendations, or dosage adjustments..."
                      className={`w-full border rounded-lg p-3 text-xs focus:outline-none focus:border-cyan-500 ${
                        theme === 'dark' 
                          ? 'bg-slate-950 border-slate-800 text-slate-200' 
                          : 'bg-slate-50 border-slate-300 text-slate-800'
                      }`}
                    />
                    <div className="flex items-center justify-between">
                      <span className={`text-xs ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
                        Status: {selectedReport.risk_assessment?.clinician_signed_off ? 'Signed Off' : 'Pending Verification'}
                      </span>
                      <button 
                        onClick={handleSignOff}
                        className="px-4 py-2 bg-emerald-600 hover:bg-emerald-500 text-white rounded-lg text-xs font-semibold flex items-center gap-1.5 transition shadow">
                        <CheckCircle className="w-4 h-4" /> Record Clinician Sign-off
                      </button>
                    </div>
                  </div>
                </>
              ) : (
                <div className="p-12 text-center text-slate-500">Select a report from the queue to view details.</div>
              )}
            </div>
          </div>
        )}

        {/* Tab 2: Lab Staff Upload & QC */}
        {activeTab === 'lab' && (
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
                    className={`w-full border rounded-lg p-2.5 text-xs focus:outline-none focus:border-indigo-500 ${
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
                      </span>
                      <div className={`text-[10px] mt-1 ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>{r.status}</div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
        {/* Tab 3: Patient Health & Longitudinal Trends (FR-26) */}
        {activeTab === 'patient' && (
          <div className="space-y-6">
            <div className={`p-6 rounded-xl border shadow-sm ${
              theme === 'dark' ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200'
            }`}>
              <div className="flex items-center justify-between mb-4">
                <div>
                  <h3 className={`font-semibold text-base flex items-center gap-2 ${
                    theme === 'dark' ? 'text-slate-200' : 'text-slate-800'
                  }`}>
                    <TrendingUp className="w-5 h-5 text-emerald-500" />
                    Longitudinal Biomarker Trajectory Analysis
                  </h3>
                  <p className={`text-xs ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
                    Track vital laboratory biomarkers across multi-visit clinical history.
                  </p>
                </div>
                {currentUser?.role !== 'patient' && (
                  <select 
                    onChange={(e) => fetchTrends(e.target.value)}
                    className={`border rounded-lg p-2 text-xs ${
                      theme === 'dark' 
                        ? 'bg-slate-950 border-slate-800 text-slate-200' 
                        : 'bg-slate-50 border-slate-300 text-slate-800'
                    }`}>
                    {patients.map(p => (
                      <option key={p.patient_id} value={p.patient_id}>{p.full_name}</option>
                    ))}
                  </select>
                )}
              </div>

              {trends ? (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  {Object.entries(trends).map(([paramName, points]: [string, any]) => {
                    if (!points || points.length === 0) return null;
                    return (
                      <div key={paramName} className={`p-4 rounded-xl border ${
                        theme === 'dark' ? 'bg-slate-950 border-slate-800' : 'bg-slate-50 border-slate-200'
                      }`}>
                        <div className="flex items-center justify-between mb-2">
                          <span className={`text-xs font-semibold ${theme === 'dark' ? 'text-slate-200' : 'text-slate-800'}`}>{paramName}</span>
                          <span className={`text-[10px] ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>{points[0]?.unit}</span>
                        </div>
                        <div className="h-44 w-full">
                          <ResponsiveContainer width="100%" height="100%">
                            <LineChart data={points} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
                              <CartesianGrid strokeDasharray="3 3" stroke={theme === 'dark' ? '#1e293b' : '#e2e8f0'} />
                              <XAxis dataKey="date" stroke={theme === 'dark' ? '#64748b' : '#94a3b8'} tick={{ fontSize: 10 }} />
                              <YAxis stroke={theme === 'dark' ? '#64748b' : '#94a3b8'} tick={{ fontSize: 10 }} />
                              <Tooltip contentStyle={{ 
                                backgroundColor: theme === 'dark' ? '#0f172a' : '#ffffff', 
                                borderColor: theme === 'dark' ? '#334155' : '#cbd5e1',
                                color: theme === 'dark' ? '#ffffff' : '#000000'
                              }} />
                              <Line type="monotone" dataKey="value" stroke="#06b6d4" strokeWidth={2} dot={{ r: 4 }} />
                            </LineChart>
                          </ResponsiveContainer>
                        </div>
                      </div>
                    );
                  })}
                </div>
              ) : (
                <div className="p-8 text-center text-slate-500 text-xs">No multi-visit trend data found.</div>
              )}
            </div>

            {/* Patient's Individual Report List & Diagnostic Explanations */}
            <div className={`p-6 rounded-xl border space-y-4 shadow-sm ${
              theme === 'dark' ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200'
            }`}>
              <div className="flex items-center justify-between">
                <div>
                  <h3 className={`font-semibold text-base flex items-center gap-2 ${
                    theme === 'dark' ? 'text-slate-200' : 'text-slate-800'
                  }`}>
                    <FileText className="w-5 h-5 text-cyan-500" />
                    {currentUser?.role === 'patient' ? 'My Diagnostic Reports & Clinical Explanations' : 'Patient Diagnostic Reports'}
                  </h3>
                  <p className={`text-xs ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
                    Click on any report to review complete parameter extractions, disease chances, and personalized recommendations.
                  </p>
                </div>
                <span className={`text-xs px-2.5 py-1 rounded font-medium ${
                  theme === 'dark' ? 'bg-slate-800 text-slate-300' : 'bg-slate-100 text-slate-700'
                }`}>
                  {reports.length} Available Report{reports.length === 1 ? '' : 's'}
                </span>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
                {reports.map((r) => {
                  const isSelected = selectedReport?.report_id === r.report_id;
                  const isCrit = r.risk_tier === 'Critical';
                  const isHigh = r.risk_tier === 'High';

                  return (
                    <div 
                      key={r.report_id}
                      onClick={() => fetchReportDetails(r.report_id)}
                      className={`p-4 rounded-xl border cursor-pointer transition flex flex-col justify-between ${
                        isSelected 
                          ? theme === 'dark' ? 'border-cyan-500 bg-cyan-950/40 ring-1 ring-cyan-500' : 'border-cyan-500 bg-cyan-50/80 ring-1 ring-cyan-500'
                          : theme === 'dark' ? 'border-slate-800 bg-slate-950/60 hover:bg-slate-800/80' : 'border-slate-200 bg-slate-50 hover:bg-slate-100'
                      }`}>
                      <div>
                        <div className="flex items-center justify-between mb-2">
                          <span className={`text-[10px] px-2 py-0.5 rounded font-bold uppercase ${
                            isCrit ? 'bg-rose-950 text-rose-400 border border-rose-800' :
                            isHigh ? 'bg-amber-950 text-amber-400 border border-amber-800' :
                            'bg-emerald-950 text-emerald-400 border border-emerald-800'
                          }`}>
                            {r.risk_tier || 'Pending'}
                          </span>
                          <span className={`text-[10px] ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
                            {new Date(r.created_at).toLocaleDateString()}
                          </span>
                        </div>
                        <h4 className={`text-xs font-semibold line-clamp-1 ${theme === 'dark' ? 'text-slate-200' : 'text-slate-800'}`}>
                          {r.original_filename}
                        </h4>
                        <div className={`text-[11px] mt-1 ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
                          Patient: <strong className={theme === 'dark' ? 'text-slate-300' : 'text-slate-700'}>{r.patient_name}</strong>
                        </div>
                        <div className={`text-[11px] mt-0.5 ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
                          Severity Score: <strong className="text-cyan-500">{r.composite_score ?? '--'}</strong> / 100
                        </div>
                      </div>

                      <div className="mt-3 pt-2 border-t border-slate-800/40 flex items-center justify-between text-[11px]">
                        <span className="text-cyan-500 font-medium flex items-center gap-1">
                          <Eye className="w-3.5 h-3.5" /> View Full Analysis
                        </span>
                        {r.clinician_signed_off && (
                          <span className="text-emerald-500 flex items-center gap-1 text-[10px] font-semibold">
                            <CheckCircle className="w-3 h-3" /> Signed Off
                          </span>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>

              {/* Display Detailed Report & AI Recommendations for Patient View */}
              {selectedReport && (
                <div className="mt-6 pt-6 border-t border-slate-800/60 space-y-4">
                  <div className={`p-4 rounded-xl border ${
                    theme === 'dark' ? 'bg-slate-950 border-slate-800' : 'bg-slate-50 border-slate-200'
                  }`}>
                    <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                      <div>
                        <span className="text-[10px] uppercase font-bold tracking-wider text-cyan-500">Selected Diagnostic Record</span>
                        <h3 className={`text-base font-bold ${theme === 'dark' ? 'text-white' : 'text-slate-900'}`}>
                          {selectedReport.original_filename} ({selectedReport.patient_name})
                        </h3>
                      </div>
                      <div className="flex items-center gap-2">
                        <button 
                          onClick={() => handleDownloadFHIR(selectedReport.report_id)}
                          className="px-3 py-1.5 bg-indigo-600 hover:bg-indigo-500 text-white rounded-lg text-xs font-medium flex items-center gap-1.5 transition">
                          <Download className="w-3.5 h-3.5" /> Download FHIR R4 Bundle
                        </button>
                      </div>
                    </div>

                    {/* DengueNet v5 Calibrated Dual-Expert AI Prediction Card */}
                    <div className="mb-4">
                      <DengueNetV5Card 
                        dengueData={
                          selectedReport.dengue_prediction || 
                          selectedReport.risk_assessment?.dengue_prediction || 
                          selectedReport.risk_assessment?.gemini_insights?.disease_ml_results
                        } 
                        theme={theme} 
                      />
                      <div className="mt-4">
                        <MalariaNetV2Card 
                          malariaData={
                            selectedReport.malaria_prediction ||
                            selectedReport.risk_assessment?.malaria_prediction ||
                            selectedReport.dengue_prediction?.malaria ||
                            selectedReport.risk_assessment?.gemini_insights?.disease_ml_results?.malaria
                          }
                          theme={theme}
                        />
                      </div>
                    </div>

                    {/* Patient-Friendly Explanation Card */}
                    {selectedReport.risk_assessment?.gemini_insights?.patient_friendly_explanation && (
                      <div className={`p-4 rounded-xl border mb-4 ${
                        theme === 'dark' ? 'bg-indigo-950/30 border-indigo-800/50 text-indigo-200' : 'bg-indigo-50 border-indigo-200 text-indigo-900'
                      }`}>
                        <div className="text-xs font-bold uppercase tracking-wider mb-1 flex items-center gap-1.5">
                          <ShieldCheck className="w-4 h-4 text-emerald-500" /> Patient Medical Interpretation & Plain-Language Summary
                        </div>
                        <p className={`text-xs leading-relaxed ${theme === 'dark' ? 'text-slate-300' : 'text-slate-700'}`}>
                          {selectedReport.risk_assessment.gemini_insights.patient_friendly_explanation}
                        </p>
                      </div>
                    )}

                    {/* Disease Chances and Critical Alerts */}
                    {selectedReport.risk_assessment?.gemini_insights?.disease_probabilities?.length > 0 && (
                      <div className="mb-4">
                        <div className={`text-xs font-bold uppercase tracking-wider mb-2 flex items-center gap-1.5 ${
                          theme === 'dark' ? 'text-amber-400' : 'text-amber-700'
                        }`}>
                          <AlertTriangle className="w-4 h-4 text-amber-500" /> Differential Disease Chances & Triage Risk
                        </div>
                        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
                          {selectedReport.risk_assessment.gemini_insights.disease_probabilities.map((item: any, idx: number) => (
                            <div key={idx} className={`p-3 rounded-lg border ${
                              item.is_critical || item.severity === 'Critical'
                                ? theme === 'dark' ? 'bg-rose-950/40 border-rose-800/80 text-rose-300' : 'bg-rose-50 border-rose-200 text-rose-900'
                                : theme === 'dark' ? 'bg-slate-900 border-slate-800 text-slate-200' : 'bg-white border-slate-200 text-slate-800'
                            }`}>
                              <div className="flex items-center justify-between mb-1">
                                <span className="font-semibold text-xs">{item.disease_name}</span>
                                <span className={`text-[10px] px-1.5 py-0.5 rounded font-bold uppercase ${
                                  item.is_critical || item.severity === 'Critical' ? 'bg-rose-600 text-white' : 'bg-slate-600 text-white'
                                }`}>
                                  {item.is_critical ? 'CRITICAL' : item.severity}
                                </span>
                              </div>
                              <div className="text-xs font-mono font-bold text-cyan-500 mb-1">
                                {item.probability_percentage}% Probability
                              </div>
                              <p className={`text-[11px] leading-relaxed ${theme === 'dark' ? 'text-slate-300' : 'text-slate-600'}`}>
                                {item.clinical_rationale}
                              </p>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* Recommended Next Steps */}
                    {selectedReport.risk_assessment?.gemini_insights?.recommended_next_steps?.length > 0 && (
                      <div className={`p-3 rounded-lg border mb-4 ${
                        theme === 'dark' ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200'
                      }`}>
                        <div className={`text-xs font-bold uppercase tracking-wider mb-1.5 ${
                          theme === 'dark' ? 'text-amber-400' : 'text-amber-700'
                        }`}>Recommended Actions & Next Steps:</div>
                        <ul className={`list-disc list-inside text-xs space-y-1 ${
                          theme === 'dark' ? 'text-slate-300' : 'text-slate-700'
                        }`}>
                          {selectedReport.risk_assessment.gemini_insights.recommended_next_steps.map((step: string, idx: number) => (
                            <li key={idx}>{step}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {/* Laboratory Values Table */}
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead className={`uppercase text-[10px] tracking-wider ${
                          theme === 'dark' ? 'bg-slate-900 text-slate-400' : 'bg-slate-100 text-slate-600'
                        }`}>
                          <tr>
                            <th className="p-2.5">Parameter</th>
                            <th className="p-2.5">Observed Value</th>
                            <th className="p-2.5">Reference Range</th>
                            <th className="p-2.5">Status Flag</th>
                            <th className="p-2.5">ICD-10 Code</th>
                          </tr>
                        </thead>
                        <tbody className={`divide-y ${theme === 'dark' ? 'divide-slate-800' : 'divide-slate-200'}`}>
                          {selectedReport.entities?.map((e: any) => (
                            <tr key={e.entity_id} className={theme === 'dark' ? 'hover:bg-slate-900' : 'hover:bg-slate-50'}>
                              <td className="p-2.5 font-medium">{e.parameter_name}</td>
                              <td className="p-2.5 font-mono font-bold text-cyan-500">
                                {e.numeric_value !== null ? `${e.numeric_value} ${e.unit || ''}` : e.raw_value}
                              </td>
                              <td className="p-2.5 text-slate-400">
                                {e.reference_low ? `${e.reference_low} - ${e.reference_high} ${e.unit}` : '--'}
                              </td>
                              <td className="p-2.5">
                                <span className={`px-2 py-0.5 rounded font-bold uppercase text-[10px] ${
                                  e.flag?.includes('CRITICAL') ? 'bg-rose-950 text-rose-400 border border-rose-800' :
                                  e.flag?.includes('HIGH') || e.flag?.includes('LOW') ? 'bg-amber-950 text-amber-400 border border-amber-800' :
                                  'bg-emerald-950 text-emerald-400 border border-emerald-800'
                                }`}>
                                  {e.flag}
                                </span>
                              </td>
                              <td className="p-2.5 font-mono text-cyan-500">{e.icd10_code || '--'}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {/* Tab 3: Patient Health & Longitudinal Trends (FR-26) */}
        {activeTab === 'patient' && (
          <div className="space-y-6">
            <div className={`p-6 rounded-xl border shadow-sm ${
              theme === 'dark' ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200'
            }`}>
              <div className="flex items-center justify-between mb-4">
                <div>
                  <h3 className={`font-semibold text-base flex items-center gap-2 ${
                    theme === 'dark' ? 'text-slate-200' : 'text-slate-800'
                  }`}>
                    <TrendingUp className="w-5 h-5 text-emerald-500" />
                    Longitudinal Biomarker Trajectory Analysis
                  </h3>
                  <p className={`text-xs ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
                    Track vital laboratory biomarkers across multi-visit clinical history.
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <select 
                    onChange={(e) => fetchTrends(e.target.value)}
                    className={`border rounded-lg p-2 text-xs ${
                      theme === 'dark' 
                        ? 'bg-slate-950 border-slate-800 text-slate-200' 
                        : 'bg-slate-50 border-slate-300 text-slate-800'
                    }`}>
                    {patients.map(p => (
                      <option key={p.patient_id} value={p.patient_id}>{p.full_name}</option>
                    ))}
                  </select>
                  {currentUser?.role !== 'patient' && (
                    <button 
                      onClick={() => setShowAddPatientModal(true)}
                      className="px-2.5 py-2 text-xs font-semibold rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white flex items-center gap-1 shadow-sm transition">
                      <UserPlus className="w-3.5 h-3.5" /> + Add Patient
                    </button>
                  )}
                </div>
              </div>

              {trends ? (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  {Object.entries(trends).map(([paramName, points]: [string, any]) => {
                    if (!points || points.length === 0) return null;
                    return (
                      <div key={paramName} className={`p-4 rounded-xl border ${
                        theme === 'dark' ? 'bg-slate-950 border-slate-800' : 'bg-slate-50 border-slate-200'
                      }`}>
                        <div className="flex items-center justify-between mb-2">
                          <span className={`text-xs font-semibold ${theme === 'dark' ? 'text-slate-200' : 'text-slate-800'}`}>{paramName}</span>
                          <span className={`text-[10px] ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>{points[0]?.unit}</span>
                        </div>
                        <div className="h-44 w-full">
                          <ResponsiveContainer width="100%" height="100%">
                            <LineChart data={points} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
                              <CartesianGrid strokeDasharray="3 3" stroke={theme === 'dark' ? '#1e293b' : '#e2e8f0'} />
                              <XAxis dataKey="date" stroke={theme === 'dark' ? '#64748b' : '#94a3b8'} tick={{ fontSize: 10 }} />
                              <YAxis stroke={theme === 'dark' ? '#64748b' : '#94a3b8'} tick={{ fontSize: 10 }} />
                              <Tooltip contentStyle={{ 
                                backgroundColor: theme === 'dark' ? '#0f172a' : '#ffffff', 
                                borderColor: theme === 'dark' ? '#334155' : '#cbd5e1',
                                color: theme === 'dark' ? '#ffffff' : '#000000'
                              }} />
                              <Line type="monotone" dataKey="value" stroke="#06b6d4" strokeWidth={2} dot={{ r: 4 }} />
                            </LineChart>
                          </ResponsiveContainer>
                        </div>
                      </div>
                    );
                  })}
                </div>
              ) : (
                <div className="p-8 text-center text-slate-500 text-xs">No multi-visit trend data found.</div>
              )}
            </div>
          </div>
        )}

        {/* Tab 4: DPDP Act 2023 & Hash-Chained Audit Logs (FR-28, FR-29, FR-30) */}
        {activeTab === 'audit' && (
          <div className="space-y-6">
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
        )}
      </div>

      {/* Manual Login Modal */}
      {showLoginModal && (
        <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 max-w-md w-full shadow-2xl space-y-4">
            <div className="flex items-center justify-between pb-2 border-b border-slate-800">
              <div className="flex items-center gap-2">
                <Lock className="w-5 h-5 text-cyan-400" />
                <h3 className="font-semibold text-base text-white">Sign in to MedReport AI</h3>
              </div>
              <button 
                onClick={() => setShowLoginModal(false)}
                className="text-slate-400 hover:text-white text-xs px-2 py-1 rounded bg-slate-800">
                Cancel
              </button>
            </div>

            {loginError && (
              <div className="p-3 rounded-lg bg-rose-950/80 border border-rose-800 text-rose-300 text-xs">
                {loginError}
              </div>
            )}

            <form onSubmit={(e) => {
              e.preventDefault();
              loginAs(loginEmail, loginPassword);
            }} className="space-y-3">
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1">Email Address</label>
                <input 
                  type="email"
                  required
                  value={loginEmail}
                  onChange={(e) => setLoginEmail(e.target.value)}
                  placeholder="doctor@medreport.ai"
                  className="w-full bg-slate-950 border border-slate-800 rounded-lg p-2.5 text-xs text-white focus:outline-none focus:border-cyan-500"
                />
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1">Password</label>
                <input 
                  type="password"
                  required
                  value={loginPassword}
                  onChange={(e) => setLoginPassword(e.target.value)}
                  placeholder="••••••••"
                  className="w-full bg-slate-950 border border-slate-800 rounded-lg p-2.5 text-xs text-white focus:outline-none focus:border-cyan-500"
                />
              </div>

              <button 
                type="submit" 
                disabled={loading}
                className="w-full py-2.5 bg-gradient-to-r from-cyan-600 to-blue-600 hover:from-cyan-500 hover:to-blue-500 text-white rounded-lg text-xs font-semibold flex items-center justify-center gap-1.5 transition disabled:opacity-50 shadow-lg">
                <User className="w-4 h-4" />
                {loading ? 'Authenticating...' : 'Sign In'}
              </button>
            </form>

            <div className="pt-2 border-t border-slate-800 text-[11px] text-slate-400">
              <span className="font-semibold text-slate-300">Default Test Accounts:</span>
              <div className="grid grid-cols-1 gap-1 mt-1 font-mono text-[10px]">
                <div onClick={() => { setLoginEmail('doctor@medreport.ai'); setLoginPassword('doctor123'); }} className="cursor-pointer hover:text-cyan-300">
                  • Doctor: doctor@medreport.ai (pwd: doctor123)
                </div>
                <div onClick={() => { setLoginEmail('lab@medreport.ai'); setLoginPassword('lab123'); }} className="cursor-pointer hover:text-indigo-300">
                  • Lab Staff: lab@medreport.ai (pwd: lab123)
                </div>
                <div onClick={() => { setLoginEmail('ramesh.kumar@gmail.com'); setLoginPassword('patient123'); }} className="cursor-pointer hover:text-emerald-300">
                  • Patient: ramesh.kumar@gmail.com (pwd: patient123)
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Register Patient Modal (Doctor & Lab Staff) */}
      {showAddPatientModal && (
        <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4">
          <div className={`border rounded-2xl p-6 max-w-md w-full shadow-2xl space-y-4 ${
            theme === 'dark' ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200'
          }`}>
            <div className={`flex items-center justify-between pb-3 border-b ${
              theme === 'dark' ? 'border-slate-800' : 'border-slate-200'
            }`}>
              <div className="flex items-center gap-2">
                <UserPlus className="w-5 h-5 text-indigo-500" />
                <h3 className={`font-semibold text-base ${theme === 'dark' ? 'text-white' : 'text-slate-900'}`}>
                  Register New Patient
                </h3>
              </div>
              <button 
                onClick={() => setShowAddPatientModal(false)}
                className={`text-xs px-2.5 py-1 rounded transition ${
                  theme === 'dark' ? 'text-slate-400 hover:text-white bg-slate-800' : 'text-slate-600 hover:text-slate-900 bg-slate-100'
                }`}>
                Cancel
              </button>
            </div>

            <form onSubmit={handleCreatePatient} className="space-y-3">
              <div>
                <label className={`block text-xs font-medium mb-1 ${theme === 'dark' ? 'text-slate-300' : 'text-slate-700'}`}>
                  Full Name *
                </label>
                <input 
                  type="text"
                  required
                  placeholder="e.g. Anjali Sharma"
                  value={newPatientName}
                  onChange={(e) => setNewPatientName(e.target.value)}
                  className={`w-full border rounded-lg p-2.5 text-xs focus:outline-none focus:border-indigo-500 ${
                    theme === 'dark' ? 'bg-slate-950 border-slate-800 text-white' : 'bg-slate-50 border-slate-300 text-slate-800'
                  }`}
                />
              </div>

              <div>
                <label className={`block text-xs font-medium mb-1 ${theme === 'dark' ? 'text-slate-300' : 'text-slate-700'}`}>
                  Email Address *
                </label>
                <input 
                  type="email"
                  required
                  placeholder="anjali.sharma@example.com"
                  value={newPatientEmail}
                  onChange={(e) => setNewPatientEmail(e.target.value)}
                  className={`w-full border rounded-lg p-2.5 text-xs focus:outline-none focus:border-indigo-500 ${
                    theme === 'dark' ? 'bg-slate-950 border-slate-800 text-white' : 'bg-slate-50 border-slate-300 text-slate-800'
                  }`}
                />
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className={`block text-xs font-medium mb-1 ${theme === 'dark' ? 'text-slate-300' : 'text-slate-700'}`}>
                    Birth Year
                  </label>
                  <input 
                    type="number"
                    min="1920"
                    max="2026"
                    value={newPatientDob}
                    onChange={(e) => setNewPatientDob(e.target.value)}
                    className={`w-full border rounded-lg p-2.5 text-xs focus:outline-none focus:border-indigo-500 ${
                      theme === 'dark' ? 'bg-slate-950 border-slate-800 text-white' : 'bg-slate-50 border-slate-300 text-slate-800'
                    }`}
                  />
                </div>

                <div>
                  <label className={`block text-xs font-medium mb-1 ${theme === 'dark' ? 'text-slate-300' : 'text-slate-700'}`}>
                    Gender
                  </label>
                  <select 
                    value={newPatientSex}
                    onChange={(e) => setNewPatientSex(e.target.value)}
                    className={`w-full border rounded-lg p-2.5 text-xs focus:outline-none focus:border-indigo-500 ${
                      theme === 'dark' ? 'bg-slate-950 border-slate-800 text-white' : 'bg-slate-50 border-slate-300 text-slate-800'
                    }`}>
                    <option value="Male">Male</option>
                    <option value="Female">Female</option>
                    <option value="Other">Other</option>
                  </select>
                </div>
              </div>

              <div>
                <label className={`block text-xs font-medium mb-1 ${theme === 'dark' ? 'text-slate-300' : 'text-slate-700'}`}>
                  Medical Record Number (MRN)
                </label>
                <input 
                  type="text"
                  placeholder="Optional (Auto-generated if empty)"
                  value={newPatientMrn}
                  onChange={(e) => setNewPatientMrn(e.target.value)}
                  className={`w-full border rounded-lg p-2.5 text-xs focus:outline-none focus:border-indigo-500 ${
                    theme === 'dark' ? 'bg-slate-950 border-slate-800 text-white' : 'bg-slate-50 border-slate-300 text-slate-800'
                  }`}
                />
              </div>

              <div className={`p-3 rounded-lg text-[11px] leading-relaxed ${
                theme === 'dark' ? 'bg-indigo-950/40 text-indigo-300 border border-indigo-900/60' : 'bg-indigo-50 text-indigo-800 border border-indigo-200'
              }`}>
                ✓ Automatically generates encrypted ABDM ABHA token & DPDP Act 2023 consent record.
              </div>

              <button 
                type="submit" 
                disabled={addingPatient}
                className="w-full py-2.5 bg-gradient-to-r from-indigo-600 to-cyan-600 hover:from-indigo-500 hover:to-cyan-500 text-white rounded-lg text-xs font-semibold flex items-center justify-center gap-1.5 transition disabled:opacity-50 shadow-md">
                <UserPlus className="w-4 h-4" />
                {addingPatient ? 'Registering Patient...' : 'Complete Patient Registration'}
              </button>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
