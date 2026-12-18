import React from 'react';
import {
  Activity, ShieldCheck, FileText, AlertTriangle, CheckCircle,
  UploadCloud, TrendingUp, Cpu, Lock, User, LogOut, Download, RefreshCw, Sparkles,
  Sun, Moon, UserPlus, Eye, LayoutDashboard
} from 'lucide-react';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, ReferenceLine, Cell } from 'recharts';
import { CompareResultPanel } from '../components/CompareResultPanel';
import { DiseaseModelGrid } from '../components/DiseaseModelCard';
import { apiFetch } from '../api/client';

export default function DoctorDashboard(props: any) {
  const {
  theme, reports, selectedReport, patients, alerts, compareMode, compareSelection, compareResult,
  analyzingGemini, signOffNote, setSignOffNote,
  fetchReportDetails, handleSignOff, handleGeminiAnalyze, handleDownloadFHIR, handleDownloadSummaryPdf,
  toggleCompareReport, handleCompareReports, exitCompareMode, setCompareMode, loadAllData, setCompareResult, setShowAddPatientModal,
} = props;
  return (
  <div className="mr-panel grid grid-cols-1 lg:grid-cols-3 gap-6">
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
            onClick={() => (compareMode ? exitCompareMode() : setCompareMode(true))}
            className={`px-2.5 py-1 text-xs font-semibold rounded-lg border flex items-center gap-1 transition ${
              compareMode ? 'bg-cyan-600 text-white border-cyan-500' : 'border-slate-600 text-slate-300 hover:bg-slate-800/40'
            }`}>
            <Eye className="w-3 h-3" /> {compareMode ? 'Exit Compare' : 'Compare'}
          </button>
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
          const compareIdx = compareSelection.indexOf(r.report_id);

          return (
            <div 
              key={r.report_id} 
              onClick={() => (compareMode ? toggleCompareReport(r) : fetchReportDetails(r.report_id))}
              className={`p-3 rounded-lg border cursor-pointer transition ${
                compareMode && compareIdx !== -1
                  ? theme === 'dark' ? 'border-cyan-500 bg-cyan-950/30 ring-1 ring-cyan-500' : 'border-cyan-500 bg-cyan-50/80 ring-1 ring-cyan-500'
                  : isSelected 
                  ? theme === 'dark' ? 'border-cyan-500 bg-cyan-950/30' : 'border-cyan-500 bg-cyan-50/80 ring-1 ring-cyan-500'
                  : theme === 'dark' ? 'border-slate-800 bg-slate-900/60 hover:bg-slate-800/80' : 'border-slate-200 bg-slate-50 hover:bg-slate-100'
              }`}>
              <div className="flex items-center justify-between">
                <span className={`font-medium text-xs flex items-center gap-1.5 ${theme === 'dark' ? 'text-slate-200' : 'text-slate-800'}`}>
                  {compareMode && (
                    <span className={`w-4 h-4 rounded border flex items-center justify-center text-[9px] font-bold ${
                      compareIdx !== -1 ? 'bg-cyan-500 border-cyan-400 text-slate-950' : 'border-slate-500'
                    }`}>{compareIdx !== -1 ? compareIdx + 1 : ''}</span>
                  )}
                  {r.patient_name}
                </span>
                <span className={`text-[10px] px-2 py-0.5 rounded-full font-bold uppercase ${
                  isCritical ? 'bg-rose-950 text-rose-400 border border-rose-800' :
                  isHigh ? 'bg-amber-950 text-amber-400 border border-amber-800' :
                  r.risk_tier === 'Low' ? 'bg-emerald-950 text-emerald-400 border border-emerald-800' :
                  'bg-slate-900 text-slate-400 border border-slate-700'
                }`}>
                  {r.risk_tier || 'Pending'}
                </span>
              </div>
              <div className={`mt-1 flex items-center justify-between text-[11px] ${
                theme === 'dark' ? 'text-slate-400' : 'text-slate-500'
              }`}>
                <span>Rule index: <strong className={theme === 'dark' ? 'text-slate-200' : 'text-slate-800'}>{r.triage_index ?? r.composite_score ?? '--'}</strong> / 100 (not a probability)</span>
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

      {compareMode && (
        <div className={`pt-3 mt-2 border-t flex items-center justify-between ${
          theme === 'dark' ? 'border-slate-800' : 'border-slate-200'
        }`}>
          <span className={`text-[11px] ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
            {compareSelection.length}/2 reports selected
          </span>
          <button
            onClick={handleCompareReports}
            disabled={compareSelection.length !== 2}
            className="px-3 py-1.5 text-xs font-semibold rounded-lg bg-cyan-600 hover:bg-cyan-500 disabled:opacity-40 disabled:cursor-not-allowed text-white transition">
            Compare Reports
          </button>
        </div>
      )}
    </div>

    {compareResult && (
      <CompareResultPanel result={compareResult} theme={theme} onClose={() => setCompareResult(null)} />
    )}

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
                <div className={`text-xs ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>Rule Triage Index</div>
                <div className="text-lg font-bold text-indigo-500">{selectedReport.risk_assessment?.triage_index ?? selectedReport.risk_assessment?.composite_score ?? '—'}</div>
              </div>
              <div className={`text-center p-3 rounded-lg border ${
                theme === 'dark' ? 'bg-slate-950 border-slate-800' : 'bg-slate-50 border-slate-200'
              }`}>
                <div className={`text-xs ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>Composed triage (legacy mirror)</div>
                <div className={`mr-metric text-2xl font-black ${
                  selectedReport.risk_assessment?.risk_tier === 'Critical' ? 'text-rose-500' :
                  selectedReport.risk_assessment?.risk_tier === 'High' ? 'text-amber-500' :
                  selectedReport.risk_assessment?.risk_tier === 'Low' ? 'text-emerald-500' : 'text-slate-400'
                }`}>
                  {selectedReport.risk_assessment?.triage_level ?? selectedReport.risk_assessment?.risk_tier ?? 'Unknown'}
                </div>
                <div className="text-[10px] text-slate-400">index {selectedReport.risk_assessment?.triage_index ?? '—'} / 100 · not a probability</div>
              </div>
            </div>
            {(selectedReport.risk_assessment?.abstained || selectedReport.risk_assessment?.rule_status === 'partial') && (
              <div className={`w-full text-xs rounded-lg px-3 py-2 border ${theme === 'dark' ? 'bg-amber-950/40 border-amber-800 text-amber-200' : 'bg-amber-50 border-amber-300 text-amber-800'}`}>
                Incomplete panel — rule status: {selectedReport.risk_assessment?.rule_status ?? 'abstained'}.
                Missing core analytes are not normal results. {selectedReport.risk_assessment?.abstained ? 'No overall triage was issued.' : 'Overall triage remains Unknown unless a model head drove it.'}
                {selectedReport.risk_assessment?.provenance?.legacy_score_label ? ` Legacy score: ${selectedReport.risk_assessment.provenance.legacy_score_label}.` : ''}
              </div>
            )}
            <div className="flex items-center gap-2">
              <button 
                onClick={handleGeminiAnalyze}
                disabled={analyzingGemini}
                className="mr-btn text-xs font-medium gap-1.5 disabled:opacity-50">
                <Activity className={`w-3.5 h-3.5 ${analyzingGemini ? 'animate-spin' : ''}`} />
                {analyzingGemini ? 'Evaluating Report...' : 'Re-Evaluate Report'}
              </button>
              <button 
                onClick={() => handleDownloadFHIR(selectedReport.report_id)}
                className="px-3 py-2 bg-indigo-600 hover:bg-indigo-500 rounded-lg text-xs font-medium flex items-center gap-1.5 transition">
                <Download className="w-3.5 h-3.5" /> Export FHIR R4
              </button>
              <button 
                onClick={() => handleDownloadSummaryPdf(selectedReport.report_id)}
                className="px-3 py-2 bg-emerald-600 hover:bg-emerald-500 rounded-lg text-xs font-medium flex items-center gap-1.5 transition">
                <FileText className="w-3.5 h-3.5" /> PDF Summary
              </button>
            </div>
          </div>

          <DiseaseModelGrid report={selectedReport} theme={theme} />

          {/* Immutable model-version snapshot + regulatory class (CDSCO MDR 2017) */}
          {selectedReport.risk_assessment?.model_versions && (
            <div className={`p-4 rounded-xl border text-xs space-y-2 ${theme === 'dark' ? 'bg-slate-900 border-slate-800 text-slate-300' : 'bg-white border-slate-200 text-slate-700'}`}>
              <div className="font-semibold text-[11px] uppercase tracking-wide">Model versions · {selectedReport.risk_assessment.regulatory_classification || 'NON_DEVICE_CDS_AND_SHADOW_SAMD'}</div>
              <div className="flex flex-wrap gap-1.5">
                {Object.entries(selectedReport.risk_assessment.model_versions).map(([k, v]: any) => (
                  <span key={k} className={`px-2 py-0.5 rounded-full border ${theme === 'dark' ? 'border-slate-700 bg-slate-950' : 'border-slate-300 bg-slate-50'}`}>
                    {k}: {v?.version || '—'} · {v?.mode || '—'} · {v?.regulatory_class || '—'}{v?.artifact_sha256 ? ` · ${(v.artifact_sha256 as string).slice(0, 8)}…` : ''}
                  </span>
                ))}
              </div>
            </div>
          )}

          {/* Structured clinician override (original output stays intact) */}
          <ClinicianOverrideForm report={selectedReport} theme={theme} onDone={() => loadAllData?.()} />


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
                    <th className="mr-btn-ghost p-2.5 rounded-lg">Parameter</th>
                    <th className="mr-btn-ghost p-2.5 rounded-lg">Observed Value</th>
                    <th className="mr-btn-ghost p-2.5 rounded-lg">Reference Range</th>
                    <th className="mr-btn-ghost p-2.5 rounded-lg">Status Flag</th>
                    <th className="mr-btn-ghost p-2.5 rounded-lg">ICD-10 Code</th>
                    <th className="mr-btn-ghost p-2.5 rounded-lg">SNOMED / LOINC</th>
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
                      <td className="mr-btn-ghost p-2.5 rounded-lg">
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
              className={`mr-field text-xs focus:border-cyan-500 ${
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
  );
}


function ClinicianOverrideForm({ report, theme, onDone }: { report: any; theme: string; onDone?: () => void }) {
  const [tier, setTier] = React.useState('High');
  const [reason, setReason] = React.useState('CLINICAL_CONTEXT');
  const [rationale, setRationale] = React.useState('');
  const [busy, setBusy] = React.useState(false);
  const [msg, setMsg] = React.useState('');
  const submit = async () => {
    if (!rationale.trim()) { setMsg('Rationale is required.'); return; }
    setBusy(true);
    try {
      const { createOverride } = await import('../api/reports');
      await createOverride(report.report_id, { overridden_risk_tier: tier, reason_code: reason, rationale });
      setMsg('Override recorded. Original model output preserved.');
      onDone?.();
    } catch (e: any) { setMsg(`Failed: ${e?.message || e}`); }
    finally { setBusy(false); }
  };
  return (
    <div className={`p-4 rounded-xl border space-y-3 ${theme === 'dark' ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200'}`}>
      <div className={`text-xs font-semibold ${theme === 'dark' ? 'text-slate-200' : 'text-slate-800'}`}>Clinician Override</div>
      <div className="flex flex-wrap gap-2">
        <select value={tier} onChange={(e) => setTier(e.target.value)} className="text-xs px-2 py-1.5 rounded-lg border border-slate-600 bg-transparent">
          {['Low','Moderate','High','Critical','Unknown'].map((t) => <option key={t} value={t}>{t}</option>)}
        </select>
        <select value={reason} onChange={(e) => setReason(e.target.value)} className="text-xs px-2 py-1.5 rounded-lg border border-slate-600 bg-transparent">
          {['CLINICAL_CONTEXT','OCR_ARTIFACT','LAB_ERROR','GUIDELINE_EXCEPTION','OTHER'].map((r) => <option key={r} value={r}>{r}</option>)}
        </select>
      </div>
      <textarea value={rationale} onChange={(e) => setRationale(e.target.value)} rows={2}
        placeholder="Rationale (required, auditable)"
        className={`w-full text-xs rounded-lg border px-2.5 py-2 bg-transparent ${theme === 'dark' ? 'border-slate-700 text-slate-200' : 'border-slate-300 text-slate-800'}`} />
      <button onClick={submit} disabled={busy} className="mr-btn text-xs px-3 py-1.5 disabled:opacity-50">{busy ? 'Recording…' : 'Record Override'}</button>
      {msg && <div className="text-[11px] text-slate-400">{msg}</div>}
    </div>
  );
}
