import React from 'react';
import {
  Activity, ShieldCheck, FileText, AlertTriangle, CheckCircle,
  UploadCloud, TrendingUp, Cpu, Lock, User, LogOut, Download, RefreshCw, Sparkles,
  Sun, Moon, UserPlus, Eye, LayoutDashboard
} from 'lucide-react';
import { canManagePatients } from '../auth/session';
import { RiskTrendChart } from '../components/RiskTrendChart';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, LineChart, Line, CartesianGrid, ReferenceLine, Cell } from 'recharts';
import { DiseaseModelGrid } from '../components/DiseaseModelCard';

export default function PatientPortal(props: any) {
  const {
  theme, currentUser, reports, selectedReport, patients, trends, riskTrends,
  fetchReportDetails, fetchTrends, handleDownloadFHIR, handleDownloadSummaryPdf, setShowAddPatientModal,
} = props;
  return (
  <>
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
        {canManagePatients(currentUser.role) && (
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

      {riskTrends.length > 0 && <RiskTrendChart points={riskTrends} theme={theme} />}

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
                  Rule index: <strong className="text-cyan-500">{r.triage_index ?? r.composite_score ?? '--'}</strong> / 100 (not a probability)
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
                <button 
                  onClick={() => handleDownloadSummaryPdf(selectedReport.report_id)}
                  className="px-3 py-1.5 bg-emerald-600 hover:bg-emerald-500 text-white rounded-lg text-xs font-medium flex items-center gap-1.5 transition">
                  <FileText className="w-3.5 h-3.5" /> Download PDF Summary
                </button>
              </div>
            </div>

            {/* DengueNet v5 Calibrated Dual-Expert AI Prediction Card */}
            <div className="mb-4">
              <DiseaseModelGrid report={selectedReport} theme={theme} />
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
                    <th className="mr-btn-ghost p-2.5 rounded-lg">Parameter</th>
                    <th className="mr-btn-ghost p-2.5 rounded-lg">Observed Value</th>
                    <th className="mr-btn-ghost p-2.5 rounded-lg">Reference Range</th>
                    <th className="mr-btn-ghost p-2.5 rounded-lg">Status Flag</th>
                    <th className="mr-btn-ghost p-2.5 rounded-lg">ICD-10 Code</th>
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
                      <td className="mr-btn-ghost p-2.5 rounded-lg">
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
  <div className="mr-panel space-y-6">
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
          {canManagePatients(currentUser.role) && (
            <button 
              onClick={() => setShowAddPatientModal(true)}
              className="px-2.5 py-2 text-xs font-semibold rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white flex items-center gap-1 shadow-sm transition">
              <UserPlus className="w-3.5 h-3.5" /> + Add Patient
            </button>
          )}
        </div>
      </div>

      {riskTrends.length > 0 && <RiskTrendChart points={riskTrends} theme={theme} />}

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
  </>
  );
}
