import React, { useState, useEffect, useRef } from 'react';
import { closeTopLayer } from './utils/motion';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import HomePage from './pages/HomePage';
import DoctorDashboard from './pages/DoctorDashboard';
import LabDashboard from './pages/LabDashboard';
import PatientPortal from './pages/PatientPortal';
import AuditDashboard from './pages/AuditDashboard';
import { apiFetch } from './api/client';
import LoginPage from './pages/LoginPage';
import {
  HOME_PATH, LOGIN_PATH, ROLE_LABEL, VIEW_META, VIEW_ROUTE, authHeader, canManagePatients,
  canOpen, clearSession, homePathFor, readSession, viewForPath, viewsFor, writeSession,
  type SessionUser, type View,
} from './auth/session';
import { 
  Activity, ShieldCheck, FileText, AlertTriangle, CheckCircle, 
  UploadCloud, TrendingUp, Cpu, Lock, User, LogOut, Download, RefreshCw, Sparkles,
  Sun, Moon, UserPlus, Eye, LayoutDashboard
} from 'lucide-react';


export default function App() {
  const [currentUser, setCurrentUser] = useState<SessionUser | null>(null);
  const navigate = useNavigate();
  const { pathname } = useLocation();
  // Authorization: which workspace renders is decided by the URL crossed with the
  // role table in auth/session.ts, never by component state.
  const allowedViews = viewsFor(currentUser?.role);
  const routeView = viewForPath(pathname);
  const activeTab: View = routeView && allowedViews.includes(routeView) ? routeView : allowedViews[0] ?? 'patient';
  const [reports, setReports] = useState<any[]>([]);
  const [selectedReport, setSelectedReport] = useState<any>(null);
  const [patients, setPatients] = useState<any[]>([]);
  const [trends, setTrends] = useState<any>(null);
  const [riskTrends, setRiskTrends] = useState<any[]>([]);
  const [compareMode, setCompareMode] = useState(false);
  const [compareSelection, setCompareSelection] = useState<string[]>([]);
  const [compareResult, setCompareResult] = useState<any>(null);
  const [auditVerify, setAuditVerify] = useState<any>(null);
  const [alerts, setAlerts] = useState<any[]>([]);
  const [loading, setLoading] = useState(false);
  const [signOffNote, setSignOffNote] = useState('');
  const [uploadPatientId, setUploadPatientId] = useState('');
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [analyzingGemini, setAnalyzingGemini] = useState(false);
  const [showAddPatientModal, setShowAddPatientModal] = useState(false);
  const [newPatientName, setNewPatientName] = useState('');
  const [newPatientEmail, setNewPatientEmail] = useState('');
  const [newPatientDob, setNewPatientDob] = useState('1992');
  const [newPatientSex, setNewPatientSex] = useState('Male');
  const [newPatientMrn, setNewPatientMrn] = useState('');
  const [addingPatient, setAddingPatient] = useState(false);
  const addPatientDialogRef = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const dialog = addPatientDialogRef.current;
    if (!dialog) return;
    if (showAddPatientModal && !dialog.open) {
      dialog.showModal();
    } else if (!showAddPatientModal && dialog.open) {
      closeTopLayer(dialog);
    }
  }, [showAddPatientModal]);

  const requestCloseAddPatientModal = () => {
    closeTopLayer(addPatientDialogRef.current, () => setShowAddPatientModal(false));
  };
  const [theme, setTheme] = useState<'dark' | 'light'>(() => {
    return (localStorage.getItem('theme') as 'dark' | 'light') || 'dark';
  });

  const toggleTheme = () => {
    const nextTheme = theme === 'dark' ? 'light' : 'dark';
    setTheme(nextTheme);
    localStorage.setItem('theme', nextTheme);
  };

  // Authentication: a stored session is rehydrated, nothing more.
  useEffect(() => {
    const saved = readSession();
    if (saved) {
      setCurrentUser(saved.user);
      loadAllData(saved.token, saved.user);
    }
  }, []);

  // Authorization guard: signed-out visitors never reach a workspace, and a signed-in
  // user is moved off '/login' and off any view their role is not allowed to open.
  useEffect(() => {
    if (!currentUser) {
      if (routeView) navigate(LOGIN_PATH, { replace: true });
      return;
    }
    if (!routeView || !canOpen(currentUser.role, routeView)) {
      navigate(homePathFor(currentUser.role), { replace: true });
    }
  }, [currentUser, routeView, navigate]);

  // Called by LoginPage once the API has confirmed the credentials. Where the user
  // lands is decided here, from the authoritative role returned by the backend.
  const handleAuthenticated = (user: SessionUser, token: string) => {
    writeSession(token, user);
    setCurrentUser(user);
    loadAllData(token, user);
    navigate(homePathFor(user.role), { replace: true });
  };

  const handleLogout = () => {
    clearSession();
    setCurrentUser(null);
    setReports([]);
    setSelectedReport(null);
    navigate(LOGIN_PATH, { replace: true });
  };

  const getAuthHeaders = () => authHeader();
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

    // Patients cannot list all patients, so fetch their own trends directly
    if (currentUser.role === 'patient' && (currentUser as any).patient_id) {
      fetchTrends((currentUser as any).patient_id, headers);
    }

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
      const rtRes = await fetch(`/api/v1/clinical/risk-trends/${patientId}`, { headers });
      if (rtRes.ok) {
        const rtData = await rtRes.json();
        setRiskTrends(rtData.risk_trends || []);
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

  const handleDownloadSummaryPdf = async (reportId: string) => {
    try {
      const res = await fetch(`/api/v1/reports/${reportId}/summary-pdf`, {
        headers: getAuthHeaders()
      });
      if (res.ok) {
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `MedReport_Summary_${reportId.substring(0, 8)}.pdf`;
        a.click();
        URL.revokeObjectURL(url);
      } else {
        alert('PDF summary export failed for this report.');
      }
    } catch (e) { console.error(e); }
  };

  const toggleCompareReport = (r: any) => {
    setCompareSelection((prev) => {
      if (prev.includes(r.report_id)) return prev.filter((id) => id !== r.report_id);
      if (prev.length === 2) return [r.report_id];
      if (prev.length === 1) {
        const first = reports.find((x) => x.report_id === prev[0]);
        if (first && first.patient_id !== r.patient_id) {
          alert('Only reports from the same patient can be compared.');
          return prev;
        }
      }
      return [...prev, r.report_id];
    });
  };

  const handleCompareReports = async () => {
    if (compareSelection.length !== 2) return;
    try {
      const [a, b] = compareSelection;
      const res = await fetch(`/api/v1/reports/compare?report_a=${a}&report_b=${b}`, {
        headers: getAuthHeaders()
      });
      if (res.ok) {
        setCompareResult(await res.json());
      } else {
        const err = await res.json().catch(() => ({}));
        alert(`Comparison failed: ${err.detail || 'Unknown error'}`);
      }
    } catch (e) { console.error(e); }
  };

  const exitCompareMode = () => {
    setCompareMode(false);
    setCompareSelection([]);
    setCompareResult(null);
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
        requestCloseAddPatientModal();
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

  // Public surface: no workspace data is mounted until a session exists.
  if (!currentUser) {
    return (
      <div data-theme={theme} className="mr-shell min-h-screen">
        {pathname === LOGIN_PATH
          ? <LoginPage onAuthenticated={handleAuthenticated} />
          : <HomePage />}
      </div>
    );
  }

  return (
    <div data-theme={theme} className={`mr-shell flex h-full min-h-screen flex-col transition-colors duration-300 ${
      theme === 'dark' 
        ? 'bg-slate-950 text-slate-100' 
        : 'bg-slate-50 text-slate-800'
    }`}>
      {/* Header Bar */}
      <header className={`mr-header sticky top-0 z-50 flex flex-wrap items-center justify-between gap-x-5 gap-y-3 border-b px-5 py-3 backdrop-blur transition-colors sm:px-6 ${
        theme === 'dark' 
          ? 'border-slate-800 bg-slate-900/90' 
          : 'border-slate-200 bg-white/95 shadow-sm'
      }`}>
        <div className="flex items-center gap-3">
          <div className="mr-mark p-2 rounded-lg">
            <Activity className="w-6 h-6 text-white" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className={`mr-wordmark text-lg ${
                theme === 'dark' 
                  ? 'bg-gradient-to-r from-white via-slate-200 to-cyan-400 bg-clip-text text-transparent' 
                  : 'text-slate-900 font-extrabold'
              }`}>MedReport AI</span>
              <span className={`hidden whitespace-nowrap rounded-full border px-2 py-0.5 text-xs font-medium md:inline-block ${
                theme === 'dark' 
                  ? 'bg-cyan-950 text-cyan-400 border border-cyan-800' 
                  : 'bg-cyan-50 text-cyan-700 border border-cyan-200'
              }`}>2026-27-AIML-25</span>
            </div>
            <p className={`hidden text-xs lg:block ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
              DPDP Act 2023 Compliant • BioClinicalBERT NER • Hybrid XGBoost/SHAP • Gemini Insights
            </p>
          </div>
        </div>

        {/* Identity, not a switcher: the role comes from the verified session. */}
        <div className={`flex items-center gap-2 rounded-xl border px-3 py-1.5 ${
          theme === 'dark' ? 'bg-slate-900 border-slate-800' : 'bg-slate-100 border-slate-200'
        }`}>
          <ShieldCheck className={`w-4 h-4 ${theme === 'dark' ? 'text-cyan-400' : 'text-cyan-600'}`} />
          <span className={`text-xs font-semibold ${theme === 'dark' ? 'text-slate-200' : 'text-slate-700'}`}>
            {ROLE_LABEL[currentUser.role]}
          </span>
          <span className={`hidden text-[11px] lg:inline ${theme === 'dark' ? 'text-slate-500' : 'text-slate-500'}`}>
            {allowedViews.length} workspace{allowedViews.length === 1 ? '' : 's'}
          </span>
        </div>

        <div className="ml-auto flex items-center gap-3 text-xs">
          <div className="text-right">
            <div className={`font-semibold ${theme === 'dark' ? 'text-slate-200' : 'text-slate-800'}`}>
              {currentUser?.full_name || 'Not signed in'}
            </div>
            <div className={`capitalize flex items-center justify-end gap-1 ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
              <span className={`w-2 h-2 rounded-full ${currentUser ? 'bg-emerald-500 animate-pulse' : 'bg-rose-500'}`}></span>
              {currentUser?.role?.replace('_', ' ') || 'Guest'}
            </div>
          </div>
          {canManagePatients(currentUser.role) && (
            <button 
              onClick={() => setShowAddPatientModal(true)} 
              title="Register a new patient record"
              className="mr-btn text-xs gap-1.5">
              <UserPlus className="w-3.5 h-3.5" />
              <span>+ Add Patient</span>
            </button>
          )}

          <Link
            to={HOME_PATH}
            title="Product overview"
            className={`mr-btn-ghost hidden items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-medium transition sm:flex ${
              theme === 'dark' ? 'bg-slate-800 hover:bg-slate-700 text-slate-300' : 'bg-slate-200 hover:bg-slate-300 text-slate-700'
            }`}>
            <LayoutDashboard className="w-3.5 h-3.5" />
            <span>Overview</span>
          </Link>
          <button
            onClick={handleLogout}
            title="Sign out"
            className={`mr-btn-ghost flex items-center gap-1 rounded-lg px-2.5 py-1.5 transition ${
              theme === 'dark'
                ? 'bg-slate-800 hover:bg-rose-900/60 text-slate-300 hover:text-rose-200'
                : 'bg-slate-200 hover:bg-rose-100 text-slate-700 hover:text-rose-700'
            }`}>
            <LogOut className="w-3.5 h-3.5" />
            <span>Sign out</span>
          </button>
          <button 
            onClick={toggleTheme}
            className={`mr-btn-ghost p-2 rounded-lg transition flex items-center gap-1.5 ${theme === 'dark' ? 'bg-slate-800 hover:bg-slate-700 text-amber-300' : 'bg-slate-200 hover:bg-slate-300 text-amber-600'}`}
            title={`Switch to ${theme === 'dark' ? 'Bright / Light' : 'Dark'} Mode`}>
            {theme === 'dark' ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            <span className="hidden sm:inline font-medium text-[11px]">{theme === 'dark' ? 'Bright' : 'Dark'}</span>
          </button>
          <button onClick={() => loadAllData()} className={`mr-btn-ghost p-2 rounded-lg transition ${theme === 'dark' ? 'bg-slate-800 hover:bg-slate-700 text-slate-300' : 'bg-slate-200 hover:bg-slate-300 text-slate-700'}`} title="Refresh">
            <RefreshCw className="w-4 h-4" />
          </button>
        </div>
      </header>

      <div className="mr-stagger flex-1 px-5 py-6 sm:px-8 max-w-[86rem] w-full mx-auto space-y-6">
        {/* Real-Time Critical Alerts Banner (FR-22) */}
        {alerts.filter(a => !a.ack_at).length > 0 && (
          <div className="mr-alert p-4 rounded-xl bg-rose-950/60 border border-rose-800/80 flex items-start justify-between">
            <div className="flex items-start gap-3">
              <div className="p-2 bg-rose-600 rounded-lg text-white animate-bounce">
                <AlertTriangle className="w-5 h-5" />
              </div>
              <div>
                <h4 className="font-semibold text-rose-300 text-sm">Critical Clinical Alerts Requiring Physician Action</h4>
                <div className="space-y-1 mt-1 text-xs text-rose-200">
                  {alerts.filter(a => !a.ack_at).map(a => (
                    <div key={a.alert_id} className="mr-alert-item flex items-center gap-2">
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

        {/* Workspace navigation: one link per view this role may open. */}
        <nav
          aria-label="Workspace sections"
          className={`mr-tabs flex flex-wrap items-center gap-4 border-b text-sm font-medium ${
            theme === 'dark' ? 'border-slate-800' : 'border-slate-200'
          }`}
        >
          {allowedViews.map((v) => (
            <Link
              key={v}
              to={VIEW_ROUTE[v]}
              title={VIEW_META[v].blurb}
              aria-current={activeTab === v ? 'page' : undefined}
              className={`mr-tab flex items-center gap-2 px-2 pb-3 transition ${
                activeTab === v
                  ? 'is-active font-semibold ' + VIEW_META[v].accent
                  : theme === 'dark' ? 'text-slate-400 hover:text-slate-200' : 'text-slate-500 hover:text-slate-800'
              }`}
            >
              {v === 'doctor' && <Activity className="w-4 h-4" />}
              {v === 'lab' && <UploadCloud className="w-4 h-4" />}
              {v === 'patient' && <TrendingUp className="w-4 h-4" />}
              {v === 'audit' && <Lock className="w-4 h-4" />}
              {currentUser.role === 'patient' && v === 'patient' ? 'My Health Records & Trends' : VIEW_META[v].label}
            </Link>
          ))}
        </nav>
        {activeTab === 'doctor' && (
          <DoctorDashboard theme={theme} reports={reports} selectedReport={selectedReport} patients={patients} alerts={alerts} compareMode={compareMode} compareSelection={compareSelection} compareResult={compareResult} analyzingGemini={analyzingGemini} signOffNote={signOffNote} setSignOffNote={setSignOffNote} fetchReportDetails={fetchReportDetails} handleSignOff={handleSignOff} handleGeminiAnalyze={handleGeminiAnalyze} handleDownloadFHIR={handleDownloadFHIR} handleDownloadSummaryPdf={handleDownloadSummaryPdf} toggleCompareReport={toggleCompareReport} handleCompareReports={handleCompareReports} exitCompareMode={exitCompareMode} setCompareMode={setCompareMode} loadAllData={loadAllData} setCompareResult={setCompareResult} setShowAddPatientModal={setShowAddPatientModal} currentUser={currentUser} />
        )}
        {activeTab === 'lab' && (
          <LabDashboard theme={theme} reports={reports} patients={patients} loading={loading} uploadPatientId={uploadPatientId} setUploadPatientId={setUploadPatientId} uploadFile={uploadFile} setUploadFile={setUploadFile} handleUpload={handleUpload} onQCFinalized={() => loadAllData()} setShowAddPatientModal={setShowAddPatientModal} />
        )}
        {activeTab === 'patient' && (
          <PatientPortal theme={theme} currentUser={currentUser} reports={reports} selectedReport={selectedReport} patients={patients} trends={trends} riskTrends={riskTrends} fetchReportDetails={fetchReportDetails} fetchTrends={fetchTrends} handleDownloadFHIR={handleDownloadFHIR} handleDownloadSummaryPdf={handleDownloadSummaryPdf} setShowAddPatientModal={setShowAddPatientModal} />
        )}
        {activeTab === 'audit' && (
          <AuditDashboard theme={theme} auditVerify={auditVerify} />
        )}
      </div>


      <dialog
        ref={addPatientDialogRef}
        onCancel={(e) => {
          e.preventDefault();
          requestCloseAddPatientModal();
        }}
        onClick={(e) => {
          if (e.target === addPatientDialogRef.current) {
            requestCloseAddPatientModal();
          }
        }}
        aria-labelledby="add-patient-title"
        className={`mr-dialog ${
          theme === 'dark' ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200'
        }`}
      >
        <div className="p-6 space-y-4">
          <div className={`flex items-center justify-between pb-3 border-b ${
            theme === 'dark' ? 'border-slate-800' : 'border-slate-200'
          }`}>
            <div className="flex items-center gap-2">
              <UserPlus className="w-5 h-5 text-indigo-500" />
              <h3 id="add-patient-title" className={`font-semibold text-base ${theme === 'dark' ? 'text-white' : 'text-slate-900'}`}>
                Register New Patient
              </h3>
            </div>
            <button
              type="button"
              onClick={requestCloseAddPatientModal}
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
                className={`mr-field text-xs focus:border-indigo-500 ${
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
                className={`mr-field text-xs focus:border-indigo-500 ${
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
                  className={`mr-field text-xs focus:border-indigo-500 ${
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
                  className={`mr-field text-xs focus:border-indigo-500 ${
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
                className={`mr-field text-xs focus:border-indigo-500 ${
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
              className="mr-btn w-full py-2.5 text-xs font-semibold gap-1.5 disabled:opacity-50">
              <UserPlus className="w-4 h-4" />
              {addingPatient ? 'Registering Patient...' : 'Complete Patient Registration'}
            </button>
          </form>
        </div>
      </dialog>
    </div>
  );
}

