import { useEffect, useRef } from 'react';
import { Link } from 'react-router-dom';
import { observeScrollReveals } from '../utils/motion';
import {
  Activity, ShieldCheck, FileText, AlertTriangle, Cpu, Lock,
  UploadCloud, TrendingUp, Download, ScanLine, Stethoscope, FlaskConical,
} from 'lucide-react';

const MODULES = [
  {
    icon: UploadCloud,
    title: 'Secure ingestion & bilingual OCR',
    body: 'PDF, PNG and JPEG up to 20 MB with MIME and header validation, OpenCV deskew and denoise, then Tesseract 5.4 in eng+hin. Anything below 75% confidence is flagged for manual QC.',
    accent: 'text-cyan-400',
  },
  {
    icon: ShieldCheck,
    title: 'PHI de-identification',
    body: 'Names, mobile numbers, Aadhaar, ABHA tokens, date of birth and pin codes are tokenised before any model sees the text, with the vault held separately for authorised re-identification.',
    accent: 'text-emerald-400',
  },
  {
    icon: ScanLine,
    title: 'Clinical NER & normalisation',
    body: 'Fine-tuned BioClinicalBERT extracts parameters, diagnoses and medications, normalised to ICD-10, SNOMED CT / LOINC and RxNorm with character offsets back to the source.',
    accent: 'text-indigo-400',
  },
  {
    icon: Cpu,
    title: 'Hybrid risk scoring + SHAP',
    body: 'Deterministic panic rules and a calibrated XGBoost classifier combine into a four-tier score, and TreeExplainer reports the exact marginal contribution of every biomarker.',
    accent: 'text-amber-400',
  },
  {
    icon: Stethoscope,
    title: 'Role-scoped dashboards',
    body: 'Clinicians work a prioritised queue and sign reports off, laboratory staff run the ingestion queue, patients read plain-language summaries and track trends over time.',
    accent: 'text-cyan-400',
  },
  {
    icon: Lock,
    title: 'Hash-chained audit log',
    body: 'Append-only records linked by SHA-256, so any edit or deletion breaks the chain and the integrity endpoint reports exactly which entry was tampered with.',
    accent: 'text-rose-400',
  },
];

const PIPELINE = [
  { step: '01', title: 'Upload', body: 'Encrypted at rest with AES-256-GCM before processing starts.' },
  { step: '02', title: 'Extract', body: 'Tesseract and Gemini multimodal read the panel; values are merged and deduplicated.' },
  { step: '03', title: 'De-identify', body: 'PHI is tokenised, then entities are normalised to ICD-10 / SNOMED / RxNorm.' },
  { step: '04', title: 'Score', body: 'Panic rules and XGBoost produce the composite tier; SHAP explains it.' },
  { step: '05', title: 'Dispatch', body: 'Critical findings push a WebSocket alert and the report exports as FHIR R4.' },
];

const COMPLIANCE = [
  { label: 'DPDP Act 2023', detail: 'Purpose-scoped consent with grant and revocation tracking' },
  { label: 'AES-256-GCM', detail: 'Every stored report encrypted before it is parsed' },
  { label: 'HL7 FHIR R4', detail: 'DiagnosticReportLab and Observation profiles, ABDM aligned' },
  { label: 'SHA-256 chain', detail: 'Tamper-evident audit trail with integrity verification' },
];

export default function HomePage() {
  const pageRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!pageRef.current) return;
    return observeScrollReveals(pageRef.current);
  }, []);

  return (
    <div ref={pageRef} className="mr-page">
      <div className="mr-scroll-progress" aria-hidden="true" />
      <nav className="mr-page-nav">
        <div className="flex items-center gap-3">
          <div className="mr-mark p-2 rounded-lg">
            <Activity className="w-5 h-5 text-white" />
          </div>
          <span className="mr-wordmark text-lg">MedReport AI</span>
          <span className="mr-label hidden sm:inline">2026-27-AIML-25</span>
        </div>
        <div className="flex items-center gap-2">
          <a href="#modules" className="mr-btn-ghost rounded-lg px-3 py-1.5 text-xs font-medium">Modules</a>
          <a href="#pipeline" className="mr-btn-ghost rounded-lg px-3 py-1.5 text-xs font-medium">Pipeline</a>
          <Link to="/login" className="mr-btn text-xs">Sign in</Link>
        </div>
      </nav>

      <header className="mr-hero">
        <div className="mr-hero-copy">
          <span className="mr-pill">
            <FileText className="w-3.5 h-3.5" />
            Laboratory report intelligence
          </span>
          <h1>
            From a photographed lab report to a
            <span className="mr-wordmark"> defensible clinical decision</span>
          </h1>
          <p className="mr-lead">
            MedReport AI reads CBC, lipid, glucose and renal panels in Hindi or English, strips identifying
            information before inference, normalises every value to standard terminology, and returns a
            four-tier risk score with the SHAP contribution of each biomarker behind it.
          </p>
          <div className="flex flex-wrap items-center gap-3">
            <Link to="/login" className="mr-btn px-4 py-2.5 text-sm">
              <ShieldCheck className="w-4 h-4" />
              Sign in to the workspace
            </Link>
            <a href="#pipeline" className="mr-btn-ghost rounded-lg px-4 py-2.5 text-sm font-semibold">
              See how a report is processed
            </a>
          </div>
          <dl className="mr-hero-stats">
            <div><dt>Composite score</dt><dd className="mr-metric">0&ndash;100</dd></div>
            <div><dt>Risk tiers</dt><dd className="mr-metric">4</dd></div>
            <div><dt>OCR languages</dt><dd className="mr-metric">eng + hin</dd></div>
          </dl>
        </div>

        <div className="mr-hero-panel">
          <div className="mr-hero-panel-head">
            <div className="flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 text-rose-400" />
              <span className="mr-label">Risk assessment preview</span>
            </div>
            <span className="mr-pill mr-pill-critical">Critical</span>
          </div>
          <div className="mr-score">
            <div className="mr-score-value mr-metric">86</div>
            <div className="mr-score-track">
              <i style={{ width: '26%' }} /><i style={{ width: '25%' }} /><i style={{ width: '25%' }} /><i style={{ width: '24%' }} />
            </div>
            <p className="text-xs">Low &middot; Moderate &middot; High &middot; Critical</p>
          </div>
          <ul className="mr-features">
            <li><span>Serum Potassium</span><b className="mr-metric">6.8 mEq/L</b></li>
            <li><span>Serum Creatinine</span><b className="mr-metric">4.6 mg/dL</b></li>
            <li><span>Fasting Blood Sugar</span><b className="mr-metric">188 mg/dL</b></li>
            <li><span>Hemoglobin</span><b className="mr-metric">8.2 g/dL</b></li>
          </ul>
          <div className="mr-hero-panel-foot">
            <TrendingUp className="w-3.5 h-3.5 text-cyan-400" />
            Panic rule R&#8321; triggered: potassium &ge; 6.2 mEq/L escalates the tier on its own.
          </div>
        </div>
      </header>

      <section id="modules" className="mr-section">
        <div className="mr-section-head mr-reveal">
          <h2>Six modules, one audit trail</h2>
          <p>Each module is independently testable and maps to the functional requirements in SRS v1.0.</p>
        </div>
        <div className="mr-grid-3">
          {MODULES.map((m) => (
            <article key={m.title} className="mr-tile mr-reveal">
              <m.icon className={`w-5 h-5 ${m.accent}`} />
              <h3>{m.title}</h3>
              <p>{m.body}</p>
            </article>
          ))}
        </div>
      </section>

      <section id="pipeline" className="mr-section">
        <div className="mr-section-head mr-reveal">
          <h2>What happens between upload and alert</h2>
          <p>A single report passes through five stages; every one of them writes to the hash-chained audit log.</p>
        </div>
        <ol className="mr-flow">
          {PIPELINE.map((s) => (
            <li key={s.step} className="mr-reveal">
              <span className="mr-flow-step mr-metric">{s.step}</span>
              <div>
                <h3>{s.title}</h3>
                <p>{s.body}</p>
              </div>
            </li>
          ))}
        </ol>
      </section>

      <section className="mr-section">
        <div className="mr-section-head mr-reveal">
          <h2>Compliance is a feature, not a footnote</h2>
          <p>Built for an Indian clinical context, where DPDP obligations and ABDM interoperability arrive together.</p>
        </div>
        <div className="mr-grid-4">
          {COMPLIANCE.map((c) => (
            <article key={c.label} className="mr-tile mr-tile-quiet mr-reveal">
              <h3 className="mr-display">{c.label}</h3>
              <p>{c.detail}</p>
            </article>
          ))}
        </div>
      </section>

      <section className="mr-section">
        <div className="mr-cta mr-reveal">
          <div>
            <h2>Three roles, three separate workspaces</h2>
            <p>Signing in resolves your role to the workspaces it is authorised to open &mdash; a patient never sees a
              clinician queue, and laboratory staff never see sign-off controls.</p>
          </div>
          <Link to="/login" className="mr-btn px-4 py-2.5 text-sm">
            <Download className="w-4 h-4" />
            Start with a demo account
          </Link>
        </div>
      </section>

      <footer className="mr-page-foot">
        <div className="flex items-center gap-2">
          <FlaskConical className="w-4 h-4 text-cyan-400" />
          <span>MedReport AI &middot; SKIT Jaipur &middot; RTU Kota &middot; Session 2026-27</span>
        </div>
        <Link to="/login" className="text-xs hover:underline">Sign in</Link>
      </footer>
    </div>
  );
}
