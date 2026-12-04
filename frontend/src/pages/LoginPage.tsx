import { useState, type FormEvent } from 'react';
import { Link } from 'react-router-dom';
import { Activity, AlertTriangle, Lock, ShieldCheck, Stethoscope, FlaskConical, User } from 'lucide-react';
import { ROLE_LABEL, signIn, type SessionUser } from '../auth/session';

// Demo identities from the project README. Each chip fills only its own role's
// credentials; the workspace a user lands in is decided after the API confirms
// their role, never by this selector.
const DEMO = [
  { role: 'doctor' as const, email: 'doctor@medreport.ai', password: 'doctor123', icon: Stethoscope },
  { role: 'lab_staff' as const, email: 'lab@medreport.ai', password: 'lab123', icon: FlaskConical },
  { role: 'patient' as const, email: 'ramesh.kumar@gmail.com', password: 'patient123', icon: User },
];

export default function LoginPage({ onAuthenticated }: { onAuthenticated: (user: SessionUser, token: string) => void }) {
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (busy) return;
    setBusy(true);
    setError('');
    const result = await signIn(email, password);
    if ('error' in result) {
      setError(result.error);
      setBusy(false);
      return;
    }
    onAuthenticated(result.user, result.token);
  };

  return (
    <div className="mr-auth">
      <aside className="mr-auth-aside">
        <Link to="/" className="flex items-center gap-3">
          <div className="mr-mark p-2 rounded-lg">
            <Activity className="w-5 h-5 text-white" />
          </div>
          <span className="mr-wordmark text-lg">MedReport AI</span>
        </Link>

        <h1>Sign in to your workspace</h1>
        <p className="mr-lead">
          Your role decides what you see. Clinicians get the risk queue and sign-off, laboratory staff get
          ingestion and QC, patients get their own records and consent register.
        </p>

        <ul className="mr-auth-points">
          <li><ShieldCheck className="w-4 h-4 text-emerald-400" /> PHI is tokenised before any model runs</li>
          <li><Lock className="w-4 h-4 text-cyan-400" /> Reports encrypted at rest with AES-256-GCM</li>
          <li><AlertTriangle className="w-4 h-4 text-rose-400" /> Panic-rule findings alert clinicians in real time</li>
        </ul>

        <p className="mr-auth-note">
          Session 2026-27 &middot; SKIT Jaipur &middot; RTU Kota
        </p>
      </aside>

      <main className="mr-auth-main">
        <form onSubmit={submit} className="mr-auth-card">
          <h2 className="mr-display">Credentials</h2>

          {error && (
            <div className="mr-auth-error" role="alert">
              <AlertTriangle className="w-4 h-4" />
              <span>{error}</span>
            </div>
          )}

          <label htmlFor="email">Email address</label>
          <input
            id="email"
            type="email"
            required
            autoComplete="username"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            placeholder="you@hospital.in"
            className="mr-field text-xs"
          />

          <label htmlFor="password">Password</label>
          <input
            id="password"
            type="password"
            required
            autoComplete="current-password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="••••••••"
            className="mr-field text-xs"
          />

          <button type="submit" disabled={busy} className="mr-btn mt-1 w-full py-2.5 text-sm">
            <Lock className="w-4 h-4" />
            {busy ? 'Authenticating…' : 'Sign in'}
          </button>

          <div className="mr-auth-demo">
            <p className="mr-label">Demo accounts</p>
            <div className="mr-auth-chips">
              {DEMO.map((d) => (
                <button
                  key={d.role}
                  type="button"
                  onClick={() => { setEmail(d.email); setPassword(d.password); setError(''); }}
                  className="mr-chip"
                >
                  <d.icon className="w-3.5 h-3.5" />
                  <span>{ROLE_LABEL[d.role]}</span>
                </button>
              ))}
            </div>
            <p className="mr-auth-hint">
              Fills the form only &mdash; the backend still has to accept the credentials.
            </p>
          </div>

          <Link to="/" className="mr-auth-back">Back to overview</Link>
        </form>
      </main>
    </div>
  );
}
