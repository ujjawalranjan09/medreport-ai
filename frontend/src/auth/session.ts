// Authentication (who you are) and authorization (what you may open) are kept in
// separate places on purpose: signIn()/readSession() deal with credentials and the
// token, while ROLE_VIEWS is the only table that decides which workspace a role can
// reach. Nothing else in the app hard-codes a role check.

export type Role = 'doctor' | 'compliance' | 'lab_staff' | 'patient';
export type View = 'doctor' | 'lab' | 'patient' | 'audit';

export interface SessionUser {
  user_id: string;
  full_name: string;
  email: string;
  role: Role;
  patient_id: string | null;
}

export const HOME_PATH = '/';
export const LOGIN_PATH = '/login';

export const VIEW_ROUTE: Record<View, string> = {
  doctor: '/doctor',
  lab: '/lab',
  patient: '/patient',
  audit: '/audit',
};

export const VIEW_META: Record<View, { label: string; short: string; blurb: string; accent: string }> = {
  doctor: { label: 'Clinician Decision Support', short: 'Clinician', blurb: 'Prioritised risk queue, SHAP explanations, sign-off', accent: 'text-cyan-500' },
  lab: { label: 'Laboratory Ingestion & QC', short: 'Laboratory', blurb: 'Upload reports, OCR confidence, manual QC review', accent: 'text-indigo-500' },
  patient: { label: 'Health Records & Trends', short: 'My Health', blurb: 'Plain-language summaries, biomarker trends, consent', accent: 'text-emerald-500' },
  audit: { label: 'DPDP & Audit Chain', short: 'Governance', blurb: 'Consent register, hash-chained audit log, integrity check', accent: 'text-amber-500' },
};

// Order matters: the first entry is where that role lands after signing in.
export const ROLE_VIEWS: Record<Role, View[]> = {
  doctor: ['doctor', 'lab', 'patient', 'audit'],
  compliance: ['doctor', 'audit'],
  lab_staff: ['lab', 'patient'],
  patient: ['patient'],
};

export const ROLE_LABEL: Record<Role, string> = {
  doctor: 'Doctor / Clinician',
  compliance: 'Compliance Officer',
  lab_staff: 'Laboratory Staff',
  patient: 'Patient',
};

export function viewsFor(role?: Role | null): View[] {
  return role ? ROLE_VIEWS[role] ?? [] : [];
}

export function canOpen(role: Role | null | undefined, view: View): boolean {
  return viewsFor(role).includes(view);
}

// Patient registration is a staff action; keeping it here stops components from
// re-deriving the rule from a raw role string.
export function canManagePatients(role: Role | null | undefined): boolean {
  return role === 'doctor' || role === 'lab_staff' || role === 'compliance';
}

export function homePathFor(role?: Role | null): string {
  const first = viewsFor(role)[0];
  return first ? VIEW_ROUTE[first] : LOGIN_PATH;
}

export function viewForPath(pathname: string): View | null {
  const entry = (Object.entries(VIEW_ROUTE) as [View, string][]).find(([, path]) => path === pathname);
  return entry ? entry[0] : null;
}

export function readSession(): { token: string; user: SessionUser } | null {
  const token = localStorage.getItem('token');
  const raw = localStorage.getItem('user');
  if (!token || !raw) return null;
  try {
    return { token, user: JSON.parse(raw) as SessionUser };
  } catch {
    clearSession();
    return null;
  }
}

export function writeSession(token: string, user: SessionUser): void {
  localStorage.setItem('token', token);
  localStorage.setItem('user', JSON.stringify(user));
}

export function clearSession(): void {
  localStorage.removeItem('token');
  localStorage.removeItem('user');
}

export function authHeader(token?: string | null): Record<string, string> {
  const active = token ?? localStorage.getItem('token');
  return active ? { Authorization: `Bearer ${active}` } : {};
}

// Authentication only: exchanges credentials for a token. It never decides where
// the user goes afterwards — the caller routes based on the returned role.
// Exactly one branch is populated; callers test it with `'user' in result`.
export type SignInResult =
  | { user: SessionUser; token: string }
  | { error: string };

export async function signIn(email: string, password: string): Promise<SignInResult> {
  try {
    const res = await fetch('/api/v1/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, password }),
    });
    if (!res.ok) {
      const detail = await res.json().catch(() => null);
      return { error: detail?.detail || 'Sign in failed. Please check your credentials.' };
    }
    const data = await res.json();
    return { user: data.user, token: data.access_token };
  } catch (err) {
    return { error: err instanceof Error ? err.message : 'Network error during sign in.' };
  }
}
