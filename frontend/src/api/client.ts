import { authHeader } from '../auth/session';

// Single typed fetch helper: every page goes through here so auth headers,
// error shaping and the /api/v1 base live in one place.
export async function apiFetch<T = any>(path: string, init: RequestInit = {}, token?: string): Promise<T> {
  const headers: Record<string, string> = { ...(init.headers as Record<string, string> | undefined) };
  if (token) headers['Authorization'] = `Bearer ${token}`;
  else Object.assign(headers, authHeader());
  const res = await fetch(path, { ...init, headers });
  if (!res.ok) throw new Error(`HTTP ${res.status} ${path}`);
  return res.json() as Promise<T>;
}
