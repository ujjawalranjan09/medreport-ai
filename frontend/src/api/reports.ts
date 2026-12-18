import { apiFetch } from './client';

export interface QCEntityEdit { entity_id: string; parameter_name?: string; raw_value?: string; numeric_value?: number; unit?: string }
export interface OverrideRequest { overridden_risk_tier: string; overridden_triage_level?: string | null; reason_code: string; rationale: string }

export const listReports = (token?: string) => apiFetch('/api/v1/reports', {}, token);
export const getReport = (id: string, token?: string) => apiFetch(`/api/v1/reports/${id}`, {}, token);

export function patchQCEntities(reportId: string, entities: QCEntityEdit[], token?: string) {
  return apiFetch(`/api/v1/reports/${reportId}/qc/entities`, {
    method: 'PATCH', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ entities }),
  }, token);
}

export function createOverride(reportId: string, body: OverrideRequest, token?: string) {
  return apiFetch(`/api/v1/reports/${reportId}/override`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  }, token);
}
