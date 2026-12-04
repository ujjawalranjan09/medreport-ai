# 11 — Frontend

`frontend/src/App.tsx` (~2,165 lines) + `frontend/src/main.tsx` + `vite.config.ts`.

---

## 1. Stack and build

| Item | Value |
|---|---|
| Framework | React 19 + TypeScript |
| Build | Vite 6, `tsc && vite build` |
| Charts | Recharts 2 |
| Icons | lucide-react |
| Styling | Tailwind via CDN in `index.html`, plus inline styles |
| Dev server | `http://localhost:5173` |
| Proxy | `/api` → `http://127.0.0.1:8001`, `/ws` → `ws://127.0.0.1:8001` with `ws: true` |

The SPA uses **relative** URLs (`/api/v1/...`), so it only works behind the Vite
proxy in dev or a reverse proxy in production. There is no configurable API base
URL.

---

## 2. Application shell

`App` holds all state; there is no router, no context, no state library.

### State

| State | Purpose |
|---|---|
| `currentUser` | Restored from `localStorage.user` on mount |
| `activeTab` | `'doctor' \| 'lab' \| 'patient' \| 'audit'` |
| `reports` | Report list |
| `selectedReport` | Detail payload |
| `patients` | Patient list |
| `trends` | Longitudinal biomarker data |
| `auditVerify` | Hash-chain verification result |
| `alerts` | Critical alerts |
| `uploadFile`, upload metadata | Lab upload form |
| `theme` | `'dark' \| 'light'`, persisted to `localStorage.theme` |

### Session

- On mount, reads `token` and `user` from `localStorage`; if present, sets
  `currentUser` and selects the tab for the role (`doctor` → doctor,
  `lab_staff` → lab, everyone else → patient).
- Login posts JSON to `/api/v1/auth/login`, stores `token` and `user`, and sets
  the tab by role.
- Logout clears both keys.
- There is no token refresh and no expiry handling; an expired token yields 401
  responses that surface as empty lists/error banners.

## 3. Tabs and capabilities

| Tab | Visible to | Contents |
|---|---|---|
| Doctor | `doctor`, `compliance` | Report queue, risk-tier cards, selected report detail, sign-off, Gemini re-analysis, FHIR export |
| Lab | `lab_staff`, `doctor` | Upload form, patient creation, report queue |
| Patient | everyone (label changes for patients) | Own reports, biomarkers, trends, patient-friendly narrative |
| Audit | `doctor`, `compliance` | Hash-chain verification result and alerts (the audit-log list endpoint is not called by the UI) |

Role gating is presentational: hiding a tab does not protect the endpoint. The
backend guards are the real control.

## 4. API calls made

| Action | Request |
|---|---|
| Login | `POST /api/v1/auth/login` |
| List reports | `GET /api/v1/reports` |
| Report detail | `GET /api/v1/reports/{id}` |
| Upload | `POST /api/v1/reports/upload` (FormData: `file`, `patient_id`, `ocr_lang`) |
| Sign off | `POST /api/v1/reports/{id}/signoff` |
| Re-analyze | `POST /api/v1/reports/{id}/analyze-gemini` |
| FHIR export | `GET /api/v1/reports/{id}/fhir`, then downloads the JSON |
| Alerts | `GET /api/v1/clinical/alerts` |
| Acknowledge | `POST /api/v1/clinical/alerts/ack` |
| Patients | `GET /api/v1/clinical/patients`, `POST /api/v1/clinical/patients` |
| Trends | `GET /api/v1/clinical/trends/{patient_id}` |
| Audit verify | `GET /api/v1/clinical/audit/verify` |

All authenticated calls send `Authorization: Bearer <localStorage.token>`.

There is **no polling loop**; data is fetched on mount, tab switch and explicit
refresh. After an upload the user must refresh or switch tabs to see the result.
The WebSocket alert channel is not opened by the SPA.

## 5. The two model cards

### `DengueNetV5Card({ dengueData, theme })`

Props: the combined inference object from `report.risk_assessment.dengue_prediction`
(or top-level `dengue_prediction`).

Displays:

- grade badge 0–3 with the matching colour (`green/yellow/orange/red`),
- `severity_label`, `confidence`, `active_expert`,
- class probability bars,
- panic alerts,
- clinical ratios (`PLI`, `NLR`, `TLP`, `SII`, `De_Ritis_Ratio`, `PCT`, `LHI`),
- extracted biomarkers,
- SHAP contributions (top 6),
- `model_info` version string.

### `MalariaNetV2Card({ malariaData, theme })`

Props: `malaria_prediction` — the malaria sub-object.

Displays:

- v2.2 badge and heading,
- grade badge and `severity_label`,
- **equivocal banner** when `screening_state === "equivocal"`, asking for RDT or
  microscopy confirmation,
- **reduced-CBC notice** when `reduced_cbc` is true, listing missing features from
  `input_completeness`,
- `detection_probability` and `confidence`,
- WHO severe criteria (`who_severe_criteria_met`),
- clinical flags,
- SHAP contributions,
- external-validation chips (AUC / sensitivity / specificity) from `model_info`,
- species context.

Both cards tolerate missing data: if the prop is null the card is not rendered by
the parent; internal fields use optional chaining and fallbacks.

## 6. Upload flow

1. User picks a file and a patient (or creates one first).
2. `FormData` is posted with `ocr_lang` (default `eng+hin`).
3. On success the UI shows the returned `report_id` / `job_id`; the pipeline runs
   in the background on the server.
4. The report list is not auto-refreshed; the user refreshes to see `QUEUED` →
   `PROCESSING` → `COMPLETED`.

Errors surface the backend `detail` string.

## 7. Patient view

- Report list limited by the backend to the patient's own reports.
- Biomarker trend chart from `/clinical/trends/{patient_id}` using Recharts.
- Patient-friendly explanation from `gemini_insights.patient_friendly_explanation`.
- The patient may trigger `analyze-gemini` on their own report.

## 8. Theme

- Defaults to `dark`, persisted in `localStorage.theme`.
- Toggle flips a `theme` state used for conditional classes and inline colours.
- Tailwind is loaded from CDN, so the production bundle does not contain the
  utility CSS; an offline deploy will lose styling.

## 9. Known gaps

1. **No routing.** Deep links do not exist; refresh always lands on the default
   tab. `selectedReport` is lost on refresh.
2. **No auto-refresh/polling** after upload; status changes require manual action.
3. **No WebSocket client**, despite the backend endpoint.
4. **No pagination** on reports, patients or alerts; the backend returns
   everything (audit is capped at 100).
5. **No optimistic UI or loading skeletons**; slow model calls block the view.
6. **Token in `localStorage`** — readable by any XSS. An httpOnly cookie would be
   safer.
7. **All UI in one file** — no component library, no shared types; the report
   payload is `any`, so backend shape changes are not caught by `tsc`.
8. **No error boundary**; a render error blanks the app.
9. **Bundle size** ~747 kB (existing Vite warning); Recharts dominates.

## 10. Running

```bash
cd frontend
npm install
npm run dev      # http://localhost:5173, proxies to :8001
npm run build    # tsc + vite build → dist/
npm run preview
```

The backend must be running on port 8001 for the proxy to work.

## 11. Related documents

- Response shapes the cards consume: [04-api-reference.md](04-api-reference.md)
- Model output fields: [08-ml-dengue.md](08-ml-dengue.md), [09-ml-malaria.md](09-ml-malaria.md)
