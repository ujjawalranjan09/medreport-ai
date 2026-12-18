# 11 — Frontend

`frontend/src/App.tsx` (~700 lines, shell/router) + `frontend/src/pages/` + `frontend/src/api/` +
`frontend/src/components/DiseaseModelCard.tsx` + `frontend/src/auth/session.ts` +
`frontend/src/styles/theme.css` + `frontend/src/main.tsx` + `vite.config.ts`.

---

## 1. Stack and build

| Item | Value |
|---|---|
| Framework | React 19 + TypeScript |
| Routing | react-router-dom (`BrowserRouter` in `main.tsx`) |
| Build | Vite 6, `tsc && vite build` |
| Charts | Recharts 2 |
| Icons | lucide-react |
| Styling | Tailwind via CDN in `index.html` + design tokens in `src/styles/theme.css` |
| Dev server | `http://localhost:5173` |
| Proxy | `/api` → `http://127.0.0.1:8001`, `/ws` → `ws://127.0.0.1:8001` with `ws: true` |

The SPA uses **relative** URLs (`/api/v1/...`), so it only works behind the Vite
proxy in dev or a reverse proxy in production. There is no configurable API base
URL.

Because routing is client-side, a production host must fall back to `index.html`
for `/login`, `/doctor`, `/lab`, `/patient` and `/audit`.

---

## 2. Authentication and authorization

Two modules, deliberately not merged:

| Concern | Where | What it knows |
|---|---|---|
| Authentication — who you are | `src/auth/session.ts`: `signIn()`, `readSession()`, `writeSession()`, `clearSession()`, `authHeader()` | credentials, the bearer token, `localStorage` |
| Authorization — what you may open | `src/auth/session.ts`: `ROLE_VIEWS`, `viewsFor()`, `canOpen()`, `homePathFor()`, `viewForPath()`, `canManagePatients()` | role → workspace map, never credentials |

`ROLE_VIEWS` is the only place a role is mapped to screens:

```ts
doctor:     ['doctor', 'lab', 'patient', 'audit']   // lands on /doctor
compliance: ['doctor', 'audit']                     // lands on /doctor
lab_staff:  ['lab', 'patient']                      // lands on /lab
patient:    ['patient']                             // lands on /patient
```

The first entry of each list is the landing route, so `handleAuthenticated()` in
`App.tsx` navigates with `homePathFor(user.role)` using the role returned by the
API — the login page never decides where a user goes.

### Routes

| Path | Requires | Renders |
|---|---|---|
| `/` | nothing | `pages/HomePage.tsx` — public overview |
| `/login` | nothing | `pages/LoginPage.tsx` — credentials form |
| `/doctor` | role in `doctor`, `compliance` | Clinician decision-support workspace |
| `/lab` | role in `doctor`, `lab_staff` | Ingestion & QC workspace |
| `/patient` | any signed-in role | Records & trends workspace |
| `/audit` | role in `doctor`, `compliance` | Consent register + hash-chain audit |

An `effect` in `App.tsx` enforces the table: signed-out visitors on a workspace
path are sent to `/login`, and a signed-in user on `/`, `/login` or a path their
role cannot open is sent to `homePathFor(role)`. Until that redirect lands, the
public page is what renders — no workspace component mounts without a session.
The backend remains the real control; the route guard only prevents rendering.

## 3. Application shell

`App` holds the data state; the *view* is derived from the URL, not from state.

### State

| State | Purpose |
|---|---|
| `currentUser` | `SessionUser \| null`, restored with `readSession()` on mount |
| `pathname` | `useLocation()`; `activeTab` is derived from it via `viewForPath()` |
| `reports` | Report list |
| `selectedReport` | Detail payload |
| `patients` | Patient list |
| `trends` | Longitudinal biomarker data |
| `auditVerify` | Hash-chain verification result |
| `alerts` | Critical alerts |
| `uploadFile`, upload metadata | Lab upload form |
| `theme` | `'dark' \| 'light'`, persisted to `localStorage.theme` |

`activeTab` is no longer settable by a button; it equals the route when the role
may open that route, otherwise the role's first allowed view.

### Session

- On mount, `readSession()` rehydrates `token` + `user` from `localStorage`.
  There is **no automatic demo login** any more — with no session the app renders
  the public landing page.
- Sign-in goes through `signIn()`, which only returns a token and user; `App`
  stores them and routes by role.
- Logout calls `clearSession()`, drops the report state and navigates to `/login`.
- There is no token refresh and no expiry handling; an expired token yields 401
  responses that surface as empty lists/error banners, and the guard sends the
  user to `/login` only after an explicit sign-out.

## 4. Workspaces and capabilities

| Workspace | Landable by | Contents |
|---|---|---|
| `/doctor` | `doctor`, `compliance` | Report queue, risk-tier cards, selected report detail, sign-off, Gemini re-analysis, FHIR export |
| `/lab` | `doctor`, `lab_staff` | Upload form, patient creation, report queue |
| `/patient` | every role (`patient` lands here) | Own reports, biomarkers, trends, patient-friendly narrative |
| `/audit` | `doctor`, `compliance` | Hash-chain verification result and alerts (the audit-log list endpoint is not called by the UI) |

Lab staff no longer get an audit tab: `GET /clinical/audit/verify` accepts only
`doctor` and `compliance`, so the previous tab led to a 403.

Navigation between them is a row of `Link`s generated from `viewsFor(role)`;
there are no role-switching buttons in the header — only a badge with the role
from the verified session and the number of workspaces it unlocks.

## 5. API calls made

| Action | Request |
|---|---|
| Login | `POST /api/v1/auth/login` (from `pages/LoginPage.tsx` via `signIn()`) |
| List reports | `GET /api/v1/reports` |
| Report detail | `GET /api/v1/reports/{id}` |
| Upload | `POST /api/v1/reports/upload` (FormData: `file`, `patient_id`, `ocr_lang`) |
| Sign off | `POST /api/v1/reports/{id}/signoff` |
| Re-analyze | `POST /api/v1/reports/{id}/analyze-gemini` |
| Patient summary PDF | `GET /api/v1/reports/{id}/summary-pdf` — blob download named `MedReport_Summary_<id>.pdf`; alerts on failure |
| Compare reports | `GET /api/v1/reports/compare?report_a=<id>&report_b=<id>` (doctor workspace compare mode) |
| FHIR export | `GET /api/v1/reports/{id}/fhir`, then downloads the JSON |
| Alerts | `GET /api/v1/clinical/alerts` |
| Acknowledge | `POST /api/v1/clinical/alerts/ack` |
| Patients | `GET /api/v1/clinical/patients`, `POST /api/v1/clinical/patients` |
| Biomarker trends | `GET /api/v1/clinical/trends/{patient_id}` |
| Risk trends | `GET /api/v1/clinical/risk-trends/{patient_id}` |
| Audit verify | `GET /api/v1/clinical/audit/verify` |
| ML model metadata | `GET /api/v1/ml/metadata` (from `DiseaseModelCard.tsx`, once per session) |
| ML model card | `GET /api/v1/ml/cards/{key}` (link on each card, opened in a new tab) |

All authenticated calls send `Authorization: Bearer <localStorage.token>`.

There is **no polling loop**; data is fetched on mount, tab switch and explicit
refresh. After an upload the user must refresh or switch tabs to see the result.
The WebSocket alert channel is not opened by the SPA.

### Report comparison (doctor workspace)

The report queue has a Compare mode (the `Compare` / `Exit Compare` toggle).
Select exactly two reports for the same patient; the `Compare Reports` action
stays disabled until two are chosen. `handleCompareReports` calls
`GET /api/v1/reports/compare` and passes the result to `CompareResultPanel`,
which renders one row per marker with baseline and current values, absolute and
percentage delta, and the `NEW` / `REMOVED` / `IMPROVED` / `WORSENED` /
`STABLE` status, alongside a risk summary block. The backend picks the baseline
by earlier `created_at`, so the UI's selection order is not significant. Only
the `doctor` role can call the endpoint.

### Patient summary PDF

The report detail has a download action that calls
`GET /api/v1/reports/{id}/summary-pdf` with the auth header and saves the
response as `MedReport_Summary_<first 8 chars of the report id>.pdf` through a
blob URL and an anchor click. A non-2xx response alerts
"PDF summary export failed for this report." The backend generates the PDF with
reportlab and logs a `SUMMARY_EXPORT` audit event; patients may download only
their own report.

## 6. The registry-driven model card

The hand-written `DengueNetV5Card` and `MalariaNetV2Card` components are **gone**.
One component now renders every model:
`frontend/src/components/DiseaseModelCard.tsx`, imported into `App.tsx` as
`<DiseaseModelGrid report={selectedReport} theme={theme} />` — once in the doctor
workspace detail and once in the patient detail.

### Envelope resolution — `selectDiseaseML(report)`

Report rows carry the v2 envelope under different keys depending on when they were
written, so the component walks a fallback chain instead of pinning one path:

1. `report.risk_assessment.disease_ml`
2. `report.disease_ml`
3. `report.risk_assessment.gemini_insights.disease_ml_results`
4. `report.dengue_prediction`

The first candidate that is an object with a `models` map wins; otherwise nothing
renders.

### Layout and ordering

- `orderModels()` sorts the blocks **urgent → soon → routine → abstained/error →
  disabled** (alphabetically within a rank), so the most actionable head is top-left.
  Inside the scored band a head whose nested `confirmation.confirmed` is true leads —
  the roll-up names only the heads at the top level, so without that a positive
  anaemia screen could sit below a routine dengue card.
- Above the roll-up banner, a **confirmed-conditions banner** (`ConfirmedConditionsBanner`)
  renders `moe.confirmed_conditions` as chips (`display_name · triage_level ·
  predicted_class_label · confidence%`, equation heads show no percentage) plus the
  `moe.overall_risk_summary` co-detection sentence, and when nothing confirmed the
  sentence alone ("No condition confirmed"). The banner reads the MoE block, **not**
  the roll-up, so a co-detection survives next to the single urgency level. It renders
  only when `envelope.moe` exists — a report cached before the router shows no banner
  and looks exactly as before. Its footer keeps the honesty line: a confirmed screen
  means the model's own triage rule placed the finding above routine, not that the
  patient has the disease (a condition can be detected without confirming — thyroid
  subclinical dysfunction is the standing example).
- A roll-up banner shows `rollup.triage_level` ("highest of the scored models"), the
  driver names, the scored count plus not-scored and not-enabled counts (`not_scored`
  minus `disabled`, then `disabled` — a head the deployment switched off is not a panel
  that was too thin), `rollup.method`/`note`, and a
  "Raised by a measured value, not a model output." line when
  `escalated_by_measured_value` is set. When no head could be scored, only the
  roll-up note renders — never a reassuring "routine".
- The `insufficient_data` cards are grouped out of the main grid into a collapsed
  `<details>` labelled **"Not screened (missing biomarkers) — N"**: an abstention is a
  statement about the panel, not about the patient. `disabled` cards *stay* at the end
  of the main grid as the "Not enabled" tail — folding the two together would make a
  deployment choice (`ML_ENABLED_MODELS`) look like missing clinical data.
- Display names come from `GET /api/v1/ml/metadata`, fetched **once per session**
  (module-level promise, failure tolerated — worst case the registry key is
  title-cased as the fallback).

### Per-card content (`DiseaseModelCard`)

For `status === "ok"`: triage badge, `model_version` chip, headline
(`<LEVEL> — <label>`), probability bar (accepts 0–1 or 0–100 scales),
predicted class (`predicted_class_label`, falling back to the numeric
`predicted_class` a WHO head publishes), alerts, SHAP "Top drivers" bars (log-odds vs margin label),
class-distribution bars, holdout AUROC when the block carries it, an
"Inputs scored" disclosure listing `feature_units` and `held_out_covariates`,
the disclaimer and a link to `/api/v1${model_card_url}`.

Honesty rules the layout enforces:

- a null `probability` is printed as an equation/guideline note
  ("Deterministic guideline equation — no probability by construction."), never as
  0%;
- an abstention renders as **"Not scored"** with `reason`, the missing features
  (`missing_required`/`missing_features`) and the coverage percentage — plus the
  explicit line "No prediction issued — this is not a normal result." It never
  renders as `routine`;
- any non-`ok` card whose block carries `routing.gate` adds a monospace
  `router: <gate>` line ("not-run: missing Serum Creatinine, Urine ACR", …) so the
  card itself says why the expert did not look at this panel;
- when the block carries `recalibration` (a local cohort re-mapped the prior; see
  [docs/10-disease-service.md](./10-disease-service.md) §8), a footnote under the probability
  names the cohort, its `n`, and the threshold change, and states that AUROC is unchanged while
  the card metrics still describe the source cohort. Absent the field, nothing renders.

The disease-specific payloads (WHO grade, panic alerts, equivocal/reduced-CBC
notices for malaria) still exist inside each block's `legacy` sub-object; the card
surfaces them through `alerts`, `class_probabilities` and `shap` rather than through
bespoke components.

## 7. Upload flow

1. User picks a file and a patient (or creates one first).
2. `FormData` is posted with `ocr_lang` (default `eng+hin`).
3. On success the UI shows the returned `report_id` / `job_id`; the pipeline runs
   in the background on the server.
4. The report list is not auto-refreshed; the user refreshes to see `QUEUED` →
   `PROCESSING` → `COMPLETED`.

Errors surface the backend `detail` string.

## 8. Patient view

- Report list limited by the backend to the patient's own reports.
- Biomarker trend chart from `/clinical/trends/{patient_id}` using Recharts.
- Risk-score trend chart from `/api/v1/clinical/risk-trends/{patient_id}`
  (`RiskTrendChart`), shown whenever the patient has at least one completed
  report with a `RiskAssessment`; the doctor view renders the same chart.
- Patient-friendly explanation from `gemini_insights.patient_friendly_explanation`.
- The patient may trigger `analyze-gemini` on their own report.

## 9. Theme

- Defaults to `dark`, persisted in `localStorage.theme`.
- Toggle flips a `theme` state used for conditional classes and inline colours.
- The root element of every page (workspace, landing and sign-in) carries
  `mr-shell` plus `data-theme="dark|light"`; `src/styles/theme.css` defines the
  colour, shadow and motion tokens for both themes and the component classes
  (`mr-btn`, `mr-tab`, `mr-field`, `mr-panel`, `mr-hero`, `mr-auth`, …) used
  instead of ad-hoc colour literals.
- Motion is CSS-driven (`mr-rise`, `mr-pop`, `mr-pan`, `mr-shimmer`, `mr-drift`)
  and disabled under `prefers-reduced-motion`.
- Tailwind is loaded from CDN, so the production bundle does not contain the
  utility CSS; an offline deploy will lose styling.

## 10. Known gaps

1. **Routing without a route tree.** The workspace is read from
   `useLocation().pathname` inside `App`; there is no `<Routes>`/`<Route>`
   definition, so an unknown path renders the landing page instead of a 404, and
   `selectedReport` is still component state — lost on refresh.
2. **No auto-refresh/polling** after upload; status changes require manual action.
3. **No WebSocket client**, despite the backend endpoint.
4. **No pagination** on reports, patients or alerts; the backend returns
   everything (audit is capped at 100).
5. **No optimistic UI or loading skeletons**; slow model calls block the view.
6. **Token in `localStorage`** — readable by any XSS. An httpOnly cookie would be
   safer.
7. **Mostly one file.** The public pages (`pages/HomePage.tsx`,
   `pages/LoginPage.tsx`), the auth helpers (`auth/session.ts`) and the model card
   (`components/DiseaseModelCard.tsx`) were extracted; the four dashboards and
   modals still live in `App.tsx`; workspaces moved to `pages/*`. `DiseaseModelCard.tsx` types the v2 envelope
   (`DiseaseModelResult`, `DiseaseRollup`, ...), but the grid takes
   `report: any`, so backend shape changes above the envelope are still not
   caught by `tsc`.
8. **No error boundary**; a render error blanks the app.
9. **Bundle size** ~762 kB (existing Vite warning); Recharts dominates.
10. **No client-side test of the guards.** `tsc` and the pytest RBAC suite cover
    the backend rules; the redirect behaviour itself is unchecked.
11. **Role-blind data loading.** `loadAllData` fires the same requests for every
    workspace, and the ones a patient token cannot use — `/clinical/alerts`
    (`App.tsx:253`) and `/clinical/patients` (`App.tsx:262`), both
    `require_role(["doctor","lab_staff"])`, plus `/clinical/audit/verify`
    (`App.tsx:280`, doctor/compliance) — come back **403**. Each response is read
    through `if (res.ok)`, so the failures are silent: the patient's alert panel and
    patient picker are simply empty, and the console carries the errors. Trends are
    rescued by a dedicated branch (`App.tsx:274`) that calls
    `/clinical/trends/{patient_id}` with the id from the login payload, which
    `get_current_user` does allow — the pattern the other three should follow.

## 11. Running

```bash
cd frontend
npm install
npm run dev      # http://localhost:5173, proxies to :8001
npm run build    # tsc + vite build → dist/
npm run preview
```

The backend must be running on port 8001 for the proxy to work. Nothing here needs
Docker: two processes (uvicorn + vite) against a local PostgreSQL are enough — see
[15-getting-started.md](15-getting-started.md).

## 12. Related documents

- Response shapes the cards consume: [04-api-reference.md](04-api-reference.md)
- Model output fields: [08-ml-dengue.md](08-ml-dengue.md), [09-ml-malaria.md](09-ml-malaria.md)


---

## Clinical workflow UI (QC, override, governance)

- **LabDashboard** — `qc_flagged` reports show a **QC Review** button opening the
  cell editor (low-confidence entities, editable numeric value). Saving calls
  `PATCH /reports/{id}/qc/entities`; the backend auto re-scores and the list
  refreshes via `onQCFinalized`.
- **DoctorDashboard** — selected report shows the immutable **model-version
  snapshot** (head · mode · regulatory class) and a **Clinician Override** form
  (tier, reason code, required rationale) → `POST /reports/{id}/override`.
- **AuditDashboard** — **CDSCO Regulatory Matrix** (`GET /ml/regulatory-status`)
  and **Drift Summary (PSI)** (`GET /ml/drift-summary`) panels.
