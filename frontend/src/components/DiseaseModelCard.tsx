import React, { useEffect, useState } from 'react';
import { Activity, AlertTriangle, Info } from 'lucide-react';
import { authHeader } from '../auth/session';

/**
 * Generic renderer for the v2 disease-ML envelope.
 *
 * One card per registry key rather than one hand-written component per disease: the
 * envelope already declares its own vocabulary (`status`, `triage_level`,
 * `feature_units`, `missing_required`), so a card that reads the block cannot drift out
 * of sync with a new model. Names and triage wording come from `/ml/metadata`
 * (the generated model cards) when reachable; the key itself is the fallback.
 *
 * Two honesty rules the layout enforces:
 *  - a null `probability` is printed as an equation, never as 0%;
 *  - an abstention renders as "not scored" with the missing features, never as routine.
 */

export type TriageLevel = 'routine' | 'soon' | 'urgent';
export type ModelStatus = 'ok' | 'insufficient_data' | 'disabled' | 'error';

export interface ShapTerm {
  feature: string;
  value?: number | string | null;
  shap?: number | null;
  shap_value?: number | null;
  direction?: string;
  stage?: string;
}

export interface DiseaseModelResult {
  activation_policy?: { mode?: string; advisory_only?: boolean; max_level?: string | null } | null;
  gate_status?: string | null;
  gate_reason?: string | null;
  calibration_status?: string | null;
  key?: string;
  status: ModelStatus;
  model_version?: string;
  task?: string;
  label?: string;
  triage_level?: TriageLevel | null;
  triage_escalation?: string | null;
  probability?: number | null;
  calibrated_probability?: number | null;
  probability_note?: string;
  predicted_class?: string | null;
  predicted_class_label?: string | null;
  class_probabilities?: Record<string, number> | null;
  operating_point?: Record<string, unknown> | null;
  recalibration?: RecalibrationInfo | null;
  shap?: ShapTerm[] | null;
  shap_space?: string;
  alerts?: string[] | null;
  missing_required?: string[] | null;
  missing_features?: string[] | null;
  coverage?: number | null;
  reason?: string | null;
  note?: string | null;
  method?: string | null;
  metrics?: Record<string, number> | null;
  bootstrap_ci_95?: Record<string, unknown> | null;
  feature_units?: Record<string, string> | null;
  held_out_covariates?: string[] | null;
  model_card_url?: string | null;
  disclaimer?: string | null;
  legacy?: Record<string, unknown> | null;
  routing?: RoutingBlock | null;
  confirmation?: ConfirmationBlock | null;
  [extra: string]: unknown;
}

export interface RecalibrationInfo {
  method?: string;
  slope?: number;
  intercept?: number;
  threshold?: number | null;
  threshold_changed_from?: number | null;
  fitted_on?: { cohort?: string; n?: number; prevalence?: number; date?: string } & Record<string, unknown>;
  note?: string;
}

export interface RoutingBlock {
  // Which of this expert's signature markers the report actually carried. Advisory: an expert
  // with none matched still runs whenever its required inputs are present.
  activated_by?: string[] | null;
  text_markers?: string[] | null;
  priority?: number | null;
  eligible?: boolean;
  gate?: string | null;
  display_name?: string | null;
}

export interface ConfirmationBlock {
  // "Confirmed" means this head's own triage map placed the finding above routine, after any
  // escalation on a measured value. It is not a diagnosis, and it is not "condition present":
  // a head may detect something it deliberately maps to routine.
  confirmed?: boolean;
  confidence?: number | null;
  basis?: string | null;
  triage_level?: TriageLevel | null;
  predicted_class_label?: string | null;
  escalated_by_measured_value?: boolean;
}

export interface ConfirmedCondition {
  key: string;
  display_name?: string | null;
  triage_level?: TriageLevel | null;
  confidence?: number | null;
  predicted_class_label?: string | null;
  basis?: string | null;
}

export interface MoESummary {
  schema_version?: string;
  confirmed_conditions?: ConfirmedCondition[] | null;
  overall_triage?: TriageLevel | null;
  overall_risk_summary?: string | null;
  co_detections?: number | null;
  active_experts?: string[] | null;
  skipped_experts?: Record<string, { missing_required?: string[]; coverage?: number }> | null;
  disabled_experts?: string[] | null;
  errored_experts?: string[] | null;
  routing?: Record<string, RoutingBlock> | null;
  method?: string | null;
  note?: string | null;
  disclaimer?: string | null;
}

export interface DiseaseRollup {
  triage_level?: TriageLevel | null;
  drivers?: string[] | null;
  scored?: string[] | null;
  not_scored?: string[] | null;
  // Registered heads the operator left out of ML_ENABLED_MODELS: a subset of not_scored.
  disabled?: string[] | null;
  levels?: Record<string, TriageLevel> | null;
  method?: string | null;
  note?: string | null;
  escalated_by_measured_value?: string[] | null;
  disclaimer?: string | null;
}

export interface DiseaseMLResults {
  schema_version?: string;
  models?: Record<string, DiseaseModelResult> | null;
  rollup?: DiseaseRollup | null;
  // Absent on a report cached before the MoE stage existed; the banner simply does not render.
  moe?: MoESummary | null;
  demographics?: Record<string, unknown> | null;
  screened_models?: string[] | null;
}

export interface ModelMetadata {
  key: string;
  display_name?: string;
  task?: string;
  label?: string;
  required_features?: string[];
  optional_features?: string[];
  triage_map?: Record<string, string>;
  disclaimer?: string;
}

const TRIAGE_ORDER: Record<TriageLevel, number> = { routine: 0, soon: 1, urgent: 2 };

const TRIAGE_RAMP: Record<TriageLevel, string> = {
  routine: 'border-emerald-500/40 bg-emerald-50 text-emerald-700 dark:bg-emerald-950/40 dark:text-emerald-300',
  soon: 'border-amber-500/40 bg-amber-50 text-amber-700 dark:bg-amber-950/40 dark:text-amber-300',
  urgent: 'border-rose-500/50 bg-rose-50 text-rose-700 dark:bg-rose-950/40 dark:text-rose-300',
};

const TRIAGE_BORDER: Record<TriageLevel, string> = {
  routine: 'border-emerald-500/40',
  soon: 'border-amber-500/40',
  urgent: 'border-rose-500/50',
};

const STATUS_RAMP = 'border-slate-300/70 bg-slate-50 text-slate-600 dark:border-slate-700 dark:bg-slate-900/50 dark:text-slate-400';

const STATUS_HEADLINE: Record<ModelStatus, string> = {
  ok: '',
  insufficient_data: 'Not scored',
  disabled: 'Not enabled',
  error: 'Model error',
};

const ACRONYMS: Record<string, string> = {
  ckd: 'CKD', kfre: 'KFRE', ascvd: 'ASCVD', nafld: 'NAFLD',
};

function titleCase(key: string) {
  return key
    .replace(/[_-]+/g, ' ')
    .split(' ')
    .map((word) => ACRONYMS[word.toLowerCase()] || word.replace(/^\w/, (c) => c.toUpperCase()))
    .join(' ');
}

/** `0.7258` and `72.58` both arrive here depending on the head; both mean the same thing. */
function asPercent(value?: number | null): number | null {
  if (value === undefined || value === null || Number.isNaN(Number(value))) return null;
  const num = Number(value);
  const pct = num <= 1 ? num * 100 : num;
  return Math.min(100, Math.max(0, pct));
}

function probabilityOf(block: DiseaseModelResult): number | null {
  return asPercent(block.probability ?? block.calibrated_probability);
}

/**
 * The report payloads carry the envelope under a few different keys depending on when the
 * row was written, so the resolution order lives here instead of at each call site.
 */
export function selectDiseaseML(report: any): DiseaseMLResults | null {
  const candidates = [
    report?.risk_assessment?.disease_ml,
    report?.disease_ml,
    report?.risk_assessment?.gemini_insights?.disease_ml_results,
    report?.dengue_prediction,
  ];
  for (const env of candidates) {
    if (env && typeof env === 'object' && (env as any).models) return env as DiseaseMLResults;
  }
  return null;
}

/** Highest urgency first, then abstentions, then models that are switched off. */
export function orderModels(models: Record<string, DiseaseModelResult>): DiseaseModelResult[] {
  const rank = (b: DiseaseModelResult) => {
    if (b.status === 'disabled') return 4;
    if (b.status !== 'ok') return 3;
    return 2 - (TRIAGE_ORDER[(b.triage_level || 'routine') as TriageLevel] ?? 0);
  };
  // Inside the scored band a confirmed screen leads. The roll-up names only the heads at the top
  // level, so without this a positive anaemia screen could sit below a routine dengue card.
  const confirmed = (b: DiseaseModelResult) => (b.confirmation?.confirmed ? 0 : 1);
  return Object.entries(models)
    .map(([key, block]) => ({ key, ...block }))
    .sort((a, b) => (a.status === 'ok' && b.status === 'ok' ? confirmed(a) - confirmed(b) : 0)
      || rank(a) - rank(b)
      || String(a.key).localeCompare(String(b.key)));
}

let metadataPromise: Promise<Record<string, ModelMetadata>> | null = null;

/** Loaded once per session; a failure here only costs us the pretty names. */
function loadModelMetadata(): Promise<Record<string, ModelMetadata>> {
  if (!metadataPromise) {
    metadataPromise = fetch('/api/v1/ml/metadata', { headers: authHeader() })
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error('metadata unavailable'))))
      .then((body: { models?: { key: string; metadata?: ModelMetadata }[] }) => {
        const map: Record<string, ModelMetadata> = {};
        for (const entry of body?.models || []) {
          if (entry?.key) map[entry.key] = { key: entry.key, ...(entry.metadata || {}) } as ModelMetadata;
        }
        return map;
      })
      .catch(() => ({} as Record<string, ModelMetadata>));
  }
  return metadataPromise;
}

function ShapBars({ terms, theme, space }: { terms: ShapTerm[]; theme: string; space?: string }) {
  const magnitudes = terms.map((t) => Math.abs(Number(t.shap ?? t.shap_value ?? 0)));
  const max = Math.max(0.0001, ...magnitudes);
  return (
    <div className={`p-3 rounded-lg border space-y-1.5 ${
      theme === 'dark' ? 'bg-slate-950 border-slate-800' : 'bg-white border-slate-200'}`}>
      <div className="flex items-center justify-between text-[11px] font-semibold mb-1">
        <span className={theme === 'dark' ? 'text-slate-300' : 'text-slate-700'}>Top drivers</span>
        <span className="text-[10px] text-slate-500">
          {space ? 'log-odds contribution' : 'margin contribution'}
        </span>
      </div>
      {terms.slice(0, 5).map((t, i) => {
        const raw = Number(t.shap ?? t.shap_value ?? 0);
        const pushesRisk = raw > 0 || t.direction === 'increases_risk';
        return (
          <div key={`${t.feature}-${i}`} className="text-[11px]">
            <div className="flex items-center justify-between gap-2">
              <span className={`truncate ${theme === 'dark' ? 'text-slate-300' : 'text-slate-700'}`}>
                {t.feature}
                {t.value !== null && t.value !== undefined && (
                  <span className="text-[10px] text-slate-500"> ({t.value})</span>
                )}
              </span>
              <span className={`font-mono font-bold ${pushesRisk ? 'text-rose-500' : 'text-emerald-500'}`}>
                {pushesRisk ? '+' : ''}{raw.toFixed(3)}
              </span>
            </div>
            <div className={`h-1 rounded-full overflow-hidden ${theme === 'dark' ? 'bg-slate-800' : 'bg-slate-200'}`}>
              <div
                className={pushesRisk ? 'h-1 rounded-full bg-rose-500' : 'h-1 rounded-full bg-emerald-500'}
                style={{ width: `${Math.min(100, (Math.abs(raw) / max) * 100)}%` }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function DiseaseModelCard({
  model, meta, theme,
}: { model: DiseaseModelResult; meta?: ModelMetadata; theme: string }) {
  const key = model.key || '';
  const level = (model.triage_level || null) as TriageLevel | null;
  const status = (model.status || 'error') as ModelStatus;
  const pct = probabilityOf(model);
  const title = meta?.display_name || titleCase(key);
  const headline = status === 'ok'
    ? (level ? `${level.toUpperCase()} — ${model.label || title}` : model.label || title)
    : `${STATUS_HEADLINE[status]}: ${title}`;
  const alerts = model.alerts || [];
  const shap = model.shap || [];
  const missing = model.missing_required || model.missing_features || [];
  const auroc = model.metrics?.auroc ?? model.metrics?.auc;
  const recal = model.status === 'ok' ? model.recalibration ?? null : null;
  // WHO heads keep the numeric grade in `predicted_class` because it keys the triage map,
  // so the readable decision arrives separately as `predicted_class_label`.
  const klass = model.predicted_class_label || model.predicted_class;

  return (
    <div className={`rounded-xl border p-4 space-y-3 shadow-sm ${
      theme === 'dark' ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200'} ${
      status === 'ok' && level ? TRIAGE_BORDER[level] : ''}`}>
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="flex items-center gap-2 flex-wrap">
            <h4 className={`text-sm font-bold truncate ${theme === 'dark' ? 'text-white' : 'text-slate-900'}`}>{title}</h4>
            {model.model_version && (
              <span className={`text-[10px] font-mono px-1.5 py-0.5 rounded ${
                theme === 'dark' ? 'bg-slate-800 text-slate-300' : 'bg-slate-100 text-slate-600'}`}>
                {model.model_version}
              </span>
            )}
            {model.activation_policy?.mode && (
              <span className={`text-[10px] font-bold px-1.5 py-0.5 rounded uppercase ${
                model.activation_policy.mode === 'active' ? 'bg-emerald-900/40 text-emerald-300' :
                model.activation_policy.mode === 'advisory' ? 'bg-sky-900/40 text-sky-300' :
                model.activation_policy.mode === 'disabled' ? 'bg-slate-800 text-slate-400' :
                'bg-amber-900/40 text-amber-300'}`}>
                {model.activation_policy.mode}{model.activation_policy.advisory_only ? ' · advisory-only' : ''}
              </span>
            )}
            {status === 'disabled' && model.gate_reason && (
              <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-rose-900/40 text-rose-200">
                {model.gate_status || 'disabled'}: {model.gate_reason}
              </span>
            )}
            {model.calibration_status && model.calibration_status !== 'not_applicable' && (
              <span className={`text-[10px] font-mono px-1.5 py-0.5 rounded ${
                model.calibration_status === 'local_recalibrated' ? 'bg-emerald-900/40 text-emerald-300' :
                model.calibration_status === 'invalid_map' ? 'bg-rose-900/40 text-rose-200' :
                'bg-slate-800 text-slate-300'}`}>
                calibration: {model.calibration_status}
              </span>
            )}
          </div>
          <p className="mr-label mt-0.5">{headline}</p>
        </div>
        <span className={`text-[11px] font-bold px-2.5 py-1 rounded-lg border ${
          status === 'ok' && level ? TRIAGE_RAMP[level] : STATUS_RAMP}`}>
          {status === 'ok' ? (level || 'scored') : STATUS_HEADLINE[status]}
        </span>
      </div>

      {alerts.map((msg, i) => (
        <div key={i} className={`flex items-start gap-2 text-xs font-medium rounded-lg px-3 py-2 border ${
          theme === 'dark' ? 'bg-rose-950/40 border-rose-900 text-rose-200' : 'bg-rose-50 border-rose-200 text-rose-800'}`}>
          <AlertTriangle className="w-3.5 h-3.5 mt-0.5 flex-shrink-0" />
          <span>{msg}</span>
        </div>
      ))}

      {status === 'ok' ? (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          <div className={`p-3 rounded-lg border ${theme === 'dark' ? 'bg-slate-950 border-slate-800' : 'bg-slate-50 border-slate-200'}`}>
            <div className="mr-label mb-1">
              {pct === null ? 'Score' : 'Predicted probability'}
            </div>
            {pct === null ? (
              <p className="text-xs text-slate-500">
                {model.method || model.note || 'Deterministic guideline equation — no probability by construction.'}
              </p>
            ) : (
              <>
                <div className={`mr-metric text-2xl font-black ${
                  level === 'urgent' ? 'text-rose-500' : level === 'soon' ? 'text-amber-500' : 'text-emerald-500'}`}>
                  {pct.toFixed(1)}%
                </div>
                <div className={`h-2 rounded-full overflow-hidden mt-1 ${theme === 'dark' ? 'bg-slate-800' : 'bg-slate-200'}`}>
                  <div
                    className={`h-2 rounded-full ${
                      level === 'urgent' ? 'bg-rose-500' : level === 'soon' ? 'bg-amber-500' : 'bg-emerald-500'}`}
                    style={{ width: `${Math.max(2, pct)}%` }}
                  />
                </div>
                {klass && (
                  <div className="text-[11px] mt-1 text-slate-500">class: <span className="font-mono">{klass}</span></div>
                )}
                {model.probability_note && (
                  <div className="text-[10px] mt-1 text-slate-500 italic">{model.probability_note}</div>
                )}
              </>
            )}
            {typeof auroc === 'number' && (
              <div className="text-[10px] mt-2 text-slate-500">holdout AUROC {auroc.toFixed(3)}</div>
            )}
            {recal && (
              <div className="text-[10px] mt-1 text-sky-700 dark:text-sky-300">
                Prior re-mapped for{' '}
                {recal.fitted_on?.cohort || 'a local cohort'}
                {typeof recal.fitted_on?.n === 'number' ? ` (n=${recal.fitted_on.n})` : ''}
                {recal.threshold != null && recal.threshold_changed_from != null
                  ? `, threshold ${recal.threshold_changed_from} → ${recal.threshold}` : ''}
                {'. AUROC is unchanged by a monotone map; the card metrics are still the source cohort.'}
              </div>
            )}
          </div>

          <div className="space-y-3">
            {shap.length > 0 && <ShapBars terms={shap} space={model.shap_space} theme={theme} />}
            {model.class_probabilities && Object.keys(model.class_probabilities).length > 0 && (
              <div className={`p-3 rounded-lg border ${theme === 'dark' ? 'bg-slate-950 border-slate-800' : 'bg-white border-slate-200'}`}>
                <div className="text-[11px] font-semibold mb-2 text-slate-500">Class distribution</div>
                {Object.entries(model.class_probabilities).map(([cls, p]) => {
                  const value = asPercent(Number(p)) ?? 0;
                  return (
                    <div key={cls} className="mb-1.5">
                      <div className="flex justify-between text-[11px]">
                        <span className={theme === 'dark' ? 'text-slate-300' : 'text-slate-700'}>{cls}</span>
                        <span className="font-mono font-bold text-indigo-400">{value.toFixed(1)}%</span>
                      </div>
                      <div className={`h-1 rounded-full overflow-hidden ${theme === 'dark' ? 'bg-slate-800' : 'bg-slate-200'}`}>
                        <div className="h-1 rounded-full bg-indigo-500" style={{ width: `${value}%` }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      ) : (
        <div className={`p-3 rounded-lg border text-xs space-y-1 ${
          status === 'disabled'
            ? (theme === 'dark' ? 'bg-slate-950 border-slate-800 text-slate-400' : 'bg-slate-50 border-slate-200 text-slate-600')
            : (theme === 'dark' ? 'bg-amber-950/30 border-amber-900 text-amber-200' : 'bg-amber-50 border-amber-200 text-amber-900')}`}>
          <div className="flex items-start gap-2">
            <Info className="w-3.5 h-3.5 mt-0.5 flex-shrink-0" />
            <span>{model.reason || model.note || 'This model produced no prediction for this panel.'}</span>
          </div>
          {status !== 'disabled' && missing.length > 0 && (
            <div className="text-[11px] opacity-90">
              Needed: {missing.join(', ')}
              {typeof model.coverage === 'number' && ` (${Math.round(model.coverage * 100)}% of required features present)`}
            </div>
          )}
          {status === 'insufficient_data' && (
            <div className="text-[10px] italic opacity-80">
              No prediction issued — this is not a normal result.
            </div>
          )}
        </div>
      )}

      {status !== 'ok' && model.routing?.gate && (
        <div className="text-[10px] text-slate-500 font-mono">router: {model.routing.gate}</div>
      )}

      {model.triage_escalation && (
        <p className="text-[11px] text-rose-500 font-medium">{model.triage_escalation}</p>
      )}

      {model.feature_units && Object.keys(model.feature_units).length > 0 && status === 'ok' && (
        <details className="text-[11px]">
          <summary className={`cursor-pointer ${theme === 'dark' ? 'text-slate-400' : 'text-slate-500'}`}>
            Inputs scored ({Object.keys(model.feature_units).length})
          </summary>
          <div className="mt-1.5 flex flex-wrap gap-1">
            {Object.entries(model.feature_units).map(([feature, unit]) => (
              <span key={feature} className={`text-[10px] font-mono px-1.5 py-0.5 rounded border ${
                theme === 'dark' ? 'bg-slate-950 border-slate-800 text-slate-400' : 'bg-slate-50 border-slate-200 text-slate-600'}`}>
                {feature} {unit}
              </span>
            ))}
          </div>
          {model.held_out_covariates && model.held_out_covariates.length > 0 && (
            <div className="mt-1 text-[10px] text-slate-500">
              Not used at inference: {model.held_out_covariates.join(', ')}
            </div>
          )}
        </details>
      )}

      <div className="flex items-center justify-between gap-2 pt-1">
        <p className="text-[10px] text-slate-500 leading-snug">
          {model.disclaimer || 'Research use only. Not a diagnosis. Must be reviewed by a qualified clinician.'}
        </p>
        {model.model_card_url && (
          <a href={`/api/v1${model.model_card_url}`} target="_blank" rel="noreferrer"
             className="text-[10px] font-medium text-indigo-400 hover:text-indigo-300 whitespace-nowrap">
            model card
          </a>
        )}
      </div>
    </div>
  );
}

/**
 * What the MoE stage 2 actually concluded, above the roll-up.
 *
 * The roll-up answers "how fast should this be seen"; this answers "which conditions did the
 * panel flag". A single level hides a co-detection, so a dengue + malaria panel that reads
 * `urgent` gives no hint that two independent experts agreed on escalation.
 *
 * The wording is deliberate: a chip says a screen was confirmed, not that the patient has the
 * disease. `basis` is shown so the reader can see which rule placed the finding above routine.
 */
export function ConfirmedConditionsBanner({
  moe, metaMap, theme,
}: { moe: MoESummary; metaMap: Record<string, ModelMetadata>; theme: string }) {
  const confirmed = moe.confirmed_conditions || [];
  const dark = theme === 'dark';
  return (
    <div className={`rounded-xl border p-4 ${
      confirmed.length === 0
        ? (dark ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200')
        : 'border-rose-500/50 bg-rose-50 dark:bg-rose-950/25 dark:border-rose-900/60'}`}>
      <div className="mr-label">Confirmed by screening experts</div>
      {confirmed.length === 0 ? (
        <p className={`text-xs mt-1 ${dark ? 'text-slate-400' : 'text-slate-600'}`}>
          {moe.overall_risk_summary || 'No condition confirmed.'}
        </p>
      ) : (
        <>
          <div className="flex flex-wrap gap-1.5 mt-1.5">
            {confirmed.map((cond) => {
              const level = (cond.triage_level || 'soon') as TriageLevel;
              const name = cond.display_name || metaMap[cond.key]?.display_name || titleCase(cond.key);
              const confidence = asPercent(cond.confidence);
              return (
                <span key={cond.key}
                      title={cond.basis || undefined}
                      className={`text-[11px] font-semibold px-2.5 py-1 rounded-lg border ${TRIAGE_RAMP[level]}`}>
                  {name}
                  {cond.predicted_class_label ? ` · ${cond.predicted_class_label}` : ''}
                  {confidence !== null && ` · ${confidence.toFixed(0)}%`}
                </span>
              );
            })}
          </div>
          {moe.overall_risk_summary && (
            <p className={`text-xs mt-2 font-medium ${dark ? 'text-rose-200' : 'text-rose-800'}`}>
              {moe.overall_risk_summary}
            </p>
          )}
          <p className="text-[10px] mt-1.5 opacity-80">
            A confirmed screen means the model's own triage rule placed this finding above routine.
            It is not a diagnosis, and a condition can be detected without being confirmed.
          </p>
        </>
      )}
    </div>
  );
}

export function DiseaseModelGrid({ report, theme }: { report: any; theme: string }) {
  const envelope = selectDiseaseML(report);
  const [metaMap, setMetaMap] = useState<Record<string, ModelMetadata>>({});

  useEffect(() => {
    let alive = true;
    loadModelMetadata().then((map) => { if (alive) setMetaMap(map); });
    return () => { alive = false; };
  }, []);

  if (!envelope?.models || Object.keys(envelope.models).length === 0) return null;
  const blocks = orderModels(envelope.models);
  const rollup = envelope.rollup || {};
  const level = (rollup.triage_level || null) as TriageLevel | null;
  const drivers = (rollup.drivers || []).map((d) => metaMap[d]?.display_name || titleCase(String(d)));
  // Disabled heads are also inside not_scored, so the abstention count subtracts them; a
  // head switched off by the operator is not a panel that was too thin to score. An older
  // payload without `disabled` falls back to the single combined count.
  const disabledKeys = rollup.disabled || [];
  const abstained = (rollup.not_scored || []).filter((k) => !disabledKeys.includes(k));
  const escalated = (rollup.escalated_by_measured_value || [])
    .map((k) => metaMap[k]?.display_name || titleCase(String(k)));
  // An abstention is a statement about the panel, not about the patient, so the heads the panel
  // was too thin for are grouped out of the way rather than sharing a grid with real results.
  // `disabled` stays at the end of the main grid: the operator switched those off, which is a
  // different fact from "the report did not contain the analyte", and folding them together would
  // make a deployment choice look like missing clinical data.
  const moe = envelope.moe || null;
  const isAbstained = (b: DiseaseModelResult) => b.status === 'insufficient_data';
  const scored = blocks.filter((b) => !isAbstained(b));
  const notScreened = blocks.filter(isAbstained);

  return (
    <div className="space-y-3">
      {moe && <ConfirmedConditionsBanner moe={moe} metaMap={metaMap} theme={theme} />}

      {level && (
        <div className={`rounded-xl border p-4 ${TRIAGE_RAMP[level]}`}>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="mr-label">Overall triage (highest of the scored models)</div>
              <div className="text-base font-black uppercase tracking-wide">{level}</div>
              <p className="text-xs mt-0.5 opacity-90">
                {drivers.length > 0 ? `Driven by ${drivers.join(', ')}. ` : ''}
                {rollup.method || ''}
              </p>
            </div>
            <div className="text-right text-[11px] opacity-90">
              <div>{(rollup.scored || []).length} scored</div>
              {abstained.length > 0 && (
                <div>{abstained.length} not scored</div>
              )}
              {disabledKeys.length > 0 && (
                <div>{disabledKeys.length} not enabled</div>
              )}
            </div>
          </div>
          {escalated.length > 0 && (
            <p className="text-[11px] mt-1 font-medium">
              {escalated.join(', ')} raised by a measured value, not a model output.
            </p>
          )}
          {rollup.note && <p className="text-[11px] mt-1 opacity-90">{rollup.note}</p>}
        </div>
      )}

      {!level && rollup.note && (
        <div className={`rounded-xl border p-4 text-xs ${STATUS_RAMP}`}>
          <div className="flex items-start gap-2">
            <Activity className="w-4 h-4 mt-0.5" />
            <span>{rollup.note}</span>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-3 mr-stagger">
        {scored.map((block) => (
          <DiseaseModelCard key={block.key} model={block} meta={metaMap[block.key]} theme={theme} />
        ))}
      </div>

      {notScreened.length > 0 && (
        <details className={`text-[11px] rounded-lg border px-3 py-2 ${
          theme === 'dark' ? 'border-slate-800 bg-slate-900/40' : 'border-slate-200 bg-slate-50'}`}>
          <summary className={`cursor-pointer font-medium ${theme === 'dark' ? 'text-slate-400' : 'text-slate-600'}`}>
            Not screened (missing biomarkers) — {notScreened.length}
          </summary>
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-3 mt-2 mr-stagger">
            {notScreened.map((block) => (
              <DiseaseModelCard key={block.key} model={block} meta={metaMap[block.key]} theme={theme} />
            ))}
          </div>
        </details>
      )}
    </div>
  );
}

export default DiseaseModelGrid;
