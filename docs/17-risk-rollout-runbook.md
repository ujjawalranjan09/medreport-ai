# Risk & Triage rollout runbook

1. **Table approval (lab director):** review `critical_values.json` against
   the lab's CLIA/NABL critical list; set `status: approved`, `approved_by`,
   `approved_at`; update `critical_values_provenance.md`. Until then alerts
   are suppressed and flags are screening-only.
2. **Config:** `.env` — `ML_ALLOW_RUNTIME_TRAINING=false`, `ML_HEAD_MODE=shadow`,
   `ML_CALIBRATION_MODE=required`. All are defaults; set explicitly in prod.
3. **Migration:** apply `002_risk_assessment_provenance.sql` (additive;
   verify on a scratch DB copy first). Legacy blended scores stay in place
   and are labelled `legacy/synthetic-xgboost-retired` at read time.
4. **Verify:** `pytest tests/test_risk_rules.py tests/test_validation_gate.py
   tests/test_no_synthetic_production.py tests/test_risk_migration.py -q`,
   then full `pytest tests -q`; `npm --prefix frontend run build`.
5. **Shadow evaluation:** with `ML_HEAD_MODE=shadow`, review head outputs in
   logs vs clinician judgement for ≥2 weeks before any `advisory` promotion.
6. **Per-head activation:** a head leaves shadow only when its card has a
   named acceptance reviewer AND (probability heads) a local recalibration
   from ≥200 rows / ≥50 positives / ≥50 negatives with a zero-synthetic
   sidecar manifest (`app.ml.training.recalibrate --write --manifest`).
7. **Rollback:** table `status` back to `draft` (alerts stop, flags remain)
   and/or `ML_HEAD_MODE=shadow`. Never re-enable the retired synthetic
   service; it no longer exists in the serving path.

## Monitoring (Task 12)

Structured events on logger `medreport.risk_metrics` (JSON lines, stdlib only;
`app.ml.monitoring`). Alert on:

| Signal | Source event / field | Suggested threshold |
|---|---|---|
| Rule-engine errors | `rule_evaluation` status=`error` | any sustained rise |
| Unknown-unit rate | `rule_evaluation.unknown_unit` non-empty | >2% of reports/hour |
| Critical-alert rate | `rule_evaluation.critical_alerts` > 0 | step-change vs baseline |
| Abstention rate | `rule_evaluation.abstained=true` | >20%/hour (panel completeness) |
| Disabled heads | `head_gate_disabled` / `pipeline_completed.disabled_heads` | any new key |
| Calibration status | `calibration_required_missing` / `calibration_invalid_map` | any in required mode |
| p95 latency | `pipeline_completed.latency_ms` (also `monitoring.snapshot()`) | >2x baseline |

Audit log (`INFERENCE` events) is the durable record; counters are in-process.

## Rollback drill (run before first active promotion, re-run per release)

1. Set `ML_HEAD_MODE=shadow` and `ML_ENABLED_MODELS=ckd_stage,ckd_kfre`; restart.
2. Upload a panel with K=6.8 mEq/L → expect rule `critical` flag, tier
   `Critical`, calculators only, no model probabilities, no training on boot.
3. Upload an empty/qualitative-only report → expect `abstained`, Unknown tier,
   zero `CriticalAlert` rows, no `Low`.
4. Confirm logs show `rule_evaluation` events and `/ml/metadata` still lists
   every disabled head with `validation_status`/`disabled_reason`.
5. Restore normal config. The retired synthetic service must never be the
   rollback target — it no longer exists in the serving path.
