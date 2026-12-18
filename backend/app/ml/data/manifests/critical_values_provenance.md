# Critical-values table provenance (`local-critical-v1`)

Status at implementation: **draft** — derived from the pre-existing
`ONTOLOGY_CATALOG` (NER) thresholds and the retired `RiskScoringService` rule
floors, unified into one versioned table with inclusive boundaries and
canonical-unit comparison (`backend/app/ml/data/critical_values.json`).

## Source

- `backend/app/services/ner_service.py` ONTOLOGY_CATALOG (ref/critical ranges)
- legacy `risk_service.evaluate_rules` score floors (K 90/95, glucose 92/88/60,
  creatinine 90/65, hemoglobin 85, platelets 88; base 10)
- Units: `backend/app/ml/features/units.py` CONVERSIONS (+ mmHg-independent
  analytes U/L, %)

## Governance (required before alerts fire clinically)

The table ships `status: draft` with no `approved_by`/`approved_at`. While
draft, the engine flags critical values but **suppresses `critical_alerts`**
and never reports `no_critical_detected`. Activation requires:

1. Laboratory director review against the lab's CLIA/NABL 112 (ISO 15189)
   critical-values list — the table is a starting proposal, not a claim that
   these values are universally mandated.
2. Set `status: approved`, `approved_by`, `approved_at` in
   `critical_values.json`; record the review meeting/date here.
3. Re-run `tests/test_risk_rules.py` (boundary/unit/draft-suppression tests).

## Boundaries & units

Inclusive: a value exactly at a threshold is critical. Comparison happens in
the table's canonical unit after conversion; unknown/missing units are
`not_evaluated`, never guessed from magnitude (a creatinine of 360 µmol/L is
4.07 mg/dL; a bare 360 with no unit is not evaluated).

## Scope limits (v1)

Alert-producing rules are limited to the five analytes that alerted under the
retired service (potassium, fasting glucose, creatinine, hemoglobin,
platelets). The other twelve analytes flag only. Qualitative results
(NS1, dengue IgM/IgG, malaria parasite) are excluded from the numeric panic
table. Sodium/calcium/magnesium/phosphate/lactate/troponin/ABG are out of
scope until the lab adds them to its approved list.
