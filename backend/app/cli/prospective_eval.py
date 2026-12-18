"""Prospective local-cohort validation runner (clinical plan, Component 5).

Two modes: score-column mode (precomputed scores in a CSV -> AUC/ECE/Brier/
sensitivity/specificity + sex/age subgroups) and model mode (row features ->
head.predict_proba). Never auto-promotes a head: promotion requires human
acceptance through validation.py's gate.

Usage:
  python -m app.cli.prospective_eval --head anemia --csv cohort.csv [--score-col score]
"""
from __future__ import annotations
import argparse, csv, json, sys
from collections import defaultdict
from app.core.config import settings


def _ece(probs, labels, bins=10):
    n = len(probs)
    if not n: return 0.0
    tot = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, p in enumerate(probs) if lo <= p < hi or (b == bins - 1 and p == 1.0)]
        if idx:
            tot += len(idx) / n * abs(sum(probs[i] for i in idx) / len(idx)
                                      - sum(labels[i] for i in idx) / len(idx))
    return round(tot, 6)


def _auc(probs, labels):
    pos = [p for p, l in zip(probs, labels) if l == 1]
    neg = [p for p, l in zip(probs, labels) if l == 0]
    if not pos or not neg: return None
    wins = sum(1 if p > n else 0.5 if p == n else 0 for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 6)


def _sens_spec(probs, labels, threshold=0.5):
    tp = sum(1 for p, l in zip(probs, labels) if p >= threshold and l == 1)
    fn = sum(1 for p, l in zip(probs, labels) if p < threshold and l == 1)
    tn = sum(1 for p, l in zip(probs, labels) if p < threshold and l == 0)
    fp = sum(1 for p, l in zip(probs, labels) if p >= threshold and l == 0)
    return {"sensitivity": round(tp / (tp + fn), 4) if tp + fn else None,
            "specificity": round(tn / (tn + fp), 4) if tn + fp else None}


def _summarize(pairs, subgroup_key=None, rows=None):
    probs = [p for p, _ in pairs]; labels = [l for _, l in pairs]
    out = {"n": len(probs), "positives": int(sum(labels)), "auroc": _auc(probs, labels),
           "ece": _ece(probs, labels),
           "brier": round(sum((p - l) ** 2 for p, l in zip(probs, labels)) / len(probs), 6) if probs else None,
           **_sens_spec(probs, labels)}
    if subgroup_key and rows:
        groups = defaultdict(list)
        for (p, l), r in zip(pairs, rows):
            groups[str(r.get(subgroup_key, "unknown"))].append((p, l))
        out["subgroups"] = {k: _summarize(v) for k, v in groups.items()}
    else:
        out["subgroups"] = {}
    return out


def evaluate_cohort(csv_path: str, score_col: str = "score", label_col: str = "label") -> dict:
    """Score-column cohort evaluation (CSV with a precomputed score column)."""
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    pairs, kept = [], []
    for r in rows:
        try:
            pairs.append((float(r[score_col]), int(float(r[label_col])))); kept.append(r)
        except Exception:
            continue
    sub_col = "sex" if kept and "sex" in kept[0] else ("age_group" if kept and "age_group" in kept[0] else None)
    summary = _summarize(pairs, sub_col, kept)
    summary["csv_path"] = csv_path
    return summary


def run_eval(csv_path: str, task: str = "anemia", score_col: str = "score",
             label_col: str = "label", out_path: str | None = None) -> dict:
    result = evaluate_cohort(csv_path, score_col=score_col, label_col=label_col)
    result["task"] = task
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    return result


def evaluate_model(head: str, rows: list[dict]) -> dict:
    """Model mode: score rows through a registered head (features from artifact)."""
    from app.ml.registry import load_model
    model = load_model(head)
    if model is None:
        return {"head": head, "available": False, "reason": "artifact missing or gated"}
    features = list(model.feature_columns)
    pairs = []
    for r in rows:
        try:
            vec = [float(r[f]) for f in features]; y = int(float(r["label"]))
        except Exception:
            continue
        p = model.predict_proba(vec)
        pairs.append((float(p[1] if len(p) > 1 else p[0]), y))
    return {"head": head, "available": True, **_summarize(pairs)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True); ap.add_argument("--csv", required=True)
    ap.add_argument("--score-col", default="score"); ap.add_argument("--label-col", default="label")
    ap.add_argument("--out", default=None); ap.add_argument("--acceptance-ids", default="")
    a = ap.parse_args(argv)
    result = run_eval(a.csv, task=a.head, score_col=a.score_col, label_col=a.label_col, out_path=a.out)
    print(json.dumps(result, indent=2))
    if a.acceptance_ids and result.get("n", 0) >= 200:
        from app.ml.validation import validate_head
        ids = [x.strip() for x in a.acceptance_ids.split(",") if x.strip()]
        print(json.dumps(validate_head(a.head, result, acceptance_ids=ids), indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
