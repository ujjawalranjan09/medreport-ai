"""Training and evaluation protocol shared by every registry model (plan §2.3).

Three rules shape this module:

* Splits are **participant-level** (`groups=SEQN`), not row-level. The malaria model's
  split was row-level, which lets the same person land in train and test.
* The test set is sliced once, its sorted-`SEQN` hash is stored with the report, and
  nothing here reads it during tuning.
* Every metric is reported with what it was computed on: n, the operating point, and
  whether survey weights were applied. A bare AUC is not a result.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
QUALITY_DIR = os.path.join(DATA_DIR, "data_quality")
ARTIFACT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "artifacts")

AGE_BANDS = ((18, 39), (40, 59), (60, 74), (75, 200))
BMI_BANDS = ((0, 25), (25, 30), (30, 35), (35, 200))


def default_seed() -> int:
    from app.core.config import settings

    return int(getattr(settings, "ML_SEED", 20240115))


# ─── dataset access ───────────────────────────────────────────────────────────

def load_quality(task: str) -> dict:
    path = os.path.join(QUALITY_DIR, f"{task}.json")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


# Covariates carried in every frame for subgroup reporting. They are deliberately NOT
# model inputs: sex and race are the dimensions the metrics must be broken down by, and a
# model that gets race as an input would encode the very thing CKD-EPI 2021 removed.
CATEGORY_COVARIATES = ("Sex", "Race Ethnicity", "Smoking Status", "Diabetes Status",
                       "Hypertension Status", "Pregnancy Status", "BP Treatment")


@dataclass
class Dataset:
    task: str
    frame: pd.DataFrame
    features: list[str]
    target: str = "label"
    positive: Optional[str] = None          # binary heads: which class is the event
    classes: list[str] = field(default_factory=list)
    cycles: list[str] = field(default_factory=list)
    synthetic_participant_ids: bool = False

    @property
    def model_features(self) -> list[str]:
        """The audited feature list minus the categorical covariates (see CATEGORY_COVARIATES)."""
        return [f for f in self.features if f not in CATEGORY_COVARIATES]

    @property
    def X(self) -> pd.DataFrame:
        return self.frame[self.model_features]

    @property
    def y(self) -> pd.Series:
        return self.frame[self.target]

    @property
    def groups(self) -> pd.Series:
        return self.frame["SEQN"]

    def encode(self) -> np.ndarray:
        if self.positive is not None:
            return (self.y == self.positive).astype(int).to_numpy()
        return np.array([self.classes.index(v) for v in self.y])

    def describe(self) -> dict:
        return {
            "task": self.task,
            "target": self.target,
            "multiclass": self.positive is None,
            "positive_class": self.positive,
            "classes": self.classes if self.positive is None else [self.negative_class, self.positive],
            "rows": int(len(self.frame)),
            "participants": int(self.frame["SEQN"].nunique()),
            "participant_key": ("synthetic row index - the source cohort has no participant id"
                                if self.synthetic_participant_ids else "SEQN"),
            "cycles": self.cycles,
            "n_features": len(self.model_features),
            "audited_features": len(self.features),
            "held_out_as_covariates": [f for f in self.features if f in CATEGORY_COVARIATES],
            "source_manifest_sha256": load_quality(self.task).get("source_manifest_sha256"),
            "parquet_sha256": load_quality(self.task).get("parquet_sha256"),
        }

    @property
    def negative_class(self) -> str:
        return next(c for c in self.classes if c != self.positive)


def load_dataset(task: str, target: str = "label", positive: Optional[str] = None,
                 drop_unlabelled: bool = True) -> Dataset:
    """Read `processed/<task>.parquet` with the feature list the builder audited.

    The feature list comes from `data_quality/<task>.json`, not re-derived here, so the
    non-circularity assert the pipeline ran is the same one the trainer respects.
    """
    frame = pd.read_parquet(os.path.join(PROCESSED_DIR, f"{task}.parquet"))
    quality = load_quality(task)
    features = [c for c in quality["feature_columns"] if c in frame.columns]
    missing = [c for c in quality["feature_columns"] if c not in frame.columns]
    if missing:
        raise ValueError(f"{task}: audited features absent from parquet: {missing}")
    if target not in frame:
        raise ValueError(f"{task}: no '{target}' column; has {sorted(frame.columns)[:20]}")
    synthetic_ids = False
    if drop_unlabelled:
        frame = frame[frame[target].notna()].reset_index(drop=True)
    if "SEQN" not in frame.columns:
        # Cohorts with no participant id (the 1986 UCI thyroid extract) get a synthetic one
        # from the row index. The parquet is written sorted and one-row-per-person, so a
        # participant-level split degenerates to a row split rather than silently leaking.
        frame = frame.copy()
        frame["SEQN"] = np.arange(1, len(frame) + 1, dtype="int64")
        synthetic_ids = True

    classes = sorted(str(c) for c in frame[target].unique())
    if positive is None and len(classes) > 2:
        raise ValueError(f"{task}: {len(classes)} classes {classes}; pass positive= to make it binary")
    return Dataset(
        task=task,
        frame=frame,
        features=features,
        target=target,
        positive=positive,
        classes=classes,
        cycles=sorted(str(c) for c in frame["cycle"].dropna().unique()) if "cycle" in frame else [],
        synthetic_participant_ids=synthetic_ids,
    )


# ─── participant-level splits ─────────────────────────────────────────────────

def seqn_hash(seqns: Iterable[int]) -> str:
    """Fingerprint of a row set by participant id; stable under row order."""
    return hashlib.sha256(",".join(str(int(s)) for s in sorted(seqns)).encode()).hexdigest()


@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    fractions: tuple[float, float, float]
    seed: int

    @property
    def counts(self) -> dict:
        return {"train": len(self.train), "val": len(self.val), "test": len(self.test)}

    @property
    def test_seqn_sha256(self) -> str:
        return seqn_hash(self.test["SEQN"])


def participant_split(ds: Dataset, fractions: Sequence[float] = (0.70, 0.15, 0.15),
                      seed: Optional[int] = None) -> Split:
    """Stratified 70/15/15 on participants.

    Stratification uses target x cycle so a pooled head (thyroid) cannot put one panel
    entirely in test. A participant with two rows (should not happen; the builder asserts
    one SEQN per cycle) is never split across folds.
    """
    seed = default_seed() if seed is None else seed
    if len(fractions) != 3 or abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError(f"fractions must sum to 1, got {fractions}")
    frame = ds.frame
    strata = frame[ds.target].astype("string")
    if "cycle" in frame:
        strata = strata + "|" + frame["cycle"].astype("string")

    # One participant, one row for every dataset here; the guard keeps it that way.
    dupes = frame["SEQN"].duplicated().sum()
    if dupes:
        raise ValueError(f"{ds.task}: {dupes} duplicate SEQN rows; participant split is undefined")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(frame))
    strata_values = strata.to_numpy()[order]

    # Shuffle inside each stratum, then take the leading 70% / next 15% of every stratum.
    train_idx, val_idx, test_idx = [], [], []
    for value in pd.unique(strata_values):
        members = order[strata_values == value]
        members = rng.permutation(members)
        n = len(members)
        n_train = int(round(n * fractions[0]))
        n_val = int(round(n * fractions[1]))
        train_idx.extend(members[:n_train])
        val_idx.extend(members[n_train:n_train + n_val])
        test_idx.extend(members[n_train + n_val:])

    idx = [np.array(sorted(i), dtype=int) for i in (train_idx, val_idx, test_idx)]
    parts = [frame.iloc[i].reset_index(drop=True) for i in idx]
    for name, part in zip(("train", "val", "test"), parts):
        if part["SEQN"].duplicated().any():
            raise AssertionError(f"{ds.task}: SEQN appears in one split twice ({name})")
    overlap = set(parts[0]["SEQN"]) & set(parts[2]["SEQN"]) | set(parts[1]["SEQN"]) & set(parts[2]["SEQN"])
    if overlap:
        raise AssertionError(f"{ds.task}: {len(overlap)} test participants also present in train/val")
    return Split(train=parts[0], val=parts[1], test=parts[2],
                 fractions=tuple(fractions), seed=seed)


def grouped_cv(ds: Dataset, n_splits: int = 5, n_repeats: int = 3, seed: Optional[int] = None) -> list:
    """5-fold x 3 repeats, grouped by participant, stratified by class (plan §2.3).

    scikit-learn has no RepeatedStratifiedGroupKFold, so a repeat is an independent
    StratifiedGroupKFold over the same rows with its own shuffle seed. Returns a
    materialised list of (train_idx, test_idx) so the splitter is re-iterable and the
    fold layout is reproducible from (seed, n_splits, n_repeats) alone.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    seed = default_seed() if seed is None else seed
    y, groups = ds.y, ds.groups
    if ds.positive is not None or len(np.unique(y)) <= 2:
        y = ds.encode()
    return [
        (tr, te)
        for rep in range(n_repeats)
        for tr, te in StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                           random_state=seed + rep).split(ds.X, y, groups)
    ]


def cv_auc(ds: Dataset, estimator_factory, n_splits: int = 5, n_repeats: int = 1,
           seed: Optional[int] = None) -> dict:
    """Grouped CV AUROC on the training rows only. Replaces DengueNet's hard-coded 0.9941."""
    from sklearn.model_selection import cross_val_score

    seed = default_seed() if seed is None else seed
    X, y = ds.X, ds.encode()
    scores = cross_val_score(
        estimator_factory(), X, y,
        scoring="roc_auc_ovr" if ds.positive is None else "roc_auc",
        cv=grouped_cv(ds, n_splits=n_splits, n_repeats=n_repeats, seed=seed),
        n_jobs=1,
    )
    return {
        "cv_folds": n_splits,
        "cv_repeats": n_repeats,
        "roc_auc_mean": round(float(np.mean(scores)), 4),
        "roc_auc_std": round(float(np.std(scores)), 4),
        "roc_auc_min": round(float(np.min(scores)), 4),
        "roc_auc_max": round(float(np.max(scores)), 4),
        "n_folds": int(len(scores)),
    }


# ─── metrics ─────────────────────────────────────────────────────────────────

def brier_score(y_true: np.ndarray, proba: np.ndarray) -> float:
    return float(np.mean((np.asarray(proba, float) - np.asarray(y_true, float)) ** 2))


def expected_calibration_error(y_true: np.ndarray, proba: np.ndarray, bins: int = 10) -> float:
    proba = np.asarray(proba, float)
    y_true = np.asarray(y_true, int)
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.searchsorted(edges, proba, side="right") - 1, 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = idx == b
        if not mask.any():
            continue
        ece += (mask.mean()) * abs(proba[mask].mean() - y_true[mask].mean())
    return float(ece)


def reliability_table(y_true: np.ndarray, proba: np.ndarray, bins: int = 10) -> list[dict]:
    proba = np.asarray(proba, float)
    y_true = np.asarray(y_true, int)
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.searchsorted(edges, proba, side="right") - 1, 0, bins - 1)
    out = []
    for b in range(bins):
        mask = idx == b
        out.append({
            "bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}",
            "n": int(mask.sum()),
            "mean_predicted": round(float(proba[mask].mean()), 4) if mask.any() else None,
            "observed_rate": round(float(y_true[mask].mean()), 4) if mask.any() else None,
        })
    return out


def roc_points(y_true: np.ndarray, proba: np.ndarray, max_points: int = 60) -> list[list[float]]:
    """Downsampled ROC polyline, so the paper's figure comes from the stored report alone.

    Persisting the curve rather than the raw scores keeps the artifact small and makes the
    figure reproducible without reloading the model or rebuilding the test split.
    """
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(np.asarray(y_true, int), np.asarray(proba, float))
    if len(fpr) > max_points:
        keep = np.linspace(0, len(fpr) - 1, max_points).round().astype(int)
        keep = np.unique(np.concatenate([[0, len(fpr) - 1], keep]))
        fpr, tpr = fpr[keep], tpr[keep]
    return [[round(float(a), 4), round(float(b), 4)] for a, b in zip(fpr, tpr)]


def calibration_slope_intercept(y_true: np.ndarray, proba: np.ndarray) -> dict:
    """Logistic regression of outcome on logit(p). Slope 1 / intercept 0 is ideal."""
    from sklearn.linear_model import LogisticRegression

    p = np.clip(np.asarray(proba, float), 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    y = np.asarray(y_true, int)
    if len(np.unique(y)) < 2:
        return {"slope": None, "intercept": None, "n": int(len(y))}
    try:
        # C=inf is the un-penalised fit calibration slope needs; penalty=None is deprecated
        # in sklearn 1.8 and lbfgs accepts it.
        lr = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=1000).fit(logit, y)
        slope = float(lr.coef_[0][0])
        intercept = float(lr.intercept_[0])
    except Exception:  # pragma: no cover - degenerate single-class input
        slope = intercept = None
    return {"slope": round(slope, 4) if slope is not None else None,
            "intercept": round(intercept, 4) if intercept is not None else None,
            "n": int(len(y))}


def operating_point(y_true: np.ndarray, proba: np.ndarray, target_sensitivity: Optional[float] = None) -> dict:
    """Youden's J by default, or the lowest threshold meeting a sensitivity target."""
    from sklearn.metrics import roc_curve

    y_true = np.asarray(y_true, int)
    proba = np.asarray(proba, float)
    if len(np.unique(y_true)) < 2:
        return {"threshold": None, "method": "undefined_single_class"}
    fpr, tpr, thr = roc_curve(y_true, proba)
    if target_sensitivity is not None:
        ok = np.where(tpr >= target_sensitivity)[0]
        i = int(ok[0]) if len(ok) else int(np.argmax(tpr))
        method = f"target_sensitivity_{target_sensitivity}"
    else:
        i = int(np.argmax(tpr - fpr))
        method = "youden_j"
    return {
        "threshold": round(float(thr[i]), 4),
        "tpr": round(float(tpr[i]), 4),
        "fpr": round(float(fpr[i]), 4),
        "method": method,
        "youden_j": round(float((tpr - fpr).max()), 4),
    }


def binary_metrics(y_true, proba, threshold: float, weights: Optional[np.ndarray] = None,
                   groups: Optional[np.ndarray] = None) -> dict:
    """AUROC/AUPRC + sens/spec/PPV/NPV + calibration + DCA at one declared threshold."""
    from sklearn.metrics import (average_precision_score, confusion_matrix, roc_auc_score)

    y = np.asarray(y_true, int)
    p = np.asarray(proba, float)
    w = None if weights is None else np.asarray(weights, float)
    pred = (p >= threshold).astype(int)

    out: dict = {"n": int(len(y)), "prevalence": round(float(y.mean()), 4), "threshold": round(float(threshold), 4)}
    if len(np.unique(y)) > 1:
        out["roc_auc"] = round(float(roc_auc_score(y, p, sample_weight=w)), 4)
        out["roc_points"] = roc_points(y, p)
        # sklearn 1.9 changed average_precision_score's default to "macro". For a binary
        # target "micro" is the positive-class AP, which is the number a clinician means.
        aps = average_precision_score(y, p, average="micro")
        out["pr_auc"] = round(float(aps), 4)
    else:
        out["roc_auc"] = None
        out["pr_auc"] = None
        out["roc_points"] = []

    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out["confusion"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    out["sensitivity"] = round(tp / (tp + fn), 4) if tp + fn else None
    out["specificity"] = round(tn / (tn + fp), 4) if tn + fp else None
    out["ppv"] = round(tp / (tp + fp), 4) if tp + fp else None
    out["npv"] = round(tn / (tn + fn), 4) if tn + fn else None
    out["accuracy"] = round((tp + tn) / len(y), 4)
    out["brier"] = round(brier_score(y, p), 4)
    out["ece"] = round(expected_calibration_error(y, p), 4)
    out["reliability_bins"] = reliability_table(y, p)
    out["calibration"] = calibration_slope_intercept(y, p)
    out["predictive_values_by_prevalence"] = predictive_values(out["sensitivity"], out["specificity"])
    if groups is not None:
        out["bootstrap_ci_95"] = bootstrap_auc(y, p, groups)
    return out


def predictive_values(sens: Optional[float], spec: Optional[float],
                      prevalences: Iterable[float] = (0.01, 0.03, 0.05, 0.10, 0.20, 0.30, 0.50)) -> list[dict]:
    """PPV/NPV a screening programme actually feels, at each assumed prevalence."""
    rows = []
    if sens is None or spec is None:
        return rows
    for prev in prevalences:
        ppv = sens * prev / (sens * prev + (1 - spec) * (1 - prev))
        npv = spec * (1 - prev) / (spec * (1 - prev) + (1 - sens) * prev)
        rows.append({"prevalence": prev, "ppv": round(ppv, 4), "npv": round(npv, 4)})
    return rows


def bootstrap_auc(y_true, proba, groups, n_boot: int = 1000, seed: Optional[int] = None) -> dict:
    """Participant-level resampling: resampling rows would understate the CI width."""
    from sklearn.metrics import roc_auc_score
    from sklearn.utils import resample

    seed = default_seed() if seed is None else seed
    y = np.asarray(y_true, int)
    p = np.asarray(proba, float)
    g = np.asarray(groups)
    if len(np.unique(y)) < 2:
        return {"roc_auc": None}
    rng = np.random.default_rng(seed)
    point = float(roc_auc_score(y, p))
    aucs = []
    for _ in range(n_boot):
        # Resample unique participant ids, then take every row belonging to them.
        ids = np.unique(g)
        picked = resample(ids, random_state=int(rng.integers(0, 2**31 - 1)))
        mask = np.isin(g, picked)
        yy, pp = y[mask], p[mask]
        if len(np.unique(yy)) < 2:
            continue
        aucs.append(float(roc_auc_score(yy, pp)))
    if not aucs:
        return {"roc_auc": round(point, 4), "ci_low": None, "ci_high": None, "n_boot": 0}
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return {"roc_auc": round(point, 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4),
            "n_boot": len(aucs), "resample_unit": "participant"}


def decision_curve(y_true, proba, thresholds: Sequence[float] = (0.01, 0.05, 0.10, 0.20, 0.30, 0.50)) -> list[dict]:
    """Net benefit vs treat-all / treat-none at each threshold (plan §2.3)."""
    y = np.asarray(y_true, int)
    p = np.asarray(proba, float)
    n = len(y)
    prev = y.mean()
    rows = []
    for t in thresholds:
        flag = p >= t
        tp = float(((y == 1) & flag).sum())
        fp = float(((y == 0) & flag).sum())
        nb_model = (tp - fp * (t / (1 - t))) / n if t < 1 else None
        nb_all = prev - (1 - prev) * (t / (1 - t)) if t < 1 else None
        rows.append({"threshold": t,
                     "net_benefit_model": round(float(nb_model), 4) if nb_model is not None else None,
                     "net_benefit_treat_all": round(float(nb_all), 4) if nb_all is not None else None,
                     "net_benefit_treat_none": 0.0,
                     "flagged": int(flag.sum())})
    return rows


def subgroup_metrics(frame: pd.DataFrame, y_true, proba, threshold: float,
                     min_n: int = 100) -> dict:
    """Sex / age band / race / BMI band, each with n and a flag when n is too small."""
    from sklearn.metrics import confusion_matrix, roc_auc_score

    y = np.asarray(y_true, int)
    p = np.asarray(proba, float)
    pred = (p >= threshold).astype(int)
    age = pd.to_numeric(frame.get("Age"), errors="coerce") if "Age" in frame else None
    bands = (np.select(
        [(age >= lo) & (age <= hi) for lo, hi in AGE_BANDS],
        [f"{lo}-{hi}" for lo, hi in AGE_BANDS], default="unknown") if age is not None else None)
    bmi = frame.get("BMI")
    bmi_bands = (np.select(
        [(bmi >= lo) & (bmi < hi) for lo, hi in BMI_BANDS],
        [f"{lo}-{hi}" for lo, hi in BMI_BANDS], default="unknown") if bmi is not None else None)

    dims = {
        "sex": frame.get("Sex").astype("string").fillna("unknown") if "Sex" in frame else None,
        "age_band": pd.Series(bands, index=frame.index).astype("string") if bands is not None else None,
        "race": frame.get("Race Ethnicity").astype("string").fillna("unknown") if "Race Ethnicity" in frame else None,
        "bmi_band": pd.Series(bmi_bands, index=frame.index).astype("string") if bmi_bands is not None else None,
    }
    out: dict[str, dict] = {}
    for dim, keys in dims.items():
        if keys is None:
            continue
        groups: dict[str, dict] = {}
        for label in sorted(set(keys.dropna().astype(str))):
            mask = (keys.astype(str) == label).to_numpy()
            n = int(mask.sum())
            if n == 0:
                continue
            entry = {"n": n, "prevalence": round(float(y[mask].mean()), 4),
                     "flagged": int(pred[mask].sum())}
            if len(np.unique(y[mask])) > 1:
                entry["roc_auc"] = round(float(roc_auc_score(y[mask], p[mask])), 4)
                tn, fp, fn, tp = confusion_matrix(y[mask], pred[mask], labels=[0, 1]).ravel()
                entry["sensitivity"] = round(tp / (tp + fn), 4) if tp + fn else None
                entry["specificity"] = round(tn / (tn + fp), 4) if tn + fp else None
            groups[label] = entry
            if n < min_n:
                entry["low_n_warning"] = f"n={n} < {min_n}: interval too wide to interpret"
        out[dim] = groups
    return out


# ─── estimator + calibration ──────────────────────────────────────────────────

def missingness_association(frame: pd.DataFrame, target: str, positive: str,
                           features: list[str], min_missing: float = 0.15) -> dict:
    """Is a feature's ABSENCE itself predictive? (informative missingness, MNAR).

    NHANES analytes are ordered on clinical suspicion, so ferritin is present in 22 % of
    rows and those rows are sicker. A tree model happily splits on NaN-vs-value, which means
    part of its "skill" is predicting who got an extra test. Measured here so the model card
    can say so instead of the effect hiding inside a SHAP bar.
    """
    out: dict[str, dict] = {}
    y = (frame[target] == positive).to_numpy().astype(int)
    for f in features:
        if f not in frame.columns:
            continue
        miss = frame[f].isna().to_numpy()
        frac = float(miss.mean())
        if frac < min_missing or miss.all() or not miss.any():
            continue
        n1, n0 = int((~miss).sum()), int(miss.sum())
        p1, p0 = float(y[~miss].mean()), float(y[miss].mean())
        pooled = (p1 * n1 + p0 * n0) / (n1 + n0)
        se = (pooled * (1 - pooled) * (1 / n1 + 1 / n0)) ** 0.5
        z = (p1 - p0) / se if se > 0 else 0.0
        out[f] = {
            "pct_missing": round(frac * 100, 1),
            "prevalence_when_measured": round(p1, 4),
            "prevalence_when_absent": round(p0, 4),
            "z": round(float(z), 2),
            "informative": bool(abs(z) > 3.0),
        }
    return out


def xgb_classifier(seed: Optional[int] = None, **overrides):
    """XGBoost only for the new heads (plan §2.3): 5-9k rows x 15-30 features does not
    justify a penta-ensemble, which triples serve cost and complicates SHAP."""
    import xgboost as xgb

    seed = default_seed() if seed is None else seed
    params = dict(
        n_estimators=400, max_depth=4, learning_rate=0.03, subsample=0.85,
        colsample_bytree=0.85, reg_lambda=1.0, min_child_weight=5,
        objective="binary:logistic", eval_metric="logloss", tree_method="hist",
        random_state=seed, n_jobs=1, verbosity=0,
    )
    params.update(overrides)
    return xgb.XGBClassifier(**params)


def choose_calibrator(train_df: pd.DataFrame, features: list[str], target: str, positive: str,
                      seed: Optional[int] = None, inner_folds: int = 5) -> dict:
    """Nested comparison of isotonic vs Platt on inner folds, scored by Brier (plan §2.3)."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score

    seed = default_seed() if seed is None else seed
    X = train_df[features]
    y = (train_df[target] == positive).astype(int).to_numpy()
    results = {}
    for method in ("sigmoid", "isotonic"):
        oof = np.zeros(len(y))
        kf = StratifiedKFold(n_splits=min(inner_folds, int(np.bincount(y).min()) or 2),
                             shuffle=True, random_state=seed)
        for tr, te in kf.split(X, y):
            base = xgb_classifier(seed=seed)
            cal = CalibratedClassifierCV(estimator=base, method=method, cv=2)
            try:
                cal.fit(X.iloc[tr], y[tr])
                oof[te] = cal.predict_proba(X.iloc[te])[:, 1]
            except Exception as exc:  # pragma: no cover - tiny inner folds
                results[method] = {"error": str(exc)[:160]}
                oof = None
                break
        if oof is None:
            continue
        results[method] = {
            "brier": round(brier_score(y, oof), 4),
            "ece": round(expected_calibration_error(y, oof), 4),
            "roc_auc": round(float(roc_auc_score(y, oof)), 4) if len(np.unique(y)) > 1 else None,
            "calibration": calibration_slope_intercept(y, oof),
        }
    scored = {m: r for m, r in results.items() if "brier" in r}
    best = min(scored, key=lambda m: scored[m]["brier"]) if scored else None
    return {"candidates": results, "selected": best,
            "rule": "lowest inner-fold Brier; ties keep sigmoid (monotone, lower variance at small n)"}


# ─── artifacts ────────────────────────────────────────────────────────────────

def survey_weights(frame: pd.DataFrame) -> Optional[np.ndarray]:
    """WTMEC2YR normalised to mean 1 (plan §1.3), or None when the column is unusable."""
    col = "WTMEC2YR" if "WTMEC2YR" in frame else None
    if col is None:
        return None
    w = frame[col].to_numpy(dtype="float64")
    if not np.isfinite(w).all() or w.sum() <= 0:
        return None
    return w / w.mean()


def artifact_dir(task: str, version: str) -> str:
    root = os.environ.get("ML_ARTIFACT_DIR") or ARTIFACT_DIR
    path = os.path.join(root, task, version)
    os.makedirs(path, exist_ok=True)
    return path


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: str, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")
