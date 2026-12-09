"""Paper figures, drawn from the stored training reports.

    cd backend && python -W ignore -m app.ml.training.figures

Nothing here retrains or reloads a model. Each plot is rendered from
`artifacts/<task>/v1.0/training_report.json`, which is the same evidence the model card
quotes, so a figure cannot drift from its caption. If a report predates a field the plot
needs, that figure is skipped with a warning rather than drawn from a guess; re-running
`app.ml.training.train --task <task>` fills the field in.

Outputs land in `docs/paper/figures/`.
"""

import argparse
import json
import os
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import common as C  # noqa: E402

TASKS = ("anemia", "diabetes", "dyslipidemia", "nafld", "thyroid_nhanes", "thyroid_uci")
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
ARTIFACTS = os.environ.get("ML_ARTIFACT_DIR") or C.ARTIFACT_DIR
FIG_DIR = os.path.join(REPO_ROOT, "docs", "paper", "figures")
STYLE = {"figure.dpi": 140, "font.size": 8.5, "axes.spines.top": False,
         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25}


def _report(task: str) -> Optional[dict]:
    path = os.path.join(ARTIFACTS, task, "v1.0", "training_report.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _baselines(test: dict) -> list:
    """(name, metrics) for every published-equation comparator that scored, definitional or not."""
    bc = test.get("baseline_comparison") or {}
    if isinstance(bc.get("baselines"), list):
        return [(b.get("baseline") or "?", b) for b in bc["baselines"]]
    return [(name, blk) for name, blk in bc.items()
            if not name.startswith("_") and isinstance(blk, dict)]


def _display(report: dict) -> str:
    return "{} ({})".format(report["task"], report.get("dataset", {}).get("positive_class") or "-")


def roc(task: str, report: dict) -> Optional[str]:
    test = report["test"]
    points = test.get("roc_points") or []
    if len(points) < 3:
        print(f"  {task}: no roc_points in the report - retrain to draw the ROC")
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    baselines = [(name, blk) for name, blk in _baselines(test)
                 if blk.get("roc_auc") is not None]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        ax.plot(xs, ys, lw=1.8, color="#1d4ed8",
                label=f"Model AUROC {test['roc_auc']:.3f}")
        ax.plot([0, 1], [0, 1], ls="--", lw=1, color="#9ca3af", label="Chance 0.500")
        # A published equation is scored at its own cut-off, so it has one operating point and no
        # curve of its own; the number is printed rather than drawn as a fake ROC.
        for row, (name, blk) in enumerate(baselines):
            mark = " (definitional)" if blk.get("definitional") else ""
            ax.annotate(f"{name}: AUROC {blk['roc_auc']:.3f}{mark}",
                        xy=(0.98, 0.34 + 0.085 * row), xycoords="axes fraction",
                        ha="right", fontsize=7, color="#b45309")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.01)
        ax.set_xlabel("1 - specificity")
        ax.set_ylabel("Sensitivity")
        ax.set_title(_display(report))
        ci = test.get("bootstrap_ci_95") or {}
        handles, labels = ax.get_legend_handles_labels()
        labels = [f"{l} [{ci.get('ci_low', 0):.3f}-{ci.get('ci_high', 0):.3f}]"
                  if l.startswith("Model AUROC") and ci else l for l in labels]
        ax.legend(handles, labels, fontsize=7, loc="lower right", frameon=False)
        fig.tight_layout()
        out = os.path.join(FIG_DIR, f"{task}_roc.png")
        fig.savefig(out)
        plt.close(fig)
    return out


def calibration(task: str, report: dict, ax=None, combined: bool = False) -> Optional[str]:
    test = report["test"]
    bins = [b for b in (test.get("reliability_bins") or [])
            if b.get("mean_predicted") is not None and b.get("observed_rate") is not None]
    if not bins:
        print(f"  {task}: no reliability bins - cannot draw calibration")
        return None
    xs = [b["mean_predicted"] for b in bins]
    ys = [b["observed_rate"] for b in bins]
    ns = [b["n"] for b in bins]
    own_ax = ax is None
    with plt.rc_context(STYLE):
        if own_ax:
            fig, ax = plt.subplots(figsize=(4.2, 3.6))
        else:
            fig = ax.figure
        ax.plot([0, 1], [0, 1], ls="--", lw=1, color="#9ca3af")
        ax.scatter(xs, ys, s=[max(12, min(180, n / 3)) for n in ns], zorder=3,
                   color="#1d4ed8", alpha=0.85, edgecolor="white", linewidth=0.6)
        cal = test.get("calibration") or {}
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Observed rate")
        if combined:
            ax.set_title(f"{task}\nslope {cal.get('slope')}, ECE {test.get('ece')}", fontsize=8)
        else:
            ax.set_title(_display(report))
            ax.annotate(f"calibration slope {cal.get('slope')}\nECE {test.get('ece')}  "
                        f"Brier {test.get('brier')}",
                        xy=(0.03, 0.95), xycoords="axes fraction", va="top", fontsize=7.5)
            fig.tight_layout()
            out = os.path.join(FIG_DIR, f"{task}_calibration.png")
            fig.savefig(out)
            plt.close(fig)
            return out
    if combined:
        fig.tight_layout()
        out = os.path.join(FIG_DIR, "calibration_all.png")
        fig.savefig(out)
        plt.close(fig)
        return out
    return None


def subgroups(task: str, report: dict) -> Optional[str]:
    subs = report["test"].get("subgroups") or {}
    rows = []
    for axis, groups in subs.items():
        if not isinstance(groups, dict):
            continue
        for level, blk in groups.items():
            if blk.get("roc_auc") is None:
                continue
            # `flagged` in the report is how many rows this subgroup scored positive;
            # the small-sample marker is its own key, written by subgroup_metrics().
            rows.append((f"{axis}: {level}", blk["roc_auc"], blk.get("n", 0),
                         blk.get("flagged"), bool(blk.get("low_n_warning"))))
    if not rows:
        print(f"  {task}: no subgroup metrics")
        return None
    rows.sort(key=lambda r: r[1])
    labels = [r[0] for r in rows]
    aucs = [r[1] for r in rows]
    low_n = [r[4] for r in rows]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(5.0, max(2.4, 0.24 * len(rows) + 1.2)))
        colors = ["#9ca3af" if f else "#1d4ed8" for f in low_n]
        ax.barh(labels, aucs, color=colors, height=0.62)
        ax.axvline(report["test"].get("roc_auc") or 0, ls="--", lw=1, color="#b45309",
                   label=f"overall {report['test'].get('roc_auc'):.3f}")
        ax.set_xlim(0.5, 1.0)
        ax.set_xlabel("AUROC within subgroup")
        ax.set_title(_display(report))
        ax.legend(fontsize=7, loc="lower right", frameon=False)
        for y, (_, auc, n, pos, f) in enumerate(rows):
            # `pos` is how many rows the model flagged at the operating point, not how many were
            # truly positive; the label has to say so or the figure reads as a confusion matrix.
            ax.text(auc + 0.004, y, f"{auc:.3f} (n={n}, {pos} flagged){'  low-n' if f else ''}",
                    va="center", fontsize=6.5, color="#374151")
        fig.tight_layout()
        out = os.path.join(FIG_DIR, f"{task}_subgroups.png")
        fig.savefig(out)
        plt.close(fig)
    return out


def decision_curve(task: str, report: dict) -> Optional[str]:
    dc = [d for d in (report["test"].get("decision_curve") or []) if d.get("threshold") is not None]
    if len(dc) < 3:
        return None
    thr = [d["threshold"] for d in dc]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(4.2, 3.4))
        ax.plot(thr, [d["net_benefit_model"] for d in dc], "-o", ms=3, lw=1.6,
                color="#1d4ed8", label="Model")
        prev = report["test"].get("prevalence") or 0.0
        ax.plot(thr, [prev - (1 - prev) * t / max(th, 1e-9) for t, th in zip(thr, thr)],
                ls=":", color="#b45309", label="Treat all")
        ax.axhline(0, ls="--", lw=1, color="#9ca3af", label="Treat none")
        ax.set_xlabel("Treatment threshold")
        ax.set_ylabel("Net benefit")
        ax.set_title(_display(report))
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        out = os.path.join(FIG_DIR, f"{task}_dca.png")
        fig.savefig(out)
        plt.close(fig)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Render docs/paper figures from stored training reports")
    ap.add_argument("--tasks", default=",".join(TASKS))
    args = ap.parse_args(argv)

    os.makedirs(FIG_DIR, exist_ok=True)
    wanted = [t.strip() for t in args.tasks.split(",") if t.strip()]
    written, reports = [], {}
    for task in wanted:
        report = _report(task)
        if report is None:
            print(f"  {task}: no artifact - train it first")
            continue
        reports[task] = report
        for fn in (roc, calibration, subgroups, decision_curve):
            out = fn(task, report)
            if out:
                written.append(os.path.relpath(out, REPO_ROOT).replace("\\", "/"))
                print(f"  wrote {os.path.relpath(out, REPO_ROOT).replace(os.sep, '/')}")

    learn = [t for t in wanted if t in reports and t != "thyroid_uci"]
    if len(learn) >= 2:
        with plt.rc_context(STYLE):
            fig, axes = plt.subplots(1, len(learn), figsize=(3.5 * len(learn), 3.3))
            for ax, task in zip(axes, learn):
                calibration(task, reports[task], ax=ax, combined=True)
            fig.suptitle("Calibration of the learned heads (test split)", y=1.02)
            out = os.path.join(FIG_DIR, "calibration_all.png")
            fig.savefig(out, bbox_inches="tight")
            plt.close(fig)
            written.append(os.path.relpath(out, REPO_ROOT).replace("\\", "/"))
            print(f"  wrote {os.path.relpath(out, REPO_ROOT).replace(os.sep, '/')}")

    with open(os.path.join(FIG_DIR, "figures.json"), "w", encoding="utf-8") as handle:
        json.dump({"figures": written, "tasks": [t for t in wanted if t in reports]}, handle, indent=2)
    print(f"{len(written)} figures in docs/paper/figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
