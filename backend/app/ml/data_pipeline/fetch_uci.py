"""UCI repository fetcher for the thyroid head.

UCI Thyroid (id 102) is 1986 Garavan Institute data. It stays a *separate* model
head from the NHANES thyroid set: assays, units and reference ranges differ by
four decades, and pooling them would manufacture a distribution that corresponds
to no laboratory anywhere.

The `ucimlrepo` package refuses id 102 with DatasetNotFoundError ("exists in the
repository, but is not available for import"), so the canonical source is the
static zip: https://archive.ics.uci.edu/static/public/102/thyroid+disease.zip
The zip bytes are hashed and recorded in the manifest; the parsed frame is what
build_datasets consumes.

The Pima Indians diabetes set is deliberately absent. On the current UCI ids it
resolves to the Adult census table through the Python import path, and the NHANES
2021-2023 glycemic cohort (5,767 rows) is larger, more recent and better
documented, so there is nothing Pima would add that justifies the ambiguity.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import zipfile
from datetime import datetime, timezone

import pandas as pd

from app.ml.data_pipeline.fetch_nhanes import (
    RAW_DIR,
    download,
    load_manifest,
    save_manifest,
    sha256_of,
)

UCI_DIR = os.path.join(os.path.dirname(RAW_DIR), "uci")  # data/raw/uci

ANN_COLUMNS = [
    # The zip's own readme says the 21 attributes are "15 binary, 6 continuous"
    # and that the donor knows no more detail. Naming them a1..a15 / c1..c6 keeps
    # that gap visible instead of inventing a mapping to laboratory analytes.
    *[f"binary_attr_{i}" for i in range(1, 16)],
    *[f"continuous_attr_{i}" for i in range(1, 7)],
    "diagnosis",
]

# new-thyroid.data: 215 rows, class first, every attribute documented in
# new-thyroid.names (Coomans et al., Meth. Inform. Med. 22 (1983) 93-101).
NEW_THYROID_COLUMNS = [
    "diagnosis_code",
    "t3_resin_uptake_pct",
    "total_thyroxin_displacement",
    "total_t3_ria",
    "basal_tsh_ria",
    "trh_max_difference",
]

DIAGNOSIS_MAP = {1: "normal", 2: "hyperfunction", 3: "subnormal_functioning"}

DATASETS = {
    "thyroid": {
        "id": 102,
        "name": "Thyroid Disease Data Set",
        "zip_url": "https://archive.ics.uci.edu/static/public/102/thyroid+disease.zip",
        "members": {"ann-train.data": "train", "ann-test.data": "test", "new-thyroid.data": "quinlan"},
        "licence": "UCI ML Repository licence: CC BY 4.0 (see dataset page).",
        "citation": "Kuhn T. Thyroid Disease Data Set. UCI Machine Learning Repository, 1986. doi:10.24432/C5J33W",
    },
    "ckd": {
        "id": 336,
        "name": "Chronic_Kidney_Disease",
        "zip_url": None,
        "licence": "UCI ML Repository licence: CC BY 4.0 (see dataset page).",
        "citation": "Rojkar N. Chronic Kidney Disease. UCI ML Repository, 2017. doi:10.24432/C5MK75",
    },
}


def _record(manifest: dict, entry: dict) -> None:
    rows = [d for d in manifest["datasets"] if d.get("id") != entry["id"]]
    rows.append(entry)
    manifest["datasets"] = sorted(rows, key=lambda d: d["id"])


def fetch_thyroid(manifest: dict) -> dict:
    spec = DATASETS["thyroid"]
    out_dir = os.path.join(UCI_DIR, "thyroid")
    os.makedirs(out_dir, exist_ok=True)
    zip_path = os.path.join(out_dir, "thyroid+disease.zip")
    if not os.path.exists(zip_path):
        size = download(spec["zip_url"], zip_path)
        print(f"  downloaded {spec['zip_url']} ({size} bytes)")

    parsed = {}
    with zipfile.ZipFile(zip_path) as zf:
        ann = []
        for member, split in spec["members"].items():
            if member == "new-thyroid.data":
                continue
            frame = pd.read_csv(io.BytesIO(zf.read(member)), header=None, sep=r"\s+", names=ANN_COLUMNS)
            frame["split"] = split
            ann.append(frame)
        ann_frame = pd.concat(ann, ignore_index=True)
        ann_frame["label"] = ann_frame["diagnosis"].map(DIAGNOSIS_MAP).astype("string")
        new = pd.read_csv(io.BytesIO(zf.read("new-thyroid.data")), header=None, names=NEW_THYROID_COLUMNS)
        new["label"] = new["diagnosis_code"].map(DIAGNOSIS_MAP).astype("string")

    ann_parquet = os.path.join(out_dir, "uci_thyroid_ann.parquet")
    new_parquet = os.path.join(out_dir, "uci_thyroid_new.parquet")
    ann_frame.to_parquet(ann_parquet, index=False)
    new.to_parquet(new_parquet, index=False)

    entry = {
        "id": "uci/thyroid",
        "uci_id": spec["id"],
        "file": os.path.basename(zip_path),
        "url": spec["zip_url"],
        "sha256": sha256_of(zip_path),
        "bytes": os.path.getsize(zip_path),
        "parsed_rows": {"ann_21_attribute": int(len(ann_frame)), "new_thyroid_5_attribute": int(len(new))},
        "parsed_sha256": {"ann": sha256_of(ann_parquet), "new": sha256_of(new_parquet)},
        "columns": {"ann": list(ann_frame.columns), "new": list(new.columns)},
        "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "licence": spec["licence"],
        "citation": spec["citation"],
        "status": "downloaded",
    }
    _record(manifest, entry)
    return entry


def fetch_ucimlrepo(name: str, manifest: dict) -> dict:
    spec = DATASETS[name]
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError:
        print("ucimlrepo is not installed: python -m pip install ucimlrepo", file=sys.stderr)
        return {"id": f"uci/{name}", "status": "missing_dependency"}
    dataset = fetch_ucirepo(id=spec["id"])
    frame = dataset.data.features.copy()
    targets = dataset.data.targets
    if targets is not None and len(targets.columns):
        frame[targets.columns[0]] = targets[targets.columns[0]]
    out_dir = os.path.join(UCI_DIR, name)
    os.makedirs(out_dir, exist_ok=True)
    parquet = os.path.join(out_dir, f"uci_{name}.parquet")
    frame.to_parquet(parquet, index=False)
    entry = {
        "id": f"uci/{name}",
        "uci_id": spec["id"],
        "file": os.path.basename(parquet),
        "url": f"https://archive.ics.uci.edu/dataset/{spec['id']}",
        "sha256": sha256_of(parquet),
        "bytes": os.path.getsize(parquet),
        "parsed_rows": int(len(frame)),
        "columns": list(map(str, frame.columns)),
        "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "licence": spec["licence"],
        "citation": spec["citation"],
        "status": "downloaded",
    }
    _record(manifest, entry)
    return entry


def fetch(name: str) -> int:
    if name not in DATASETS:
        raise SystemExit(f"Unknown UCI dataset '{name}'. Known: {', '.join(DATASETS)}")
    manifest = load_manifest()
    entry = fetch_thyroid(manifest) if name == "thyroid" else fetch_ucimlrepo(name, manifest)
    save_manifest(manifest)
    print(json.dumps({k: v for k, v in entry.items() if k != "columns"}, indent=2))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Fetch a UCI dataset into data/raw/uci with provenance.")
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    args = parser.parse_args(argv)
    return fetch(args.dataset)


if __name__ == "__main__":
    raise SystemExit(main())
