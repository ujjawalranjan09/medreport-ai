"""Manifest integrity check (Part-1 gate 1).

Re-hashes every raw file the manifest claims to have and exits 1 on any
mismatch, so a corrupted or hand-edited download cannot silently feed a model.
Also asserts that every downloaded row carries licence + citation + retrieved_at,
because those are the fields a reviewer asks for.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from app.ml.data_pipeline.fetch_nhanes import MANIFEST_PATH, RAW_DIR, sha256_of

DATA_ROOT = os.path.dirname(os.path.dirname(RAW_DIR))  # data/
UCI_DIR = os.path.join(DATA_ROOT, "raw", "uci")

PROVENANCE_FIELDS = ("url", "sha256", "bytes", "retrieved_at", "licence", "citation")


def _manifest_path_for(row: dict) -> str | None:
    """nhanes/<cycle>/<FILE> -> raw/nhanes/<cycle>/<FILE>.xpt; uci/<name> -> the stored file."""
    file_id = row.get("id", "")
    if file_id.startswith("nhanes/"):
        _, cycle, name = file_id.split("/", 2)
        return os.path.join(RAW_DIR, cycle, f"{name}.xpt")
    if file_id.startswith("uci/"):
        name = file_id.split("/", 1)[1]
        return os.path.join(UCI_DIR, name, row.get("file", ""))
    return row.get("path")


def _disk_ids() -> set[str]:
    ids = set()
    for cycle_dir in sorted(os.listdir(RAW_DIR)) if os.path.isdir(RAW_DIR) else []:
        full = os.path.join(RAW_DIR, cycle_dir)
        if not os.path.isdir(full):
            continue
        for name in sorted(os.listdir(full)):
            if name.endswith(".part"):
                continue
            if cycle_dir == "uci":  # nested layout under data/raw/uci (pre-fix leftovers)
                continue
            ids.add(f"nhanes/{cycle_dir}/{name[:-4] if name.endswith('.xpt') else name}")
    if os.path.isdir(UCI_DIR):
        for dataset in sorted(os.listdir(UCI_DIR)):
            if os.path.isdir(os.path.join(UCI_DIR, dataset)):
                ids.add(f"uci/{dataset}")
    return ids


def check(strict: bool = True) -> tuple[list[str], list[str]]:
    if not os.path.exists(MANIFEST_PATH):
        return [f"missing manifest: {MANIFEST_PATH}"], []
    with open(MANIFEST_PATH, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    errors: list[str] = []
    warnings: list[str] = []
    for row in manifest.get("datasets", []):
        file_id = row.get("id", "?")
        if row.get("status") != "downloaded":
            warnings.append(f"{file_id}: status={row.get('status')} (no file to verify)")
            continue
        path = _manifest_path_for(row)
        if not path or not os.path.exists(path):
            errors.append(f"{file_id}: recorded as downloaded but the file is absent ({path})")
            continue
        actual = sha256_of(path)
        if actual != row.get("sha256"):
            errors.append(f"{file_id}: sha256 mismatch (manifest {row.get('sha256','')[:12]} != disk {actual[:12]})")
        if os.path.getsize(path) != row.get("bytes"):
            warnings.append(f"{file_id}: byte count differs from manifest")
        missing = [f for f in PROVENANCE_FIELDS if not row.get(f)]
        if missing:
            errors.append(f"{file_id}: provenance fields missing: {missing}")

    recorded = {r["id"] for r in manifest.get("datasets", [])}
    orphans = sorted(_disk_ids() - recorded)
    for file_id in orphans:
        errors.append(f"{file_id}: present on disk but absent from the manifest")
    for cycle_dir in sorted(os.listdir(RAW_DIR)) if os.path.isdir(RAW_DIR) else []:
        full = os.path.join(RAW_DIR, cycle_dir)
        if os.path.isdir(full):
            for name in os.listdir(full):
                if name.endswith(".part"):
                    warnings.append(f"leftover partial download: {cycle_dir}/{name}")
    return errors, warnings


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Verify every manifest entry against the files on disk.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable output for CI")
    args = parser.parse_args(argv)

    errors, warnings = check()
    if args.json:
        print(json.dumps({"errors": errors, "warnings": warnings}, indent=2))
    else:
        for warning in warnings:
            print(f"WARN  {warning}")
        for error in errors:
            print(f"FAIL  {error}", file=sys.stderr)
        print(f"verify_manifest: {len(errors)} error(s), {len(warnings)} warning(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
