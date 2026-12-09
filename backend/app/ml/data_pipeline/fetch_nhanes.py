"""NHANES fetcher: idempotent, checksummed, resumable.

Files land in app/ml/data/raw/nhanes/<cycle>/ and every download is recorded in
app/ml/data/manifests/datasets.json with url, sha256, bytes, retrieved_at, licence
and citation. Re-running skips anything whose sha256 already matches, so a
partial download resumes instead of restarting.

NHANES is a US federal survey: the files are not PHI we handle, they are public
data, and the licence/citation fields exist because a paper has to reproduce
where every row came from.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Optional

CYCLE_YEAR = {
    "2021-2023": "2021",
    "2017-2020P": "2017",
    "2017-2018": "2017",
    "2019-2020": "2019",
    "2015-2016": "2015",
    "2011-2012": "2011",
    "2007-2008": "2007",
}

URL_TEMPLATE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt"

LICENCE = (
    "NHANES public data files. The National Health and Nutrition Examination "
    "Survey is conducted by NCHS/CDC; public-use data files are unrestricted "
    "public domain US Government work with an attribution requirement."
)
CITATION = (
    "U.S. Department of Health and Human Services, Centers for Disease Control and "
    "Prevention, National Center for Health Statistics. National Health and "
    "Nutrition Examination Survey. https://www.cdc.gov/nchs/nhanes/index.htm"
)

DATA_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
RAW_DIR = os.path.join(DATA_ROOT, "raw", "nhanes")
MANIFEST_DIR = os.path.join(DATA_ROOT, "manifests")
MANIFEST_PATH = os.path.join(MANIFEST_DIR, "datasets.json")


def sha256_of(path: str, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest() -> dict:
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, "r", encoding="utf-8") as handle:
            return json.load(handle)
    return {"datasets": [], "note": "sha256 of each downloaded source file; consumed by verify_manifest.py"}


def save_manifest(manifest: dict) -> None:
    os.makedirs(MANIFEST_DIR, exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _record(manifest: dict, entry: dict) -> None:
    datasets = [d for d in manifest["datasets"] if d.get("id") != entry["id"]]
    datasets.append(entry)
    manifest["datasets"] = sorted(datasets, key=lambda d: d["id"])


def _find(manifest: dict, file_id: str) -> Optional[dict]:
    return next((d for d in manifest["datasets"] if d.get("id") == file_id), None)


def download(url: str, dest: str, resume: bool = True) -> int:
    """Fetch url to dest via a .part file, resuming if the server supports ranges."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    existing = os.path.getsize(part) if (resume and os.path.exists(part)) else 0
    request = urllib.request.Request(url, headers={"User-Agent": "medreport-ai-data-pipeline/1.0"})
    if existing:
        request.add_header("Range", f"bytes={existing}-")
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            mode = "ab" if response.status == 206 and existing else "wb"
            start = existing if mode == "ab" else 0
            with open(part, mode) as out:
                written = start
                while True:
                    block = response.read(1 << 20)
                    if not block:
                        break
                    out.write(block)
                    written += len(block)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return 404
        raise
    os.replace(part, dest)
    return written


def fetch(cycle: str, filenames: list[str], manifest: dict, force: bool = False) -> dict:
    year = CYCLE_YEAR.get(cycle)
    if year is None:
        raise SystemExit(f"Unknown cycle '{cycle}'. Known: {', '.join(CYCLE_YEAR)}")
    results = {}
    for name in filenames:
        file_id = f"nhanes/{cycle}/{name}"
        dest = os.path.join(RAW_DIR, cycle, f"{name}.xpt")
        url = URL_TEMPLATE.format(year=year, name=name)
        if os.path.exists(dest) and not force:
            digest = sha256_of(dest)
            prior = _find(manifest, file_id)
            if prior and prior.get("sha256") == digest:
                results[name] = "cached"
                continue
        else:
            digest = None

        print(f"  fetching {name} <- {url}")
        try:
            size = download(url, dest)
        except urllib.error.URLError as exc:
            print(f"  !! {name}: network error {exc}", file=sys.stderr)
            _record(manifest, {"id": file_id, "url": url, "status": "fetch_failed", "error": str(exc)})
            results[name] = "error"
            continue
        if size == 404:
            print(f"  ?? {name}: 404 (file does not exist in this cycle)")
            _record(manifest, {"id": file_id, "url": url, "status": "not_available"})
            results[name] = "missing"
            continue
        digest = sha256_of(dest)
        _record(
            manifest,
            {
                "id": file_id,
                "cycle": cycle,
                "file": name,
                "url": url,
                "sha256": digest,
                "bytes": os.path.getsize(dest),
                "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "licence": LICENCE,
                "citation": CITATION,
                "status": "downloaded",
            },
        )
        results[name] = "downloaded"
        time.sleep(0.3)  # be polite to the NCHS servers
    return results


def dump_columns(cycle: str, filenames: list[str]) -> None:
    """Print the real variable names per file: the mapping table in build_datasets
    is written against these, never against remembered variable codes."""
    import pandas as pd

    for name in filenames:
        path = os.path.join(RAW_DIR, cycle, f"{name}.xpt")
        if not os.path.exists(path):
            print(f"{name}: not downloaded")
            continue
        frame = _read_xpt(path)
        print(f"\n=== {name} ({len(frame)} rows, {len(frame.columns)} cols) ===")
        print(", ".join(sorted(frame.columns)))


def _read_xpt(path: str):
    """pyreadstat is preferred (it keeps labels) but raises UnicodeDecodeError on
    NHANES files whose labels contain a non-UTF-8 micro sign, so fall back."""
    import pandas as pd

    try:
        import pyreadstat

        frame, _meta = pyreadstat.read_xport(path)
        return frame
    except Exception:
        return pd.read_sas(path, format="xport")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Fetch NHANES XPT files into data/raw and record provenance.")
    parser.add_argument("--cycle", required=True, choices=sorted(CYCLE_YEAR))
    parser.add_argument("--files", nargs="*", default=None, help="Component files, e.g. DEMO_L GHB_L BIOPRO_L")
    parser.add_argument("--force", action="store_true", help="Re-download even when the checksum matches")
    parser.add_argument("--dump-columns", action="store_true", help="Print variable names for fetched files")
    parser.add_argument("--list", action="store_true", dest="show", help="Show manifest rows for the cycle")
    args = parser.parse_args(argv)

    manifest = load_manifest()
    files = args.files or []
    if files:
        results = fetch(args.cycle, files, manifest, force=args.force)
        save_manifest(manifest)
        print(json.dumps(results, indent=2))
    if args.dump_columns:
        dump_columns(args.cycle, files)
    if args.show:
        for row in manifest["datasets"]:
            if row.get("cycle") == args.cycle:
                print(f"{row['id']}: {row.get('status')} {row.get('sha256', '')[:12]} {row.get('bytes', '')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
