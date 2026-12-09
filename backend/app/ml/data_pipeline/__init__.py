"""Offline data-collection tooling for the Tier-1 disease models.

Run from the backend directory:
    python -m app.ml.data_pipeline.fetch_nhanes --cycle 2021-2023 --dump-columns
    python -m app.ml.data_pipeline.fetch_uci --dataset thyroid
    python -m app.ml.data_pipeline.build_datasets --task all
    python -m app.ml.data_pipeline.verify_manifest
"""
