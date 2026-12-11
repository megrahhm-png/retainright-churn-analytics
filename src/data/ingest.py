"""Stage 1 - Ingestion (FR1). Reads the two Cell2Cell extracts listed in the Module 2 Data Dictionary.

Source: Kaggle "Telecom churn (cell2cell)" (jpacse, 2018), downloaded with the Kaggle API into the
access-controlled raw zone. Ingestion records file checksums for lineage and logs the read.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.validate import check_columns
from src.governance.audit import audit_event, file_sha256, require_access

SOURCES = {
    "train": "cell2celltrain.csv",      # 51,047 rows x 58 columns, Churn labelled
    "holdout": "cell2cellholdout.csv",  # 20,000 rows x 58 columns, Churn blank (RAID I-01)
}


def read_source(raw_dir: str | Path, name: str, role: str = "pipeline_service") -> pd.DataFrame:
    require_access(role, "raw", "read")
    path = Path(raw_dir) / SOURCES[name]
    df = pd.read_csv(path, dtype={"CustomerID": "int64"})
    problems = check_columns(df.columns)
    if problems:
        audit_event("read", role=role, dataset=f"raw/{path.name}", status="failed", problems=problems)
        raise ValueError(f"{path.name}: {problems}")
    audit_event("read", role=role, dataset=f"raw/{path.name}", rows_out=len(df), cols_out=df.shape[1],
                file_sha256=file_sha256(path))
    return df


def ingest(raw_dir: str | Path = "data/raw") -> pd.DataFrame:
    """Read both extracts and stack them with a ``source_file`` column (integration key)."""
    frames = []
    for name in SOURCES:
        df = read_source(raw_dir, name)
        df.insert(1, "source_file", name)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    print(ingest().groupby("source_file").size())
