"""RetainRight ETL orchestration DAG (Prefect 3).

    ingest -> validate_raw -> anonymize -> clean -> transform -> integrate
           -> validate_processed -> bias_scan -> publish

Run locally:   RR_HASH_SALT=<secret> python -m pipeline.retainright_flow
Run in Docker: docker build -t retainright-pipeline . && docker run --env-file .env \
                 -v $PWD/data:/app/data -v $PWD/reports:/app/reports -v $PWD/logs:/app/logs retainright-pipeline
Schedule:      prefect deploy (monthly, aligned with the Module 2 monthly CRM refresh)
"""
from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml
from prefect import flow, get_run_logger, task

from src.data.clean import clean, quality_profile, save_params
from src.data.expectations import (
    processed_expectations,
    raw_expectations,
    run_suite,
    write_summary,
)
from src.data.ingest import ingest
from src.fairness.representation import representation_report, write_report
from src.features.build_features import integrate, transform
from src.governance.audit import RUN_ID, audit_event, fingerprint, require_access
from src.privacy.anonymize import (
    anonymize,
    enforce_k_anonymity,
    k_anonymity,
    residual_pii_columns,
    split_fairness_table,
)

FAIRNESS_QIS = ["hh_age_band", "income_band", "CreditRating", "area_type"]

PARAMS = yaml.safe_load(Path("configs/params.yaml").read_text(encoding="utf-8"))
LINEAGE: list[dict] = []
K_REPORT: dict = {}


def _lineage(stage: str, df: pd.DataFrame, note: str) -> None:
    LINEAGE.append({"stage": stage, "rows": len(df), "columns": int(df.shape[1]),
                    "sha256": fingerprint(df)[:16], "note": note})


@task(name="1 ingest", retries=2, retry_delay_seconds=10)
def ingest_task(raw_dir: str) -> pd.DataFrame:
    df = ingest(raw_dir)
    _lineage("ingest", df, "cell2celltrain.csv + cell2cellholdout.csv stacked with source_file")
    get_run_logger().info("ingested %s rows x %s columns", *df.shape)
    return df


@task(name="2 validate_raw")
def validate_raw_task(df: pd.DataFrame) -> dict:
    summary = run_suite(df, "raw_cell2cell_suite", raw_expectations(list(df.columns)), "raw_cell2cell")
    get_run_logger().info("raw suite: %s/%s passed, %s warnings", summary["passed"],
                          summary["evaluated"], summary["warnings_failed"])
    if not summary["gate_passed"]:
        raise ValueError("raw validation gate failed - see Data Docs")
    return summary


@task(name="3 anonymize")
def anonymize_task(df: pd.DataFrame) -> pd.DataFrame:
    out = anonymize(df)
    leaked = residual_pii_columns(out.columns)
    if leaked:
        raise ValueError(f"PII columns survived anonymization: {leaked}")
    _lineage("anonymize", out, "CustomerID hashed; ServiceArea, age, income generalized; 13 fields dropped")
    return out


@task(name="4 clean")
def clean_task(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    before = quality_profile(df)
    out, params = clean(df)
    after = quality_profile(out)
    save_params(params)
    _lineage("clean", out, "duplicates, negatives, missing blocks, HandsetPrice Unknown, caps")
    return out, {"before": before, "after": after}


@task(name="5 transform")
def transform_task(df: pd.DataFrame) -> pd.DataFrame:
    out = transform(df)
    _lineage("transform", out, "8 engineered drivers from the Module 2 root-cause analysis")
    return out


@task(name="6 integrate")
def integrate_task(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = PARAMS["split"]
    out = integrate(df, s["test_size"], s["validation_size"], s["random_state"])
    analytics, fairness = split_fairness_table(out)
    K_REPORT["before"] = k_anonymity(fairness, FAIRNESS_QIS)
    fairness, K_REPORT["suppression"] = enforce_k_anonymity(fairness, FAIRNESS_QIS)
    _lineage("integrate", analytics, "metro aggregates joined; stratified 60/20/20 split; "
             "protected attributes moved to restricted table")
    return analytics, fairness


@task(name="7 validate_processed")
def validate_processed_task(df: pd.DataFrame) -> dict:
    summary = run_suite(df, "processed_churn_suite", processed_expectations(list(df.columns)),
                        "processed_churn_features")
    get_run_logger().info("processed suite: %s/%s passed", summary["passed"], summary["evaluated"])
    if not summary["gate_passed"]:
        raise ValueError("processed validation gate failed - nothing published")
    return summary


@task(name="8 bias_scan")
def bias_task(analytics: pd.DataFrame, fairness: pd.DataFrame) -> dict:
    report = representation_report(analytics, fairness)
    report["k_anonymity"] = {
        "fairness_table_before": K_REPORT["before"],
        "suppression": K_REPORT["suppression"],
        "fairness_table_after": k_anonymity(fairness, FAIRNESS_QIS),
        "analytics_table": k_anonymity(analytics, ["service_metro"]),
    }
    write_report(report)
    return report


@task(name="9 publish")
def publish_task(analytics: pd.DataFrame, fairness: pd.DataFrame, quality: dict,
                 summaries: list[dict], bias: dict, started: float) -> dict:
    require_access("pipeline_service", "processed", "write")
    require_access("pipeline_service", "fairness", "write")
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("data/restricted").mkdir(parents=True, exist_ok=True)
    analytics.to_parquet("data/processed/churn_features.parquet", index=False)
    fairness.to_parquet("data/restricted/fairness_attributes.parquet", index=False)
    # Dashboard feed: segment aggregates only (no customer-level rows reach Power BI).
    labelled = analytics[analytics["source_file"] == "train"]
    feed = (labelled.groupby(["tenure_band", "handset_over_1yr", "service_metro"], observed=True)
            .agg(customers=("customer_key", "size"), churn_rate=("Churn", "mean"),
                 avg_revenue=("MonthlyRevenue", "mean")).reset_index())
    feed = feed[feed["customers"] >= 10]  # small-cell suppression
    feed.to_parquet("data/processed/dashboard_segment_feed.parquet", index=False)
    for name, frame in [("processed/churn_features", analytics), ("restricted/fairness_attributes", fairness),
                        ("processed/dashboard_segment_feed", feed)]:
        audit_event("write", role="pipeline_service", dataset=name, rows_out=len(frame),
                    cols_out=frame.shape[1], output_sha256=fingerprint(frame))
    _lineage("publish", analytics, "churn_features.parquet (model + scoring), dashboard feed, fairness table")
    manifest = {
        "run_id": RUN_ID,
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "seconds": round(time.time() - started, 1),
        "lineage": LINEAGE,
        "quality": quality,
        "validation": [{k: v for k, v in s.items() if k != "results"} for s in summaries],
        "bias_overall": bias["overall_status"],
        "outputs": {"churn_features": list(analytics.shape), "fairness_attributes": list(fairness.shape),
                    "dashboard_segment_feed": list(feed.shape)},
        "split_counts": analytics["split"].value_counts().to_dict(),
    }
    Path("reports/pipeline_manifest.json").write_text(json.dumps(manifest, indent=2, default=str),
                                                      encoding="utf-8")
    return manifest


@flow(name="retainright-etl", log_prints=True)
def retainright_etl(raw_dir: str = "data/raw") -> dict:
    started = time.time()
    LINEAGE.clear()
    K_REPORT.clear()
    raw = ingest_task(raw_dir)
    raw_summary = validate_raw_task(raw)
    pseudo = anonymize_task(raw)
    cleaned, quality = clean_task(pseudo)
    features = transform_task(cleaned)
    analytics, fairness = integrate_task(features)
    processed_summary = validate_processed_task(analytics)
    summaries = [raw_summary, processed_summary]
    write_summary(summaries)
    bias = bias_task(analytics, fairness)
    return publish_task(analytics, fairness, quality, summaries, bias, started)


if __name__ == "__main__":
    result = retainright_etl()
    print(json.dumps({k: result[k] for k in ("run_id", "outputs", "split_counts", "validation")},
                     indent=2, default=str))
