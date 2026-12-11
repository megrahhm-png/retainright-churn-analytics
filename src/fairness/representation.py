"""Stage 7 - Bias Detection Suite: representation bias in the prepared data (Fairlearn).

Runs before any model exists, so it audits the data, not predictions. For each Module 2 fairness
attribute (household age band, income band, credit rating, area type) it reports:

* share       - group share of the labelled training rows; groups under 2% are "under-represented"
* rep_ratio   - training share / holdout share. The holdout is an independent draw of the same
                customer base, so a ratio outside 0.80-1.25 signals sampling bias
* split_ratio - min/max share across train, validation and test, proving the split kept groups intact
* base_rate   - observed churn rate per group via Fairlearn MetricFrame; the min/max ratio is the
                label-imbalance ratio a model could learn (Module 1 threshold 0.80)
* unknown     - share of "Unknown", a missing-not-at-random warning (RAID I-02)
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from fairlearn.metrics import MetricFrame, count, selection_rate

from src.governance.audit import audit_event, require_access

ATTRIBUTES = ["hh_age_band", "income_band", "CreditRating", "area_type"]
MIN_SHARE = 0.02
REP_BAND = (0.80, 1.25)
RATIO_THRESHOLD = 0.80


def representation_report(processed: pd.DataFrame, fairness: pd.DataFrame,
                          role: str = "fairness_auditor") -> dict:
    require_access(role, "fairness", "read")
    df = processed[["customer_key", "Churn", "split", "source_file"]].merge(
        fairness, on="customer_key", how="inner", validate="one_to_one")
    labelled = df[df["source_file"] == "train"]
    holdout = df[df["source_file"] == "holdout"]
    y = labelled["Churn"].astype(int)
    report = {"rows_labelled": len(labelled), "rows_holdout": len(holdout), "attributes": {}}
    for attr in ATTRIBUTES:
        mf = MetricFrame(metrics={"count": count, "base_rate": selection_rate},
                         y_true=y, y_pred=y, sensitive_features=labelled[attr])
        g = mf.by_group.copy()
        g["share"] = g["count"] / len(labelled)
        hold_share = holdout[attr].value_counts(normalize=True)
        g["holdout_share"] = g.index.map(hold_share).fillna(0)
        g["rep_ratio"] = g["share"] / g["holdout_share"].where(g["holdout_share"] > 0)
        split_shares = (labelled.groupby("split")[attr].value_counts(normalize=True).unstack(0))
        g["split_ratio"] = (split_shares.min(axis=1) / split_shares.max(axis=1)).reindex(g.index)
        known = g.drop(index=["Unknown", "Suppressed"], errors="ignore")
        flags = []
        for grp, row in g.iterrows():
            if grp == "Suppressed":  # k-anonymity suppression bucket, reported separately
                continue
            if row["share"] < MIN_SHARE:
                flags.append(f"{grp}: under-represented ({row['share']:.1%} of rows)")
            if not (REP_BAND[0] <= row["rep_ratio"] <= REP_BAND[1]):
                flags.append(f"{grp}: train/holdout representation ratio {row['rep_ratio']:.2f}")
        base_ratio = float(known["base_rate"].min() / known["base_rate"].max())
        if base_ratio < RATIO_THRESHOLD:
            flags.append(f"churn base-rate ratio {base_ratio:.2f} < {RATIO_THRESHOLD}")
        unknown_share = float(g.loc["Unknown", "share"]) if "Unknown" in g.index else 0.0
        if unknown_share > 0.10:
            flags.append(f"Unknown = {unknown_share:.1%} (missing not at random check)")
        report["attributes"][attr] = {
            "groups": {str(k): {kk: (round(float(vv), 4) if pd.notna(vv) else None)
                                for kk, vv in v.items()} for k, v in g.iterrows()},
            "base_rate_ratio_known_groups": round(base_ratio, 3),
            "min_split_ratio": round(float(g.drop(index="Suppressed", errors="ignore")["split_ratio"].min()), 3),
            "unknown_share": round(unknown_share, 4),
            "flags": flags,
            "status": "review" if flags else "pass",
        }
    report["overall_status"] = ("review" if any(a["status"] == "review"
                                                for a in report["attributes"].values()) else "pass")
    audit_event("bias_scan", role=role, dataset="fairness", status=report["overall_status"],
                attributes=ATTRIBUTES,
                flags=sum(len(a["flags"]) for a in report["attributes"].values()))
    return report


def write_report(report: dict, path: str | Path = "reports/bias_report.json") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, indent=2), encoding="utf-8")
