"""Stages 4-5 - Transformation and integration.

Transformation builds the engineered drivers found in the Module 2 root-cause analysis
(Figure 1): ageing handsets, the contract window, falling usage and care contact.
Integration stacks the two extracts, adds metro-level network aggregates (no target used)
and assigns the stratified 60/20/20 split that replaces the unlabelled holdout (RAID I-01).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.governance.audit import audited


def derive_drivers(df: pd.DataFrame) -> pd.DataFrame:
    """Pure function used by the pipeline, the model and the API (one definition, no train/serve skew)."""
    out = df.copy()
    out["handset_over_1yr"] = (out["CurrentEquipmentDays"] > 365).astype("int8")      # 33.4% vs 25.3%
    out["contract_window_11_16"] = out["MonthsInService"].between(11, 16).astype("int8")  # 35.1% churn
    out["tenure_band"] = pd.cut(out["MonthsInService"], [0, 10, 16, 24, 36, np.inf],
                                labels=["0-10", "11-16", "17-24", "25-36", "37+"]).astype(str)
    out["minutes_falling_sharply"] = (out["PercChangeMinutes"] <= -83).astype("int8")  # lowest quartile
    out["any_care_call"] = (out["CustomerCareCalls"] > 0).astype("int8")
    out["drop_block_per_100_min"] = 100 * out["DroppedBlockedCalls"] / (out["MonthlyMinutes"] + 1)
    out["overage_share"] = out["OverageMinutes"] / (out["MonthlyMinutes"] + 1)
    out["revenue_per_minute"] = out["MonthlyRevenue"] / (out["MonthlyMinutes"] + 1)
    return out


@audited("transform", zone="interim")
def transform(df: pd.DataFrame) -> pd.DataFrame:
    return derive_drivers(df)


@audited("integrate", zone="processed")
def integrate(df: pd.DataFrame, test_size: float = 0.20, validation_size: float = 0.20,
              random_state: int = 42) -> pd.DataFrame:
    out = df.copy()
    metro = out.groupby("service_metro").agg(
        metro_customers=("customer_key", "size"),
        metro_avg_dropped_calls=("DroppedCalls", "mean"),
        metro_avg_revenue=("MonthlyRevenue", "mean"),
    ).reset_index()
    out = out.merge(metro, on="service_metro", how="left", validate="many_to_one")
    out["split"] = "holdout_scoring"
    labelled = out.index[out["source_file"] == "train"]
    y = out.loc[labelled, "Churn"].astype(int)
    trval, test = train_test_split(labelled, test_size=test_size, stratify=y, random_state=random_state)
    train, val = train_test_split(trval, test_size=validation_size / (1 - test_size),
                                  stratify=y.loc[trval], random_state=random_state)
    out.loc[train, "split"] = "train"
    out.loc[val, "split"] = "validation"
    out.loc[test, "split"] = "test"
    return out
