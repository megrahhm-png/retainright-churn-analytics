"""Stage 3 - Cleaning (FR1, RAID I-02, I-03). Each rule maps to a Data Dictionary quality note.

Imputation statistics are fitted on the labelled training rows only and re-applied to the holdout,
so no information from scoring data leaks into training (Kreuzberger et al., 2023).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.governance.audit import audited

REVENUE_BLOCK = ["MonthlyRevenue", "MonthlyMinutes", "TotalRecurringCharge", "DirectorAssistedCalls",
                 "OverageMinutes", "RoamingCalls"]                 # 156 blanks in train, 60 in holdout
CHANGE_BLOCK = ["PercChangeMinutes", "PercChangeRevenues"]          # 367 / 135 blanks
EQUIPMENT_BLOCK = ["Handsets", "HandsetModels", "CurrentEquipmentDays"]  # 1 blank row
NON_NEGATIVE = ["MonthlyRevenue", "TotalRecurringCharge", "CurrentEquipmentDays"]  # 3 / 8 / 76 negatives
CAP_COLUMNS = ["MonthlyRevenue", "MonthlyMinutes", "OverageMinutes", "TotalRecurringCharge"]
CAP_QUANTILE = 0.999
YES_NO = ["HandsetRefurbished", "HandsetWebCapable", "OptOutMailings", "NewCellphoneUser",
          "NotNewCellphoneUser", "MadeCallToRetentionTeam"]


def quality_profile(df: pd.DataFrame) -> dict:
    """Counts reported before and after cleaning (shown on the data-preparation slide)."""
    train = df[df["source_file"] == "train"]
    return {
        "rows": len(df),
        "duplicate_keys": int(df["customer_key"].duplicated().sum()),
        "duplicate_rows": int(df.drop(columns=["customer_key"]).duplicated().sum()),
        "cells_missing": int(df.drop(columns=["Churn"]).isna().sum().sum()),
        "train_missing_revenue_block": int(train["MonthlyRevenue"].isna().sum()),
        "train_missing_change_block": int(train["PercChangeMinutes"].isna().sum()),
        "negative_values": {c: int((df[c] < 0).sum()) for c in NON_NEGATIVE},
        "handset_price_unknown": int((df["HandsetPrice"].astype(str) == "Unknown").sum()),
    }


def fit_cleaning_params(train: pd.DataFrame) -> dict:
    numeric = [*REVENUE_BLOCK, *CHANGE_BLOCK, *EQUIPMENT_BLOCK, "HandsetPrice"]
    t = train.copy()
    for c in NON_NEGATIVE:
        t.loc[t[c] < 0, c] = np.nan
    t["HandsetPrice"] = pd.to_numeric(t["HandsetPrice"], errors="coerce")
    return {
        "medians": {c: float(t[c].median()) for c in numeric},
        "caps": {c: float(t[c].quantile(CAP_QUANTILE)) for c in CAP_COLUMNS},
    }


@audited("clean", zone="interim")
def clean(df: pd.DataFrame, params: dict | None = None) -> tuple[pd.DataFrame, dict]:
    out = df.copy()
    # 1. Duplicates: exact-row and key duplicates are removed (none found in Cell2Cell, check kept).
    out = out.drop_duplicates()
    out = out.drop_duplicates(subset="customer_key", keep="first")
    # 2. Target: Yes/No -> 1/0; holdout stays missing by design (scoring only).
    out["Churn"] = out["Churn"].map({"Yes": 1, "No": 0}).astype("Int8")
    for c in YES_NO:
        out[c] = out[c].map({"Yes": 1, "No": 0}).astype("int8")
    # Block-level missing flags are taken before any value is blanked by the rules below.
    out["usage_missing"] = out["MonthlyRevenue"].isna().astype("int8")
    out["change_missing"] = out["PercChangeMinutes"].isna().astype("int8")
    # 3. Impossible values -> missing, with flags (negative revenue, charge, equipment age).
    for c in NON_NEGATIVE:
        out[f"{c}_was_negative"] = (out[c] < 0).astype("int8")
        out.loc[out[c] < 0, c] = np.nan
    # 4. HandsetPrice "Unknown" (56.8% of train) -> numeric + unknown flag, never dropped (RAID I-02).
    out["handset_price_unknown"] = (out["HandsetPrice"].astype(str) == "Unknown").astype("int8")
    out["HandsetPrice"] = pd.to_numeric(out["HandsetPrice"], errors="coerce")
    # 5. Missing blocks -> train median + block-level missing flag.
    params = params or fit_cleaning_params(out[out["source_file"] == "train"])
    for c, m in params["medians"].items():
        out[c] = out[c].fillna(m)
    # 6. Heavy tails capped at the 99.9th percentile of train (protects linear baseline).
    for c, cap in params["caps"].items():
        out[c] = out[c].clip(upper=cap)
    return out.reset_index(drop=True), params


def save_params(params: dict, path: str | Path = "reports/cleaning_params.json") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(params, indent=2), encoding="utf-8")
