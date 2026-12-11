"""Stage 2 - Anonymization and PII removal (Data Anonymization Plan, docs/ANONYMIZATION_PLAN.md).

Cell2Cell has no names, phone numbers or addresses, but it does hold a persistent customer
identifier, a fine-grained location code (747 service areas) and household demographics that
act as quasi-identifiers. The plan applies four controls, in order:

1. Pseudonymize  CustomerID -> salted SHA-256 ``customer_key`` (salt held by the Data Steward).
2. Generalize    ServiceArea -> 3-letter metro; AgeHH1 -> age band; IncomeGroup -> income band.
3. Minimize      drop the 13 household fields excluded by the Module 1 Ethical AI Charter.
4. Separate      protected attributes move to a restricted fairness table keyed by customer_key.

A k-anonymity check on the remaining quasi-identifiers is reported after generalization.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd

from src.data.validate import EXCLUDED_DEMOGRAPHICS
from src.governance.audit import audited

K_THRESHOLD = 5            # minimum equivalence-class size
METRO_MIN_CUSTOMERS = 100  # metros smaller than this are suppressed to "OTH"
FAIRNESS_COLUMNS = ["customer_key", "hh_age_band", "income_band", "CreditRating", "area_type"]
QUASI_IDENTIFIERS = ["service_metro", "hh_age_band", "income_band", "area_type"]


def get_salt() -> str:
    salt = os.environ.get("RR_HASH_SALT")
    if not salt:
        raise RuntimeError("RR_HASH_SALT is not set; the Data Steward issues it via the secret store")
    return salt


def hash_id(value, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{value}".encode()).hexdigest()[:16]


def age_band(age: pd.Series) -> pd.Series:
    """AgeHH1 of 0 or blank means unknown in Cell2Cell; bands follow Module 2 fairness groups."""
    bins = [0, 34, 49, 64, np.inf]
    labels = ["18-34", "35-49", "50-64", "65+"]
    banded = pd.cut(age.where(age > 0), bins=bins, labels=labels).astype("object")
    return banded.fillna("Unknown")


def income_band(income: pd.Series) -> pd.Series:
    mapping = {0: "Unknown", 1: "Low", 2: "Low", 3: "Low", 4: "Middle", 5: "Middle", 6: "Middle",
               7: "High", 8: "High", 9: "High"}
    return pd.to_numeric(income, errors="coerce").map(mapping).fillna("Unknown")


@audited("anonymize", zone="interim")
def anonymize(df: pd.DataFrame, salt: str | None = None) -> pd.DataFrame:
    salt = salt or get_salt()
    out = df.copy()
    out.insert(0, "customer_key", out["CustomerID"].map(lambda v: hash_id(v, salt)))
    metro = out["ServiceArea"].fillna("UNK").str[:3].str.upper()
    counts = metro.map(metro.value_counts())
    out["service_metro"] = metro.where(counts >= METRO_MIN_CUSTOMERS, "OTH")
    out["hh_age_band"] = age_band(out["AgeHH1"])
    out["income_band"] = income_band(out["IncomeGroup"])
    out["area_type"] = out["PrizmCode"].fillna("Unknown")
    drop = ["CustomerID", "AgeHH1", "AgeHH2", "IncomeGroup", "PrizmCode", *EXCLUDED_DEMOGRAPHICS]
    return out.drop(columns=[c for c in drop if c in out.columns])


def split_fairness_table(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (analytics table without protected attributes, restricted fairness table)."""
    fairness = df[FAIRNESS_COLUMNS].copy()
    analytics = df.drop(columns=[c for c in FAIRNESS_COLUMNS if c != "customer_key"])
    return analytics, fairness


def k_anonymity(df: pd.DataFrame, quasi_identifiers=QUASI_IDENTIFIERS, k: int = K_THRESHOLD) -> dict:
    sizes = df.groupby(list(quasi_identifiers), observed=True).size()
    small = sizes[sizes < k]
    return {
        "quasi_identifiers": list(quasi_identifiers),
        "k_threshold": k,
        "equivalence_classes": len(sizes),
        "min_class_size": int(sizes.min()),
        "classes_below_k": len(small),
        "records_in_classes_below_k": int(small.sum()),
        "share_records_below_k": round(float(small.sum() / len(df)), 4),
    }


def enforce_k_anonymity(df: pd.DataFrame, quasi_identifiers, k: int = K_THRESHOLD,
                        suppress_order=("hh_age_band", "income_band", "area_type")) -> tuple[pd.DataFrame, dict]:
    """Local suppression: set "Suppressed" on one quasi-identifier at a time for rows that sit in
    equivalence classes smaller than k, until every class has at least k rows."""
    out = df.copy()
    for col in suppress_order:
        sizes = out.groupby(list(quasi_identifiers), observed=True)[quasi_identifiers[0]].transform("size")
        small = sizes < k
        if not small.any():
            break
        out.loc[small, col] = "Suppressed"
    sizes = out.groupby(list(quasi_identifiers), observed=True)[quasi_identifiers[0]].transform("size")
    cells = {c: int((out[c] == "Suppressed").sum()) for c in suppress_order}
    withheld = int((sizes < k).sum())
    out = out[sizes >= k]  # last resort: withhold the record from the fairness store
    return out, {"cells_suppressed": cells, "records_withheld": withheld}


def residual_pii_columns(columns) -> list[str]:
    """Columns that must never appear in interim/processed zones."""
    banned = {"CustomerID", "ServiceArea", "AgeHH1", "AgeHH2", *EXCLUDED_DEMOGRAPHICS}
    return sorted(banned & set(columns))
