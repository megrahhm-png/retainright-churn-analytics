import json

import pandas as pd
import pytest

from src.data.clean import clean, quality_profile
from src.features.build_features import integrate, transform
from src.governance import audit
from src.privacy.anonymize import (
    anonymize,
    enforce_k_anonymity,
    hash_id,
    k_anonymity,
    residual_pii_columns,
    split_fairness_table,
)


def _prepared(raw_df):
    cleaned, _ = clean(anonymize(raw_df, salt="test-salt"))
    return integrate(transform(cleaned))


def test_anonymize_removes_direct_and_quasi_identifiers(raw_df):
    out = anonymize(raw_df, salt="test-salt")
    assert residual_pii_columns(out.columns) == []
    assert out["customer_key"].str.fullmatch(r"[0-9a-f]{16}").all()
    assert out["customer_key"].is_unique


def test_hash_is_salted_and_deterministic():
    assert hash_id(3000002, "a") == hash_id(3000002, "a")
    assert hash_id(3000002, "a") != hash_id(3000002, "b")


def test_age_zero_becomes_unknown(raw_df):
    out = anonymize(raw_df, salt="test-salt")
    zero_age = raw_df["AgeHH1"].eq(0).values
    assert (out.loc[zero_age, "hh_age_band"] == "Unknown").all()


def test_clean_leaves_no_missing_or_negative_values(raw_df):
    cleaned, params = clean(anonymize(raw_df, salt="test-salt"))
    prof = quality_profile(cleaned)
    assert prof["cells_missing"] == 0
    assert all(v == 0 for v in prof["negative_values"].values())
    assert cleaned["usage_missing"].sum() == 10          # 5 train + 5 holdout rows had blanks
    assert set(params["medians"]) >= {"MonthlyRevenue", "HandsetPrice"}


def test_clean_keeps_holdout_unlabelled(raw_df):
    cleaned, _ = clean(anonymize(raw_df, salt="test-salt"))
    assert cleaned.loc[cleaned["source_file"] == "holdout", "Churn"].isna().all()
    assert set(cleaned.loc[cleaned["source_file"] == "train", "Churn"].unique()) <= {0, 1}


def test_clean_drops_duplicates(raw_df):
    dup = pd.concat([raw_df, raw_df.iloc[[0]]], ignore_index=True)
    cleaned, _ = clean(anonymize(dup, salt="test-salt"))
    assert len(cleaned) == len(raw_df)


def test_engineered_flags_match_rules(raw_df):
    df = _prepared(raw_df)
    assert ((df["CurrentEquipmentDays"] > 365) == df["handset_over_1yr"].astype(bool)).all()
    assert (df["MonthsInService"].between(11, 16) == df["contract_window_11_16"].astype(bool)).all()


def test_split_is_stratified_60_20_20(raw_df):
    df = _prepared(raw_df)
    train = df[df["source_file"] == "train"]
    shares = train["split"].value_counts(normalize=True)
    assert shares["train"] == pytest.approx(0.6, abs=0.02)
    assert (df.loc[df["source_file"] == "holdout", "split"] == "holdout_scoring").all()


def test_fairness_attributes_are_separated(raw_df):
    analytics, fairness = split_fairness_table(_prepared(raw_df))
    for col in ["hh_age_band", "income_band", "CreditRating", "area_type"]:
        assert col not in analytics.columns and col in fairness.columns


def test_k_anonymity_enforced(raw_df):
    _, fairness = split_fairness_table(_prepared(raw_df))
    qis = ["hh_age_band", "income_band", "CreditRating", "area_type"]
    safe, _ = enforce_k_anonymity(fairness, qis, k=5)
    assert k_anonymity(safe, qis, k=5)["classes_below_k"] == 0


def test_access_control_default_deny_is_logged():
    assert audit.check_access("data_scientist", "processed", "read")
    with pytest.raises(PermissionError):
        audit.require_access("data_scientist", "raw", "read")
    with pytest.raises(PermissionError):
        audit.require_access("retention_agent", "processed", "read")
    lines = [json.loads(x) for x in audit.AUDIT_PATH.read_text().splitlines()]
    assert [x["status"] for x in lines] == ["granted", "denied", "denied"]


def test_every_transform_is_audited(raw_df):
    _prepared(raw_df)
    steps = [json.loads(x)["step"] for x in audit.AUDIT_PATH.read_text().splitlines()
             if json.loads(x)["event"] == "transform"]
    assert steps == ["anonymize", "clean", "transform", "integrate"]
    rec = json.loads(audit.AUDIT_PATH.read_text().splitlines()[0])
    assert "CustomerID" in rec["columns_removed"] and len(rec["output_sha256"]) == 64
