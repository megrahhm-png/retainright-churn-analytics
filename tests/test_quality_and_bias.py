import pytest

from src.data.clean import clean
from src.data.expectations import processed_expectations, raw_expectations, run_suite
from src.fairness.representation import representation_report
from src.features.build_features import integrate, transform
from src.privacy.anonymize import anonymize, split_fairness_table


@pytest.fixture
def gx_root(tmp_path, monkeypatch):
    import src.data.expectations as ex
    monkeypatch.setattr(ex, "GX_ROOT", tmp_path / "gx")


def test_raw_suite_flags_known_defects_without_blocking(raw_df, gx_root):
    s = run_suite(raw_df, "raw_test_suite", raw_expectations(list(raw_df.columns), min_rows=100), "raw_test")
    assert s["gate_passed"]                 # schema, keys and label domain are fine
    assert s["warnings_failed"] >= 1        # negative revenue / equipment days are reported


def test_processed_suite_passes_after_cleaning(raw_df, gx_root):
    cleaned, _ = clean(anonymize(raw_df, salt="test-salt"))
    analytics, _ = split_fairness_table(integrate(transform(cleaned)))
    exps = [e for e in processed_expectations(list(analytics.columns), min_rows=100)
            if e.__class__.__name__ != "ExpectColumnMeanToBeBetween"]  # synthetic churn rate varies
    s = run_suite(analytics, "processed_test_suite", exps, "processed_test")
    assert s["gate_passed"], [r for r in s["results"] if not r["success"]]


def test_processed_suite_blocks_leaked_identifier(raw_df, gx_root):
    cleaned, _ = clean(anonymize(raw_df, salt="test-salt"))
    analytics, _ = split_fairness_table(integrate(transform(cleaned)))
    expected_cols = list(analytics.columns)
    analytics["CustomerID"] = range(len(analytics))   # simulate a PII leak
    s = run_suite(analytics, "leak_test_suite", processed_expectations(expected_cols, min_rows=100)[:1], "leak_test")
    assert not s["gate_passed"]


def test_bias_suite_reports_every_attribute(raw_df):
    cleaned, _ = clean(anonymize(raw_df, salt="test-salt"))
    analytics, fairness = split_fairness_table(integrate(transform(cleaned)))
    rep = representation_report(analytics, fairness)
    assert set(rep["attributes"]) == {"hh_age_band", "income_band", "CreditRating", "area_type"}
    age = rep["attributes"]["hh_age_band"]
    assert age["unknown_share"] > 0.10 and any("Unknown" in f for f in age["flags"])
