from pathlib import Path

from src.data.validate import HELD_OUT_FOR_FAIRNESS, check_columns, feature_columns


def test_gitignore_blocks_raw_data():
    content = Path(".gitignore").read_text(encoding="utf-8")
    assert "data/raw/*" in content
    assert "*.csv" in content


def test_fairness_fields_never_reach_model():
    cols = ["CustomerID", "Churn", "MonthlyRevenue", *HELD_OUT_FOR_FAIRNESS]
    assert feature_columns(cols) == ["MonthlyRevenue"]


def test_check_columns_flags_missing_target():
    problems = check_columns(["CustomerID", "MonthlyRevenue"])
    assert any("Churn" in p for p in problems)
