"""Module 5: engineered ratio features are finite-or-missing and keep the API input contract unchanged."""
import numpy as np
import pandas as pd

from src.models.features import ENGINEERED, FEATURES, add_engineered_features, engineer


def _frame() -> pd.DataFrame:
    row = {c: 1.0 for c in FEATURES}
    row["tenure_band"] = "11-16"
    zero = dict(row, ActiveSubs=0.0, MonthlyMinutes=0.0, OutboundCalls=0.0, UnansweredCalls=0.0,
                MonthlyRevenue=-1.0, HandsetPrice=np.nan, MonthsInService=0.0)
    return pd.DataFrame([row, zero])


def test_adds_all_engineered_columns_without_infinities():
    out = add_engineered_features(_frame())
    assert set(ENGINEERED) <= set(out.columns)
    assert not np.isinf(out[ENGINEERED].to_numpy(dtype=float)).any()


def test_input_frame_is_not_mutated():
    df = _frame()
    engineer().fit_transform(df)
    assert list(df.columns) == FEATURES
