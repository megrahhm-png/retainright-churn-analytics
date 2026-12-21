"""FastAPI /predict contract tests. A tiny model is trained on random numbers here, so CI never needs real data."""
import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.models.features import FEATURES, NUMERIC, engineer, preprocessor

CUSTOMER = {"customer_key": "abc123", "MonthsInService": 14, "CurrentEquipmentDays": 420, "MonthlyRevenue": 58.0,
            "MonthlyMinutes": 520, "TotalRecurringCharge": 45, "OverageMinutes": 30, "PercChangeMinutes": -120,
            "DroppedCalls": 9, "BlockedCalls": 3, "DroppedBlockedCalls": 12, "CustomerCareCalls": 2,
            "HandsetWebCapable": 1, "HandsetRefurbished": 0, "HandsetPrice": None, "MadeCallToRetentionTeam": 0}


def _fake_frame(n, rng):
    df = pd.DataFrame(rng.gamma(2, 10, size=(n, len(NUMERIC))), columns=NUMERIC)
    df["tenure_band"] = rng.choice(["0-10", "11-16", "17-24", "25-36", "37+"], n)
    return df[FEATURES]


@pytest.fixture()
def client(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    X, y = _fake_frame(600, rng), rng.integers(0, 2, 600)
    pipe = Pipeline([("engineer", engineer()), ("prep", preprocessor(scale=False)),
                     ("clf", XGBClassifier(n_estimators=20, max_depth=3, n_jobs=1))]).fit(X, y)
    cal = CalibratedClassifierCV(pipe, method="sigmoid", cv="prefit")
    cal = cal.fit(_fake_frame(300, rng), rng.integers(0, 2, 300))
    path = tmp_path / "model.joblib"
    joblib.dump({"model": cal, "features": FEATURES, "threshold": 0.5, "contact_share": 0.2, "champion": "xgboost",
                 "version": "test", "mlflow_run_id": "none", "model_uri": "none", "trained_on": "fake"}, path)
    from src.api import app as api
    monkeypatch.setattr(api, "MODEL_PATH", path)
    api.load_bundle.cache_clear()
    yield TestClient(api.app)
    api.load_bundle.cache_clear()


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_predict_contract(client):
    r = client.post("/predict", json=CUSTOMER)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["risk_tier"] in {"High", "Medium", "Low"}
    assert isinstance(body["flag_for_retention"], bool)
    assert len(body["reason_codes"]) <= 3


def test_batch_and_missing_values(client):
    sparse = {"MonthsInService": 30, "CurrentEquipmentDays": 100}
    r = client.post("/predict/batch", json={"customers": [CUSTOMER, sparse]})
    assert r.status_code == 200 and len(r.json()["predictions"]) == 2


def test_protected_attributes_rejected(client):
    r = client.post("/predict", json={**CUSTOMER, "CreditRating": "5-Low"})
    assert r.status_code == 422           # schema forbids extra fields: no protected attributes at scoring


def test_input_validation(client):
    assert client.post("/predict", json={**CUSTOMER, "MonthsInService": -3}).status_code == 422
