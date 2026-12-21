"""RetainRight FastAPI scoring service (Module 4; deployed in Module 5, RR-14).

POST /predict        one customer  -> calibrated churn probability, risk tier, top-3 reason codes
POST /predict/batch  up to 1,000 customers
GET  /health, /model-info

Protected attributes are not accepted: the request schema simply has no age, income, credit-rating or area field.
Each scoring call writes a privacy audit record (no feature values, only the pseudonymous key and the result).

Run:  uvicorn src.api.app:app --port 8000
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.explain.xai import Explainer, predict_proba
from src.features.build_features import derive_drivers
from src.governance.audit import audit_event
from src.models.features import FEATURES

MODEL_PATH = Path(os.environ.get("RR_MODEL_PATH", "models/retainright_churn_model.joblib"))


class Customer(BaseModel):
    """Behavioural and account fields from the Module 2 Data Dictionary (cleaned scale). Missing values allowed."""

    model_config = ConfigDict(extra="forbid")
    customer_key: str | None = Field(None, description="Pseudonymous key (salted SHA-256), never the CustomerID")
    MonthsInService: float = Field(..., ge=0, le=120)
    CurrentEquipmentDays: float = Field(..., ge=0, le=3000)
    MonthlyRevenue: float | None = None
    MonthlyMinutes: float | None = None
    TotalRecurringCharge: float | None = None
    DirectorAssistedCalls: float | None = None
    OverageMinutes: float | None = None
    RoamingCalls: float | None = None
    PercChangeMinutes: float | None = None
    PercChangeRevenues: float | None = None
    DroppedCalls: float | None = None
    BlockedCalls: float | None = None
    UnansweredCalls: float | None = None
    CustomerCareCalls: float | None = None
    ThreewayCalls: float | None = None
    ReceivedCalls: float | None = None
    OutboundCalls: float | None = None
    InboundCalls: float | None = None
    PeakCallsInOut: float | None = None
    OffPeakCallsInOut: float | None = None
    DroppedBlockedCalls: float | None = None
    CallForwardingCalls: float | None = None
    CallWaitingCalls: float | None = None
    UniqueSubs: float | None = None
    ActiveSubs: float | None = None
    Handsets: float | None = None
    HandsetModels: float | None = None
    HandsetRefurbished: int | None = Field(None, ge=0, le=1)
    HandsetWebCapable: int | None = Field(None, ge=0, le=1)
    RetentionCalls: float | None = None
    RetentionOffersAccepted: float | None = None
    NewCellphoneUser: int | None = Field(None, ge=0, le=1)
    NotNewCellphoneUser: int | None = Field(None, ge=0, le=1)
    ReferralsMadeBySubscriber: float | None = None
    AdjustmentsToCreditRating: float | None = None
    HandsetPrice: float | None = None
    MadeCallToRetentionTeam: int | None = Field(None, ge=0, le=1)


class Batch(BaseModel):
    customers: list[Customer] = Field(..., min_length=1, max_length=1000)


@lru_cache(maxsize=1)
def load_bundle() -> dict:
    if not MODEL_PATH.exists():
        raise RuntimeError(f"model file not found: {MODEL_PATH}")
    bundle = joblib.load(MODEL_PATH)
    bundle["explainer"] = Explainer(bundle)
    return bundle


def to_frame(customers: list[Customer]) -> pd.DataFrame:
    df = pd.DataFrame([c.model_dump(exclude={"customer_key"}) for c in customers]).astype(float)
    df["usage_missing"] = df["MonthlyRevenue"].isna().astype(float)
    df["change_missing"] = df["PercChangeMinutes"].isna().astype(float)
    df["handset_price_unknown"] = df["HandsetPrice"].isna().astype(float)
    for col in ["MonthlyRevenue", "TotalRecurringCharge", "CurrentEquipmentDays"]:
        df[f"{col}_was_negative"] = 0.0
    out = derive_drivers(df)          # NaN inputs stay NaN; the model pipeline imputes training medians
    return out[FEATURES]


def tier(p: float, thr: float) -> str:
    return "High" if p >= thr else ("Medium" if p >= 0.5 * thr else "Low")


def score(customers: list[Customer]) -> list[dict]:
    bundle = load_bundle()
    X = to_frame(customers)
    probs = predict_proba(bundle, X)
    reasons = bundle["explainer"].reason_codes(X)
    thr = bundle["threshold"]
    results = []
    for c, p, r in zip(customers, probs, reasons, strict=True):
        results.append({"customer_key": c.customer_key, "churn_probability": round(float(p), 4),
                        "flag_for_retention": bool(p >= thr), "risk_tier": tier(float(p), thr),
                        "reason_codes": [x["reason"] for x in r]})
    audit_event("score", role="pipeline_service", dataset="api_request", rows=len(results),
                flagged=int(sum(x["flag_for_retention"] for x in results)), model_version=bundle["version"])
    return results


app = FastAPI(title="RetainRight Churn Scoring API", version="0.5.0",
              description="Calibrated 31-60 day churn risk with SHAP reason codes. Agents review every flag.")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.get("/model-info")
def model_info() -> dict:
    b = load_bundle()
    return {"version": b["version"], "champion": b["champion"], "threshold": round(b["threshold"], 4),
            "contact_share": b["contact_share"], "mlflow_run_id": b["mlflow_run_id"], "n_features": len(b["features"]),
            "trained_on": b["trained_on"]}


@app.post("/predict")
def predict(customer: Customer) -> dict:
    try:
        return score([customer])[0]
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/predict/batch")
def predict_batch(batch: Batch) -> dict:
    try:
        return {"predictions": score(batch.customers)}
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
