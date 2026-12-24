"""RetainRight FastAPI scoring service (Module 4; deployed in Module 5, RR-14).

POST /predict        one customer  -> calibrated churn probability, risk tier, top-3 reason codes
POST /predict/batch  up to 1,000 customers
GET  /explanations/{id}   the stored audit record behind one score
POST /override            an agent records that the flag was not followed, with a coded reason
GET  /health, /model-info

Protected attributes are not accepted: the request schema simply has no age, income, credit-rating or area field.
Each scoring call writes a privacy audit record (no feature values, only the pseudonymous key and the result).

Run:  uvicorn src.api.app:app --port 8000
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

from src.explain.xai import Explainer, predict_proba
from src.features.build_features import derive_drivers
from src.governance import explanation_store as store
from src.governance.audit import audit_event
from src.models.calibrate import live_base_rate, rebase
from src.models.features import FEATURES, label

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = Path(os.environ.get("RR_MODEL_PATH", "models/retainright_churn_model.joblib"))


class Customer(BaseModel):
    """Behavioural and account fields from the Module 2 Data Dictionary (cleaned scale). Missing values allowed."""

    model_config = ConfigDict(extra="forbid")
    customer_key: str | None = Field(None, pattern=r"^[A-Za-z0-9_-]{1,64}$",
                                     description="Pseudonymous key (salted SHA-256), never the CustomerID")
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


class Override(BaseModel):
    """Coded reasons only: no free text, so agents cannot type personal data into the audit log."""

    model_config = ConfigDict(extra="forbid")
    explanation_id: str = Field(..., pattern=r"^[0-9a-f]{32}$")
    decision: Literal["contacted_anyway", "not_contacted"]
    reason: Literal[store.OVERRIDE_REASONS]


class Batch(BaseModel):
    customers: list[Customer] = Field(..., min_length=1, max_length=1000)


@lru_cache(maxsize=1)
def load_bundle() -> dict:
    if not MODEL_PATH.exists():
        raise RuntimeError(f"model file not found: {MODEL_PATH}")
    bundle = joblib.load(MODEL_PATH)
    bundle["explainer"] = Explainer(bundle)
    bundle["live_base_rate"] = live_base_rate(str(ROOT / "configs/params.yaml"))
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
    sv, _ = bundle["explainer"].shap_values(X)
    names = bundle["explainer"].names
    live = rebase(probs, bundle["live_base_rate"])
    thr = bundle["threshold"]
    results, records = [], []
    for i, c in enumerate(customers):
        p, flag = round(float(probs[i]), 4), bool(probs[i] >= thr)
        up = [j for j in np.argsort(-sv[i])[:3] if sv[i, j] > 0]
        reasons = [label(names[j]) for j in up]
        results.append({"customer_key": c.customer_key, "churn_probability": p,
                        "churn_probability_monthly": round(float(live[i]), 4),
                        "flag_for_retention": flag, "risk_tier": tier(float(probs[i]), thr), "reason_codes": reasons,
                        "model_version": bundle["version"]})
        top = np.argsort(-np.abs(sv[i]))[:10]
        records.append({"customer_key": c.customer_key, "model_version": bundle["version"],
                        "mlflow_run_id": bundle["mlflow_run_id"], "score": p, "threshold": round(thr, 4),
                        "flag_for_retention": flag, "reason_codes": reasons,
                        "shap_top10": {names[j]: round(float(sv[i, j]), 4) for j in top},
                        "input_sha256": store.input_fingerprint(c.model_dump(exclude={"customer_key"}))})
    for res, eid in zip(results, store.save_many(records), strict=True):
        res["explanation_id"] = eid
    audit_event("score", role="pipeline_service", dataset="api_request", rows=len(results),
                flagged=int(sum(x["flag_for_retention"] for x in results)), model_version=bundle["version"])
    return results


app = FastAPI(title="RetainRight Churn Scoring API", version="1.0.0",
              description="Calibrated 31-60 day churn risk with SHAP reason codes. Agents review every flag.")


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse("/docs")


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


@app.get("/explanations/{explanation_id}")
def explanation(explanation_id: str) -> dict:
    """The stored record for one score. The random 128-bit ID is only known to the caller that made the score."""
    rec = store.get(explanation_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="no such explanation")
    return rec


@app.post("/override")
def override(o: Override) -> dict:
    try:
        rec = store.add_override(o.explanation_id, o.decision, o.reason)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="no such explanation") from exc
    audit_event("agent_override", role="retention_agent", dataset="explanation_store", decision=o.decision,
                reason=o.reason)
    return rec


@app.get("/audit/verify")
def audit_verify() -> dict:
    """Row counts and hash-chain status of the explanation store. No customer data is returned."""
    return store.verify_chain()
