"""Leakage check promised in RAID R-03: refit the champion recipe without the three retention-team fields.

Run:  python -m src.models.leakage_check
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from src.models.evaluate import classification_report, threshold_for_share
from src.models.features import LEAKAGE_CHECKED, split_frame


def main() -> dict:
    df = pd.read_parquet("data/processed/churn_features.parquet")
    pipe = joblib.load("models/retainright_churn_model.joblib")["model"].calibrated_classifiers_[0].estimator
    (Xt, yt), (Xv, yv), (Xe, ye) = (split_frame(df, s) for s in ("train", "validation", "test"))
    out = {"fields": LEAKAGE_CHECKED,
           "share_of_customers_with_retention_contact": round(float((Xt["MadeCallToRetentionTeam"] > 0).mean()), 4)}
    for name, drop in [("with_fields", False), ("without_fields", True)]:
        A, V, E = Xt.copy(), Xv.copy(), Xe.copy()
        if drop:
            for d in (A, V, E):
                d[LEAKAGE_CHECKED] = 0.0        # a constant column carries no information
        m = clone(pipe).fit(A, yt)
        thr = threshold_for_share(m.predict_proba(V)[:, 1], 0.20)
        s = m.predict_proba(E)[:, 1]
        r = classification_report(ye, s, thr)
        out[name] = {k: round(float(r[k]), 4) for k in ("roc_auc", "top_decile_lift", "precision", "recall")}
        out[name]["validation_auc"] = round(float(roc_auc_score(yv, m.predict_proba(V)[:, 1])), 4)
    out["auc_change"] = round(out["without_fields"]["roc_auc"] - out["with_fields"]["roc_auc"], 4)
    Path("reports/leakage_check.json").write_text(json.dumps(out, indent=2, default=np.float64))
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
