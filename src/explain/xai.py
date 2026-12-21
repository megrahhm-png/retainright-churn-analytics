"""Explainability toolkit (Module 2 explainability framework): SHAP reason codes, LIME, counterfactuals.

SHAP values are computed on the champion's uncalibrated tree model (log-odds scale). Isotonic calibration is
monotonic, so the ranking of customers and the direction of each reason code are unchanged.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import shap

from src.features.build_features import derive_drivers
from src.models.features import FEATURES, NUMERIC, label

# Actionable levers the retention team controls (Module 1 prescriptive actions); everything else is immutable.
LEVERS = {
    "handset_upgrade": {"CurrentEquipmentDays": lambda r: 30.0, "HandsetWebCapable": lambda r: 1.0,
                        "HandsetRefurbished": lambda r: 0.0},
    "network_fix": {"DroppedCalls": lambda r: r["DroppedCalls"] * 0.5,
                    "BlockedCalls": lambda r: r["BlockedCalls"] * 0.5,
                    "DroppedBlockedCalls": lambda r: r["DroppedBlockedCalls"] * 0.5},
    "plan_rightsizing": {"OverageMinutes": lambda r: 0.0},
    "care_resolution": {"CustomerCareCalls": lambda r: 0.0},
}


def base_pipeline(bundle: dict):
    """The fitted (uncalibrated) sklearn Pipeline inside the CalibratedClassifierCV wrapper."""
    return bundle["model"].calibrated_classifiers_[0].estimator


class Explainer:
    def __init__(self, bundle: dict):
        self.bundle = bundle
        self.pipe = base_pipeline(bundle)
        self.prep, self.clf = self.pipe.named_steps["prep"], self.pipe.named_steps["clf"]
        self.eng = self.pipe.named_steps.get("engineer")   # Module 5 ratio features (absent in v0.4.0)
        self.names = list(self.prep.get_feature_names_out())
        self.tree = shap.TreeExplainer(self.clf)

    def shap_values(self, X: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
        Xf = X[FEATURES] if self.eng is None else self.eng.transform(X[FEATURES])
        Z = pd.DataFrame(self.prep.transform(Xf), columns=self.names, index=X.index)
        sv = self.tree.shap_values(Z)
        if isinstance(sv, list):                            # some explainers return one array per class
            sv = sv[-1]
        return np.asarray(sv), Z

    def reason_codes(self, X: pd.DataFrame, k: int = 3) -> list[list[dict]]:
        """Top-k features pushing each customer's risk UP, in plain language (Module 1 FR3)."""
        sv, Z = self.shap_values(X)
        out = []
        for i in range(len(X)):
            order = np.argsort(-sv[i])
            codes = [{"feature": self.names[j], "reason": label(self.names[j]), "value": float(Z.iat[i, j]),
                      "shap": round(float(sv[i, j]), 4)} for j in order[:k] if sv[i, j] > 0]
            out.append(codes)
        return out


def predict_proba(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    return bundle["model"].predict_proba(X[FEATURES])[:, 1]


def apply_levers(row: pd.Series, levers: tuple[str, ...]) -> pd.DataFrame:
    r = row.copy()
    for lever in levers:
        for col, fn in LEVERS[lever].items():
            r[col] = fn(r)
    return derive_drivers(r.to_frame().T.infer_objects())


def counterfactual(bundle: dict, row: pd.Series) -> dict:
    """Smallest set of actionable levers that moves a flagged customer below the contact threshold."""
    thr = bundle["threshold"]
    base = float(predict_proba(bundle, row.to_frame().T.infer_objects())[0])
    tried = []
    for size in range(1, len(LEVERS) + 1):
        hits = []
        for combo in combinations(LEVERS, size):
            p = float(predict_proba(bundle, apply_levers(row, combo))[0])
            tried.append({"levers": list(combo), "score": round(p, 4)})
            if p < thr:
                hits.append((p, combo))
        if hits:
            p, combo = min(hits)
            return {"original_score": round(base, 4), "threshold": round(thr, 4), "levers": list(combo),
                    "new_score": round(p, 4), "flips": True, "tried": tried}
    best = min(tried, key=lambda t: t["score"])
    return {"original_score": round(base, 4), "threshold": round(thr, 4), "levers": best["levers"],
            "new_score": best["score"], "flips": False, "tried": tried}


def lime_frame(X: pd.DataFrame) -> tuple[np.ndarray, list[str], dict]:
    """LIME needs a numeric matrix: tenure band is ordinal-coded and decoded inside the predict function."""
    cats = ["0-10", "11-16", "17-24", "25-36", "37+"]
    M = X[NUMERIC].copy()
    M["tenure_band"] = X["tenure_band"].map({c: i for i, c in enumerate(cats)}).fillna(0)
    return M.to_numpy(dtype=float), list(M.columns), {len(NUMERIC): cats}


def lime_predict_fn(bundle: dict):
    cats = ["0-10", "11-16", "17-24", "25-36", "37+"]

    def fn(arr: np.ndarray) -> np.ndarray:
        df = pd.DataFrame(arr[:, :len(NUMERIC)], columns=NUMERIC)
        df["tenure_band"] = [cats[int(np.clip(round(v), 0, 4))] for v in arr[:, len(NUMERIC)]]
        p = predict_proba(bundle, df)
        return np.column_stack([1 - p, p])
    return fn
