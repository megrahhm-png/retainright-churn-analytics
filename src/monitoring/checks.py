"""Monitoring calculations: drift (PSI), performance and fairness per batch, plus the alert rules.

Rules (docs/MONITORING_PLAN.md):
* PSI > 0.20 on the score or on any of the 10 most important inputs -> drift alert, investigate, consider retraining;
* a fairness ratio below 0.80 -> fairness warning; the same ratio below 0.80 in two consecutive batches -> escalate
  to the AI Ethics and Data Privacy Committee;
* AUC more than 0.03 below the validation reference -> performance alert;
* share of customers flagged outside 15%-25% -> call-budget alert.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PSI_ALERT, PSI_WATCH, FAIR_MIN, AUC_DROP, FLAG_RANGE = 0.20, 0.10, 0.80, 0.03, (0.15, 0.25)


def psi(reference, current, bins: int = 10) -> float:
    """Population Stability Index on reference deciles; missing values form their own bin."""
    ref, cur = pd.Series(reference).astype(float), pd.Series(current).astype(float)
    edges = np.unique(np.nanquantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:                       # near-constant or binary column: one bin per value
        vals = np.unique(ref.dropna())
        edges = np.append(vals, vals[-1] + 1) if len(vals) else np.array([0.0, 1.0])
    edges = edges.astype(float)
    edges[0], edges[-1] = -np.inf, np.inf

    def dist(s):
        counts = np.append(np.histogram(s.dropna(), edges)[0], s.isna().sum()).astype(float)
        return np.clip(counts / max(len(s), 1), 1e-4, None)

    r, c = dist(ref), dist(cur)
    return float(np.sum((c - r) * np.log(c / r)))


def alerts(batch: dict, previous: dict | None, reference_auc: float) -> list[dict]:
    """Turn one batch's numbers into alerts. ``previous`` is the batch before it (for the two-in-a-row rule)."""
    out = []
    if batch["score_psi"] > PSI_ALERT:
        out.append({"type": "prediction_drift", "level": "alert", "detail": f"score PSI {batch['score_psi']:.2f}"})
    for f, v in batch["feature_psi"].items():
        if v > PSI_ALERT:
            out.append({"type": "data_drift", "level": "alert", "detail": f"{f} PSI {v:.2f}"})
    lo, hi = FLAG_RANGE
    if not lo <= batch["flag_rate"] <= hi:
        out.append({"type": "call_budget", "level": "alert",
                    "detail": f"{batch['flag_rate']:.1%} of customers flagged"})
    if batch.get("performance") and batch["performance"]["roc_auc"] < reference_auc - AUC_DROP:
        out.append({"type": "performance", "level": "alert", "detail": f"AUC {batch['performance']['roc_auc']:.3f}"})
    for attr, m in batch["fairness"].items():
        for metric in ("selection_ratio", "recall_ratio"):
            v = m.get(metric)
            if v is None or v >= FAIR_MIN:
                continue
            prev = ((previous or {}).get("fairness", {}).get(attr) or {}).get(metric)
            twice = prev is not None and prev < FAIR_MIN
            note = " (second batch in a row)" if twice else ""
            out.append({"type": "fairness", "level": "escalate" if twice else "warning",
                        "detail": f"{attr} {metric.replace('_', ' ')} {v:.2f}{note}"})
    return out
