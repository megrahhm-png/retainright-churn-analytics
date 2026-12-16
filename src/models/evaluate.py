"""Fit-for-purpose classification metrics for churn targeting (Module 1 Table 1 goals)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def top_decile_lift(y: np.ndarray, score: np.ndarray, frac: float = 0.10) -> float:
    """Churn rate in the highest-scored `frac` of customers divided by the overall churn rate."""
    y, score = np.asarray(y), np.asarray(score)
    if np.ptp(score) == 0:          # constant score (majority baseline) ranks nobody: lift is 1 by definition
        return 1.0
    n = max(1, int(round(frac * len(y))))
    order = np.argsort(-np.asarray(score), kind="mergesort")
    return float(y[order[:n]].mean() / y.mean())


def threshold_for_share(score: np.ndarray, share: float) -> float:
    """Score cut-off that flags the top `share` of customers (the retention team's contact capacity)."""
    return float(np.quantile(score, 1 - share))


def classification_report(y, score, threshold: float) -> dict:
    y = np.asarray(y).astype(int)
    pred = (np.asarray(score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(y, score),
        "pr_auc": average_precision_score(y, score),
        "top_decile_lift": top_decile_lift(y, score),
        "brier": brier_score_loss(y, np.clip(score, 0, 1)),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "flag_rate": pred.mean(),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }
