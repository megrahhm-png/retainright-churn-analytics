"""Rescale calibrated scores from the oversampled file to a realistic monthly churn rate (RAID R-01, A-02).

The published Cell2Cell file holds 28.8% churners, so a score of 54% is a probability *within that file*. The odds
correction for a changed base rate moves it to the live scale. It is strictly increasing, so ranking, the 20% call
list, lift and the fairness results do not change; only money calculations and what agents read as a "chance" do.
"""
from __future__ import annotations

import numpy as np
import yaml

SAMPLE_CHURN_RATE = 0.288   # churn rate of the labelled training file


def live_base_rate(path: str = "configs/params.yaml") -> float:
    with open(path, encoding="utf-8") as fh:
        return float(yaml.safe_load(fh)["model"]["realistic_monthly_churn_rate"])


def rebase(p, target: float, sample: float = SAMPLE_CHURN_RATE):
    """P(churn | x) under base rate ``target`` given P(churn | x) under base rate ``sample``."""
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    a, b = target / sample, (1 - target) / (1 - sample)
    return p * a / (p * a + (1 - p) * b)
