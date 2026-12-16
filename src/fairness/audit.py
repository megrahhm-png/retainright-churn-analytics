"""Module 4 fairness gate (Module 2 Section 6; Module 1 Table 1 "Fair treatment").

Being flagged means the customer is offered retention help, so selection is the favourable outcome.
For each protected attribute (age band, income band, credit-rating class, area type) the audit reports:

* selection rate per group and the demographic parity difference / ratio (min / max);
* disparate impact ratio: each group's selection rate / the reference (largest) group's rate (four-fifths rule);
* recall (true positive rate) and false positive rate per group, the equal-opportunity ratio (min / max recall)
  and the equalized-odds difference (largest gap in TPR or FPR);
* base churn rate per group, so differences in selection can be read against differences in true risk.

Gate (Module 2): demographic parity ratio >= 0.80 AND recall ratio >= 0.80 for every attribute.
Groups with fewer than MIN_GROUP rows (and the k-anonymity "Suppressed" cells) are reported but excluded from ratios.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    count,
    demographic_parity_difference,
    equalized_odds_difference,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)

ATTRIBUTES = ["hh_age_band", "income_band", "CreditRating", "area_type"]
MIN_GROUP = 50
GATE = {"min_selection_rate_ratio": 0.80, "min_recall_ratio": 0.80}


def _base_rate(y_true, y_pred):  # noqa: ARG001 - MetricFrame signature
    return float(np.mean(y_true))


def audit_attribute(y: pd.Series, flag: pd.Series, groups: pd.Series) -> dict:
    mask = groups.notna() & (groups != "Suppressed")
    sizes = groups[mask].value_counts()
    keep = mask & groups.isin(sizes[sizes >= MIN_GROUP].index)
    mf = MetricFrame(
        metrics={"n": count, "base_rate": _base_rate, "selection_rate": selection_rate,
                 "recall": true_positive_rate, "fpr": false_positive_rate},
        y_true=y[keep], y_pred=flag[keep], sensitive_features=groups[keep])
    table = mf.by_group.copy()
    ref = table["n"].idxmax()
    table["disparate_impact"] = table["selection_rate"] / table.loc[ref, "selection_rate"]
    sr, rc = table["selection_rate"], table["recall"]
    out = {
        "reference_group": str(ref),
        "groups": {str(g): {k: float(v) for k, v in row.items()} for g, row in table.iterrows()},
        "demographic_parity_difference": float(demographic_parity_difference(
            y[keep], flag[keep], sensitive_features=groups[keep])),
        "demographic_parity_ratio": float(sr.min() / sr.max()),
        "disparate_impact_min": float(table["disparate_impact"].min()),
        "recall_ratio": float(rc.min() / rc.max()),
        "equalized_odds_difference": float(equalized_odds_difference(
            y[keep], flag[keep], sensitive_features=groups[keep])),
        "base_rate_ratio": float(table["base_rate"].min() / table["base_rate"].max()),
        "excluded_rows": int((~keep).sum()),
    }
    out["passes_gate"] = bool(out["demographic_parity_ratio"] >= GATE["min_selection_rate_ratio"]
                              and out["recall_ratio"] >= GATE["min_recall_ratio"])
    return out


def audit(y: pd.Series, flag: pd.Series, attrs: pd.DataFrame) -> dict:
    y = pd.Series(np.asarray(y).astype(int), index=attrs.index)
    flag = pd.Series(np.asarray(flag).astype(int), index=attrs.index)
    res = {a: audit_attribute(y, flag, attrs[a]) for a in ATTRIBUTES}
    return {"attributes": res, "passes_gate": all(r["passes_gate"] for r in res.values()), "rows": int(len(y))}
