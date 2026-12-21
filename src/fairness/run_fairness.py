"""Module 4 fairness audit and mitigation (Module 2 gate: selection-rate ratio >= 0.80 and recall ratio >= 0.80).

1. Audit the calibrated champion on the test split (flag = top-20% threshold).
   Bootstrap 95% intervals separate real gaps from small-group noise.
2. Mitigation A, pre-processing (Kamiran & Calders, 2012): reweigh the training rows so that each protected group
   and label combination counts as if group and label were independent. The model still never sees the attributes.
3. Mitigation B, post-processing (Hardt et al., 2016; Fairlearn ThresholdOptimizer): group-specific thresholds
   for credit rating, the worst attribute. The attribute is then needed at scoring time.
4. Compare the trade-off between AUC, lift and recall and the gate metrics. Log everything to MLflow.

Run:  python -m src.fairness.run_fairness
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV

from src.fairness.audit import ATTRIBUTES, audit
from src.models.evaluate import classification_report, threshold_for_share
from src.models.features import FEATURES, split_frame
from src.models.train import CALIBRATION, CONTACT_SHARE, DATA, EXPERIMENT, MODEL_PATH, SEED, TRACKING_URI

ATTR_PATH = Path("data/restricted/fairness_attributes.parquet")
OUT = Path("reports/fairness_report.json")
METRICS = ["demographic_parity_ratio", "disparate_impact_min", "recall_ratio", "equalized_odds_difference",
           "demographic_parity_difference", "base_rate_ratio"]


def summary(res: dict) -> dict:
    return {a: {**{m: round(r[m], 4) for m in METRICS}, "passes_gate": r["passes_gate"]}
            for a, r in res["attributes"].items()}


def bootstrap(y, flag, attrs, n=200, seed=SEED) -> dict:
    rng = np.random.default_rng(seed)
    draws = {a: {"demographic_parity_ratio": [], "recall_ratio": []} for a in ATTRIBUTES}
    idx = np.arange(len(y))
    for _ in range(n):
        s = rng.choice(idx, len(idx), replace=True)
        r = audit(y.iloc[s].to_numpy(), flag.iloc[s].to_numpy(), attrs.iloc[s].reset_index(drop=True))
        for a in ATTRIBUTES:
            for m in draws[a]:
                draws[a][m].append(r["attributes"][a][m])
    return {a: {m: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
                for m, v in d.items()} for a, d in draws.items()}


def reweigh(y: pd.Series, attrs: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Kamiran & Calders weights w = P(A)P(Y)/P(A,Y), multiplied across attributes."""
    w = np.ones(len(y))
    py = y.value_counts(normalize=True)
    for c in cols:
        g = attrs[c].fillna("Unknown").to_numpy()
        tab = pd.crosstab(g, y.to_numpy(), normalize=True)
        pa = tab.sum(axis=1)
        w *= np.array([pa[gi] * py[yi] / tab.loc[gi, yi] for gi, yi in zip(g, y.to_numpy(), strict=True)])
    return w / w.mean()


def main() -> dict:
    df = pd.read_parquet(DATA)
    attrs_all = pd.read_parquet(ATTR_PATH).set_index("customer_key")
    bundle = joblib.load(MODEL_PATH)
    thr = bundle["threshold"]
    X_tr, y_tr = split_frame(df, "train")
    X_va, y_va = split_frame(df, "validation")
    X_te, y_te = split_frame(df, "test")
    key = lambda s: df.loc[df["split"] == s, "customer_key"].to_numpy()  # noqa: E731
    A_tr, A_va, A_te = (attrs_all.reindex(key(s)).reset_index(drop=True) for s in ["train", "validation", "test"])
    y_te_s = pd.Series(y_te.to_numpy())

    results = {}
    # 1. Champion as trained
    p0 = bundle["model"].predict_proba(X_te[FEATURES])[:, 1]
    f0 = pd.Series((p0 >= thr).astype(int))
    a0 = audit(y_te_s, f0, A_te)
    results["champion"] = {"performance": classification_report(y_te, p0, thr), "fairness": summary(a0),
                           "groups": {a: r["groups"] for a, r in a0["attributes"].items()},
                           "bootstrap_95ci": bootstrap(y_te_s, f0, A_te), "passes_gate": a0["passes_gate"],
                           "needs_attribute_at_scoring": False}

    # 2. Reweighing (pre-processing) on all four attributes
    base = bundle["model"].calibrated_classifiers_[0].estimator
    w = reweigh(pd.Series(y_tr.to_numpy()), A_tr, ATTRIBUTES)
    rw = clone(base).fit(X_tr[FEATURES], y_tr, clf__sample_weight=w)
    rw_cal = CalibratedClassifierCV(rw, method=CALIBRATION, cv="prefit").fit(X_va[FEATURES], y_va)
    thr_rw = threshold_for_share(rw_cal.predict_proba(X_va[FEATURES])[:, 1], CONTACT_SHARE)
    p1 = rw_cal.predict_proba(X_te[FEATURES])[:, 1]
    f1 = pd.Series((p1 >= thr_rw).astype(int))
    a1 = audit(y_te_s, f1, A_te)
    results["reweighing"] = {"performance": classification_report(y_te, p1, thr_rw), "fairness": summary(a1),
                             "passes_gate": a1["passes_gate"], "needs_attribute_at_scoring": False,
                             "weight_range": [round(float(w.min()), 3), round(float(w.max()), 3)]}

    # 3. Group thresholds on credit rating (post-processing, equal opportunity / TPR parity)
    sens_va = A_va["CreditRating"].fillna("Unknown")
    sens_te = A_te["CreditRating"].fillna("Unknown")
    for name, constraint in [("threshold_optimizer_tpr", "true_positive_rate_parity"),
                             ("threshold_optimizer_dp", "demographic_parity")]:
        to = ThresholdOptimizer(estimator=bundle["model"], constraints=constraint, objective="balanced_accuracy_score",
                                prefit=True, predict_method="predict_proba")
        to.fit(X_va[FEATURES], y_va, sensitive_features=sens_va)
        f2 = pd.Series(to.predict(X_te[FEATURES], sensitive_features=sens_te, random_state=SEED).astype(int))
        a2 = audit(y_te_s, f2, A_te)
        tp = int(((f2 == 1) & (y_te_s == 1)).sum())
        results[name] = {"performance": {"flag_rate": round(float(f2.mean()), 4),
                                         "precision": round(tp / max(int(f2.sum()), 1), 4),
                                         "recall": round(tp / int(y_te_s.sum()), 4),
                                         "roc_auc": results["champion"]["performance"]["roc_auc"]},
                         "fairness": summary(a2), "passes_gate": a2["passes_gate"],
                         "needs_attribute_at_scoring": True}

    # 3b. Same idea under the real 20% call budget: per-credit-rating thresholds at each group's validation
    # 80th percentile, so every credit group gets the same contact share (demographic parity by construction).
    p_va = bundle["model"].predict_proba(X_va[FEATURES])[:, 1]
    gthr = pd.Series(p_va).groupby(sens_va.to_numpy()).quantile(1 - CONTACT_SHARE)
    f3 = pd.Series((p0 >= sens_te.map(gthr).fillna(thr).to_numpy()).astype(int))
    a3 = audit(y_te_s, f3, A_te)
    tp = int(((f3 == 1) & (y_te_s == 1)).sum())
    results["group_thresholds_20pct_budget"] = {
        "performance": {"flag_rate": round(float(f3.mean()), 4), "precision": round(tp / max(int(f3.sum()), 1), 4),
                        "recall": round(tp / int(y_te_s.sum()), 4),
                        "roc_auc": results["champion"]["performance"]["roc_auc"]},
        "fairness": summary(a3), "passes_gate": a3["passes_gate"], "needs_attribute_at_scoring": True,
        "group_thresholds": {k: round(float(v), 4) for k, v in gthr.items()}}

    OUT.write_text(json.dumps(results, indent=2, default=float))
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    for name, r in results.items():
        with mlflow.start_run(run_name=f"fairness_{name}"):
            mlflow.set_tags({"stage": "fairness_audit", "parent_model_run": bundle["mlflow_run_id"]})
            mlflow.log_param("mitigation", name)
            mlflow.log_param("needs_attribute_at_scoring", r["needs_attribute_at_scoring"])
            for k in ["roc_auc", "top_decile_lift", "recall", "precision", "flag_rate"]:
                if k in r["performance"]:
                    mlflow.log_metric(f"test_{k}", float(r["performance"][k]))
            for a, m in r["fairness"].items():
                mlflow.log_metric(f"{a}_dp_ratio", m["demographic_parity_ratio"])
                mlflow.log_metric(f"{a}_recall_ratio", m["recall_ratio"])
                mlflow.log_metric(f"{a}_eod", m["equalized_odds_difference"])
            mlflow.log_metric("passes_gate", int(r["passes_gate"]))
            mlflow.log_artifact(str(OUT))
    return results


if __name__ == "__main__":
    out = main()
    for k, v in out.items():
        print(k, v["passes_gate"],
              {a: (m["demographic_parity_ratio"], m["recall_ratio"]) for a, m in v["fairness"].items()},
              {m: v["performance"].get(m) for m in ["roc_auc", "top_decile_lift", "recall", "precision"]})
