"""Automated retraining with newly labelled customers: challenger vs champion, fairness check, MLflow record.

What is automated: reading the monitoring result, refitting the champion recipe on train + new labelled rows,
recalibrating, scoring both models on the same unseen customers, applying the promotion rules and registering the
challenger in MLflow. What is NOT automated: promotion. The rules can only recommend; the AI Ethics and Data Privacy
Committee approves (Charter: accountability), so models/retainright_churn_model.joblib is never overwritten here.

Demonstration data: test half T1 plays the "new labelled month" and T2 the evaluation month. This reuses the test
split, so these numbers are a working demonstration and do not replace the reported test results.

Run:  python -m src.models.retrain            only if monitoring raised a drift or performance alert
      python -m src.models.retrain --force    scheduled quarterly retrain, or a demonstration
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV

from src.fairness.audit import audit
from src.models.evaluate import classification_report, threshold_for_share
from src.models.features import FEATURES, split_frame
from src.models.train import CALIBRATION, CONTACT_SHARE, DATA, MODEL_PATH, REGISTERED_NAME, TRACKING_URI

STATE = Path("dashboards/monitoring/assets/monitoring.json")
ATTRS = Path("data/restricted/fairness_attributes.parquet")
OUT = Path("reports/retraining_report.json")
MIN_AUC_GAIN = 0.002


def decide(champ: dict, chall: dict, fair_champ: dict, fair_chall: dict) -> dict:
    """Promotion rules. A challenger is recommended only if it ranks better AND is not less fair."""
    passes = lambda f: sum(a["passes_gate"] for a in f["attributes"].values())  # noqa: E731
    worst = lambda f: min(min(a["demographic_parity_ratio"], a["recall_ratio"])  # noqa: E731
                          for a in f["attributes"].values())
    checks = {"auc_gain_at_least_0.002": chall["roc_auc"] - champ["roc_auc"] >= MIN_AUC_GAIN,
              "lift_not_lower": chall["top_decile_lift"] >= champ["top_decile_lift"],
              "fairness_passes_not_fewer": passes(fair_chall) >= passes(fair_champ),
              "worst_fairness_ratio_not_lower": worst(fair_chall) >= worst(fair_champ)}
    return {"checks": {k: bool(v) for k, v in checks.items()},
            "recommendation": "submit challenger to Committee" if all(checks.values()) else "keep champion",
            "auto_promoted": False}


def main(force: bool = False) -> dict | None:
    state = json.loads(STATE.read_text())
    if not (state["retraining_triggered"] or force):
        print("No drift or performance alert: retraining not triggered (use --force for the quarterly run).")
        return None
    df = pd.read_parquet(DATA)
    attrs = pd.read_parquet(ATTRS).set_index("customer_key")
    champion = joblib.load(MODEL_PATH)
    (Xt, yt), (Xv, yv) = split_frame(df, "train"), split_frame(df, "validation")
    test = df[df["split"] == "test"].sample(frac=1, random_state=42).reset_index(drop=True)
    new, ev = test.iloc[: len(test) // 2], test.iloc[len(test) // 2:].reset_index(drop=True)

    recipe = champion["model"].calibrated_classifiers_[0].estimator
    model = clone(recipe).fit(pd.concat([Xt, new[FEATURES]]), pd.concat([yt, new["Churn"].astype(int)]))
    challenger = CalibratedClassifierCV(model, method=CALIBRATION, cv="prefit").fit(Xv, yv)
    thr = threshold_for_share(challenger.predict_proba(Xv)[:, 1], CONTACT_SHARE)

    y, a = ev["Churn"].astype(int), attrs.reindex(ev["customer_key"]).reset_index(drop=True)
    perf, fair = {}, {}
    for name, m, t in [("champion", champion["model"], champion["threshold"]), ("challenger", challenger, thr)]:
        s = m.predict_proba(ev[FEATURES])[:, 1]
        perf[name] = {k: round(float(v), 4) for k, v in classification_report(y, s, t).items()}
        fair[name] = audit(y, (s >= t).astype(int), a)
    result = {"trigger": "monitoring alert" if state["retraining_triggered"] else "manual (--force)",
              "champion_version": champion["version"], "new_labelled_rows": len(new), "train_rows": len(Xt) + len(new),
              "evaluation_rows": len(ev), "performance": perf,
              "fairness": {n: {k: {"selection_ratio": round(v["demographic_parity_ratio"], 4),
                                   "recall_ratio": round(v["recall_ratio"], 4), "passes": v["passes_gate"]}
                               for k, v in f["attributes"].items()} for n, f in fair.items()},
              **decide(perf["champion"], perf["challenger"], fair["champion"], fair["challenger"])}

    Path("mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("retainright-retraining")
    with mlflow.start_run(run_name="challenger_catboost_plus_T1"):
        mlflow.log_params({"trigger": result["trigger"], "train_rows": result["train_rows"],
                           "threshold": round(thr, 4)})
        for n in perf:
            mlflow.log_metrics({f"{n}_{k}": v for k, v in perf[n].items()})
        mlflow.set_tags({"recommendation": result["recommendation"], "auto_promoted": "false", "stage": "challenger"})
        mlflow.sklearn.log_model(challenger, artifact_path="model", registered_model_name=REGISTERED_NAME)
    OUT.write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    r = main(ap.parse_args().force)
    if r:
        show = ("trigger", "performance", "fairness", "checks", "recommendation")
        print(json.dumps({k: r[k] for k in show}, indent=1))
