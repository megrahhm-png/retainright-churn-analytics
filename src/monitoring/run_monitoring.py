"""Batch monitoring job: Evidently (drift reports), Fairlearn (group fairness) and PSI alert rules.

There is no live customer traffic in this academic project, so the job replays real Cell2Cell rows the model did not
train on. Nothing here is presented as production data:

* reference : validation split (10,210 rows, labelled);
* H1-H4     : the 20,000-row Cell2Cell holdout in four batches. Its churn labels are blank, so only drift, flag rate
              and selection fairness can be measured, as in the first 31-60 days of a live month;
* T1-T2     : the labelled test split in two halves: adds AUC, precision, recall and recall fairness;
* S1        : SIMULATED stress test, T2 with deliberately altered inputs, to prove that the alarms fire.

Run:  python -m src.monitoring.run_monitoring      (needs requirements-monitoring.txt and the local data)
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset, DataSummaryPreset
from sklearn.metrics import precision_score, recall_score, roc_auc_score

from src.fairness.audit import ATTRIBUTES, MIN_GROUP
from src.features.build_features import derive_drivers
from src.models.features import FEATURES, NUMERIC, label
from src.monitoring.checks import PSI_ALERT, alerts, psi

DATA, ATTRS = Path("data/processed/churn_features.parquet"), Path("data/restricted/fairness_attributes.parquet")
OUT = Path("dashboards/monitoring/assets")
TOP = ["CurrentEquipmentDays", "PercChangeMinutes", "MonthsInService", "drop_block_per_100_min", "UniqueSubs",
       "revenue_per_minute", "TotalRecurringCharge", "MonthlyMinutes", "MonthlyRevenue", "overage_share"]


def group_fairness(flag: np.ndarray, y: np.ndarray | None, attrs: pd.DataFrame) -> dict:
    from fairlearn.metrics import MetricFrame, selection_rate, true_positive_rate
    out = {}
    for a in ATTRIBUTES:
        g = attrs[a]
        sizes = g[g.notna() & (g != "Suppressed")].value_counts()
        keep = g.isin(sizes[sizes >= MIN_GROUP].index).to_numpy()
        truth = y[keep] if y is not None else flag[keep]
        sel = MetricFrame(metrics=selection_rate, y_true=truth, y_pred=flag[keep], sensitive_features=g[keep]).by_group
        res = {"selection_ratio": round(float(sel.min() / sel.max()), 4),
               "selection_by_group": {str(k): round(float(v), 4) for k, v in sel.items()},
               "group_sizes": {str(k): int(v) for k, v in sizes[sizes >= MIN_GROUP].items()}}
        if y is not None:
            rec = MetricFrame(metrics=true_positive_rate, y_true=truth, y_pred=flag[keep],
                              sensitive_features=g[keep]).by_group
            res["recall_ratio"] = round(float(rec.min() / rec.max()), 4)
        out[a] = res
    return out


def stress(X: pd.DataFrame) -> pd.DataFrame:
    """SIMULATED change: phones 240 days older, minutes down 40%, dropped and blocked calls doubled."""
    S = X.copy()
    S["CurrentEquipmentDays"] += 240
    S["MonthlyMinutes"] *= 0.6
    S["PercChangeMinutes"] -= 150
    for c in ("DroppedCalls", "BlockedCalls", "DroppedBlockedCalls"):
        S[c] *= 2
    return derive_drivers(S)[FEATURES]


def dataset(d: pd.DataFrame, score: np.ndarray) -> Dataset:
    return Dataset.from_pandas(d[TOP].astype(float).assign(churn_score=score),
                               DataDefinition(numerical_columns=[*TOP, "churn_score"]))


def split_rows(df: pd.DataFrame, n: int) -> list[pd.DataFrame]:
    return [df.iloc[i] for i in np.array_split(np.arange(len(df)), n)]


def main() -> dict:
    df = pd.read_parquet(DATA)
    attrs = pd.read_parquet(ATTRS).set_index("customer_key")
    bundle = joblib.load("models/retainright_churn_model.joblib")
    thr = bundle["threshold"]
    ref = df[df["split"] == "validation"].reset_index(drop=True)
    ref_score = bundle["model"].predict_proba(ref[FEATURES])[:, 1]
    ref_auc = float(roc_auc_score(ref["Churn"].astype(int), ref_score))

    shuffled = {s: df[df["split"] == s].sample(frac=1, random_state=42).reset_index(drop=True)
                for s in ("holdout_scoring", "test")}
    plan = [(f"H{i + 1}", "holdout, no labels", part.reset_index(drop=True), False) for i, part in
            enumerate(split_rows(shuffled["holdout_scoring"], 4))]
    halves = [h.reset_index(drop=True) for h in split_rows(shuffled["test"], 2)]
    plan += [("T1", "test split, labelled", halves[0], False), ("T2", "test split, labelled", halves[1], False),
             ("S1", "SIMULATED stress test", halves[1], True)]

    OUT.mkdir(parents=True, exist_ok=True)
    state, prev = [], None
    for name, source, part, simulated in plan:
        X = stress(part[FEATURES]) if simulated else part[FEATURES]
        score = bundle["model"].predict_proba(X)[:, 1]
        flag = (score >= thr).astype(int)
        labelled = part["Churn"].notna().all()
        y = part["Churn"].astype(int).to_numpy() if labelled else None
        a = attrs.reindex(part["customer_key"]).reset_index(drop=True)
        batch = {"batch": name, "source": source, "simulated": simulated, "customers": len(part),
                 "flag_rate": round(float(flag.mean()), 4), "mean_score": round(float(score.mean()), 4),
                 "missing_share": round(float(X[NUMERIC].isna().mean().mean()), 4),
                 "score_psi": round(psi(ref_score, score), 4),
                 "feature_psi": {label(f): round(psi(ref[f], X[f]), 4) for f in TOP},
                 "fairness": group_fairness(flag, y, a)}
        if labelled and not simulated:     # labels do not belong to altered inputs, so no accuracy claim for S1
            batch["performance"] = {"roc_auc": round(float(roc_auc_score(y, score)), 4),
                                    "precision": round(float(precision_score(y, flag)), 4),
                                    "recall": round(float(recall_score(y, flag)), 4)}
        if simulated:
            for m in batch["fairness"].values():
                m.pop("recall_ratio", None)
        # H-batches and T-batches are separate streams; the stress test never counts as a "second batch in a row"
        batch["alerts"] = alerts(batch, None if simulated else prev, ref_auc)
        state.append(batch)
        prev = batch
        if name in ("H4", "S1"):
            rep = Report([DataDriftPreset(num_method="psi", num_threshold=PSI_ALERT), DataSummaryPreset()])
            res = rep.run(dataset(X.reset_index(drop=True), score), dataset(ref, ref_score))
            res.save_html(str(OUT / f"evidently_{name}.html"))
    out = {"generated_utc": datetime.now(UTC).isoformat(timespec="seconds"), "model_version": bundle["version"],
           "threshold": round(thr, 4), "reference": {"rows": len(ref), "roc_auc": round(ref_auc, 4),
                                                     "flag_rate": round(float((ref_score >= thr).mean()), 4)},
           "rules": {"psi_alert": PSI_ALERT, "fairness_min": 0.80, "auc_drop": 0.03, "flag_range": [0.15, 0.25]},
           "batches": state}
    # Pooled view: 20,000 fresh customers give far steadier group rates than one 5,000-row batch
    h = shuffled["holdout_scoring"]
    h_attrs = attrs.reindex(h["customer_key"]).reset_index(drop=True)
    hf = (bundle["model"].predict_proba(h[FEATURES])[:, 1] >= thr).astype(int)
    out["holdout_pooled"] = {"customers": len(h), "flag_rate": round(float(hf.mean()), 4),
                             "fairness": group_fairness(hf, None, h_attrs)}
    out["retraining_triggered"] = any(a["type"] in {"data_drift", "prediction_drift", "performance"}
                                      for b in state if not b["simulated"] for a in b["alerts"])
    (OUT / "monitoring.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    for b in (r := main())["batches"]:
        print(b["batch"], b["customers"], "flag", b["flag_rate"], "psi", b["score_psi"], max(b["feature_psi"].values()),
              b.get("performance"),
              {k: (v["selection_ratio"], v.get("recall_ratio")) for k, v in b["fairness"].items()})
        print("   ", [x["level"] + ": " + x["detail"] for x in b["alerts"]])
    print("retraining triggered:", r["retraining_triggered"])
