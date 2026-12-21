"""Module 4/5 - train, tune, compare, calibrate and register the RetainRight churn model.

Module 5 revision (instructor feedback: reduce test error): adds 11 behavioural ratio features (engineered inside
the pipeline, so the API contract is unchanged), a wider XGBoost search and a CatBoost candidate.

Protocol (Module 2 Section 4, RAID I-01 / I-04):
* the Module 3 stratified 60/20/20 split is reused unchanged: train (30,627) / validation (10,210) / test (10,210);
* hyperparameters are tuned by 5-fold stratified cross-validation on the training split only;
* the champion is chosen on validation ROC-AUC and must beat logistic regression to justify complexity (Module 1 goal);
* Platt (sigmoid) calibration and the operating threshold (top 20% = retention capacity) are fitted on validation;
* the test split is scored once, at the end, for the reported numbers.

Every run is tracked in MLflow (params, CV results, metrics, model artifact, champion registered).

Run:  python -m src.models.train
"""
from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import catboost
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import sklearn
import xgboost
from catboost import CatBoostClassifier
from mlflow.models import infer_signature
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.models.evaluate import classification_report, threshold_for_share
from src.models.features import ENGINEERED, FEATURES, ID, TARGET, engineer, preprocessor, split_frame

SEED = 42
CONTACT_SHARE = 0.20  # retention team can call the top 20% each month (operating point)
DATA = Path("data/processed/churn_features.parquet")
MODEL_PATH = Path("models/retainright_churn_model.joblib")
REPORTS = Path("reports")
EXPERIMENT = os.environ.get("RR_EXPERIMENT", "retainright-churn-module5")
VERSION = "0.5.0"
CALIBRATION = "sigmoid"
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlruns/mlflow.db")
REGISTERED_NAME = "retainright-churn"


def candidates(pos_weight: float) -> dict:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    lr = GridSearchCV(
        Pipeline([("engineer", engineer()), ("prep", preprocessor(scale=True)),
                  ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", solver="lbfgs"))]),
        {"clf__C": [0.01, 0.1, 1.0, 10.0]}, scoring="roc_auc", cv=cv, n_jobs=2)
    rf = RandomizedSearchCV(
        Pipeline([("engineer", engineer()), ("prep", preprocessor(scale=False)),
                  ("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                                 random_state=SEED, n_jobs=2))]),
        {"clf__max_depth": [8, 12, 16, None], "clf__min_samples_leaf": [10, 25, 50, 100],
         "clf__max_features": ["sqrt", 0.3]},
        n_iter=8, scoring="roc_auc", cv=cv, random_state=SEED, n_jobs=1)
    # Wider grid than Module 4: the M4 optimum sat on the grid edge (600 trees, lr 0.02, depth 6), and an
    # exploratory Optuna study (src/models/tune_experiment.py) pointed to lower colsample and more trees.
    xgb = RandomizedSearchCV(
        Pipeline([("engineer", engineer()), ("prep", preprocessor(scale=False)),
                  ("clf", XGBClassifier(objective="binary:logistic", eval_metric="auc", tree_method="hist",
                                        scale_pos_weight=pos_weight, random_state=SEED, n_jobs=2))]),
        {"clf__n_estimators": [600, 900, 1200], "clf__max_depth": [4, 5, 6],
         "clf__learning_rate": [0.01, 0.02], "clf__subsample": [0.75, 0.85],
         "clf__colsample_bytree": [0.4, 0.6, 0.8], "clf__min_child_weight": [1, 5, 10],
         "clf__reg_lambda": [0.5, 1.0, 5.0, 10.0], "clf__gamma": [0.0, 1.0, 2.0]},
        n_iter=16, scoring="roc_auc", cv=cv, random_state=SEED, n_jobs=1)
    cat = RandomizedSearchCV(
        Pipeline([("engineer", engineer()), ("prep", preprocessor(scale=False)),
                  ("clf", CatBoostClassifier(random_seed=SEED, thread_count=2, verbose=False,
                                             allow_writing_files=False))]),
        {"clf__iterations": [1100, 1500], "clf__depth": [5, 6, 7], "clf__learning_rate": [0.02, 0.03],
         "clf__l2_leaf_reg": [3.0, 5.0, 10.0], "clf__rsm": [0.5, 1.0]},
        n_iter=8, scoring="roc_auc", cv=cv, random_state=SEED, n_jobs=1)
    return {"logistic_regression": lr, "random_forest": rf, "xgboost": xgb, "catboost": cat}


def _log_metrics(prefix: str, metrics: dict) -> None:
    mlflow.log_metrics({f"{prefix}_{k}": float(v) for k, v in metrics.items()})


def main() -> dict:
    t0 = time.time()
    df = pd.read_parquet(DATA)
    X_tr, y_tr = split_frame(df, "train")
    X_va, y_va = split_frame(df, "validation")
    X_te, y_te = split_frame(df, "test")
    pos_weight = float((y_tr == 0).sum() / (y_tr == 1).sum())

    Path("mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    REPORTS.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    common = {"train_rows": len(X_tr), "validation_rows": len(X_va), "test_rows": len(X_te),
              "n_features": len(FEATURES) + len(ENGINEERED), "n_input_fields": len(FEATURES),
              "cv_folds": 5, "seed": SEED, "contact_share": CONTACT_SHARE,
              "sklearn": sklearn.__version__, "xgboost": xgboost.__version__,
              "catboost": catboost.__version__, "python": platform.python_version()}

    results, fitted, preds = {}, {}, {"validation": {}, "test": {}}

    # ---- Baseline: majority class (always "stays") -------------------------------------------------
    with mlflow.start_run(run_name="baseline_majority_class"):
        dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
        mlflow.log_params({**common, "model": "DummyClassifier(most_frequent)"})
        for split, X, y in [("validation", X_va, y_va), ("test", X_te, y_te)]:
            score = dummy.predict_proba(X)[:, 1]          # constant 0 -> nobody flagged
            m = classification_report(y, score, threshold=0.5)
            _log_metrics(split, m)
            results.setdefault("baseline_majority_class", {})[split] = m
            preds[split]["baseline_majority_class"] = score

    # ---- Candidate algorithms, tuned with 5-fold CV on train --------------------------------------
    for name, search in candidates(pos_weight).items():
        with mlflow.start_run(run_name=name):
            s = time.time()
            search.fit(X_tr, y_tr)
            best = search.best_estimator_
            fitted[name] = best
            cvres = pd.DataFrame(search.cv_results_)
            keep = [c for c in cvres.columns if c.startswith("param_")] + ["mean_test_score", "std_test_score",
                                                                            "rank_test_score"]
            cv_path = REPORTS / f"cv_results_{name}.csv"
            cvres[keep].sort_values("rank_test_score").to_csv(cv_path, index=False)
            mlflow.log_params({**common, "model": name, "search": type(search).__name__,
                               "n_candidates": len(cvres),
                               **{k.replace("clf__", ""): v for k, v in search.best_params_.items()}})
            mlflow.log_metric("cv_roc_auc_mean", float(search.best_score_))
            mlflow.log_metric("cv_roc_auc_std", float(cvres.loc[search.best_index_, "std_test_score"]))
            va_score = best.predict_proba(X_va)[:, 1]
            thr = threshold_for_share(va_score, CONTACT_SHARE)
            te_score = best.predict_proba(X_te)[:, 1]
            for split, y, score in [("validation", y_va, va_score), ("test", y_te, te_score)]:
                m = classification_report(y, score, thr)
                _log_metrics(split, m)
                results.setdefault(name, {})[split] = m
                preds[split][name] = score
            results[name]["cv_roc_auc"] = float(search.best_score_)
            results[name]["best_params"] = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
            mlflow.log_metric("fit_seconds", time.time() - s)
            mlflow.log_artifact(str(cv_path))
            mlflow.sklearn.log_model(best, artifact_path="model",
                                     signature=infer_signature(X_va.head(50), va_score[:50]))
            print(f"{name}: cv={search.best_score_:.4f} val_auc={results[name]['validation']['roc_auc']:.4f}")

    # ---- Champion selection: highest validation ROC-AUC, must beat logistic regression -------------
    val_auc = {n: results[n]["validation"]["roc_auc"] for n in fitted}
    champion = max(val_auc, key=val_auc.get)
    if champion != "logistic_regression" and val_auc[champion] - val_auc["logistic_regression"] < 0.005:
        champion = "logistic_regression"   # complexity not justified (Module 1 Table 1)

    # ---- Calibrate (Platt/sigmoid, validation) and fix the operating threshold ----------------------
    # Module 5 change: isotonic calibration produced only ~35 distinct scores, so ties pushed the validation flag
    # rate to 25.7% against the 20% call budget. Sigmoid is strictly monotonic (ranking preserved, no ties).
    with mlflow.start_run(run_name=f"champion_{champion}_calibrated") as run:
        calibrated = CalibratedClassifierCV(fitted[champion], method=CALIBRATION, cv="prefit")
        calibrated.fit(X_va, y_va)
        va_cal = calibrated.predict_proba(X_va)[:, 1]
        threshold = threshold_for_share(va_cal, CONTACT_SHARE)
        te_cal = calibrated.predict_proba(X_te)[:, 1]
        val_m = classification_report(y_va, va_cal, threshold)
        test_m = classification_report(y_te, te_cal, threshold)
        results["champion_calibrated"] = {"validation": val_m, "test": test_m, "base": champion,
                                          "threshold": threshold}
        preds["validation"]["champion_calibrated"] = va_cal
        preds["test"]["champion_calibrated"] = te_cal
        mlflow.log_params({**common, "model": f"{champion} + {CALIBRATION} calibration",
                           "threshold": round(threshold, 4),
                           "calibration": f"{CALIBRATION} (validation, prefit)"})
        _log_metrics("validation", val_m)
        _log_metrics("test", test_m)
        mlflow.set_tags({"stage": "candidate-release", "fairness_gate": "pending", "module": "5"})
        info = mlflow.sklearn.log_model(calibrated, artifact_path="model",
                                        signature=infer_signature(X_te.head(50), te_cal[:50]),
                                        registered_model_name=REGISTERED_NAME)
        run_id = run.info.run_id

    bundle = {"model": calibrated, "features": FEATURES, "threshold": threshold, "contact_share": CONTACT_SHARE,
              "champion": champion, "version": VERSION,
              "engineered_features": ENGINEERED, "mlflow_run_id": run_id, "model_uri": info.model_uri,
              "trained_on": "Cell2Cell train split (30,627 rows), calibrated on validation (10,210)"}
    joblib.dump(bundle, MODEL_PATH, compress=3)

    for split in ("validation", "test"):
        part = df[df["split"] == split][[ID, TARGET]].copy()
        for n, sc in preds[split].items():
            part[f"score_{n}"] = sc
        part.to_parquet(REPORTS / f"predictions_{split}.parquet", index=False)

    summary = {"champion": champion, "threshold": threshold, "mlflow_run_id": run_id,
               "seconds": round(time.time() - t0, 1),
               "results": results}
    (REPORTS / "model_results.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    return summary


if __name__ == "__main__":
    main()
