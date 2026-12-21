"""Module 5 tuning experiment (exploratory): can test error be reduced?

Fits on the training split and scores on validation only. The test split is not touched here.
Run: python -m src.models.tune_experiment
"""
from __future__ import annotations

import json
import time

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, early_stopping
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from src.models.features import ENGINEERED as EXTRA
from src.models.features import FEATURES, TARGET
from src.models.features import add_engineered_features as add_features

optuna.logging.set_verbosity(optuna.logging.WARNING)
SEED = 42
df = pd.read_parquet("data/processed/churn_features.parquet")


def matrix(d, cols):
    X = d[cols].copy()
    X["tenure_band"] = X["tenure_band"].astype("category")
    return X


dfx = add_features(df)
tr, va = dfx[dfx.split == "train"], dfx[dfx.split == "validation"]
ytr, yva = tr[TARGET].astype(int), va[TARGET].astype(int)
results = {}


def log(name, auc, extra=None):
    results[name] = {"val_auc": round(float(auc), 4), **(extra or {})}
    print(f"{time.strftime('%H:%M:%S')} {name}: val AUC {auc:.4f} {extra or ''}", flush=True)
    json.dump(results, open("reports/tuning_experiment.json", "w"), indent=2)


for tag, cols in [("base", FEATURES), ("plus_eng", FEATURES + EXTRA)]:
    Xtr, Xva = matrix(tr, cols), matrix(va, cols)
    # 1. Module 4 champion settings
    m = XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.02, subsample=0.85, colsample_bytree=0.8,
                      min_child_weight=10, reg_lambda=10, tree_method="hist", enable_categorical=True,
                      random_state=SEED, n_jobs=2).fit(Xtr, ytr)
    p_xgb_m4 = m.predict_proba(Xva)[:, 1]
    log(f"{tag}_xgb_module4_params", roc_auc_score(yva, p_xgb_m4))

    # 2. LightGBM, Optuna on an inner split of train (validation stays clean for selection)
    in_tr = tr.sample(frac=0.8, random_state=SEED)
    in_va = tr.drop(in_tr.index)
    Xi_tr, Xi_va = matrix(in_tr, cols), matrix(in_va, cols)
    yi_tr, yi_va = in_tr[TARGET].astype(int), in_va[TARGET].astype(int)

    def lgb_obj(trial):
        params = dict(learning_rate=0.02, n_estimators=4000,
                      num_leaves=trial.suggest_int("num_leaves", 8, 96, log=True),
                      min_child_samples=trial.suggest_int("min_child_samples", 20, 400, log=True),
                      feature_fraction=trial.suggest_float("feature_fraction", 0.3, 0.9),
                      bagging_fraction=trial.suggest_float("bagging_fraction", 0.5, 1.0), bagging_freq=1,
                      lambda_l2=trial.suggest_float("lambda_l2", 1e-2, 50, log=True),
                      min_split_gain=trial.suggest_float("min_split_gain", 0, 1.0),
                      random_state=SEED, n_jobs=2, verbose=-1)
        mdl = LGBMClassifier(**params).fit(Xi_tr, yi_tr, eval_set=[(Xi_va, yi_va)], eval_metric="auc",  # noqa: B023
                                           callbacks=[early_stopping(150, verbose=False)])
        trial.set_user_attr("best_iter", mdl.best_iteration_)
        return mdl.best_score_["valid_0"]["auc"]

    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(lgb_obj, n_trials=40, timeout=900)
    bp = dict(st.best_params)
    n_iter = int(st.best_trial.user_attrs["best_iter"] / 0.8)
    lgb = LGBMClassifier(learning_rate=0.02, n_estimators=n_iter, bagging_freq=1, random_state=SEED, n_jobs=2,
                         verbose=-1, **bp).fit(Xtr, ytr)
    p_lgb = lgb.predict_proba(Xva)[:, 1]
    log(f"{tag}_lgbm_optuna", roc_auc_score(yva, p_lgb), {"params": bp, "n_estimators": n_iter,
                                                           "inner_auc": round(st.best_value, 4)})

    # 3. XGBoost, Optuna with early stopping
    def xgb_obj(trial):
        mdl = XGBClassifier(
            n_estimators=4000, learning_rate=0.02, early_stopping_rounds=150, eval_metric="auc",
            max_depth=trial.suggest_int("max_depth", 3, 8),
            min_child_weight=trial.suggest_float("min_child_weight", 1, 100, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 0.9),
            reg_lambda=trial.suggest_float("reg_lambda", 0.1, 100, log=True),
            gamma=trial.suggest_float("gamma", 0, 5),
            tree_method="hist", enable_categorical=True, random_state=SEED, n_jobs=2)
        mdl.fit(Xi_tr, yi_tr, eval_set=[(Xi_va, yi_va)], verbose=False)  # noqa: B023
        trial.set_user_attr("best_iter", mdl.best_iteration)
        return mdl.best_score

    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(xgb_obj, n_trials=30, timeout=900)
    bp = dict(st.best_params)
    n_iter = int((st.best_trial.user_attrs["best_iter"] + 1) / 0.8)
    xgb = XGBClassifier(n_estimators=n_iter, learning_rate=0.02, tree_method="hist", enable_categorical=True,
                        random_state=SEED, n_jobs=2, **bp).fit(Xtr, ytr)
    p_xgb = xgb.predict_proba(Xva)[:, 1]
    log(f"{tag}_xgb_optuna", roc_auc_score(yva, p_xgb), {"params": bp, "n_estimators": n_iter,
                                                         "inner_auc": round(st.best_value, 4)})

    # 4. CatBoost with early stopping on the inner split, then refit
    cb_cols = cols
    cb = CatBoostClassifier(iterations=5000, learning_rate=0.03, depth=6, l2_leaf_reg=5, eval_metric="AUC",
                            od_type="Iter", od_wait=200, random_seed=SEED, thread_count=2, verbose=False,
                            cat_features=["tenure_band"])
    cb.fit(in_tr[cb_cols], yi_tr, eval_set=(in_va[cb_cols], yi_va))
    n_cb = int(cb.get_best_iteration() / 0.8) + 1
    cb = CatBoostClassifier(iterations=n_cb, learning_rate=0.03, depth=6, l2_leaf_reg=5, random_seed=SEED,
                            thread_count=2, verbose=False, cat_features=["tenure_band"]).fit(tr[cb_cols], ytr)
    p_cb = cb.predict_proba(va[cb_cols])[:, 1]
    log(f"{tag}_catboost", roc_auc_score(yva, p_cb), {"iterations": n_cb})

    # 5. Rank-average ensemble
    rk = lambda p: pd.Series(p).rank().to_numpy()  # noqa: E731
    ens = (rk(p_lgb) + rk(p_xgb) + rk(p_cb)) / 3
    log(f"{tag}_ensemble_lgb_xgb_cb", roc_auc_score(yva, ens))
    np.save(f"reports/_val_preds_{tag}.npy", np.vstack([p_xgb_m4, p_lgb, p_xgb, p_cb]))

print("done", flush=True)
