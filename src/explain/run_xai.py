"""Module 4 explainability, counterfactual, sensitivity and proxy analysis (Module 2 Explainability Framework).

Outputs go to reports/figures/*.png, reports/shap_global_importance.csv, reports/lr_coefficients.csv and
reports/xai_summary.json.
Run after training:  python -m src.explain.run_xai
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from lime.lime_tabular import LimeTabularExplainer  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.explain.xai import Explainer, counterfactual, lime_frame, lime_predict_fn, predict_proba  # noqa: E402
from src.models.features import FEATURES, NUMERIC, label  # noqa: E402
from src.models.train import DATA, EXPERIMENT, MODEL_PATH, SEED, TRACKING_URI  # noqa: E402

FIG = Path("reports/figures")
RNG = np.random.default_rng(SEED)
FLAGS = ["usage_missing", "change_missing", "handset_price_unknown", "MonthlyRevenue_was_negative",
         "TotalRecurringCharge_was_negative", "CurrentEquipmentDays_was_negative"]
USAGE = ["MonthlyMinutes", "PercChangeMinutes", "PercChangeRevenues", "OverageMinutes", "RoamingCalls"]


def lr_coefficients() -> pd.DataFrame:
    mlflow.set_tracking_uri(TRACKING_URI)
    exp = mlflow.get_experiment_by_name(EXPERIMENT)
    run = mlflow.search_runs([exp.experiment_id], "tags.mlflow.runName = 'logistic_regression'").iloc[0]
    lr = mlflow.sklearn.load_model(f"runs:/{run.run_id}/model")
    names = lr.named_steps["prep"].get_feature_names_out()
    coef = lr.named_steps["clf"].coef_[0]
    out = pd.DataFrame({"feature": names, "label": [label(n) for n in names], "coefficient": coef,
                        "odds_ratio_per_sd": np.exp(coef)})
    return out.reindex(out["coefficient"].abs().sort_values(ascending=False).index)


def main() -> dict:
    FIG.mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(MODEL_PATH)
    thr = bundle["threshold"]
    df = pd.read_parquet(DATA)
    test = df[df["split"] == "test"].reset_index(drop=True)
    y = test["Churn"].astype(int).to_numpy()
    p = predict_proba(bundle, test)
    ex = Explainer(bundle)
    summary: dict = {"threshold": thr, "champion": bundle["champion"]}

    # Global SHAP on a 2,000-row sample of the test split
    samp = test.sample(2000, random_state=SEED)
    sv, Z = ex.shap_values(samp)
    pretty = [label(n) for n in ex.names]
    imp = pd.DataFrame({"feature": ex.names, "label": pretty, "mean_abs_shap": np.abs(sv).mean(axis=0)})
    imp = imp.sort_values("mean_abs_shap", ascending=False)
    imp.to_csv("reports/shap_global_importance.csv", index=False)
    summary["shap_top10"] = imp.head(10)[["label", "mean_abs_shap"]].round(4).to_dict("records")
    exp_obj = shap.Explanation(values=sv, base_values=np.full(len(sv), ex.tree.expected_value), data=Z.to_numpy(),
                               feature_names=pretty)
    plt.figure()
    shap.plots.beeswarm(exp_obj, max_display=15, show=False, color_bar_label="Feature value")
    plt.gcf().set_size_inches(9, 6.5)
    plt.tight_layout()
    plt.savefig(FIG / "shap_beeswarm.png", dpi=200, bbox_inches="tight")
    plt.close("all")
    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["label"], top["mean_abs_shap"], color="#FEF323", edgecolor="#000000", lw=0.6)
    ax.set_xlabel("Mean |SHAP value| (log-odds)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "shap_bar.png", dpi=200)
    plt.close(fig)

    # Logistic regression coefficients (Module 2: global drivers in business language)
    coefs = lr_coefficients()
    coefs.to_csv("reports/lr_coefficients.csv", index=False)
    summary["lr_top10"] = coefs.head(10)[["label", "coefficient", "odds_ratio_per_sd"]].round(3).to_dict("records")
    rank_corr = spearmanr(imp.set_index("feature")["mean_abs_shap"],
                          coefs.set_index("feature")["coefficient"].abs().reindex(imp["feature"])).statistic
    summary["shap_vs_lr_rank_spearman"] = round(float(rank_corr), 3)

    # Local explanations for three archetype customers
    M_train, names_l, cat_map = lime_frame(df[df["split"] == "train"])
    # Representative (not extreme) customers: a churner near the 95th score percentile, the customer closest to the
    # contact threshold, and a stayer near the 10th percentile.
    def near(q, cond):
        target = np.quantile(p, q)
        cand = np.where(cond)[0]
        return int(cand[np.argmin(np.abs(p[cand] - target))])
    cases = {"high_risk_churner": near(0.95, y == 1), "borderline": int(np.argmin(np.abs(p - thr))),
             "low_risk_stayer": near(0.10, y == 0)}
    flag_idx = [names_l.index(c) for c in FLAGS]
    lime_ex = LimeTabularExplainer(M_train, feature_names=[label(n) for n in names_l], class_names=["Stays", "Churns"],
                                   categorical_features=list(cat_map), categorical_names=cat_map,
                                   discretize_continuous=True, random_state=SEED, mode="classification")
    M_test, _, _ = lime_frame(test)
    fn = lime_predict_fn(bundle)
    local = {}
    for case, i in cases.items():
        row = test.iloc[[i]]
        s, z = ex.shap_values(row)
        e1 = shap.Explanation(values=s[0], base_values=ex.tree.expected_value, data=z.iloc[0].to_numpy(),
                              feature_names=pretty)
        plt.figure()
        shap.plots.waterfall(e1, max_display=10, show=False)
        plt.gcf().set_size_inches(9, 5.5)
        plt.tight_layout()
        plt.savefig(FIG / f"shap_waterfall_{case}.png", dpi=200, bbox_inches="tight", pad_inches=0.3)
        plt.close("all")
        def fn_i(arr, i=i):
            arr = arr.copy()
            arr[:, flag_idx] = M_test[i, flag_idx]    # data-quality flags held at observed values (realistic samples)
            return fn(arr)
        le = lime_ex.explain_instance(M_test[i], fn_i, num_features=8, num_samples=5000)
        fig = le.as_pyplot_figure(label=1)
        fig.set_size_inches(9, 4.8)
        fig.axes[0].set_title("")
        fig.tight_layout()
        fig.savefig(FIG / f"lime_{case}.png", dpi=200)
        plt.close(fig)
        local[case] = {"test_index": int(i), "score": round(float(p[i]), 4), "actual_churn": int(y[i]),
                       "flagged": bool(p[i] >= thr), "reason_codes": [r["reason"] for r in ex.reason_codes(row)[0]],
                       "lime": [(a, round(b, 4)) for a, b in le.as_list(label=1)],
                       "lime_local_r2": round(float(le.score), 3)}
    summary["local"] = local

    # Reason-code coverage for every flagged test customer (Module 1 FR3 / transparency KPI)
    flagged = test[p >= thr]
    codes = ex.reason_codes(flagged)
    summary["reason_code_coverage"] = {"flagged": len(flagged),
                                       "with_3_codes": int(sum(len(c) == 3 for c in codes)),
                                       "with_any_code": int(sum(len(c) > 0 for c in codes))}
    summary["most_common_reason_codes"] = Counter(c["reason"] for cs in codes for c in cs).most_common(8)

    # Counterfactuals (Wachter et al., 2018) on 500 flagged customers
    cf_rows = flagged.sample(min(500, len(flagged)), random_state=SEED)
    cfs = [counterfactual(bundle, r) for _, r in cf_rows.iterrows()]
    flips = [c for c in cfs if c["flips"]]
    summary["counterfactuals"] = {
        "evaluated": len(cfs), "flip_share": round(len(flips) / len(cfs), 3),
        "single_lever_share": round(sum(len(c["levers"]) == 1 for c in flips) / len(cfs), 3),
        "lever_frequency": Counter("+".join(c["levers"]) for c in flips).most_common(8),
        "median_score_drop": round(float(np.median([c["original_score"] - c["new_score"] for c in cfs])), 4),
        "example": {k: v for k, v in cfs[0].items() if k != "tried"}}

    # Sensitivity analysis
    base_auc = roc_auc_score(y, p)
    sens = {"base_auc": round(base_auc, 4)}
    cont = [c for c in NUMERIC if test[c].nunique() > 2]
    for sd in [0.05, 0.10]:
        noisy = test.copy()
        noisy[cont] = noisy[cont] * RNG.normal(1, sd, size=(len(noisy), len(cont)))
        pn = predict_proba(bundle, noisy)
        sens[f"noise_{int(sd * 100)}pct"] = {"auc": round(roc_auc_score(y, pn), 4),
                                             "spearman_vs_base": round(float(spearmanr(p, pn).statistic), 4),
                                             "flag_flip_rate": round(float(np.mean((pn >= thr) != (p >= thr))), 4)}
    miss = test.copy()
    rows = RNG.random(len(miss)) < 0.10
    miss.loc[rows, USAGE] = np.nan
    pm = predict_proba(bundle, miss)
    sens["usage_missing_10pct_rows"] = {"auc": round(roc_auc_score(y, pm), 4),
                                        "flag_flip_rate_affected_rows": round(float(np.mean(
                                            (pm[rows] >= thr) != (p[rows] >= thr))), 4)}
    oat = []
    raw_top = [f.split("__")[-1] for f in imp["feature"] if f.split("__")[-1] in cont][:6]
    for f in raw_top:
        row = {"feature": label(f)}
        for k in [0.9, 1.1]:
            t2 = test.copy()
            t2[f] = t2[f] * k
            delta = float(np.mean(predict_proba(bundle, t2) - p))
            row[f"mean_delta_{'minus' if k < 1 else 'plus'}10"] = round(delta, 4)
        oat.append(row)
    sens["one_at_a_time_pm10pct"] = oat
    # Threshold sensitivity: contact share 10/20/30%
    sens["contact_share"] = []
    for share in [0.10, 0.20, 0.30]:
        t = np.quantile(p, 1 - share)
        f = p >= t
        sens["contact_share"].append({"share": share, "precision": round(float(y[f].mean()), 3),
                                      "recall": round(float(y[f].sum() / y.sum()), 3)})
    summary["sensitivity"] = sens

    # Proxy check (ER1): how much do protected attributes explain the score?
    attrs = pd.read_parquet("data/restricted/fairness_attributes.parquet").set_index("customer_key")
    a = attrs.reindex(test["customer_key"]).reset_index(drop=True)
    proxy = {}
    for col in a.columns:
        g = a[col].fillna("Unknown")
        means = pd.Series(p).groupby(g).transform("mean")
        eta2 = float(((means - p.mean()) ** 2).sum() / ((p - p.mean()) ** 2).sum())
        proxy[col] = {"eta_squared": round(eta2, 4),
                      "group_mean_score": pd.Series(p).groupby(g).mean().round(3).to_dict()}
    summary["proxy_check"] = proxy
    Path("reports/xai_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    s = main()
    print(json.dumps({k: s[k] for k in ["shap_top10", "reason_code_coverage", "counterfactuals", "sensitivity",
                                        "shap_vs_lr_rank_spearman"]}, indent=1, default=str)[:4000])
    print({k: v["eta_squared"] for k, v in s["proxy_check"].items()})
    print(FEATURES[:0])
