"""Build the aggregate files behind the Module 5 Streamlit dashboard (dashboards/streamlit/assets/*.json).

Data minimisation (Module 1 ER2, Module 2 privacy plan): only aggregates leave the restricted zone. The single
exception is three exemplar profiles of behavioural fields used for the sample explanations and the What-If page;
they carry no customer key, no protected attribute and no location, and are labelled Customer A/B/C.

Campaign simulation (Module 1 goal 2): on the untouched test split, compare who each targeting rule contacts at
the same budget, and how much monthly revenue from customers who actually churned each rule reaches. Save rate,
offer cost and customer lifetime are scenario assumptions applied equally to every rule, so the ratio between
rules does not depend on them.

Run: python -m src.dashboard_assets
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.api.app import Customer
from src.models.features import split_frame

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dashboards/streamlit/assets"
DATA = ROOT / "data/processed/churn_features.parquet"
ATTR = ROOT / "data/restricted/fairness_attributes.parquet"
API_FIELDS = [f for f in Customer.model_fields if f != "customer_key"]


def campaign(test: pd.DataFrame) -> list[dict]:
    rows = []
    churn_rev_total = float((test["Churn"] * test["MonthlyRevenue"].fillna(0)).sum())
    rng = np.random.default_rng(42)
    rand = rng.random(len(test))
    rules = {
        "Current rule: highest monthly bill": test["MonthlyRevenue"].fillna(0).to_numpy(),
        "Model: highest churn risk": test["p"].to_numpy(),
        "Model: highest expected revenue at risk": (test["p"] * test["MonthlyRevenue"].fillna(0)).to_numpy(),
        "Random selection": rand,
    }
    n = len(test)
    for share in np.round(np.arange(0.05, 0.51, 0.05), 2):
        k = int(round(share * n))
        for name, s in rules.items():
            idx = np.argsort(-s, kind="stable")[:k]
            sel = test.iloc[idx]
            churners = int(sel["Churn"].sum())
            rev = float((sel["Churn"] * sel["MonthlyRevenue"].fillna(0)).sum())
            rows.append({"budget_share": float(share), "contacts": k, "rule": name, "churners_reached": churners,
                         "churners_total": int(test["Churn"].sum()),
                         "churn_revenue_reached": round(rev, 2), "churn_revenue_total": round(churn_rev_total, 2),
                         "hit_rate": round(churners / k, 4)})
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(DATA)
    bundle = joblib.load(ROOT / "models/retainright_churn_model.joblib")
    thr = float(bundle["threshold"])
    X_te, y_te = split_frame(df, "test")
    test = df[df["split"] == "test"].reset_index(drop=True)
    test["p"] = bundle["model"].predict_proba(X_te[bundle["features"]])[:, 1]
    reports = ROOT / "reports"
    res = json.loads((reports / "model_results.json").read_text())
    fair = json.loads((reports / "fairness_report.json").read_text())
    xai = json.loads((reports / "xai_summary.json").read_text())

    # 1. Headline numbers
    perf = fair["champion"]["performance"]
    flagged = test[test["p"] >= thr]
    tiers = pd.cut(test["p"], [-1, 0.5 * thr, thr, 2], labels=["Low", "Medium", "High"]).value_counts()
    kpis = {"version": bundle["version"], "champion": bundle["champion"], "threshold": round(thr, 4),
            "test_customers": int(len(test)), "test_churn_rate": round(float(test["Churn"].mean()), 4),
            "flagged": int(len(flagged)), "flag_rate": round(float(len(flagged) / len(test)), 4),
            "flagged_churners": int(flagged["Churn"].sum()), "churners": int(test["Churn"].sum()),
            "performance": {k: round(float(v), 4) for k, v in perf.items()},
            "tiers": {k: int(v) for k, v in tiers.items()},
            "targets": {"roc_auc": 0.70, "top_decile_lift": 2.0, "fairness_ratio": 0.80,
                        "revenue_vs_rule": 0.15, "reason_code_coverage": 1.0},
            "reason_code_coverage": xai["reason_code_coverage"],
            "counterfactuals": {k: v for k, v in xai["counterfactuals"].items() if k != "example"},
            "sensitivity": xai["sensitivity"], "proxy_check": xai["proxy_check"],
            "models": {k: {s: {m: round(float(x), 4) for m, x in v[s].items() if isinstance(x, (int, float))}
                           for s in ("test",) if s in v} for k, v in res["results"].items()}}
    (OUT / "kpis.json").write_text(json.dumps(kpis, indent=1))

    # 2. Lift by decile and score distribution (aggregates)
    test["decile"] = pd.qcut(test["p"].rank(method="first", ascending=False), 10, labels=range(1, 11))
    dec = test.groupby("decile", observed=True).agg(customers=("Churn", "size"),
                                                    churners=("Churn", "sum")).reset_index()
    dec["churn_rate"] = dec["churners"] / dec["customers"]
    dec["lift"] = dec["churn_rate"] / test["Churn"].mean()
    bins = np.linspace(0, 1, 41)
    hist = {str(c): np.histogram(test.loc[test["Churn"] == c, "p"], bins=bins)[0].tolist() for c in (0, 1)}
    (OUT / "lift_and_distribution.json").write_text(json.dumps(
        {"deciles": dec.astype({"decile": int}).round(4).to_dict("records"),
         "hist_bins": bins.round(3).tolist(), "hist": hist}, indent=1))

    # 3. Campaign simulation
    (OUT / "campaign.json").write_text(json.dumps(campaign(test), indent=1))

    # 4. Global drivers
    shap = pd.read_csv(reports / "shap_global_importance.csv").head(15)
    (OUT / "drivers.json").write_text(json.dumps({"shap": shap.round(4).to_dict("records"),
                                                  "most_common_reason_codes": xai["most_common_reason_codes"]},
                                                 indent=1))

    # 5. Fairness (aggregates only)
    attrs = pd.read_parquet(ATTR).set_index("customer_key").reindex(test["customer_key"]).reset_index(drop=True)
    gthr = fair["group_thresholds_20pct_budget"]["group_thresholds"]
    credit = attrs["CreditRating"].fillna("Unknown")
    flag0 = (test["p"] >= thr).astype(int)
    flag3 = (test["p"] >= credit.map(gthr).fillna(thr)).astype(int)
    groups = {}
    for opt, flag in [("champion", flag0), ("credit_group_thresholds", flag3)]:
        groups[opt] = {}
        for a in ["hh_age_band", "income_band", "CreditRating", "area_type"]:
            g = attrs[a].fillna("Unknown")
            t = pd.DataFrame({"g": g, "y": test["Churn"], "f": flag})
            t = t[t["g"] != "Suppressed"]
            t = t[t.groupby("g")["g"].transform("size") >= 50]    # MIN_GROUP in src/fairness/audit.py
            agg = t.groupby("g").apply(lambda d: pd.Series({
                "customers": len(d), "churn_rate": d["y"].mean(), "selection_rate": d["f"].mean(),
                "recall": d.loc[d["y"] == 1, "f"].mean()}), include_groups=False)
            groups[opt][a] = agg.round(4).reset_index().rename(columns={"g": "group"}).to_dict("records")
    mitig = {k: {"performance": v["performance"], "fairness": v["fairness"], "passes_gate": v["passes_gate"],
                 "needs_attribute_at_scoring": v["needs_attribute_at_scoring"]} for k, v in fair.items()}
    (OUT / "fairness.json").write_text(json.dumps({"groups": groups, "options": mitig}, indent=1, default=float))

    # 6. Exemplar profiles for sample explanations and What-If (no key, no protected or location fields)
    ex = {}
    names = {"high_risk_churner": "Customer A", "borderline": "Customer B", "low_risk_stayer": "Customer C"}
    for k, label in names.items():
        i = xai["local"][k]["test_index"]
        row = test.iloc[i]
        ex[label] = {"case": k, "actual_churn": int(row["Churn"]), "score": round(float(row["p"]), 4),
                     "fields": {f: (None if pd.isna(row[f]) else float(row[f])) for f in API_FIELDS}}
    med = test[API_FIELDS].median(numeric_only=True)
    ex["Typical customer (median profile)"] = {"case": "median", "actual_churn": None, "score": None,
                                               "fields": {f: float(med[f]) for f in API_FIELDS}}
    (OUT / "exemplars.json").write_text(json.dumps(ex, indent=1))
    lc = json.loads((reports / "learning_curve_threshold.json").read_text())
    (OUT / "learning_curve.json").write_text(json.dumps(lc, indent=1))
    print("assets written to", OUT)


if __name__ == "__main__":
    main()
