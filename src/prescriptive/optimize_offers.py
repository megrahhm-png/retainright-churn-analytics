"""Budget-constrained retention-offer optimizer (Module 1 FR4, board ticket RR-13).

maximise   sum_ia x_ia * (p_i * accept_a * value_i - cost_a)
subject to one action per customer, contacts <= call capacity (20%), total offer cost <= monthly budget,
           no customer who opted out of marketing (ER6), and an offer only where the problem it fixes exists (ER3).

p is the churn score, value is 12 months of revenue. Acceptance rates and unit costs are SCENARIO ASSUMPTIONS
(RAID A-01): no offer-response data exists. The audit-only attributes are never read here.

Run:  python -m src.prescriptive.optimize_offers
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pulp
import yaml

from src.models.calibrate import rebase
from src.models.features import FEATURES

OUT = Path("reports/offer_optimization.json")
ACTIONS = {   # unit cost in USD; share of would-be leavers who stay after the offer (base scenario)
    "network_fix": {"cost": 15.0, "accept": 0.15},
    "handset_upgrade": {"cost": 60.0, "accept": 0.30},
    "plan_rightsizing": {"cost": 10.0, "accept": 0.20},
    "loyalty_credit": {"cost": 25.0, "accept": 0.15},
}
SCENARIOS = {"conservative": 0.5, "base": 1.0, "optimistic": 1.5}   # multiplies every acceptance rate
MONTHS_OF_VALUE = 12


def eligible(df: pd.DataFrame) -> pd.DataFrame:
    """Service-fix rule: each offer must answer a problem the customer actually has."""
    return pd.DataFrame({
        "network_fix": df["drop_block_per_100_min"] > df["drop_block_per_100_min"].median(),
        "handset_upgrade": df["CurrentEquipmentDays"] > 365,
        "plan_rightsizing": df["OverageMinutes"] > 0,
        "loyalty_credit": pd.Series(True, index=df.index),
    }).fillna(False)


def optimize(df: pd.DataFrame, p: np.ndarray, max_contacts: int, budget: float,
             accept_scale: float = 1.0) -> pd.DataFrame:
    """Return the chosen contacts: one row per customer with action, cost and expected net value."""
    ok = eligible(df)
    value = df["MonthlyRevenue"].fillna(df["MonthlyRevenue"].median()).clip(lower=0).to_numpy() * MONTHS_OF_VALUE
    consent = (df["OptOutMailings"].fillna(1) == 0).to_numpy()
    prob = pulp.LpProblem("retention_offers", pulp.LpMaximize)
    x, net = {}, {}
    for a, spec in ACTIONS.items():
        ev = p * spec["accept"] * accept_scale * value - spec["cost"]
        for i in np.flatnonzero(ok[a].to_numpy() & consent & (ev > 0)):
            x[i, a] = pulp.LpVariable(f"x_{i}_{a}", cat="Binary")
            net[i, a] = float(ev[i])
    if not x:
        return pd.DataFrame(columns=["row", "action", "cost", "expected_net_value"])
    prob += pulp.lpSum(net[k] * v for k, v in x.items())
    by_customer: dict[int, list] = {}
    for (i, _), v in x.items():
        by_customer.setdefault(i, []).append(v)
    for vs in by_customer.values():
        prob += pulp.lpSum(vs) <= 1
    prob += pulp.lpSum(x.values()) <= max_contacts
    prob += pulp.lpSum(ACTIONS[a]["cost"] * v for (_, a), v in x.items()) <= budget
    prob.solve(pulp.PULP_CBC_CMD(msg=False, gapRel=0.001, timeLimit=120))
    if pulp.LpStatus[prob.status] != "Optimal":
        raise RuntimeError(f"optimizer ended with status {pulp.LpStatus[prob.status]}")
    return pd.DataFrame([{"row": i, "action": a, "cost": ACTIONS[a]["cost"], "expected_net_value": net[i, a]}
                         for (i, a), v in x.items() if v.value() > 0.5])


def main() -> dict:
    with open("configs/params.yaml", encoding="utf-8") as fh:
        params = yaml.safe_load(fh)
    bundle = joblib.load("models/retainright_churn_model.joblib")
    df = pd.read_parquet("data/processed/churn_features.parquet").query("split == 'test'").reset_index(drop=True)
    p = bundle["model"].predict_proba(df[FEATURES])[:, 1]
    budget, cap = params["prescriptive"]["monthly_budget_usd"], int(len(df) * bundle["contact_share"])
    live = params["model"]["realistic_monthly_churn_rate"]
    churn, rev = df["Churn"].astype(int).to_numpy(), df["MonthlyRevenue"].fillna(0).to_numpy()
    rule = np.argsort(-rev, kind="stable")[:cap]
    out = {"customers": len(df), "max_contacts": cap, "budget_usd": budget,
           "opted_out": int(df["OptOutMailings"].sum()),
           "actions": ACTIONS, "months_of_value": MONTHS_OF_VALUE,
           "current_rule": {"contacts": cap, "leavers_reached": int(churn[rule].sum()),
                            "leaver_revenue": round(float((churn * rev)[rule].sum()))}, "runs": []}
    for rate_name, scores in [("file_28.8pct", p), ("live_2pct", rebase(p, live))]:
        for name, scale in SCENARIOS.items():
            chosen = optimize(df, scores, cap, budget, scale)
            idx = chosen["row"].to_numpy(dtype=int)
            out["runs"].append({
                "base_rate": rate_name, "scenario": name, "contacts": len(chosen),
                "spend_usd": round(float(chosen["cost"].sum())),
                "expected_net_value_usd": round(float(chosen["expected_net_value"].sum())),
                "leavers_reached": int(churn[idx].sum()), "leaver_revenue": round(float((churn * rev)[idx].sum())),
                "actions": {k: int(v) for k, v in chosen["action"].value_counts().items()}})
    OUT.write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    res = main()
    print(res["current_rule"])
    for r in res["runs"]:
        print(r)
