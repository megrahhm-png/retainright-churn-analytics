"""Final project: base-rate rescaling, offer optimizer, monitoring rules, retraining rules (random data only)."""
import numpy as np
import pandas as pd
import pytest

from src.models.calibrate import SAMPLE_CHURN_RATE, rebase
from src.monitoring.checks import alerts, psi


def test_rebase_moves_mean_and_keeps_order():
    p = np.linspace(0.01, 0.99, 200)
    q = rebase(p, 0.02)
    assert (np.diff(q) > 0).all() and (q < p).all()
    assert rebase(SAMPLE_CHURN_RATE, 0.02) == pytest.approx(0.02)


def test_psi_zero_on_same_data_and_large_on_shift():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) == pytest.approx(0, abs=1e-9)
    assert psi(x, x + 1) > 0.2
    y = x.copy()
    y[:2500] = np.nan                                  # a feed that goes half-empty must also be seen
    assert psi(x, y) > 0.2


def _batch(**kw):
    b = {"score_psi": 0.01, "feature_psi": {"Handset age": 0.01}, "flag_rate": 0.2,
         "fairness": {"CreditRating": {"selection_ratio": 0.9, "recall_ratio": 0.9}}}
    return {**b, **kw}


def test_alert_rules():
    assert alerts(_batch(), None, 0.68) == []
    low = _batch(fairness={"CreditRating": {"selection_ratio": 0.7}})
    assert [a["level"] for a in alerts(low, None, 0.68)] == ["warning"]
    assert [a["level"] for a in alerts(low, low, 0.68)] == ["escalate"]
    bad = _batch(score_psi=0.5, flag_rate=0.6, performance={"roc_auc": 0.60})
    assert {a["type"] for a in alerts(bad, None, 0.68)} == {"prediction_drift", "call_budget", "performance"}


def test_optimizer_respects_every_constraint():
    pytest.importorskip("pulp")
    from src.prescriptive.optimize_offers import ACTIONS, eligible, optimize
    rng = np.random.default_rng(1)
    n = 200
    df = pd.DataFrame({"drop_block_per_100_min": rng.gamma(1, 2, n), "CurrentEquipmentDays": rng.integers(10, 900, n),
                       "OverageMinutes": rng.integers(0, 60, n), "MonthlyRevenue": rng.gamma(4, 15, n),
                       "OptOutMailings": rng.integers(0, 2, n)})
    chosen = optimize(df, rng.uniform(0.1, 0.6, n), max_contacts=30, budget=700)
    assert 0 < len(chosen) <= 30 and chosen["cost"].sum() <= 700
    assert chosen["row"].is_unique and (chosen["expected_net_value"] > 0).all()
    assert (df.loc[chosen["row"], "OptOutMailings"] == 0).all()            # consent (ER6)
    ok = eligible(df)
    assert all(ok.loc[r, a] for r, a in zip(chosen["row"], chosen["action"], strict=True))     # ER3
    assert set(chosen["action"]) <= set(ACTIONS)


def test_retraining_never_promotes_automatically():
    pytest.importorskip("mlflow")
    from src.models.retrain import decide
    fair = {"attributes": {"a": {"passes_gate": True, "demographic_parity_ratio": 0.9, "recall_ratio": 0.9}}}
    worse = {"attributes": {"a": {"passes_gate": False, "demographic_parity_ratio": 0.7, "recall_ratio": 0.9}}}
    champ, chall = {"roc_auc": 0.67, "top_decile_lift": 1.8}, {"roc_auc": 0.70, "top_decile_lift": 2.1}
    good = decide(champ, chall, fair, fair)
    assert good["recommendation"].startswith("submit") and good["auto_promoted"] is False
    assert decide(champ, chall, fair, worse)["recommendation"] == "keep champion"   # better AUC cannot buy unfairness


def test_policy_documents_exist_and_have_content():
    from pathlib import Path
    docs = Path(__file__).resolve().parents[1] / "docs"
    if not docs.exists():
        pytest.skip("docs are not copied into the pipeline image")
    for f in ["ETHICAL_AI_FRAMEWORK", "ALGORITHMIC_IMPACT_ASSESSMENT", "REGULATORY_COMPLIANCE_REPORT",
              "PUBLIC_TRUST_STATEMENT", "GOVERNANCE_STRUCTURE", "MONITORING_PLAN", "INCIDENT_RESPONSE_PLAN",
              "DECOMMISSIONING_PLAN", "EXPLANATION_STORE", "ETHICS_RISK_REGISTER", "TRACEABILITY_MATRIX"]:
        assert len((docs / f"{f}.md").read_text(encoding="utf-8")) > 800, f
