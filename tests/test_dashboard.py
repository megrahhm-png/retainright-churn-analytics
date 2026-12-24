"""Module 5 dashboard tests: data minimisation of the published assets and every page renders without errors.

Uses only the committed model artifact and the aggregate assets in dashboards/streamlit/assets (no customer data).
"""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "dashboards/streamlit/assets"
APP = ROOT / "dashboards/streamlit/app.py"
PROTECTED = {"customer_key", "CustomerID", "hh_age_band", "income_band", "CreditRating", "area_type",
             "ServiceArea", "service_metro", "AgeHH1", "IncomeGroup"}


def _keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _keys(v)


def test_exemplars_carry_no_identifier_or_protected_field():
    ex = json.loads((ASSETS / "exemplars.json").read_text())
    assert len(ex) == 4
    for profile in ex.values():
        assert not PROTECTED & set(profile["fields"])


def test_assets_contain_no_customer_keys():
    for f in ASSETS.glob("*.json"):
        text = f.read_text()
        assert "customer_key" not in text, f.name
        keys = set(_keys(json.loads(text)))
        assert not {"customer_key", "CustomerID"} & keys, f.name


def test_fairness_groups_respect_minimum_size():
    fair = json.loads((ASSETS / "fairness.json").read_text())
    for option in fair["groups"].values():
        for rows in option.values():
            assert all(r["customers"] >= 50 for r in rows)


@pytest.mark.parametrize("page", ["page_overview", "page_campaign", "page_drivers", "page_customers",
                                  "page_whatif", "page_explain", "page_fairness", "page_limits"])
def test_every_page_renders(page, tmp_path, monkeypatch):
    if not (ROOT / "models/retainright_churn_model.joblib").exists():
        pytest.skip("model artifact not present")
    st_testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("RR_AUDIT_LOG", str(tmp_path / "audit.jsonl"))
    monkeypatch.setenv("RR_EXPLANATION_DB", str(tmp_path / "x.db"))
    script = (f"import runpy, streamlit as st\n"
              f"st.navigation = lambda pages, **k: type('N', (), {{'run': lambda self: None}})()\n"
              f"g = runpy.run_path({str(APP)!r})\n"
              f"g[{page!r}]()\n")
    at = st_testing.AppTest.from_string(script, default_timeout=180).run()
    assert not at.exception, [e.message for e in at.exception]


@pytest.mark.parametrize("page", ["page_status", "page_drift", "page_performance", "page_fairness", "page_evidently"])
def test_every_monitoring_page_renders(page):
    st_testing = pytest.importorskip("streamlit.testing.v1")
    app = ROOT / "dashboards/monitoring/app.py"
    script = (f"import runpy, streamlit as st\n"
              f"st.navigation = lambda pages, **k: type('N', (), {{'run': lambda self: None}})()\n"
              f"g = runpy.run_path({str(app)!r})\n"
              f"g[{page!r}]()\n")
    at = st_testing.AppTest.from_string(script, default_timeout=60).run()
    assert not at.exception, [e.message for e in at.exception]
