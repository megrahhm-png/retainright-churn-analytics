"""RetainRight stakeholder dashboard (Module 5).

Audience: Chief Customer Officer, marketing/CRM and retention managers, and the AI Ethics and Data Privacy
Committee (Module 1, Table 2). Every score shown on the What-If and Customer pages comes from the Module 4
FastAPI /predict endpoint: in-process by default, or a remote deployment when RR_API_URL is set.

Run locally:  streamlit run dashboards/streamlit/app.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("RR_MODEL_PATH", str(ROOT / "models/retainright_churn_model.joblib"))
os.environ.setdefault("RR_AUDIT_LOG", str(ROOT / "logs/dashboard_audit.jsonl"))
os.environ.setdefault("RR_EXPLANATION_DB", str(ROOT / "logs/dashboard_explanations.db"))
os.environ.setdefault("RR_ACCESS_POLICY", str(ROOT / "configs/access_policy.yaml"))
ASSETS = Path(__file__).parent / "assets"

YELLOW, BLACK, GREY, LIGHT = "#FEF323", "#111111", "#8A8A8A", "#F2F2F2"
GOOD, BAD = "#1B7F3B", "#B3261E"
STRATEGY_COLORS = {"Current rule: highest monthly bill": GREY, "Model: highest churn risk": BLACK,
                   "Model: highest expected revenue at risk": "#C9B800", "Random selection": "#C8C8C8"}

st.set_page_config(page_title="RetainRight Churn Dashboard", layout="wide", initial_sidebar_state="expanded")
st.markdown(f"""
<style>
  [data-testid="stSidebar"] {{ background: {BLACK}; }}
  [data-testid="stSidebar"] * {{ color: #FFFFFF !important; }}
  .rr-band {{ background:{YELLOW}; color:{BLACK}; padding:10px 16px; border-radius:6px; font-weight:700;
             margin-bottom:12px; }}
  .rr-card {{ border:1px solid #DDD; border-left:6px solid {YELLOW}; border-radius:6px; padding:10px 14px;
             background:#FFF; height:100%; }}
  .rr-card h4 {{ margin:0 0 4px 0; font-size:0.9rem; color:#555; font-weight:600; }}
  .rr-card .v {{ font-size:1.7rem; font-weight:700; color:{BLACK}; }}
  .rr-card .s {{ font-size:0.85rem; color:#555; }}
  .met {{ color:{GOOD}; font-weight:700; }} .notmet {{ color:{BAD}; font-weight:700; }}
</style>""", unsafe_allow_html=True)

# Plain-language names for model features (business vocabulary, Module 5 audience)
PLAIN = {
    "Handset age (days)": "Phone is old (days since last upgrade)",
    "Change in minutes vs prior period": "Usage is falling vs last period",
    "Tenure band 11-16": "In months 11-16 (contract-renewal window)",
    "Tenure band 0-10": "New customer (under 11 months)",
    "Tenure band 17-24": "Customer for 17-24 months",
    "Tenure band 25-36": "Customer for 25-36 months",
    "Tenure band 37+": "Customer for 3+ years",
    "Dropped/blocked per 100 min": "Dropped or blocked calls (network quality)",
    "Lines on account": "Number of lines on the account",
    "Revenue per minute": "Price paid per minute used",
    "Recurring plan charge": "Monthly plan charge",
    "Months in service": "How long they have been a customer",
    "Handset price x handset age": "Price and age of the phone combined",
    "Share of calls at peak": "Share of calls made at peak times",
    "Recurring charge share of bill": "Plan charge as share of the bill",
    "Change in revenue vs prior period": "Bill is changing vs last period",
    "Handset age relative to tenure": "Phone age relative to customer age",
    "Monthly minutes": "Minutes used per month",
    "In months 11-16 (contract window)": "In the contract-renewal window",
    "Share of minutes in overage": "Paying for minutes over the plan",
    "Refurbished handset": "Has a refurbished phone",
    "Minutes falling sharply": "Usage falling sharply",
    "Handsets per year of tenure": "Changes phones often",
    "Web-capable handset": "Phone can use mobile web",
    "Care calls per 100 min": "Calls to customer care",
    "Inbound calls": "Calls received",
    "Minutes per active line": "Minutes per line",
    "Monthly revenue": "Monthly bill",
}


def plain(name: str) -> str:
    return PLAIN.get(name, name)


@st.cache_data
def asset(name: str):
    return json.loads((ASSETS / name).read_text())


@st.cache_resource
def api_client():
    """Module 4 FastAPI app, called through its real HTTP interface."""
    url = os.environ.get("RR_API_URL")
    if url:
        import httpx
        return httpx.Client(base_url=url, timeout=30), url
    from fastapi.testclient import TestClient

    from src.api.app import app
    return TestClient(app), "in-process FastAPI app (src/api/app.py)"


def predict(fields: dict) -> dict:
    client, _ = api_client()
    r = client.post("/predict", json={k: v for k, v in fields.items() if v is not None})
    r.raise_for_status()
    return r.json()


@st.cache_resource
def explainer():
    from src.api.app import load_bundle
    return load_bundle()


def contributions(fields: dict, k: int = 8) -> pd.DataFrame:
    """SHAP contributions (log-odds) for one customer, using the same pipeline as the API."""
    from src.api.app import Customer, to_frame
    from src.models.features import label
    b = explainer()
    X = to_frame([Customer(**{f: v for f, v in fields.items() if v is not None})])
    sv, _ = b["explainer"].shap_values(X)
    d = pd.DataFrame({"feature": [label(n) for n in b["explainer"].names], "shap": sv[0]})
    d = d.groupby("feature", as_index=False)["shap"].sum()
    d = d.reindex(d["shap"].abs().sort_values(ascending=False).index).head(k)
    d["plain"] = d["feature"].map(plain)
    return d


def card(col, title: str, value: str, sub: str = "", status: bool | None = None):
    badge = "" if status is None else ("<span class='met'>Met</span>" if status
                                       else "<span class='notmet'>Not met</span>")
    col.markdown(f"<div class='rr-card'><h4>{title}</h4><div class='v'>{value}</div>"
                 f"<div class='s'>{sub} {badge}</div></div>", unsafe_allow_html=True)


def base_layout(fig, h=360, **kw):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="#FFFFFF",
                      paper_bgcolor="#FFFFFF", font=dict(color=BLACK, size=13), **kw)
    fig.update_xaxes(gridcolor="#EEE", zeroline=False)
    fig.update_yaxes(gridcolor="#EEE", zeroline=False)
    return fig


def gauge(p: float, thr: float, title: str):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=round(100 * p, 1), number={"suffix": "%", "font": {"size": 36}},
        title={"text": title, "font": {"size": 14}},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": BLACK},
               "steps": [{"range": [0, 50 * thr], "color": "#EDEDED"},
                         {"range": [50 * thr, 100 * thr], "color": "#FBF7B0"},
                         {"range": [100 * thr, 100], "color": YELLOW}],
               "threshold": {"line": {"color": BAD, "width": 3}, "value": 100 * thr}}))
    return base_layout(fig, h=230)


K = asset("kpis.json")
THR = K["threshold"]

# ----------------------------------------------------------------------------------------------------------
def page_overview():
    st.markdown("<div class='rr-band'>RetainRight: who is likely to leave, why, and who to call first</div>",
                unsafe_allow_html=True)
    st.write("Business problem (Module 1): about 29% of customers in the labelled Cell2Cell file left, and the "
             "retention team can call only about 1 in 5 customers a month. Today it calls the customers with the "
             "highest bills. RetainRight ranks customers by churn risk and explains each score so the team can "
             "call the right people with the right offer.")
    p = K["performance"]
    c = st.columns(4)
    card(c[0], "Customers scored (test set)", f"{K['test_customers']:,}", f"{K['test_churn_rate']:.1%} actually left")
    card(c[1], "Flagged for a call (20% budget)", f"{K['flagged']:,}", f"{K['flag_rate']:.1%} of customers")
    card(c[2], "Of those flagged, share who left", f"{p['precision']:.0%}",
         f"vs {K['test_churn_rate']:.0%} if chosen at random")
    card(c[3], "Leavers caught by the call list", f"{p['recall']:.0%}",
         f"{K['flagged_churners']:,} of {K['churners']:,}")
    st.subheader("Progress against the Module 1 goals")
    camp = pd.DataFrame(asset("campaign.json"))
    at20 = camp[camp["budget_share"] == 0.2].set_index("rule")
    rule = at20.loc["Current rule: highest monthly bill", "churn_revenue_reached"]
    ev = at20.loc["Model: highest expected revenue at risk", "churn_revenue_reached"]
    c = st.columns(5)
    card(c[0], "Ranking quality (ROC-AUC)", f"{p['roc_auc']:.3f}", "target 0.70", p["roc_auc"] >= 0.70)
    card(c[1], "Top-10% lift", f"{p['top_decile_lift']:.2f}x", "target 2.0x", p["top_decile_lift"] >= 2.0)
    card(c[2], "Revenue at risk reached vs today", f"{ev / rule - 1:+.0%}", "target +15%", ev / rule - 1 >= 0.15)
    card(c[3], "Fairness gate (4 groups)", "1 of 4", "released model, no adjustment", False)
    cov = K["reason_code_coverage"]
    card(c[4], "Flags with 3 reasons", f"{cov['with_3_codes'] / cov['flagged']:.0%}", "target 100%",
         cov["with_3_codes"] == cov["flagged"])
    st.caption("Lift = how many times more leavers are found in the riskiest 10% than in a random 10%.")

    d = pd.DataFrame(asset("lift_and_distribution.json")["deciles"])
    left, right = st.columns(2)
    fig = go.Figure(go.Bar(x=[f"{i}" for i in d["decile"]], y=d["churn_rate"],
                           marker_color=[YELLOW if i <= 2 else "#D9D9D9" for i in d["decile"]],
                           marker_line_color=BLACK, marker_line_width=0.6,
                           text=[f"{v:.0%}" for v in d["churn_rate"]], textposition="outside"))
    fig.add_hline(y=K["test_churn_rate"], line_dash="dash", line_color=BLACK,
                  annotation_text=f"Average {K['test_churn_rate']:.0%}", annotation_position="top right")
    base_layout(fig, title="Share who left, by risk group (1 = riskiest 10%)",
                yaxis=dict(tickformat=".0%", range=[0, 0.65], title="Share who actually left"),
                xaxis=dict(title="Risk group (tenths of customers, ranked by score)", type="category"))
    left.plotly_chart(fig, width="stretch")
    t = camp[camp["budget_share"] == 0.2]
    fig = go.Figure(go.Bar(y=t["rule"], x=t["churners_reached"], orientation="h",
                           marker_color=[STRATEGY_COLORS[r] for r in t["rule"]],
                           marker_line_color=BLACK, marker_line_width=0.6,
                           text=t["churners_reached"], textposition="outside"))
    base_layout(fig, title="Leavers reached with the same 2,042 calls (exactly 20% of customers)",
                xaxis=dict(title="Customers who went on to leave", range=[0, 1150]), yaxis=dict(autorange="reversed"))
    right.plotly_chart(fig, width="stretch")
    st.info("Reading this: the model does not predict perfectly. About half of the people it flags would have "
            "stayed, and it misses about two in three leavers at this budget. It is still much better than "
            "calling at random or by bill size, which is what the business does today.")


# ----------------------------------------------------------------------------------------------------------
def page_campaign():
    st.markdown("<div class='rr-band'>Campaign planner: what each targeting rule reaches at your budget</div>",
                unsafe_allow_html=True)
    camp = pd.DataFrame(asset("campaign.json"))
    c1, c2, c3, c4 = st.columns(4)
    share = c1.select_slider("Monthly call budget (share of customers)", options=sorted(camp["budget_share"].unique()),
                             value=0.2, format_func=lambda v: f"{v:.0%}")
    save = c2.slider("Share of reached leavers who stay after the offer", 0.05, 0.6, 0.25, 0.05,
                     help="Scenario assumption: no real offer-response data exists (Module 1 constraint).")
    months = c3.slider("Months of revenue kept per saved customer", 3, 24, 12, 1)
    cost = c4.slider("Cost per call and offer (USD)", 0, 50, 15, 5)
    t = camp[camp["budget_share"] == share].copy()
    t["value_kept"] = t["churn_revenue_reached"] * save * months
    t["campaign_cost"] = t["contacts"] * cost
    t["net_value"] = t["value_kept"] - t["campaign_cost"]
    rule = t.set_index("rule").loc["Current rule: highest monthly bill"]
    left, r = st.columns(2)
    fig = go.Figure(go.Bar(y=t["rule"], x=t["churners_reached"], orientation="h",
                           marker_color=[STRATEGY_COLORS[x] for x in t["rule"]], marker_line_color=BLACK,
                           marker_line_width=0.6, text=t["churners_reached"], textposition="outside"))
    base_layout(fig, title=f"Leavers reached ({int(t['contacts'].iloc[0]):,} calls)", yaxis=dict(autorange="reversed"),
                xaxis=dict(title="Customers who went on to leave", range=[0, t["churners_reached"].max() * 1.2]))
    left.plotly_chart(fig, width="stretch")
    fig = go.Figure(go.Bar(y=t["rule"], x=t["net_value"], orientation="h",
                           marker_color=[STRATEGY_COLORS[x] for x in t["rule"]], marker_line_color=BLACK,
                           marker_line_width=0.6, text=[f"${v:,.0f}" for v in t["net_value"]],
                           textposition="outside"))
    base_layout(fig, title="Estimated net value of the campaign (scenario)", yaxis=dict(autorange="reversed"),
                xaxis=dict(title="USD = revenue kept - campaign cost",
                           range=[min(0, t["net_value"].min() * 1.3), t["net_value"].max() * 1.3]))
    r.plotly_chart(fig, width="stretch")
    show = t[["rule", "churners_reached", "hit_rate", "churn_revenue_reached", "net_value"]].copy()
    show["vs current rule (revenue at risk reached)"] = (show["churn_revenue_reached"] /
                                                          rule["churn_revenue_reached"] - 1).map("{:+.1%}".format)
    show.columns = ["Targeting rule", "Leavers reached", "Share of calls that reach a leaver",
                    "Monthly revenue of leavers reached (USD)", "Net value (USD, scenario)",
                    "vs current rule (revenue at risk reached)"]
    st.dataframe(show.style.format({"Share of calls that reach a leaver": "{:.0%}",
                                    "Monthly revenue of leavers reached (USD)": "${:,.0f}",
                                    "Net value (USD, scenario)": "${:,.0f}"}), hide_index=True,
                 width="stretch")
    st.info("Pure risk ranking finds the most leavers but many are on smaller bills. Ranking by risk x bill "
            "(expected revenue at risk) reaches about 11% more leaver revenue than today's rule at a 20% budget, "
            "short of the 15% goal. The assumptions above change the dollar values, not the ranking of the rules.")
    offers = asset("offer_optimization.json")
    st.subheader("Reality check: the same optimizer at a real-world churn rate")
    st.write("The data file holds 29% leavers; a real carrier loses about 2% of customers a month (assumption A-02). The "
             "optimizer picks at most one offer per customer within the $50,000 budget and 2,042 calls, and skips anyone "
             "who opted out of marketing.")
    names = {"file_28.8pct": "29% (this data file)", "live_2pct": "2% (realistic month)"}
    t = pd.DataFrame([{"Churn rate": names[x["base_rate"]], "Offer acceptance scenario": x["scenario"].title(),
                       "Customers worth contacting": x["contacts"], "Offer spend (USD)": x["spend_usd"],
                       "Expected net value (USD)": x["expected_net_value_usd"]} for x in offers["runs"]])
    st.dataframe(t.style.format({"Customers worth contacting": "{:,}", "Offer spend (USD)": "${:,}",
                                 "Expected net value (USD)": "${:,}"}), hide_index=True, width="stretch")
    st.warning("At 2% churn the campaign is worth very little: about $2,400 for this customer group in the base scenario. "
               "Acceptance rates and offer costs are assumptions, so only a randomised pilot can settle the value.")
    st.caption("Measured on the 10,210 test customers the model never saw. Save rate, months and cost are "
               "assumptions applied equally to every rule.")


# ----------------------------------------------------------------------------------------------------------
def page_drivers():
    st.markdown("<div class='rr-band'>What drives churn risk across all customers</div>", unsafe_allow_html=True)
    st.write("Each bar shows how much a factor moves risk scores up or down on average (SHAP values). Longer bars "
             "matter more. These are associations the model learned, not proven causes.")
    dr = asset("drivers.json")
    d = pd.DataFrame(dr["shap"]).head(10).iloc[::-1]
    d["plain"] = d["label"].map(plain)
    fig = go.Figure(go.Bar(y=d["plain"], x=d["mean_abs_shap"], orientation="h", marker_color=YELLOW,
                           marker_line_color=BLACK, marker_line_width=0.8))
    base_layout(fig, h=430, title="Top 10 drivers of churn risk (average influence on the score)",
                xaxis_title="Average influence (mean |SHAP|, log-odds)")
    left, r = st.columns([3, 2])
    left.plotly_chart(fig, width="stretch")
    rc = pd.DataFrame(dr["most_common_reason_codes"], columns=["reason", "flags"])
    rc["Reason given to agents"] = rc["reason"].map(plain)
    rc["Share of flagged customers"] = rc["flags"] / K["flagged"]
    rc = rc.head(6).iloc[::-1]
    fig2 = go.Figure(go.Bar(y=rc["Reason given to agents"], x=rc["Share of flagged customers"], orientation="h",
                            marker_color=BLACK, text=[f"{v:.0%}" for v in rc["Share of flagged customers"]],
                            textposition="outside"))
    base_layout(fig2, h=300, title="Most common reasons on the call list",
                xaxis=dict(tickformat=".0%", range=[0, 0.7], title="Share of flagged customers"))
    r.plotly_chart(fig2, width="stretch")
    r.markdown("**What this means for the business**\n"
               "- Old phones are the biggest single signal: a handset-upgrade offer is the most common fix.\n"
               "- Falling usage is an early warning that a customer is drifting away.\n"
               "- Months 11-16 is the contract-renewal window: time offers before it.\n"
               "- Dropped and blocked calls point to network fixes, not discounts.")


# ----------------------------------------------------------------------------------------------------------
STORIES = {
    "Customer A": "Customer A is flagged (about 54%). Their usage fell by 260 minutes against the last period, they are "
                  "in month 12 (the contract-renewal window), they suffer about 53 dropped or blocked calls a month "
                  "and their phone is almost a year old. A network check plus a renewal or handset offer addresses "
                  "the reasons directly. (This customer did leave.)",
    "Customer B": "Customer B sits exactly at the call-list cut-off (38.5%). Month 13 puts them in the renewal window, "
                  "their bill is changing and they use a refurbished phone. This is a judgement call for the agent; a "
                  "light-touch check-in is reasonable. (This customer stayed, which shows the model also flags "
                  "people who would not leave.)",
    "Customer C": "Customer C is low risk (about 14%). They joined 10 months ago, so they are not yet in the renewal "
                  "window, their phone is under a year old and their usage is steady. No call is needed, so the "
                  "budget goes to customers who need it. (This customer stayed.)",
}


def page_customers():
    st.markdown("<div class='rr-band'>Sample predictions explained in plain language</div>", unsafe_allow_html=True)
    ex = asset("exemplars.json")
    who = st.radio("Choose a customer", ["Customer A", "Customer B", "Customer C"], horizontal=True)
    e = ex[who]
    res = predict(e["fields"])
    left, r = st.columns([1, 2])
    left.plotly_chart(gauge(res["churn_probability"], THR, "Chance of leaving in the next 1-2 months"),
                   width="stretch")
    left.markdown(f"**Decision support:** {'On the call list' if res['flag_for_retention'] else 'Not on the call list'} "
               f"(risk tier: {res['risk_tier']}).  \nCut-off for a call: {THR:.0%}.")
    left.markdown("**Top reasons given to the agent:**\n" + "\n".join(f"1. {plain(x)}" for x in res["reason_codes"]))
    d = contributions(e["fields"]).iloc[::-1]
    fig = go.Figure(go.Bar(y=d["plain"], x=d["shap"], orientation="h",
                           marker_color=[BLACK if v > 0 else "#BDBDBD" for v in d["shap"]]))
    base_layout(fig, h=380, title="What pushed this score up (black) or down (grey)",
                xaxis_title="Influence on this customer's score (SHAP, log-odds)")
    r.plotly_chart(fig, width="stretch")
    st.success(STORIES[who])
    st.caption("Profiles are three real test-set customers with no ID, location or demographic fields. "
               "Scores are returned by the Module 4 /predict endpoint.")


# ----------------------------------------------------------------------------------------------------------
def page_whatif():
    st.markdown("<div class='rr-band'>What-if analysis: how would the risk change if...?</div>", unsafe_allow_html=True)
    st.write("Start from a customer, change what the business can influence, and see the new score from the live "
             "model. Use this to compare offers, not to promise outcomes: the model shows association, not proof.")
    ex = asset("exemplars.json")
    who = st.selectbox("Start from", list(ex.keys()), index=0)
    f0 = dict(ex[who]["fields"])
    f = dict(f0)
    c1, c2, c3 = st.columns(3)
    f["CurrentEquipmentDays"] = c1.slider("Phone age (days since upgrade)", 0, 1500,
                                          int(f0["CurrentEquipmentDays"]), 30,
                                          help="Set to ~30 to simulate a handset upgrade offer")
    db0 = f0.get("DroppedBlockedCalls") or 0.0
    drop = c2.slider("Dropped/blocked calls per month", 0.0, max(60.0, db0 * 2), float(db0), 1.0,
                     help="Lower this to simulate a network fix")
    scale = drop / db0 if db0 else 0.0
    for k in ["DroppedCalls", "BlockedCalls"]:
        if f0.get(k) is not None:
            f[k] = f0[k] * scale if db0 else 0.0
    f["DroppedBlockedCalls"] = drop
    f["OverageMinutes"] = c3.slider("Minutes over plan per month", 0, 500, int(f0.get("OverageMinutes") or 0), 10,
                                    help="Set to 0 to simulate moving to a better-fitting plan")
    c4, c5, c6 = st.columns(3)
    f["CustomerCareCalls"] = c4.slider("Calls to customer care per month", 0.0, 30.0,
                                       float(f0.get("CustomerCareCalls") or 0), 1.0)
    f["PercChangeMinutes"] = c5.slider("Change in usage vs last period (minutes)", -1000, 1000,
                                       int(f0.get("PercChangeMinutes") or 0), 10)
    f["MonthsInService"] = c6.slider("Months as a customer", 6, 60, int(f0["MonthsInService"]), 1,
                                     help="Not something the business controls; shows the renewal-window effect")
    before, after = predict(f0), predict(f)
    left, m, r = st.columns(3)
    left.plotly_chart(gauge(before["churn_probability"], THR, "Before"), width="stretch")
    m.plotly_chart(gauge(after["churn_probability"], THR, "After your changes"), width="stretch")
    delta = after["churn_probability"] - before["churn_probability"]
    r.markdown(f"### {100 * delta:+.1f} percentage points")
    r.markdown(f"**Before:** {'call list' if before['flag_for_retention'] else 'no call'}  \n"
               f"**After:** {'call list' if after['flag_for_retention'] else 'no call'}")
    r.markdown("**Reasons after the change:**\n" + "\n".join(f"- {plain(x)}" for x in after["reason_codes"]))
    st.subheader("Offer comparison for this customer")
    offers = {"Handset upgrade": {"CurrentEquipmentDays": 30.0, "HandsetWebCapable": 1.0, "HandsetRefurbished": 0.0},
              "Network fix (halve dropped/blocked calls)": {k: (f0.get(k) or 0) * 0.5 for k in
                                                            ["DroppedCalls", "BlockedCalls", "DroppedBlockedCalls"]},
              "Plan right-sizing (no overage)": {"OverageMinutes": 0.0},
              "Resolve care issues": {"CustomerCareCalls": 0.0}}
    rows = []
    for name, ch in offers.items():
        p = predict({**f0, **ch})["churn_probability"]
        rows.append({"Offer": name, "Risk after offer": p, "Change": p - before["churn_probability"],
                     "Still on call list": "Yes" if p >= THR else "No"})
    o = pd.DataFrame(rows)
    st.dataframe(o.style.format({"Risk after offer": "{:.1%}", "Change": lambda v: f"{100 * v:+.1f} pts"}), hide_index=True,
                 width="stretch")
    cf = K["counterfactuals"]
    st.caption(f"Across 500 flagged test customers, one offer alone moved {cf['single_lever_share']:.0%} below the "
               f"cut-off (handset upgrade most often). Offers must follow the ethics-approved catalogue (Module 1 ER3).")


# ----------------------------------------------------------------------------------------------------------
def page_explain():
    st.markdown("<div class='rr-band'>Explainability: SHAP, LIME, counterfactuals and the audit record</div>",
                unsafe_allow_html=True)
    tabs = st.tabs(["All customers (SHAP)", "One customer (SHAP and LIME)", "What would change it", "Explanation store"])
    with tabs[0]:
        left, r = st.columns([3, 2])
        left.image(str(ASSETS / "shap_beeswarm.png"), caption="Each dot is one of 2,000 test customers. Right of zero "
                   "raises churn risk; red means a high value of that factor.")
        r.markdown("**How to read it**\n"
                   "- Old phones (red, right) raise risk; new phones lower it.\n"
                   "- A sharp fall in minutes (blue, right) raises risk.\n"
                   "- Months 11-16 raise risk: the contract-renewal window.\n"
                   "- More dropped or blocked calls per 100 minutes raise risk.\n\n"
                   "These are associations. They do not prove that a new phone will keep a customer.")
    ex = asset("exemplars.json")
    with tabs[1]:
        who = st.radio("Customer", ["Customer A", "Customer B", "Customer C"], horizontal=True, key="xai_who")
        L = asset("lime.json")[who]
        d = contributions(ex[who]["fields"]).iloc[::-1]
        left, r = st.columns(2)
        fig = go.Figure(go.Bar(y=d["plain"], x=d["shap"], orientation="h",
                               marker_color=[BLACK if v > 0 else "#BDBDBD" for v in d["shap"]]))
        left.plotly_chart(base_layout(fig, h=400, title="SHAP (computed live)", xaxis_title="Influence, log-odds"),
                          width="stretch")
        le = pd.DataFrame(L["lime"], columns=["rule", "weight"]).iloc[::-1]
        fig = go.Figure(go.Bar(y=le["rule"], x=le["weight"], orientation="h", marker_line_color=BLACK,
                               marker_line_width=0.6, marker_color=[YELLOW if v > 0 else "#E3E3E3" for v in le["weight"]]))
        r.plotly_chart(base_layout(fig, h=400, title="LIME (stored from the validation run)",
                                   xaxis_title="Influence, probability"), width="stretch")
        st.info(f"LIME fits a simple local model and explains only part of this score (local R-squared "
                f"{L['local_r2']:.2f}). It is a cross-check; the reasons given to agents always come from SHAP.")
    with tabs[2]:
        cf = K["counterfactuals"]
        c = st.columns(3)
        card(c[0], "Would leave the call list with some offer", f"{cf['flip_share']:.0%}", "of 500 flagged customers tested")
        card(c[1], "With one offer alone", f"{cf['single_lever_share']:.0%}", "most often a handset upgrade")
        card(c[2], "Not changeable by any offer", f"{1 - cf['flip_share']:.0%}", "needs a conversation, not a discount")
        st.write("Use page 5 (What-if analysis) to try changes on a sample customer.")
    with tabs[3]:
        st.write("Every score writes one record: ID, time, model version, score, cut-off, SHAP values, reasons and a "
                 "fingerprint of the inputs. Raw usage values are not kept. Records are hash-chained, so an edit is detected.")
        if st.button("Score Customer A and show the stored record", type="primary"):
            client, _ = api_client()
            res = predict(ex["Customer A"]["fields"])
            st.json(client.get(f"/explanations/{res['explanation_id']}").json())
            st.write("Chain check:", client.get("/audit/verify").json())
        st.caption("This demo store lives in the app's temporary disk and is cleared when the app restarts. A production "
                   "store needs a managed database (docs/EXPLANATION_STORE.md).")


# ----------------------------------------------------------------------------------------------------------
ATTR_NAMES = {"hh_age_band": "Age band", "income_band": "Income group", "CreditRating": "Credit rating",
              "area_type": "Area type"}
OPT_NAMES = {"champion": "No adjustment (model as trained)", "reweighing": "Reweighing during training",
             "threshold_optimizer_tpr": "Fairlearn equal-recall cut-offs", "threshold_optimizer_dp":
             "Fairlearn equal-selection cut-offs", "group_thresholds_20pct_budget":
             "Credit-rating cut-offs within the 20% budget (option, not activated)"}


def page_fairness():
    st.markdown("<div class='rr-band'>Ethical compliance: does the model treat customer groups fairly?</div>",
                unsafe_allow_html=True)
    st.write("The Module 1 Ethical AI Charter sets a gate: for every group, the share of customers offered help "
             "(selection rate) and the share of leavers caught (recall) must be at least 80% of the best-served "
             "group's. Demographics are never used to score customers; they are used only for this check.")
    F = asset("fairness.json")
    opt = st.radio("Show results for", ["champion", "group_thresholds_20pct_budget"],
                   format_func=lambda k: OPT_NAMES[k], horizontal=True)
    fair = F["options"][opt]["fairness"]
    cols = st.columns(4)
    for col, (a, n) in zip(cols, ATTR_NAMES.items(), strict=True):
        dp, rc = fair[a]["demographic_parity_ratio"], fair[a]["recall_ratio"]
        ok = dp >= 0.8 and rc >= 0.8
        shown = [f"{v:.3f}" if .795 <= v < .8 else f"{v:.2f}" for v in (dp, rc)]  # 0.798 must not read as 0.80
        card(col, n, " / ".join(shown), "selection / recall ratio, gate 0.80", ok)
    gkey = "champion" if opt == "champion" else "credit_group_thresholds"
    a = st.selectbox("Look inside a group", list(ATTR_NAMES), format_func=ATTR_NAMES.get, index=3)
    g = pd.DataFrame(F["groups"][gkey][a])
    g = g[g["customers"] >= 50]  # never show groups under 50 customers (privacy and stability)
    left, r = st.columns(2)
    for col, metric, title in [(left, "selection_rate", "Share offered a retention call"),
                               (r, "recall", "Share of leavers caught")]:
        fig = go.Figure()
        fig.add_bar(x=g["group"], y=g[metric], marker_color=YELLOW, marker_line_color=BLACK, marker_line_width=0.8,
                    text=[f"{v:.0%}" for v in g[metric]], textposition="inside", insidetextanchor="middle",
                    textfont=dict(color=BLACK, size=14), name=title)
        fig.add_scatter(x=g["group"], y=g["churn_rate"], mode="markers", marker=dict(color=BLACK, size=10,
                        symbol="diamond"), name="Actual churn rate")
        best = g[metric].max()
        fig.add_scatter(x=list(g["group"]), y=[0.8 * best] * len(g), mode="lines", line=dict(color=BAD, dash="dot"),
                        name="80% of best group (gate)")
        base_layout(fig, title=f"{title}: {ATTR_NAMES[a]}", yaxis=dict(tickformat=".0%", range=[0, 0.6]),
                    legend=dict(orientation="h", y=-0.2))
        col.plotly_chart(fig, width="stretch")
    st.caption("Axes start at zero so gaps are not exaggerated. Groups under 50 customers are hidden, as in the audit. Group sizes: "
               + ", ".join(f"{x} {n:,}" for x, n in zip(g["group"], g["customers"].astype(int), strict=True)) + ".")
    st.subheader("Bias mitigation options tested (Module 4, revised in v0.5.0)")
    rows = []
    for k, v in F["options"].items():
        p = v["performance"]
        rows.append({"Option": OPT_NAMES[k], "Customers called": p["flag_rate"], "Leavers caught": p["recall"],
                     "Calls reaching a leaver": p["precision"],
                     "Groups passing": sum(int(x["demographic_parity_ratio"] >= 0.8 and x["recall_ratio"] >= 0.8)
                                           for x in v["fairness"].values()),
                     "Within 20% budget": "Yes" if p["flag_rate"] <= 0.21 else "No",
                     "Needs protected data": "Yes" if v["needs_attribute_at_scoring"] else "No"})
    st.dataframe(pd.DataFrame(rows).style.format({"Customers called": "{:.0%}", "Leavers caught": "{:.0%}",
                                                  "Calls reaching a leaver": "{:.0%}",
                                                  "Groups passing": "{} of 4"}), hide_index=True,
                 width="stretch")
    st.warning("Status: NOT fully compliant. The released model passes 1 of 4 groups (income). Credit-rating "
               "cut-offs would lift this to 3 of 4, but they would use credit rating to decide who gets an offer, "
               "which the Module 1 Charter rules out. They stay switched off unless the Committee grants a written "
               "exception after legal review. Rural customers are "
               "offered calls more often than suburban ones (27% vs 19%). This favours a group that also churns "
               "more, and the call is a benefit, but it still breaches the gate. Until the Committee decides, scores may "
               "run only in shadow mode: produced and monitored, not acted on.")
    pc = K["proxy_check"]
    st.caption("Proxy check: demographics explain at most "
               f"{max(v['eta_squared'] for v in pc.values()):.1%} of the variation in risk scores (eta-squared), "
               "so the model is not quietly reconstructing them.")


# ----------------------------------------------------------------------------------------------------------
def page_limits():
    st.markdown("<div class='rr-band'>Model limitations and transparency statement</div>", unsafe_allow_html=True)
    left, r = st.columns(2)
    left.markdown("""
**What the model can do**
- Rank customers by their chance of leaving in the next 1-2 months, about 1.9x better than random in the top 10%.
- Give every flagged customer three plain-language reasons.
- Show which offer (handset, network, plan) is linked to the biggest drop in risk.
- Run the same way every month from a tagged, reproducible version.
""")
    r.markdown("""
**What the model cannot do**
- Predict with certainty: about half of flagged customers would have stayed, and most leavers are missed at a 20% budget.
- Prove cause and effect: an upgrade linked to lower risk is not guaranteed to keep a customer.
- Reflect today's market: the data is from a U.S. carrier in the early 2000s, before smartphones.
- Decide anything on its own: agents review every flag and can override it.
""")
    lc = asset("learning_curve.json")["learning_curve"]
    d = pd.DataFrame(list(lc.values()) if isinstance(lc, dict) else lc)
    xcol = "rows"
    fig = go.Figure()
    for col, name, color in [(c, n, k) for c, n, k in [("validation_auc", "Unseen customers", BLACK),
                                                       ("train_auc", "Training customers", GREY)] if c in d]:
        fig.add_scatter(x=d[xcol], y=d[col], mode="lines+markers", name=name, line=dict(color=color, width=3))
    fig.add_hline(y=0.70, line_dash="dash", line_color=BAD, annotation_text="Module 1 target 0.70")
    base_layout(fig, h=320, title="More data helps only a little: ranking quality vs training size",
                xaxis_title="Customers used for training", yaxis=dict(title="ROC-AUC", range=[0.5, 1.0]),
                legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, width="stretch")
    st.markdown("""
**Transparency statement.** RetainRight is a decision-support tool for the retention team. It estimates churn
risk from account and usage behaviour only. It never uses age, income, credit rating or location to score anyone
(one minor input counts past adjustments to a credit rating; it changed 6 of 10,210 call decisions and will be removed),
and it never decides prices or denies service. Its accuracy (ROC-AUC 0.672, top-10% lift 1.87) is below the
Module 1 targets. It passes the fairness gate on income only; age, credit rating and
area type fail, so it is cleared for a shadow period and not for live offers. Every flag carries reasons, agents can
override it with a logged reason, and every score is kept in an explanation store without customer details. The model card, fairness report and code are
public in the GitHub repository (tag v1.0.0-final).
""")


# ----------------------------------------------------------------------------------------------------------
pages = [st.Page(page_overview, title="1. Overview and goals", url_path="overview", default=True),
         st.Page(page_campaign, title="2. Campaign planner", url_path="campaign"),
         st.Page(page_drivers, title="3. What drives risk", url_path="drivers"),
         st.Page(page_customers, title="4. Sample customers", url_path="customers"),
         st.Page(page_whatif, title="5. What-if analysis", url_path="what-if"),
         st.Page(page_explain, title="6. Explainability", url_path="explainability"),
         st.Page(page_fairness, title="7. Ethical compliance", url_path="fairness"),
         st.Page(page_limits, title="8. Limits and transparency", url_path="limits")]
with st.sidebar:
    st.markdown("## RetainRight")
    st.markdown("Customer churn early-warning  \nBAN6800 Data Analytics Capstone  \nHassan Mwalimu Mbega")
nav = st.navigation(pages)
with st.sidebar:
    st.markdown("---")
    st.markdown(f"Model v{K['version']} ({K['champion']}), call cut-off {THR:.0%}")
    st.markdown("Scores served by the Module 4 FastAPI /predict endpoint")
    st.markdown("[Monitoring dashboard](https://retainright-monitoring.streamlit.app)")
    st.markdown("[Code and model card on GitHub](https://github.com/megrahhm-png/retainright-churn-analytics)")
nav.run()
