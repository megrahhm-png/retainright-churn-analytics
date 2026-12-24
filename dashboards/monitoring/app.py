"""RetainRight monitoring dashboard: drift, performance and fairness per batch (Evidently, Fairlearn, PSI rules).

Reads the aggregate output of ``python -m src.monitoring.run_monitoring``; it holds no customer rows and no model.
Run locally:  streamlit run dashboards/monitoring/app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

ASSETS = Path(__file__).parent / "assets"
YELLOW, BLACK, GREY, GOOD, BAD = "#FEF323", "#111111", "#8A8A8A", "#1B7F3B", "#B3261E"
ATTR = {"hh_age_band": "Age band", "income_band": "Income group", "CreditRating": "Credit rating", "area_type": "Area type"}

st.set_page_config(page_title="RetainRight Monitoring", layout="wide")
st.markdown(f"""<style>
 [data-testid="stSidebar"] {{ background:{BLACK}; }} [data-testid="stSidebar"] * {{ color:#FFF !important; }}
 .band {{ background:{YELLOW}; color:{BLACK}; padding:10px 16px; border-radius:6px; font-weight:700; margin-bottom:12px; }}
 .card {{ border:1px solid #DDD; border-left:6px solid {YELLOW}; border-radius:6px; padding:10px 14px; background:#FFF;
          min-height:112px; }}
 .card h4 {{ margin:0; font-size:.9rem; color:#555; }} .card .v {{ font-size:1.5rem; font-weight:700; color:{BLACK}; }}
 .card .s {{ font-size:.85rem; color:#555; }}
</style>""", unsafe_allow_html=True)


@st.cache_data
def load(name: str):
    return json.loads((ASSETS / name).read_text())


M = load("monitoring.json")
B = M["batches"]
REAL = [b for b in B if not b["simulated"]]
SIM = next(b for b in B if b["simulated"])


def card(col, title, value, sub, ok=None):
    color = BLACK if ok is None else (GOOD if ok else BAD)
    col.markdown(f"<div class='card'><h4>{title}</h4><div class='v' style='color:{color}'>{value}</div>"
                 f"<div class='s'>{sub}</div></div>", unsafe_allow_html=True)


def style(fig, title, h=340, **kw):
    fig.update_layout(title=title, height=h, margin=dict(l=10, r=10, t=50, b=10), plot_bgcolor="#FFF",
                      paper_bgcolor="#FFF", font=dict(color=BLACK, size=13), legend=dict(orientation="h", y=-0.2), **kw)
    fig.update_yaxes(gridcolor="#EEE")
    return fig


def note():
    st.caption("Batches are replayed Cell2Cell customers that the model did not train on, not live traffic. H1-H4: "
               "unlabelled holdout (20,000). T1-T2: labelled test split (10,210). S1: simulated stress test.")


def page_status():
    st.markdown("<div class='band'>RetainRight monitoring: is the model still safe to use?</div>", unsafe_allow_html=True)
    drift = max(max(b["score_psi"], *b["feature_psi"].values()) for b in REAL)
    perf = [b["performance"]["roc_auc"] for b in REAL if "performance" in b]
    esc = sum(a["level"] == "escalate" for b in REAL for a in b["alerts"])
    c = st.columns(4)
    card(c[0], "Data and score drift", "Stable" if drift <= 0.2 else "Alert", f"highest PSI {drift:.3f}, limit 0.20", drift <= 0.2)
    card(c[1], "Ranking quality (AUC)", f"{min(perf):.3f} to {max(perf):.3f}",
         f"reference {M['reference']['roc_auc']:.3f}, alert below {M['reference']['roc_auc'] - 0.03:.3f}", True)
    card(c[2], "Fairness", f"{esc} escalations", "ratio below 0.80 twice in a row", esc == 0)
    card(c[3], "Automatic retraining", "Triggered" if M["retraining_triggered"] else "Not triggered",
         "needs a drift or accuracy alert")
    st.error("Decision shown to the Committee: do not act on scores yet. The inputs are stable and the ranking holds, "
             "but credit rating stays below the 0.80 fairness gate in every batch. Drift checks alone would have "
             "reported a healthy model.")
    note()
    st.subheader("Alert log")
    rows = [{"Batch": b["batch"], "Source": b["source"], "Level": a["level"], "Type": a["type"].replace("_", " "),
             "Detail": a["detail"].replace("hh_age_band", "Age band").replace("income_band", "Income group")
             .replace("CreditRating", "Credit rating").replace("area_type", "Area type")}
            for b in B for a in b["alerts"]]
    pick = st.multiselect("Show levels", ["escalate", "alert", "warning"], ["escalate", "alert", "warning"])
    st.dataframe(pd.DataFrame([r for r in rows if r["Level"] in pick]), hide_index=True, width="stretch")
    st.caption(f"Job run {M['generated_utc']} on model v{M['model_version']}, call cut-off {M['threshold']:.3f}.")


def page_drift():
    st.markdown("<div class='band'>Data drift and prediction drift</div>", unsafe_allow_html=True)
    st.write("PSI compares today's customers with the validation customers. Below 0.10 is stable; above 0.20 raises an alert.")
    sim = st.toggle("Include the simulated stress test (S1)", value=False)
    use = B if sim else REAL
    fig = go.Figure(go.Bar(x=[b["batch"] for b in use], y=[b["score_psi"] for b in use], marker_line_color=BLACK,
                           marker_line_width=.8, marker_color=[BAD if b["score_psi"] > .2 else YELLOW for b in use],
                           text=[f"{b['score_psi']:.3f}" for b in use], textposition="outside"))
    fig.add_hline(y=0.2, line_dash="dash", line_color=BAD, annotation_text="Alert 0.20")
    left, right = st.columns(2)
    left.plotly_chart(style(fig, "Prediction drift: PSI of the churn score",
                            yaxis_range=[0, 2.6 if sim else 0.25]), width="stretch")
    fig = go.Figure(go.Bar(x=[b["batch"] for b in use], y=[b["flag_rate"] for b in use], marker_color=BLACK,
                           text=[f"{b['flag_rate']:.1%}" for b in use], textposition="outside"))
    fig.add_hrect(y0=.15, y1=.25, fillcolor=YELLOW, opacity=.35, line_width=0, layer="below")
    right.plotly_chart(style(fig, "Share flagged (allowed band 15% to 25%)",
                             yaxis=dict(tickformat=".0%", range=[0, 0.85 if sim else 0.3])), width="stretch")
    d = pd.DataFrame({b["batch"]: b["feature_psi"] for b in use})
    st.markdown("**PSI of the ten most important inputs**")
    st.dataframe(d.style.format("{:.3f}").map(lambda v: "background-color:#F6C6C2" if v > .2 else ""), width="stretch")
    if sim:
        st.warning("S1 is simulated: phones 240 days older, minutes down 40%, dropped calls doubled. It proves that "
                   "the alarms fire. It is not something that happened.")
    note()


def page_performance():
    st.markdown("<div class='band'>Model performance once outcomes are known</div>", unsafe_allow_html=True)
    st.write("Churn is only known 31 to 60 days after scoring, so accuracy always arrives later than drift. The "
             "holdout has no outcomes, so only the two labelled batches can be measured.")
    lab = [b for b in REAL if "performance" in b]
    fig = go.Figure()
    for m, n, col in [("roc_auc", "AUC", YELLOW), ("precision", "Precision", BLACK), ("recall", "Recall", GREY)]:
        fig.add_bar(x=[b["batch"] for b in lab], y=[b["performance"][m] for b in lab], name=n, marker_color=col,
                    marker_line_color=BLACK, marker_line_width=.8, text=[f"{b['performance'][m]:.3f}" for b in lab],
                    textposition="outside")
    fig.add_hline(y=M["reference"]["roc_auc"] - .03, line_dash="dash", line_color=BAD, annotation_text="AUC alert line")
    st.plotly_chart(style(fig, "AUC, precision and recall by labelled batch", yaxis_range=[0, .8]), width="stretch")
    R = load("retraining.json")
    st.subheader("Latest retraining run")
    t = pd.DataFrame(R["performance"]).loc[["roc_auc", "top_decile_lift", "precision", "recall"]]
    t.index = ["AUC", "Top-10% lift", "Precision", "Recall"]
    t.columns = ["Champion v" + R["champion_version"], f"Challenger ({R['train_rows']:,} training rows)"]
    left, right = st.columns(2)
    left.dataframe(t.style.format("{:.3f}"), width="stretch")
    right.markdown("\n".join(f"- {'Pass' if v else 'Fail'}: {k.replace('_', ' ')}" for k, v in R["checks"].items())
                   + f"\n\n**Recommendation: {R['recommendation']}.** Promotion always needs Committee approval.")
    st.caption(f"Trigger: {R['trigger']}. Both models scored on the same {R['evaluation_rows']:,} customers.")
    note()


def page_fairness():
    st.markdown("<div class='band'>Continuous fairness monitoring</div>", unsafe_allow_html=True)
    st.write("Each line is the worst-served group divided by the best-served group. Below 0.80 is a warning; twice in a "
             "row goes to the AI Ethics and Data Privacy Committee.")
    colors = {"hh_age_band": GREY, "income_band": "#C9B800", "CreditRating": BAD, "area_type": BLACK}
    dash = {"hh_age_band": "dot", "income_band": "solid", "CreditRating": "solid", "area_type": "dash"}
    left, right = st.columns(2)
    for col, metric, title in [(left, "selection_ratio", "Selection ratio (demographic parity)"),
                               (right, "recall_ratio", "Recall ratio (equal opportunity)")]:
        fig = go.Figure()
        for a, n in ATTR.items():
            pts = [(b["batch"], b["fairness"][a][metric]) for b in REAL if metric in b["fairness"][a]]
            fig.add_scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], name=n, mode="lines+markers",
                            line=dict(color=colors[a], width=3, dash=dash[a]))
        fig.add_hline(y=.8, line_dash="dash", line_color=BAD, annotation_text="Gate 0.80",
                      annotation_position="bottom left")
        col.plotly_chart(style(fig, title, yaxis_range=[0, 1.05]), width="stretch")
    st.subheader("All 20,000 holdout customers together")
    pooled = M["holdout_pooled"]["fairness"]
    a = st.selectbox("Group", list(ATTR), index=2, format_func=ATTR.get)
    g = pooled[a]
    fig = go.Figure(go.Bar(x=[f"{k}<br>n={g['group_sizes'][k]:,}" for k in g["selection_by_group"]],
                           y=list(g["selection_by_group"].values()), marker_color=YELLOW, marker_line_color=BLACK,
                           marker_line_width=.8, text=[f"{v:.1%}" for v in g["selection_by_group"].values()],
                           textposition="outside"))
    fig.add_hline(y=.8 * max(g["selection_by_group"].values()), line_dash="dash", line_color=BAD,
                  annotation_text="80% of best-served group", annotation_position="bottom left",
                  annotation_bgcolor="white")
    st.plotly_chart(style(fig, f"Share offered a retention call by {ATTR[a].lower()} (ratio {g['selection_ratio']:.2f})",
                          yaxis=dict(tickformat=".0%", range=[0, .3])), width="stretch")
    st.caption("Groups under 50 customers are hidden. Batches of about 5,000 are noisy for small groups; the pooled "
               "view is steadier. Protected attributes are joined for this audit only and never reach the model.")
    note()


def page_evidently():
    st.markdown("<div class='band'>Evidently AI reports</div>", unsafe_allow_html=True)
    which = st.radio("Report", ["H4", "S1"], horizontal=True,
                     format_func={"H4": "H4: latest unlabelled batch", "S1": "S1: simulated stress test"}.get)
    f = ASSETS / f"evidently_{which}.html"
    st.download_button("Download this report (HTML)", f.read_bytes(), f.name, "text/html")
    components.html(f.read_text(encoding="utf-8"), height=1400, scrolling=True)


pages = [st.Page(page_status, title="1. Status and alerts", url_path="status", default=True),
         st.Page(page_drift, title="2. Drift", url_path="drift"),
         st.Page(page_performance, title="3. Performance and retraining", url_path="performance"),
         st.Page(page_fairness, title="4. Fairness", url_path="fairness"),
         st.Page(page_evidently, title="5. Evidently reports", url_path="evidently")]
with st.sidebar:
    st.markdown("## RetainRight monitoring")
    st.markdown("BAN6800 Data Analytics Capstone  \nHassan Mwalimu Mbega")
nav = st.navigation(pages)
with st.sidebar:
    st.markdown("---")
    st.markdown("[Main dashboard](https://retainright-churn.streamlit.app)")
    st.markdown("[Monitoring plan and code](https://github.com/megrahhm-png/retainright-churn-analytics)")
nav.run()
