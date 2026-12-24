# RetainRight dashboards

| Dashboard | URL | Code |
|---|---|---|
| Decision and explainability | https://retainright-churn.streamlit.app (page Explainability for SHAP and LIME) | `dashboards/streamlit/` |
| Monitoring | https://retainright-monitoring.streamlit.app | `dashboards/monitoring/` |

## Decision dashboard pages
1. Overview and goals: Module 1 KPIs against results, risk by decile.
2. Campaign planner: leavers and revenue reached by call-list rule and budget (5% to 30%).
3. What drives risk: global SHAP drivers in plain language and the most common reason codes.
4. Sample customers: three real, anonymous test-set customers scored live through the Module 4 `/predict` endpoint.
5. What-if analysis: change phone age, dropped calls, overage, care calls, usage and tenure and re-score.
6. Explainability: SHAP summary, live SHAP and LIME for one customer, counterfactuals and the explanation store.
7. Ethical compliance: fairness gate (selection and recall ratios) for four groupings and five mitigation options.
8. Limits and transparency: what the model can and cannot do, and the transparency statement.

## How scores are produced
The dashboard imports the Module 4 FastAPI app (`src/api/app.py`) and calls it in-process with FastAPI's `TestClient`,
so dashboard and API share one code path. Set `RR_API_URL` to call a remote deployment of the API instead.

## Run locally
```bash
pip install -r dashboards/streamlit/requirements.txt
python -m src.dashboard_assets          # rebuild aggregate JSON assets from the model and test split
streamlit run dashboards/streamlit/app.py
```

## Deploy (Streamlit Community Cloud)
Repository `megrahhm-png/retainright-churn-analytics`, branch `main`, main file `dashboards/streamlit/app.py`,
Python 3.11. Dependencies are read from `dashboards/streamlit/requirements.txt`.

## Data minimisation
- Assets in `dashboards/streamlit/assets/` hold aggregates only, plus three anonymous customer profiles with no key,
  location or demographic fields.
- Groups with fewer than 50 customers are suppressed.
- Protected attributes are never model inputs; they appear only as aggregate fairness metrics.

Screenshots: `docs/screenshots/module5/`.
