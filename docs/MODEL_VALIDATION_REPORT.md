# Model Validation Report (Module 4): summary

> v0.5.0 tuning revision (December 21, 2026): champion is now CatBoost + sigmoid with test ROC-AUC 0.672, PR-AUC 0.450, lift 1.87, precision 0.481, recall 0.338 at exactly the 20% budget. See `MODEL_TUNING_REVISION.md`. The table below is the v0.4.0 record.

The full report with labelled figures and tables is `docs/RetainRight_Module4_Model_Validation_Report_Mbega_Hassan.docx`.

| Item | Result |
|---|---|
| Target / unit / horizon | Churn (1/0) / subscriber account / 31-60 days after the observation date |
| Split | Stratified 60/20/20: train 30,627, validation 10,210, test 10,210. 5-fold stratified CV for tuning |
| Baseline | Majority class: accuracy 0.712, AUC 0.500, recall 0 |
| Models | Logistic regression (grid), random forest (random search), XGBoost (random search), all tracked in MLflow |
| Champion | XGBoost + isotonic calibration, registered as `retainright-churn` v1 |
| Test metrics | ROC-AUC 0.671, PR-AUC 0.438, lift 1.87, accuracy 0.700, precision 0.473, recall 0.357, F1 0.407, Brier 0.189 |
| Targets | AUC >= 0.70 not met; lift >= 2.0 not met; beats LR (+0.023 AUC) met |
| Fairness | Gate failed (credit-rating DP ratio 0.64); see `FAIRNESS_METRICS_REPORT.md` |
| Explainability | SHAP global/local, LIME, counterfactual levers; 100% of flags have 3 reason codes |
| Sensitivity | 10% input noise: AUC 0.655, rank correlation 0.90, 9.3% of flags change |
| Decision | Conditional acceptance for a supervised pilot only |

Figures: `reports/figures/`. MLflow screenshots: `docs/screenshots/mlflow/`. Runs export: `reports/mlflow_runs_export.csv`.
