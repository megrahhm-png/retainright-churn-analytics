# Changelog

## [1.0.2] - 2026-12-24
- Added: the scoring API is live on Render, and GitHub Actions redeploys it after every test passes on `main`.

## [1.0.1] - 2026-12-24
- Fixed: the API image now names its source repository, so GitHub can publish it to the container registry.

## [1.0.0-final] - 2026-12-24
The model is unchanged (v0.5.0). This release joins the module deliverables and adds what was missing.
- Added the offer optimizer, base-rate rescaling, leakage check and credit-adjacent input check.
- Added monitoring (Evidently, PSI, Fairlearn), its dashboard and champion-challenger retraining.
- Added the explanation store, `/override`, `/explanations/{id}` and `/audit/verify`; API 1.0.0.
- Added an Explainability page (SHAP and LIME), Docker Compose, CI/CD with a container test, a daily live check and `render.yaml`.
- Added the ethics, compliance, monitoring, incident and decommissioning documents, a decision log and a traceability matrix.
- Changed: credit-group cut-offs are switched off because they conflict with the Charter; the next step is a shadow period, not a pilot.
- Fixed: model card and fairness report described v0.4.0; the risk register was empty; `params.yaml` and `dvc.yaml` were out of date.

## [0.6.0-module5] - 2026-12-21
- Added the Streamlit dashboard `dashboards/streamlit/app.py` (7 pages) that scores through the Module 4 FastAPI app,
  with an Ethical compliance page showing fairness metrics for four groupings and five mitigation options.
- Added `src/dashboard_assets.py` (aggregate-only JSON assets, groups under 50 suppressed), campaign simulation by
  budget and ranking rule, and `tests/test_dashboard.py` (10 tests; 36 in total).
- Added `docs/DASHBOARD.md` and Module 5 screenshots; deployed to Streamlit Community Cloud at
  https://retainright-churn.streamlit.app (Python 3.11; pinned `pyarrow==17.0.0` to match `numpy==1.26.4`).

## [0.5.0-module5-tuning] - 2026-12-21
- Responded to the Module 4 feedback on test error: added 11 engineered behavioural ratio features (inside the pipeline, so the API contract is unchanged), a wider XGBoost search and a CatBoost candidate (MLflow experiment `retainright-churn-module5`, registry v3).
- Champion is now CatBoost + sigmoid calibration. Isotonic ties had pushed the flag rate to 25.7% on validation; sigmoid holds the 20% budget exactly. Test AUC 0.672, PR-AUC 0.450, lift 1.87, precision 0.481.
- Re-ran fairness: credit-rating group thresholds now pass on age, income and credit rating (credit DP 0.84, recall 0.84); area type is still open.
- Added `src/models/learning_curve.py` (learning curve + threshold scan), `src/models/tune_experiment.py` (Optuna, LightGBM, ensemble, proxy ablation), `docs/MODEL_TUNING_REVISION.md` and engineered-feature tests.
- Module 4 results are preserved in `reports/module4_snapshot/` and tag `v0.4.0-module4`.

## [0.4.0-module4] - 2026-12-16
- Added model training (`src/models/train.py`): majority-class baseline, logistic regression (grid search), random forest and XGBoost (randomized search), 5-fold stratified CV, MLflow tracking and a model registry (`retainright-churn` v1).
- Calibrated XGBoost champion (isotonic) serialised to `models/retainright_churn_model.joblib`. Test AUC 0.671 and lift 1.87.
- Added validation figures, a fairness audit with three mitigation strategies, and SHAP/LIME/counterfactual/sensitivity analysis.
- Added the FastAPI scoring service (`src/api/app.py`) with `/predict`, `/predict/batch`, `/health` and `/model-info`, plus 5 API tests.
- Added the model card, fairness metrics report, validation report, SHAP notebook and `requirements-model.txt`/`requirements-api.txt`.
- Refactored `derive_drivers` into a pure function shared by training and the API, so the two cannot skew apart.

## [0.3.0-module3] - 2026-12-11
- Added Prefect 3 ETL flow `pipeline/retainright_flow.py` (9 tasks) run end to end on the real Cell2Cell files.
- Added Great Expectations suites `raw_cell2cell_suite` (12) and `processed_churn_suite` (26) with Data Docs.
- Implemented ingestion, anonymization (salted SHA-256, generalization, k = 5), cleaning, transformation and integration.
- Added Fairlearn representation-bias suite, role-based access policy and JSON privacy audit log.
- Replaced the Dockerfile with a pipeline container (API image moved to `docker/api.Dockerfile`).
- Added 16 pytest tests on Faker-generated fixtures (19 total); CI now runs lint, tests and a Docker build.
- Tightened the Data Dictionary (cap rule, Unknown codes) and added lineage, governance and bias documents.

## [0.2.0-module2] - 2026-12-09
- Initialized repository tree from the Module 1 Vision Document (Section 4).
- Added `requirements.txt`, `.gitignore`, `configs/params.yaml`, `dvc.yaml`, `Dockerfile`, and GitHub Actions CI.
- Added `docs/DATA_DICTIONARY.md`, `docs/PROJECT_BOARD.md` (Sprints 1-4), and `docs/RAID_LOG.md`.
- Added schema validation module and unit tests.
