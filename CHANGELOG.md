# Changelog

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
