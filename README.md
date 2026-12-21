# RetainRight: Customer Churn Early-Warning and Retention Decision System

Calibrated churn scoring, SHAP reason codes, a Fairlearn fairness gate, and a budget-constrained retention-offer optimizer for a U.S. wireless carrier (Cell2Cell data, Teradata Center for CRM at Duke University).

Traceability: this repository implements the structure proposed in Section 4 of the Module 1 Vision Document (*RetainRight: Business Analytics Project Vision Document*) and the delivery plan in the Module 2 Project Overview Report.

## Repository structure
| Path | Purpose | Module |
|---|---|---|
| `data/raw, interim, processed` | DVC-tracked Cell2Cell files; never committed to Git | M3 |
| `docs/` | Vision document, data dictionary, project board, model card, ethics/risk register | All |
| `notebooks/` | `01_eda.ipynb`, `02_baseline.ipynb` | M3–M4 |
| `src/data/` | `ingest.py`, `clean.py`, `validate.py` | M3 |
| `src/features/` | `build_features.py` | M3 |
| `src/models/` | `train.py`, `evaluate.py`, `calibrate.py` | M4 |
| `src/fairness/` | `audit.py` (Fairlearn metrics) | M4 |
| `src/prescriptive/` | `optimize_offers.py` (PuLP) | M4–M5 |
| `src/api/` | `app.py` (FastAPI scoring service) | M5 |
| `dashboards/` | `retainright.pbix` | M5 |
| `tests/` | pytest unit and data tests | All |
| `configs/params.yaml` | Splits, thresholds, budget, fairness gates | All |

## Data
Telecom Churn (Cell2Cell), Kaggle (jpacse, 2018): `cell2celltrain.csv` (51,047 x 58, labelled) and `cell2cellholdout.csv` (20,000 x 58, churn label blank). Download with the Kaggle API into `data/raw/`, then `dvc add data/raw`.

## Module 3 data pipeline
Prefect DAG `pipeline/retainright_flow.py`: ingest -> validate_raw (Great Expectations) -> anonymize -> clean -> transform -> integrate -> validate_processed -> bias_scan (Fairlearn) -> publish.
See `docs/PIPELINE.md`, `docs/DATA_LINEAGE.md`, `docs/ANONYMIZATION_PLAN.md`, `docs/DATA_GOVERNANCE.md`, `docs/BIAS_DETECTION_REPORT.md`.

```bash
cp .env.example .env   # set RR_HASH_SALT
docker build -t retainright-pipeline . && docker run --env-file .env -v $PWD/data:/app/data -v $PWD/reports:/app/reports -v $PWD/logs:/app/logs retainright-pipeline
```

## Module 4 model, explainability and fairness
```bash
pip install -r requirements-model.txt
python -m src.models.train            # baseline, LR, RF, XGBoost + CV tuning, MLflow tracking, calibrated champion
python -m src.models.report_figures   # ROC, PR, confusion matrix, calibration, lift (reports/figures)
python -m src.fairness.run_fairness   # fairness gate + reweighing / ThresholdOptimizer / group thresholds
python -m src.fairness.plot_fairness
python -m src.explain.run_xai         # SHAP, LR coefficients, LIME, counterfactuals, sensitivity, proxy check
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000
uvicorn src.api.app:app --port 8000   # POST /predict, POST /predict/batch, GET /health, GET /model-info
```
| Test split (n = 10,210) | ROC-AUC | Top-decile lift | Precision / recall at 20% |
|---|---|---|---|
| Majority-class baseline | 0.500 | 1.00 | 0 / 0 |
| Logistic regression | 0.648 | 1.70 | 0.444 / 0.308 |
| Random forest | 0.664 | 1.76 | 0.464 / 0.327 |
| XGBoost + isotonic (v0.4.0 champion) | 0.671 | 1.87 | 0.473 / 0.357 (21.7% flagged) |
| **CatBoost + sigmoid (v0.5.0 champion)** | **0.672** | **1.87** | **0.481 / 0.338 (20.2% flagged)** |

**v0.5.0 tuning revision (Module 4 feedback):** adds 11 engineered ratio features, a wider XGBoost search, a CatBoost
candidate and sigmoid calibration so that the 20% call budget is held exactly. Test AUC barely moves, while CV,
validation and test agree and the learning curve is flattening, which points to a data ceiling rather than
under-tuning. Credit-rating group thresholds now pass the fairness gate on three of four attributes (area type is
still open). See `docs/MODEL_TUNING_REVISION.md`, `python -m src.models.learning_curve` and
`python -m src.models.tune_experiment`.

The Module 1 targets were AUC 0.70 and lift 2.0, and both were missed. The fairness gate fails, most clearly on credit rating. The decision is conditional acceptance for a supervised pilot only. See `docs/MODEL_CARD.md`,
`docs/FAIRNESS_METRICS_REPORT.md`, `docs/MODEL_VALIDATION_REPORT.md` and `notebooks/04_shap_analysis.ipynb`.
The scoring API image is built with `docker build -f docker/api.Dockerfile -t retainright-api .`

## Module 5 dashboard and results presentation
Live dashboard: https://retainright-churn.streamlit.app (Streamlit Community Cloud).
```bash
pip install -r dashboards/streamlit/requirements.txt
python -m src.dashboard_assets
streamlit run dashboards/streamlit/app.py
```
Seven pages (overview, campaign planner, drivers, sample customers, what-if, ethical compliance, limits) score
customers through the Module 4 API. See `docs/DASHBOARD.md`.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
kaggle datasets download -d jpacse/datasets-for-churn-telecom -p data/raw --unzip
RR_HASH_SALT=dev python -m pytest
RR_HASH_SALT=dev python -m pipeline.retainright_flow   # or: dvc repro
```

## Branching and versioning
Simplified Git Flow (`main`, `develop`, `feature/*`); module releases tagged `v0.2.0-module2`, `v0.3.0-module3`, and so on. Models use Semantic Versioning in the MLflow registry.
