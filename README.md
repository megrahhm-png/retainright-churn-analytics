# RetainRight: Customer Churn Early-Warning and Retention Decision System

[![ci](https://github.com/megrahhm-png/retainright-churn-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/megrahhm-png/retainright-churn-analytics/actions/workflows/ci.yml)

RetainRight helps a U.S. wireless carrier decide which customers to call before they leave, and why. It joins a
**predictive** model (who may leave) to a **prescriptive** optimizer (which offer, within a budget). BAN6800 capstone,
Hassan Mwalimu Mbega. The client is simulated; the data is real and public.

**Release v1.0.0 (model v0.5.0): shadow period only.** The accuracy targets and the fairness gate were missed. See the
[model card](docs/MODEL_CARD.md).

## Live demo
| Component | Link |
|---|---|
| Decision and explainability dashboard | https://retainright-churn.streamlit.app |
| Monitoring dashboard (drift, performance, fairness) | https://retainright-monitoring.streamlit.app |
| API with `/predict` | https://retainright-churn-api.onrender.com/docs |
| CI/CD runs | https://github.com/megrahhm-png/retainright-churn-analytics/actions |

The API sleeps after 15 idle minutes and needs about a minute to wake. Send test data only: the demo has no login.

## Run everything with Docker Compose
```bash
docker compose up --build                                   # API :8000, dashboard :8501, monitoring :8502, MLflow :5000
python scripts/smoke_test.py                                # checks a running stack
docker compose --profile batch run --rm pipeline            # data pipeline (needs data/raw and RR_HASH_SALT)
docker compose --profile batch run --rm monitoring-job
docker compose --profile batch run --rm retrain
```

## How it fits together
```mermaid
flowchart LR
  D[Cell2Cell files] --> P[Prefect pipeline<br/>checks, anonymise, bias scan]
  P --> T[Training + MLflow registry]
  P -. protected attributes, audit only .-> F[Fairness audit]
  T --> F --> G{Release gate}
  G -->|shadow only| A[FastAPI /predict]
  A --> X[(Explanation store)]
  A --> S[Decision + XAI dashboard]
  T --> O[Offer optimizer] --> S
  A --> M[Monitoring: drift, performance, fairness] --> R[Retraining: champion vs challenger] --> T
```

## Repository structure
| Path | Purpose | Module |
|---|---|---|
| `pipeline/` | Prefect data pipeline | M3 |
| `src/data`, `src/features`, `src/governance` | Cleaning, features, access control, audit log, explanation store | M3, final |
| `src/models` | Training, calibration, leakage check, retraining | M4, M5, final |
| `src/fairness`, `src/explain` | Fairlearn audit; SHAP, LIME, counterfactuals | M4 |
| `src/prescriptive` | PuLP offer optimizer | Final |
| `src/monitoring` | Evidently, PSI and fairness checks | Final |
| `src/api` | FastAPI service | M4, final |
| `dashboards/` | Two Streamlit apps | M5, final |
| `notebooks/` | SHAP analysis | M4 |
| `docker/`, `docker-compose.yml`, `render.yaml`, `.github/workflows/` | Containers, hosting, CI/CD | Final |
| `reports/` | Result files behind every number | All |
| `docs/` | Governance and technical documents | All |

## Governance documents
[Traceability matrix](docs/TRACEABILITY_MATRIX.md) | [Ethical AI framework](docs/ETHICAL_AI_FRAMEWORK.md) |
[Impact assessment](docs/ALGORITHMIC_IMPACT_ASSESSMENT.md) | [Compliance](docs/REGULATORY_COMPLIANCE_REPORT.md) |
[Public trust statement](docs/PUBLIC_TRUST_STATEMENT.md) | [Governance structure](docs/GOVERNANCE_STRUCTURE.md) |
[Monitoring](docs/MONITORING_PLAN.md) | [Incident response](docs/INCIDENT_RESPONSE_PLAN.md) |
[Decommissioning](docs/DECOMMISSIONING_PLAN.md) | [Explanation store](docs/EXPLANATION_STORE.md) |
[Decision log](docs/DECISION_LOG.md) | [Ethical risks](docs/ETHICS_RISK_REGISTER.md) | [RAID log](docs/RAID_LOG.md)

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
| Logistic regression | 0.649 | 1.73 | 0.440 / 0.306 |
| Random forest | 0.665 | 1.76 | 0.474 / 0.334 |
| XGBoost + isotonic (v0.4.0 champion) | 0.671 | 1.87 | 0.473 / 0.357 (21.7% flagged) |
| **CatBoost + sigmoid (v0.5.0 champion)** | **0.672** | **1.87** | **0.481 / 0.338 (20.2% flagged)** |

**v0.5.0 tuning revision (Module 4 feedback):** adds 11 engineered ratio features, a wider XGBoost search, a CatBoost
candidate and sigmoid calibration so that the 20% call budget is held exactly. Test AUC barely moves, while CV,
validation and test agree and the learning curve is flattening, which points to a data ceiling rather than
under-tuning. Credit-rating group cut-offs would pass three of four attributes, but they conflict with the Charter and
are switched off. See `docs/MODEL_TUNING_REVISION.md`, `python -m src.models.learning_curve` and
`python -m src.models.tune_experiment`.

The Module 1 targets were AUC 0.70 and lift 2.0, and both were missed. The fairness gate fails, most clearly on credit rating. The decision is a shadow period only. See `docs/MODEL_CARD.md`,
`docs/FAIRNESS_METRICS_REPORT.md`, `docs/MODEL_VALIDATION_REPORT.md` and `notebooks/04_shap_analysis.ipynb`.
The scoring API image is built with `docker build -f docker/api.Dockerfile -t retainright-api .`

## Module 5 dashboard and results presentation
Live dashboard: https://retainright-churn.streamlit.app (Streamlit Community Cloud).
```bash
pip install -r dashboards/streamlit/requirements.txt
python -m src.dashboard_assets
streamlit run dashboards/streamlit/app.py
```
Eight pages (overview, campaign planner, drivers, sample customers, what-if, explainability, ethical compliance, limits) score
customers through the Module 4 API. See `docs/DASHBOARD.md`.

## Final stage: decisions, monitoring and retraining
```bash
python -m src.prescriptive.optimize_offers    # offers within a $50,000 budget and 20% call limit
pip install -r requirements-monitoring.txt    # separate environment
python -m src.monitoring.run_monitoring
python -m src.models.retrain --force          # trains a challenger; never promotes it
```

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
kaggle datasets download -d jpacse/datasets-for-churn-telecom -p data/raw --unzip
RR_HASH_SALT=dev python -m pytest
RR_HASH_SALT=dev python -m pipeline.retainright_flow   # or: dvc repro
```

## Branching and versioning
`main` plus `feature/*` branches with pull requests from v1.0.0 (earlier modules went straight to `main`); releases tagged `v0.2.0-module2`, `v0.3.0-module3`, and so on. Models use Semantic Versioning in the MLflow registry.
