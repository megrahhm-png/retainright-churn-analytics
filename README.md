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
