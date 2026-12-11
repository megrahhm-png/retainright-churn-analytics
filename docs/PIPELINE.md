# RetainRight Data Pipeline (Module 3)

Orchestrated by **Prefect 3** (`pipeline/retainright_flow.py`), validated by **Great Expectations 1.25**,
containerized with **Docker**, data-versioned with **DVC**. It implements boxes 1-3 and 5 of the Module 2
Technical Architecture (Figure 2): Source Extracts -> Pseudonymize & Validate -> Data & Feature Pipeline -> Fairness Gate.

## DAG

```
1 ingest -> 2 validate_raw -> 3 anonymize -> 4 clean -> 5 transform -> 6 integrate
         -> 7 validate_processed -> 8 bias_scan -> 9 publish
```

| # | Task | Module | What it does | Gate |
|---|---|---|---|---|
| 1 | ingest | `src/data/ingest.py` | Reads both Kaggle extracts, checks 58 columns, logs file SHA-256, stacks with `source_file` | Schema |
| 2 | validate_raw | `src/data/expectations.py` | `raw_cell2cell_suite`: 8 critical + 4 warning expectations | Critical failures stop run |
| 3 | anonymize | `src/privacy/anonymize.py` | Salted SHA-256 key, generalization, drops 13 excluded fields + raw age/income/area | Stops if any PII column survives |
| 4 | clean | `src/data/clean.py` | Duplicates, Yes/No mapping, negatives, missing blocks, HandsetPrice Unknown, 99.9th-pct caps | - |
| 5 | transform | `src/features/build_features.py` | 8 engineered drivers from the Module 2 root-cause analysis | - |
| 6 | integrate | `src/features/build_features.py` | Metro aggregates, stratified 60/20/20 split, protected attributes split off, k-anonymity | - |
| 7 | validate_processed | `src/data/expectations.py` | `processed_churn_suite`: 26 critical expectations | Any failure stops publish |
| 8 | bias_scan | `src/fairness/representation.py` | Fairlearn MetricFrame representation and base-rate checks | Flags go to Ethics Committee |
| 9 | publish | `pipeline/retainright_flow.py` | Writes parquet outputs, dashboard feed, manifest with lineage | Access check on write |

## Latest run on the real data (Dec 11, 2026)

* 71,047 rows in (51,047 labelled + 20,000 holdout), 71,047 rows out, 0 duplicates, 2,303 missing cells -> 0.
* Raw suite: 9/12 passed; the 3 failures are the known defects (AgeHH1 1.75% blank, 107 negative equipment days, 3 negative revenues), all repaired by `clean`.
* Processed suite: 26/26 passed.
* Split: train 30,627 / validation 10,210 / test 10,210 / holdout_scoring 20,000.
* Run time about 7 seconds on a laptop; full log in `docs/prefect_run_log.txt`.

## Run it

```bash
cp .env.example .env                      # add the salt issued by the Data Steward
pip install -r requirements-pipeline.txt
RR_HASH_SALT=... python -m pipeline.retainright_flow
# or
docker build -t retainright-pipeline .
docker run --env-file .env -v $PWD/data:/app/data -v $PWD/reports:/app/reports \
  -v $PWD/logs:/app/logs -v $PWD/gx_project:/app/gx_project retainright-pipeline
```

Great Expectations Data Docs are rebuilt on every run at `gx_project/gx/uncommitted/data_docs/local_site/index.html`.

## Scalability and collaboration

* **Scale:** each task is a pure function on a DataFrame, so the pandas engine can be swapped for Polars or Spark
  without changing the DAG; Prefect work pools can run the same container on Azure Container Apps (Module 1 Table 3).
  NFR2 (score 71,000 records in under 15 minutes) is met with a wide margin: the full ETL takes about 7 seconds.
* **Reproducibility:** pinned `requirements-pipeline.txt`, fixed `random_state: 42`, DVC-tracked inputs/outputs,
  imputation parameters saved to `reports/cleaning_params.json`, output fingerprints in the manifest.
* **Collaboration:** one module per stage maps to one ticket on the project board; CI runs ruff, 19 pytest tests on
  Faker-generated data and a Docker build on every pull request, so nobody needs real customer data to contribute.
