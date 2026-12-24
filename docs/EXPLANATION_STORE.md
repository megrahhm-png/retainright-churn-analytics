# Explanation Store

Code: `src/governance/explanation_store.py`. Filled by every call to `/predict` and `/predict/batch`.

## What one record holds
| Field | Why |
|---|---|
| `explanation_id`, `created_utc` | Find a decision later |
| `customer_key` | Pseudonymous key only; names are rejected by the API |
| `model_version`, `mlflow_run_id` | Which model made the score |
| `score`, `threshold`, `flag_for_retention` | The result and the rule applied |
| `shap_top10`, `reason_codes` | Why, in numbers and in words |
| `input_sha256` | Prove which inputs were used without storing them |
| `overrides` | What the agent did and a coded reason |

Raw usage values are not stored. An auditor who holds the original inputs can recompute the fingerprint and the score.

## Integrity
Each row stores the hash of the row before it. `GET /audit/verify` recomputes the chain and reports `intact: false` if a
row was edited or removed from the middle. A test changes one row and confirms this. The chain does not detect removal of
the newest rows, or a full rewrite by someone with file access, so production needs external anchoring of the latest hash.

## Access and retention
`GET /explanations/{id}` needs the random 128-bit ID. The public demo has no login, so **it must only receive test data**.
Production needs role checks: fairness auditor and data steward read; the API writes. Records are kept 1,095 days and
removed with `purge()`.

## Storage limits of the demo
SQLite on the host's disk. On the free hosting plan the disk is cleared at each restart, so public demo records are
temporary. Docker Compose keeps them in the `api-logs` volume. A real deployment needs a managed database with backups.
