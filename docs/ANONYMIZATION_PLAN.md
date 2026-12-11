# Data Anonymization Plan (PII removal)

Builds on the Module 1 Ethical AI Charter and the Module 2 privacy plan. Implemented in `src/privacy/anonymize.py`;
verified by `tests/test_pipeline_steps.py` and the `processed_churn_suite` column-set expectation.

| Field(s) | Risk | Technique | Result |
|---|---|---|---|
| `CustomerID` | Direct identifier | Salted SHA-256 pseudonym, 16 hex characters; salt kept in Azure Key Vault by the Data Steward, never in Git or the image | `customer_key` |
| `ServiceArea` (747 codes) | Location quasi-identifier | Generalize to 3-letter metro; metros under 100 customers suppressed to `OTH` | 42 metros, smallest 123 customers |
| `AgeHH1`, `AgeHH2` | Age quasi-identifier | Band AgeHH1 (0 = Unknown); drop AgeHH2 | `hh_age_band` |
| `IncomeGroup` | Sensitive financial | Band into Low/Middle/High/Unknown | `income_band` |
| 13 household fields (Occupation, MaritalStatus, Homeownership, ...) | Not needed for retention purpose (CPNI purpose limitation, CCPA data minimization) | Dropped at ingestion | Not stored downstream |
| Protected attributes | Discrimination risk if used as features | Moved to a restricted fairness table keyed by `customer_key`; only `fairness_auditor` may read | Model table has none |
| Small groups | Re-identification by combination | k-anonymity (k = 5) on age band x income band x credit rating x area type with local suppression | Before: 80 classes / 179 records below k. After: 0; 309 cells set to `Suppressed`, 7 records withheld |

**Why Faker is used:** the dataset has no names, phones or addresses to mask, so Faker generates the synthetic
Cell2Cell-shaped fixtures in `tests/conftest.py`. CI and contributors test every function without real customer data.

**Re-identification:** only the Data Steward can recompute a key from a CustomerID, and only for a lawful
retention contact or a data-subject request (CCPA access or deletion).
