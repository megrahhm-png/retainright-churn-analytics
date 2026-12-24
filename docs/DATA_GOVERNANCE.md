# Data Governance Framework

Owner: Chief Privacy & Compliance Officer (chair, AI Ethics and Data Privacy Committee, Module 1 Table 2).
Policy file: `configs/access_policy.yaml`; enforcement: `src/governance/audit.py` (`require_access`, default deny).

## Zones, access and retention

| Zone | Contents | pipeline_service | data_engineer | data_scientist | fairness_auditor | data_steward | retention_agent | Retention |
|---|---|---|---|---|---|---|---|---|
| raw | Kaggle extracts with CustomerID | read | - | - | - | read | - | 365 days |
| interim | pseudonymized, uncleaned | read/write | read | - | - | - | - | 90 days |
| processed | `churn_features`, dashboard feed | read/write | read | read | read | - | - | 730 days |
| fairness | protected attributes | write | - | - | read | - | - | 730 days |
| audit | privacy audit log, explanation store | write | read | - | read | read | - | 1,095 days |

Retention agents see only scores and reason codes in the CRM. Retention periods cover the FCC CPNI rule that
campaign records be kept at least one year (47 C.F.R. § 64.2009) and the Module 2 commitment to delete raw data
12 months after the course ends.

## Controls

1. **Purpose limitation:** every audit record carries `purpose: churn_retention_analytics`.
2. **Least privilege:** default deny; the container runs as non-root user `pipeline` (uid 10001).
3. **Quality gates:** raw and processed Great Expectations suites; failing a processed check blocks publish.
4. **Fairness gate:** bias flags go to the Ethics Committee before Module 4 modelling (ticket RR-12).
5. **Change control:** CI (ruff, pytest, container test) and tagged releases. Pull requests are used from v1.0.0; earlier
   modules were committed straight to `main`.
6. **Data-subject requests:** deletion by `customer_key` propagates to processed, fairness and feed tables.
7. **Privacy audit log:** JSON lines via Python `logging`, append-only, no customer-level values; see
   `docs/privacy_audit_log_sample.jsonl` (17 pipeline events plus 2 denied access attempts).
