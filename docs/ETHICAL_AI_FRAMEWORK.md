# RetainRight Ethical AI Framework

Version 1.0, December 2026. Prepared by Hassan Mwalimu Mbega. This is the umbrella document: it turns the Module 1
Ethical AI Charter into rules, evidence and owners. RetainRight is a simulated client in an academic capstone, so the
roles below are defined but no real committee has met and **no approval is claimed anywhere in this repository**.

## 1. Charter principles, controls and evidence
| Principle | Rule | Control in the system | Evidence | Status |
|---|---|---|---|---|
| Fairness | Selection and recall ratios of at least 0.80 for age, income, credit rating and area type. A gap blocks release | `src/fairness/audit.py`, `src/monitoring/` | `reports/fairness_report.json`, monitoring dashboard | **Not met** (1 of 4) |
| Transparency | Three reasons with every flag; public model card | SHAP reason codes, explanation store | 2,067 of 2,067 flagged test customers | Met |
| Accountability | A person decides; overrides are logged | `/override`, hash-chained explanation store | `tests/test_api.py` | Built, not yet used by real agents |
| Privacy and purpose limitation | Only churn retention; no demographics in scoring | API refuses protected fields; restricted zone; salted keys | `configs/access_policy.yaml` | Met, with one exception (section 3) |
| Customer benefit | Offers fix the reason for leaving; nobody who opted out is contacted | Eligibility and consent rules in the optimizer | `tests/test_monitoring_and_decisions.py` | Built, assumptions untested |

## 2. Lifecycle gates
1. **Data gate:** raw and processed Great Expectations suites, k-anonymity and bias scan. A failed processed check blocks publishing.
2. **Model gate:** AUC, lift and fairness against Module 1 targets. A failed fairness result blocks live use.
3. **Pre-deployment gate:** impact assessment, compliance report and Committee decision.
4. **Operating gate:** monthly drift, performance and fairness review. Two failures in a row escalate.
5. **Exit gate:** decommissioning checklist signed by the Chief Privacy and Compliance Officer.

## 3. Conflicts found during integration, and how they are resolved
**Credit-rating cut-offs.** Module 4 proposed different call cut-offs per credit-rating group. This raises the fairness
result from 1 of 4 to 3 of 4 attributes. It also means credit rating would influence who receives an offer, and the
Charter says demographic fields are never used for offer eligibility. The Charter outranks the technical fix. The
option is therefore switched off (`fairness.credit_group_thresholds: false`) and can only be activated by a written
Charter exception after legal review.

**A credit-adjacent input.** `AdjustmentsToCreditRating` counts past adjustments to a customer's rating. It is not the
rating, but it is close enough to matter. Setting it to zero leaves AUC at 0.672 and changes 6 of 10,210 call decisions
(`reports/credit_adjacent_check.json`). It adds risk and no value, so it will be removed at the next approved retrain.

## 4. Release position
Position under this framework: **shadow period only.** Scores may be produced and monitored; nobody is contacted because
of them. A randomised pilot needs all of: a Committee decision on the fairness gaps, CPNI approval status per customer,
validation on current RetainRight data, and a Finance-confirmed base rate and offer costs.

Related: [Impact assessment](ALGORITHMIC_IMPACT_ASSESSMENT.md) | [Compliance](REGULATORY_COMPLIANCE_REPORT.md) |
[Governance](GOVERNANCE_STRUCTURE.md) | [Public trust](PUBLIC_TRUST_STATEMENT.md) | [Monitoring](MONITORING_PLAN.md) |
[Incidents](INCIDENT_RESPONSE_PLAN.md) | [Decommissioning](DECOMMISSIONING_PLAN.md) | [Risk register](ETHICS_RISK_REGISTER.md)
