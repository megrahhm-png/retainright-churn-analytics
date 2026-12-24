# Traceability Matrix

Follow any promise from the Module 1 vision to the place where it is tested.

| Promise (Module 1) | Data (Module 3) | Model (Module 4) | Shown to users (Module 5) | Watched after release | Result |
|---|---|---|---|---|---|
| AUC at least 0.70, lift at least 2.0 | Split and leakage check | `model_results.json` | Overview page | AUC per labelled batch | Missed: 0.672, 1.87 |
| 15% more revenue than today's rule | Bill amount | `offer_optimization.json` | Campaign planner | Business measures, monthly | Missed: +10.7% to +11.4% |
| 10% fewer leavers | | | Limits page | Pilot | Not testable yet |
| Fair to all groups, 0.80 | `bias_report.json` | `fairness_report.json` | Ethical compliance page | Fairness page | Missed: 1 of 4 |
| Three reasons for every flag | | `xai_summary.json` | Explainability page | Explanation store | Met: 100% |
| Demographics never drive decisions | Restricted zone | API refuses them | Transparency statement | `credit_adjacent_check.json` | Met, one near-exception |
| People can overrule | | | | `/override` | Built |
| Consent respected | `OptOutMailings` | Optimizer rule | Campaign planner | Incident level 1 | Built; CPNI field missing |

## Module 3 bias findings carried forward
See the table "From pipeline warning to model outcome" in `FAIRNESS_METRICS_REPORT.md`.

## Module 2 root causes in the model
| Root cause | Model evidence |
|---|---|
| Old handsets (33.4% churn after one year vs 25.3%) | Handset age is the top SHAP driver |
| Contract end, months 11 to 16 (35.1%) | Third driver |
| Network quality | Fourth driver |
| 94.7% of leavers never called the retention team | Model scores everyone, so it does not wait for a call |
