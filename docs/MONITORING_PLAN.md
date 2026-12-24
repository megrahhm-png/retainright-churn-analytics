# Implementation and Monitoring Plan

Dashboard: https://retainright-monitoring.streamlit.app | Job: `python -m src.monitoring.run_monitoring`

## 1. Roll-out
| Phase | Length | What happens | Move on only if |
|---|---|---|---|
| 1. Shadow | 2 months | Score current customers, contact nobody because of a score | Stable inputs, AUC within 0.03 of reference, Committee decision on fairness gaps |
| 2. Pilot | 3 months | Random split: model list vs current rule vs no contact | 10% lower churn relative to control, positive net value |
| 3. Roll-out | Ongoing | 20% call budget, agents decide | Targets and fairness gate met |

## 2. What is measured
| Area | Measure | Alert rule | How often | Owner |
|---|---|---|---|---|
| Data drift | PSI of 10 key inputs (own rule plus Evidently report) | above 0.20 | Monthly | Data Scientist |
| Prediction drift | PSI of the score | above 0.20 | Monthly | Data Scientist |
| Performance | AUC, precision, recall | AUC falls more than 0.03 | Monthly, 31-60 days late | Data Scientist |
| Call budget | Share flagged | outside 15%-25% | Monthly | Retention |
| Fairness (bias drift) | Selection and recall ratios (Fairlearn) for 4 attributes | below 0.80: warning; two in a row: escalate | Monthly | Fairness Auditor |
| Service | Live `/predict` call and both dashboards | any failure | Daily (`live-check.yml`) | Data Engineer |
| Human use | Override rate and reasons | above 30% or below 2% | Monthly | Retention |
| Business | Churn vs control, net value | below plan two months running | Monthly | Finance |

Groups under 50 customers are not judged. Small groups are noisy in one batch, so pooled results are shown as well.

## 3. First run, December 24, 2026
Replayed Cell2Cell customers, not live traffic.

| Batch | Customers | Score PSI | Flagged | AUC | Credit rating selection ratio |
|---|---|---|---|---|---|
| H1 | 5,000 | 0.005 | 20.7% | no labels | 0.71 |
| H2 | 5,000 | 0.008 | 19.3% | no labels | 0.59 |
| H3 | 5,000 | 0.002 | 19.9% | no labels | 0.64 |
| H4 | 5,000 | 0.002 | 20.8% | no labels | 0.57 |
| T1 | 5,105 | 0.002 | 20.2% | 0.667 | 0.57 |
| T2 | 5,105 | 0.002 | 20.3% | 0.678 | 0.71 |
| S1 (simulated) | 5,105 | 2.16 | 72.5% | not claimed | 0.73 |

**Reading:** the model is stable and still unfair on credit rating in every batch. Drift checks alone would have called it
healthy. The simulated stress test set off every expected alarm.

## 4. Retraining
`python -m src.models.retrain` starts when drift or performance alerts fire, or each quarter with `--force`. It trains a
challenger, compares it with the champion on the same customers, checks fairness and logs the result to MLflow. It never
promotes a model. Demonstration: 35,732 training rows gave AUC 0.679 vs 0.678. The gain was under 0.002 and the worst
fairness ratio fell slightly, so the recommendation was **keep champion**.

## 5. Limits
The data is held on the project computer and not in GitHub, so retraining and monitoring cannot run inside GitHub
Actions. In production a scheduler next to the data would run both jobs.
