# Model Card: RetainRight Churn Risk Model v0.5.0

Format follows Mitchell et al. (2019), https://doi.org/10.1145/3287560.3287596. Prepared by Hassan Mwalimu Mbega for
BAN6800, December 24, 2026. The v0.4.0 card (XGBoost, Module 4) is kept in tag `v0.4.0-module4`.

**Release status: shadow period only.** Not approved for contacting customers.

## Model details
| Item | Value |
|---|---|
| Model | CatBoost classifier with sigmoid calibration |
| Settings | 1,100 iterations, depth 6, learning rate 0.02, rsm 0.5, l2 5 |
| Registry | MLflow `retainright-churn` version 3, run `0d9daf4954694f089e5a3444fb70f378` |
| Artifact | `models/retainright_churn_model.joblib` (model, feature list, threshold, run ID) |
| Inputs | 51 behavioural and account fields; 11 ratios are calculated inside the pipeline |
| Output | Chance of leaving within 31 to 60 days. Flag if the score is at least 0.385, about the top 20% |
| Owner | Analytics Lead. Risk owner: Head of Customer Retention |

## Intended use
- **For:** ranking active postpaid customers each month so retention agents know who to help first, and why.
- **Not for:** pricing, credit, collections or any adverse action; prepaid or business accounts; use without a person deciding.

## Data
Cell2Cell (jpacse, 2018): 51,047 labelled customers, split 60/20/20 with the same 28.8% churn rate. Early 2000s U.S. data.
The churn rate was raised by sampling; a real carrier loses about 2% a month. The API also returns
`churn_probability_monthly`, rescaled to 2%.

Excluded: customer ID, metro-level fields, mail opt-out and all protected attributes.

## Performance (test split, n = 10,210)
| Metric | v0.5.0 | Logistic regression | Module 1 target | Status |
|---|---|---|---|---|
| ROC-AUC | 0.672 | 0.649 | at least 0.70 | Not met |
| Top-decile lift | 1.87 | 1.73 | at least 2.0 | Not met |
| Precision / recall | 0.481 / 0.338 | | | |
| Brier score | 0.189 | | lower is better | |
| Accuracy | 0.704 | | 0.712 by always saying "stays" | Shows why accuracy is not used |

## Fairness (test split)
| Attribute | Selection ratio | Recall ratio | Disparate impact (lowest) | Equalized odds difference | Gate (0.80) |
|---|---|---|---|---|---|
| Age band | 0.87 | 0.79 | 0.94 | 0.076 | Fail |
| Income band | 0.87 | 0.92 | 0.87 | 0.028 | Pass |
| Credit rating | 0.69 | 0.798 | 0.82 | 0.076 | Fail |
| Area type | 0.72 | 0.73 | 0.94 | 0.116 | Fail |

On 20,000 further customers the selection ratios are age 0.84, income 0.91, credit rating **0.64** and area type 0.79.
Credit-group cut-offs would pass three of four, but they use a protected attribute and are switched off.

## Explainability
SHAP gives three reasons for every flag (2,067 of 2,067). LIME is a second opinion and is less reliable here (local R² 0.17
to 0.24). Top drivers: handset age, change in minutes, months 11 to 16, dropped or blocked calls, number of lines.
SHAP shows what the model uses, not what causes churn.

## Limitations
1. Both accuracy targets were missed. About 66% of leavers are not flagged and 52% of flagged customers would have stayed.
2. The data is over 20 years old. Performance on today's customers is unknown.
3. At a 2% churn rate the campaign's estimated value is small and depends on assumed offer acceptance.
4. The fairness gate fails on three of four attributes.
5. `AdjustmentsToCreditRating` is close to a protected attribute. It will be removed at the next retrain.
6. Retention-call fields may be recorded near the churn decision. Removing them lowers AUC by only 0.002.

## Evidence
`reports/model_results.json`, `reports/fairness_report.json`, `reports/xai_summary.json`, `reports/leakage_check.json`,
`reports/credit_adjacent_check.json`, `docs/MODEL_TUNING_REVISION.md`, `docs/MONITORING_PLAN.md`.
