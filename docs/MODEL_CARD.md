# Model Card: RetainRight Churn Risk Model v0.4.0

> **v0.5.0 revision (December 21, 2026), in response to the Module 4 feedback on test error.** The deployed model is now CatBoost (1,100 iterations, depth 6, learning rate 0.02, rsm 0.5, l2 5) with 11 engineered ratio features and sigmoid calibration (threshold 0.3850, 20.2% flagged on test). It is registered as `retainright-churn` v3 (MLflow experiment `retainright-churn-module5`, run `0d9daf4954694f089e5a3444fb70f378`). Test results: ROC-AUC 0.672, PR-AUC 0.450, lift 1.87, precision 0.481, recall 0.338, Brier 0.189. The Module 1 targets are still not met. Credit-rating group thresholds pass the fairness gate on age, income and credit rating; area type is still open. Full detail: `docs/MODEL_TUNING_REVISION.md`. The rest of this card is the v0.4.0 record submitted for Module 4.

Format follows Mitchell et al. (2019). Prepared by Hassan Mwalimu Mbega for BAN6800 Module 4 on December 16, 2026.

## Model details
| Item | Value |
|---|---|
| Model | XGBoost gradient-boosted trees (Chen & Guestrin, 2016) with isotonic calibration (`CalibratedClassifierCV`, prefit on validation) |
| Version | 0.4.0. Registered in MLflow as `retainright-churn` v1, run `7f80f4fb00f54eff84564623cc0339fc` |
| Artifact | `models/retainright_churn_model.joblib`. The bundle holds the model, the feature list, the threshold and the MLflow run ID |
| Hyperparameters | 600 trees, max_depth 6, learning_rate 0.02, subsample 0.85, colsample_bytree 0.8, min_child_weight 10, reg_lambda 10, scale_pos_weight = neg/pos. Found by RandomizedSearchCV (15 draws × 5-fold stratified CV, ROC-AUC) |
| Inputs | 51 behavioural and account features: 50 numeric plus the tenure band. Derived drivers are recomputed by `derive_drivers` |
| Output | Calibrated probability of churn within 31–60 days of the observation date. The customer is flagged if the score ≥ 0.3648, which marks the top 20% of validation scores |
| Owner | RetainRight analytics team. Risk owner: Head of Customer Retention |

## Intended use
- **Primary use:** rank active postpaid subscribers each month so the retention team can call the 20% at highest risk, with top-3 reason codes and a suggested lever (handset upgrade, network fix, plan right-sizing, care resolution).
- **Users:** retention agents and analysts. An agent reviews every flag (ER5, automation bias).
- **Out of scope:** pricing, credit, collections or any adverse action; scoring prepaid or business accounts; any use without human review; any use that feeds protected attributes into the model.

## Training and evaluation data
Cell2Cell telecom churn data (jpacse, 2018; Neslin et al., 2006): 51,047 labelled subscriber accounts, cleaned and anonymised by the Module 3 pipeline. The split is stratified 60/20/20: train 30,627, validation 10,210 and test 10,210. The churn rate is 28.8%, which is deliberately oversampled compared with a real monthly rate of about 2% (R-01). The test split was scored once only.

Excluded from the model: CustomerID; the four metro-level fields (an ER1 proxy for location); OptOutMailings (contact consent only); and the protected attributes (age, income, credit rating, area type), which sit in the restricted zone.

## Performance (test split, n = 10,210)
| Metric | Champion | Logistic regression | Target (Module 1) | Status |
|---|---|---|---|---|
| ROC-AUC | 0.671 | 0.648 | ≥ 0.70 | Not met |
| Top-decile lift | 1.87 | 1.70 | ≥ 2.0 | Not met |
| Beats LR baseline | +0.023 AUC | n/a | Must beat | Met |
| Precision / recall at top 20% | 0.473 / 0.357 | 0.444 / 0.308 | n/a | n/a |
| Brier score | 0.189 | 0.234 | Lower is better | Calibration improved |

## Fairness (Module 2 gate: selection-rate ratio ≥ 0.80 and recall ratio ≥ 0.80)
| Attribute | DP ratio | Disparate impact vs largest group | Recall ratio | EO difference | Gate |
|---|---|---|---|---|---|
| Age band | 0.90 | 0.98 | 0.78 | 0.085 | Fail (recall) |
| Income band | 0.80 | 0.80 | 0.88 | 0.044 | Fail (DP 0.798) |
| Credit rating | 0.64 | 0.79 | 0.69 | 0.134 | Fail |
| Area type | 0.72 | 0.995 | 0.79 | 0.094 | Fail (rural customers are over-selected) |

Mitigation was tested with reweighing, Fairlearn ThresholdOptimizer and group thresholds within the budget. None passes all four attributes at the 20% call budget. Details are in `docs/FAIRNESS_METRICS_REPORT.md`.

## Explainability
SHAP TreeExplainer provides the global and local explanations, and LIME is a secondary check. 100% of flagged test customers (2,219 of 2,219) receive 3 reason codes. The top global drivers are handset age, the change in minutes, months in service, lines on account and the recurring charge. In the counterfactual test, a single lever moves 80.8% of flagged customers below the threshold, and the handset upgrade is the dominant lever.

## Limitations and risks (Module 1 Risk Register)
- Discrimination is modest (AUC 0.67). Many churners are missed (recall 0.36 at a 20% budget).
- Probabilities are calibrated to the 28.8% sample rate. They must be rescaled to the live base rate before being shown as probabilities (A-02, R-01).
- The data dates from the late 1990s (concept drift, ER7). Revalidate on current RetainRight data before go-live.
- Fairness: credit-rating disparities are real (the bootstrap 95% CI for the DP ratio is 0.50–0.71). Small groups make the other gaps uncertain.
- Proxy risk (ER1): protected attributes explain at most 1.2% of the score variance (η²), with credit rating the highest.

## Recommendation
**Conditional acceptance, limited to a supervised pilot (Module 5).** The model is not approved for automated or full-scale use until the AUC and lift targets and the fairness gate are met on current data. Required controls: human review of every flag; group-threshold post-processing for credit rating applied in the governed decision layer, subject to legal review (ER6); monthly fairness and drift monitoring (PSI > 0.2 triggers a retrain); and quarterly retraining.
