# Model Tuning Revision (v0.5.0): Response to Module 4 Feedback

BAN6800: Data Analytics Capstone | Hassan Mwalimu Mbega | December 21, 2026

## Feedback addressed

> "The modeling process is well done; the right tools have been used. However, Table 6 gives poor results on the testing dataset. You may need to tune the parameters to reduce the modeling error before presenting the results in Module 5."

Table 6 of the Module 4 report compared the bias-mitigation options on the test split. Its weak recall and precision came from the champion model itself, so this revision retunes the model first and then reruns Table 6. The protocol stays the same as in Module 4: the same 60/20/20 split, 5-fold CV tuning on train only, calibration and the threshold fitted on validation, and the test split scored once at the end. The before and after figures are therefore directly comparable.

## What was changed

| # | Change | Why |
|---|---|---|
| 1 | Added 11 behavioural ratio features (for example minutes per active line, handset age relative to tenure, care calls per 100 minutes, share of calls unanswered). They are built inside the model pipeline, so the API input contract is unchanged. | Tree models find ratios hard to learn from raw counts. No protected or proxy fields are used. |
| 2 | Widened the XGBoost search (16 candidates; 600 to 1,200 trees, learning rate 0.01 to 0.02, column sampling 0.4 to 0.8, gamma). | The Module 4 optimum sat on the edge of its grid (600 trees, learning rate 0.02). |
| 3 | Added CatBoost as a fourth algorithm (8 candidates, 5-fold CV). | Ordered boosting is often stronger on noisy tabular data. |
| 4 | Ran an exploratory Optuna study (LightGBM, XGBoost, CatBoost and a rank-average ensemble) on train and validation only (`src/models/tune_experiment.py`, `reports/tuning_experiment*.json`). | This tested whether a much larger search would help. It added at most +0.005 validation AUC, and the ensemble added nothing beyond CatBoost alone. |
| 5 | Replaced isotonic calibration with Platt (sigmoid) calibration. | Isotonic calibration produced only about 35 distinct scores. Ties pushed the validation flag rate to 25.7% against the 20% call budget (Module 4 also flagged 21.7% instead of 20%). Sigmoid calibration preserves the ranking and flags exactly 20%. The decision was made on validation data. |
| 6 | Ablation: added the excluded ServiceArea fields back in. | Validation AUC was 0.680 against 0.680 without them, so the ethical exclusion of these income proxies costs no accuracy. |

All runs are in MLflow experiment `retainright-churn-module5`. The champion is registered as `retainright-churn` version 3.

## Revised model comparison (replaces Module 4 Table 4)

Test split, n = 10,210, scored once. Operating point: top 20% of customers by score.

| Model | CV ROC-AUC | Test ROC-AUC | PR-AUC | Top-decile lift | Accuracy | Precision | Recall | F1 | Brier |
|---|---|---|---|---|---|---|---|---|---|
| Majority-class baseline | n/a | 0.500 | 0.288 | 1.00 | 0.712 | 0.000 | 0.000 | 0.000 | 0.288 |
| Logistic regression | 0.654 | 0.649 | 0.419 | 1.73 | 0.688 | 0.440 | 0.306 | 0.361 | 0.234 |
| Random forest | 0.670 | 0.665 | 0.429 | 1.76 | 0.701 | 0.474 | 0.334 | 0.392 | 0.215 |
| XGBoost (wider search) | 0.678 | 0.674 | 0.452 | 1.89 | 0.705 | 0.484 | 0.339 | 0.399 | 0.219 |
| CatBoost | 0.677 | 0.672 | 0.450 | 1.87 | 0.704 | 0.481 | 0.338 | 0.397 | 0.189 |
| **Champion: CatBoost + sigmoid** | n/a | **0.672** | **0.450** | **1.87** | **0.704** | **0.481** | **0.338** | **0.397** | **0.189** |
| Module 4 champion (XGBoost + isotonic) | n/a | 0.671 | 0.438 | 1.87 | 0.700 | 0.473 | 0.357 | 0.407 | 0.189 |

CatBoost was chosen on validation AUC (0.679 against 0.678 for XGBoost), following the rule fixed in Module 4. On test, XGBoost scores 0.002 higher. Both differences are well within sampling noise.

Confusion matrix of the champion (test): TN 6,196, FP 1,072, FN 1,947, TP 995. Module 4: TN 6,099, FP 1,169, FN 1,892, TP 1,050. The Module 4 recall of 0.357 was partly a by-product of flagging 21.7% of customers instead of 20%. At the true 20% budget, precision rises from 0.473 to 0.481.

## Revised bias-mitigation table (replaces Module 4 Table 6)

| Option | Flag rate | Recall | Precision | Age DP / recall | Income DP / recall | Credit DP / recall | Area DP / recall | Passes gate | Needs attribute |
|---|---|---|---|---|---|---|---|---|---|
| None (champion) | 20.2% | 0.338 | 0.481 | 0.87 / 0.79 | 0.87 / 0.92 | 0.69 / 0.80 | 0.72 / 0.73 | No | No |
| Reweighing | 20.1% | 0.330 | 0.474 | 0.92 / 0.76 | 0.90 / 0.94 | 0.76 / 0.85 | 0.72 / 0.72 | No | No |
| ThresholdOptimizer, TPR parity | 45.9% | 0.631 | 0.396 | 0.94 / 0.86 | 0.86 / 0.91 | 0.86 / 0.90 | 0.87 / 0.88 | Yes | Yes |
| ThresholdOptimizer, DP | 46.4% | 0.634 | 0.394 | 0.94 / 0.85 | 0.86 / 0.91 | 0.89 / 0.91 | 0.87 / 0.89 | Yes | Yes |
| **Credit-rating group thresholds, 20% budget** | **20.0%** | **0.331** | **0.478** | **0.93 / 0.80** | **0.88 / 0.89** | **0.84 / 0.84** | **0.72 / 0.75** | **No (area only)** | **Yes** |

The gate is a DP ratio of at least 0.80 and a recall ratio of at least 0.80.

What improved compared with Module 4:

- **Credit rating gap:** with no mitigation, the credit-rating DP ratio rose from 0.64 to 0.69 and the recall ratio from 0.69 to 0.80.
- **Budget-feasible option:** credit-rating group thresholds now pass on age, income and credit rating (credit DP 0.78 → 0.84, recall 0.76 → 0.84), at the same 20% budget and essentially the same precision (0.478). In Module 4 this option failed on credit rating as well as area type.
- **Remaining failure:** area type is the only remaining failure. Rural customers, who also churn more (31.0% against 28.5% for the largest group), are over-selected for a beneficial retention offer: without mitigation, 26.9% of rural customers are flagged against 19.4% of suburban customers. Joint credit × area thresholds lifted the area DP ratio only to 0.79, because the rural group is small (509 test customers) and its thresholds are noisy. This is recorded as a monitored limitation rather than hidden.
- **ThresholdOptimizer:** it still passes only by calling about 46% of customers, which is more than twice the retention team's capacity, so it remains infeasible.

## Why test error cannot be tuned away (evidence for Module 5)

1. **No overfitting to fix.** CV, validation and test AUC agree within 0.007 (0.677 / 0.679 / 0.672). Tuning reduces overfitting; it cannot add signal the fields do not contain.
2. **Learning curve** (`reports/figures/learning_curve_threshold.png`, panel A). Validation AUC rises only from 0.671 to 0.679 as training rows double from 15,314 to 30,627, and the curve is flattening. More data would help slightly; more tuning does not.
3. **Accuracy depends on the cut-off** (panel B). At the 20% call budget, accuracy (0.704) sits just below the majority-class rate (0.712), because the business deliberately trades accuracy for recall. With an accuracy-maximising threshold of 0.55, chosen on validation, test accuracy is 0.722, which beats the baseline. Accuracy is the wrong yardstick at a 28.8% churn rate; lift, recall at budget and PR-AUC are the right ones.
4. **External benchmark.** In the Duke/Teradata tournament on this carrier's data, 44 entries achieved top-decile lift between 1.07 and 3.01 (mean 2.14) at a 1.8% churn base rate (Neslin et al., 2006). Lift is not directly comparable across base rates (the maximum possible lift here is 1/0.288 = 3.47), but the tournament confirms that even expert models leave most churners undetected on these fields.

## Recommendation for Module 5

- **Pilot model:** present v0.5.0 (CatBoost + sigmoid, credit-rating group thresholds) as the pilot model. It is better calibrated to the 20% budget, has higher precision, and passes the fairness gate on three of four attributes.
- **Targets:** state plainly that the AUC 0.70 and lift 2.0 targets from Module 1 are not met (0.672 and 1.87). The learning curve and benchmark show this is a data limit rather than a tuning gap.
- **Next levers:** the levers most likely to reduce error are new data, not new hyperparameters. Examples are recent billing-trend windows, complaint text, network-quality logs at cell level, and the 20,000-row holdout once labelled.
- **Area type:** keep it under monitoring in the pilot (Module 2 RAID).

## Reference

Neslin, S. A., Gupta, S., Kamakura, W., Lu, J., & Mason, C. H. (2006). Defection detection: Measuring and understanding the predictive accuracy of customer churn models. *Journal of Marketing Research, 43*(2), 204–211. https://doi.org/10.1509/jmkr.43.2.204
