# Bias Detection Report (representation bias, real data run)

Suite: `src/fairness/representation.py` (Fairlearn 0.10 MetricFrame). Labelled rows audited: 51,041; holdout rows: 19,999.

| Attribute | Group | Share of labelled rows | Train/holdout ratio | Split ratio | Churn base rate |
|---|---|---|---|---|---|
| hh_age_band | 18-34 | 20.1% | 1.00 | 0.99 | 30.4% |
| hh_age_band | 35-49 | 27.7% | 1.00 | 0.98 | 27.7% |
| hh_age_band | 50-64 | 19.7% | 0.99 | 0.99 | 27.5% |
| hh_age_band | 65+ | 3.3% | 1.02 | 0.95 | 24.9% |
| hh_age_band | Unknown | 29.0% | 1.01 | 0.98 | 30.1% |
| income_band | High | 27.5% | 0.98 | 0.99 | 28.8% |
| income_band | Low | 12.2% | 0.98 | 0.95 | 27.9% |
| income_band | Middle | 35.1% | 1.00 | 1.00 | 28.2% |
| income_band | Unknown | 25.1% | 1.02 | 0.99 | 30.2% |
| CreditRating | 1-Highest | 16.7% | 0.98 | 0.99 | 30.8% |
| CreditRating | 2-High | 37.2% | 1.01 | 0.99 | 30.1% |
| CreditRating | 3-Good | 16.5% | 1.00 | 0.98 | 31.0% |
| CreditRating | 4-Medium | 10.5% | 1.02 | 0.93 | 26.1% |
| CreditRating | 5-Low | 12.7% | 0.97 | 0.99 | 22.1% |
| CreditRating | 6-VeryLow | 2.3% | 0.99 | 0.84 | 27.4% |
| CreditRating | 7-Lowest | 4.1% | 1.00 | 0.93 | 28.9% |
| area_type | Other | 48.3% | 1.00 | 0.99 | 28.6% |
| area_type | Rural | 4.8% | 0.99 | 0.91 | 31.7% |
| area_type | Suburban | 32.1% | 1.00 | 0.98 | 28.1% |
| area_type | Town | 14.9% | 1.01 | 0.97 | 30.0% |

## Flags for the AI Ethics and Data Privacy Committee

* **hh_age_band** (review): Unknown = 29.0% (missing not at random check)
* **income_band** (review): Unknown = 25.1% (missing not at random check)
* **CreditRating** (review): churn base-rate ratio 0.71 < 0.8
* **area_type** (pass): no flags

Interpretation: every group keeps its share between training and the independent holdout (ratios 0.97-1.02) and
across the 60/20/20 split (min/max ratio 0.84 or higher), so there is no sampling bias. The risks are (1) large Unknown
shares for age (29.0%) and income (25.1%), which must be audited as their own groups, and (2) a credit-rating base-rate
ratio of 0.71 (5-Low 22.1% vs 3-Good 31.0%), which the Module 4 fairness gate must check on predictions, not just labels.

k-anonymity (k = 5) in the restricted fairness table: 80 classes / 179 records below k before suppression; 0 after
(309 cells set to `Suppressed`, 7 records withheld).
