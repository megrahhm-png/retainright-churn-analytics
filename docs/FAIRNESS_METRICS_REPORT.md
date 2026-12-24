# Fairness Metrics Report, v0.5.0

Raw output: `reports/fairness_report.json`. The v0.4.0 report is in tag `v0.4.0-module4`; its raw output is in
`reports/module4_snapshot/`.

## What is tested
Being flagged for a retention call is treated as a benefit, so being missed is the harm. Four attributes are tested: age,
income, credit rating and area type. They are held in a restricted zone and joined only for this audit.
The gate from Module 1 needs a selection ratio **and** a recall ratio of at least 0.80. Groups under 50 are left out.

## Results (test split, n = 10,210)
| Attribute | Demographic parity ratio | 95% interval | Recall ratio | Equalized odds difference | Disparate impact vs largest group | Gate |
|---|---|---|---|---|---|---|
| Age band | 0.87 | | 0.79 (0.57-0.86) | 0.076 | 0.94 | Fail |
| Income band | 0.87 | | 0.92 | 0.028 | 0.87 | Pass |
| Credit rating | 0.69 | 0.55-0.76 | 0.798 | 0.076 | 0.82 | Fail |
| Area type | 0.72 | 0.59-0.82 | 0.73 | 0.116 | 0.94 | Fail |

The simple four-fifths test against the largest group passes everywhere. The Charter's stricter test, lowest against
highest group, does not. The stricter test is the one that decides.

## From pipeline warning to model outcome
| Attribute | Module 3 data check | Module 5 model result | Lesson |
|---|---|---|---|
| Credit rating | Review (ratio 0.71) | Fails | Warning confirmed |
| Age | Review (29.0% unknown) | Fails on recall | Warning confirmed |
| Income | Review (25.1% unknown) | Passes | Missing data did not turn into a gap |
| Area type | **Passed** | **Fails** | A clean data check does not prove a fair model |

## Mitigation tested
| Option | Attributes passing | Flagged | Decision |
|---|---|---|---|
| No change (released) | 1 of 4 | 20.2% | Released for shadow use only |
| Reweighing | 1 of 4 | about 20% | No gain |
| ThresholdOptimizer | 4 of 4 | about 46% | Rejected: more than twice the call budget |
| Cut-offs by credit group | 3 of 4 (area 0.72 / 0.75) | about 20% | **Switched off:** uses a protected attribute, which the Charter forbids |

## After release: does the gap persist?
Yes. In six batches (four of 5,000 unlabelled customers, two of 5,105 test customers) the credit-rating selection ratio
is 0.57 to 0.71. Pooled over 20,000 customers it is 0.64: 5-Low is flagged 14.8% of the time and 1-Highest 23.0%. Part of
this follows real behaviour, since 5-Low customers leave less often.

## Open decision for the Committee
1. Accept the credit-rating gap because it follows lower risk, with written reasons;
2. grant a Charter exception for credit-group cut-offs after legal review; or
3. do not deploy.
