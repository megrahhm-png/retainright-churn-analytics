# Algorithmic Impact Assessment

System: RetainRight churn model v0.5.0. Structure follows the map, measure and manage functions of the NIST AI RMF
(https://doi.org/10.6028/NIST.AI.100-1) and the content expected of a GDPR Article 35 assessment.

## 1. Purpose and decision
The system ranks postpaid customers by their chance of leaving within 31 to 60 days. A retention agent sees the rank and
three reasons, and decides whether to call. The outcome is an offer of help. It does not set prices, deny service,
judge credit or end a contract.

## 2. Who is affected
| Group | Possible benefit | Possible harm | Size of evidence |
|---|---|---|---|
| Flagged customers | A relevant offer | Unwanted contact; feeling watched | About 52% of flagged test customers would have stayed |
| Customers not flagged | None | Missing help they needed | 1,947 of 2,942 leavers missed (66%) |
| Customers with low credit ratings | Same as others | Called less often | 5-Low flagged 14.8% vs 23.0% for 1-Highest (20,000 holdout customers) |
| Rural customers | Called more often | Other groups called less | 24.7% vs 19.5% suburban (holdout) |
| Retention agents | Clear reasons | Over-reliance on the score | Override log available |

## 3. Severity and likelihood
| Impact | Severity | Likelihood | Rating | Main mitigation |
|---|---|---|---|---|
| Unequal access to offers by credit rating | Medium | High (seen in every batch) | **High** | No live use; monthly audit; Committee decision |
| Use of call data beyond its purpose | High | Low | Medium | Access policy, purpose field in each audit record |
| Manipulative offers | Medium | Low | Medium | Offers must match a real service problem |
| Wrong reasons shown | Medium | Low | Low | SHAP on the scoring model; LIME cross-check |
| Weak value for customers and firm | Medium | High | **High** | Randomised pilot before any scale-up |

The gap has a partial explanation: customers rated 5-Low also leave less often (22.1% vs 30.8% for 1-Highest). That is
context for the Committee. It is not an exemption from the gate.

## 4. Necessity and proportionality
- Is the data needed? 13 household fields and the metro fields were dropped. Demographics are kept only for audits.
- Is a complex model needed? CatBoost beats logistic regression by 0.024 AUC. This is modest but passes the Module 1 rule.
- Is there a less intrusive option? Calling by bill size uses less data but reaches 567 leavers instead of 988.

## 5. Conclusion
Residual risk is **high until the fairness gaps are decided**, so the system is limited to a shadow period. Reassess
before a pilot, after any material change to the model or its inputs, and at least yearly.
