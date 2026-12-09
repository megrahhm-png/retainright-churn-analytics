# RetainRight Technical RAID Log (v1, Module 2)

Score = Likelihood x Impact (1-25). Critical >= 15, High 9-14, Medium 4-8, Low 1-3.

| ID | Type | Description | Module 1 ref | Score | Mitigation | Owner | Status |
|---|---|---|---|---|---|---|---|
| R-01 | Risk | Published file over-represents churners (28.8%), so raw probabilities and campaign value are inflated | Sec 1, Sec 5 | 16 | Calibrate (isotonic) and rescale to a Finance-confirmed base rate; report lift and rank, not raw probability | Data Scientist | Open |
| R-02 | Risk | Proxy bias: area type, service area or credit rating stand in for income (Rural churn 31.7% vs Suburban 28.1%) | Table 4 ER1 | 12 | Hold protected fields out of X; proxy-correlation test; Fairlearn ratio >=0.80 release gate | Analytics Lead | Open |
| R-03 | Risk | Leakage: retention-team fields may be logged close to the churn decision (45.0% churn among callers) | Sec 4, Sec 5 | 12 | Check timing in Cell2Cell documentation; train with and without these fields; keep only if timing is safe | Data Scientist | Open |
| R-04 | Risk | CPNI misuse or re-identification of call-usage data | Table 4 ER2, ER6 | 10 | Pseudonymized IDs; raw data blocked from Git; role-based access; consent flag before contact | Privacy Officer | Mitigating |
| R-05 | Risk | Data from early 2000s (pre-smartphone) limits generalization; drift after deployment | Sec 5, Table 4 ER7 | 12 | State limits in model card; Evidently monthly drift; retrain at least quarterly | Data Scientist | Open |
| R-06 | Risk | Automation bias: agents follow scores blindly and ignore low-score customers | Table 4 ER5 | 9 | Human-in-the-loop; logged overrides; agent training on reason codes | Retention Lead | Open |
| A-01 | Assumption | Offer-acceptance rates can be set by scenario because no real offer-response data exists | Sec 5 | 16 | Conservative/base/optimistic sensitivity runs in M4-M5; replace with pilot data | Analytics Lead | Open |
| A-02 | Assumption | Finance supplies customer lifetime value and offer costs for the expected-value formula | Table 2 (Finance), Sec 4 | 12 | Agree value proxy (MonthlyRevenue x expected tenure) with Finance in Sprint 2 | Finance Partner | Open |
| A-03 | Assumption | Logistic regression baseline can reach ROC-AUC >=0.70 on this hard dataset | Table 1 | 12 | Feature engineering first; XGBoost challenger; agree fallback target with sponsor if missed | Data Scientist | Open |
| A-04 | Assumption | Kaggle licence "unknown" permits non-commercial academic use with attribution | Sec 1 | 6 | Cite jpacse (2018) and Duke/Teradata source; no redistribution of raw files in Git | Analytics Lead | Mitigating |
| I-01 | Issue | Holdout file has 0 of 20,000 churn labels, so it cannot be used for evaluation | Sec 5 (holdout labels) | 15 | Carve stratified 60/20/20 train/validation/test split from the 51,047-row file; use holdout for scoring demo only | Data Scientist | Mitigating |
| I-02 | Issue | HandsetPrice is "Unknown" for 28,982 rows (56.8%); MaritalStatus "Unknown" for 19,700 | Sec 1 (Unknown codes) | 15 | Keep "Unknown" as its own category plus missing flag; do not impute a price | Data Scientist | Mitigating |
| I-03 | Issue | 156 rows lack the revenue/usage block; 367 lack % change; 909 lack household age; 76 negative handset ages | Sec 1 (missing values) | 10 | Drop 156 rows (0.3%); median impute with flags; clip negatives; Pandera rules | Data Scientist | Open |
| I-04 | Issue | Class imbalance: 14,711 churners vs 36,336 non-churners | Sec 1 | 8 | Stratified splits; class weights; report PR-AUC and top-decile lift | Data Scientist | Mitigating |
| D-01 | Dependency | Kaggle API token and stable dataset availability for reproducible ingest | Table 3 (M3) | 6 | Store token outside Git; DVC-hash raw files on first download | Data Engineer | Mitigating |
| D-02 | Dependency | Azure Blob / Container Apps credits for storage and the scoring API | Sec 5 (cloud credits) | 9 | Every stage also runs locally; Docker image tested on laptop | IT / Data Engineering | Open |
| D-03 | Dependency | AI Ethics and Data Privacy Committee gate reviews (M2, M4, pre-deployment) | Table 2 | 8 | Gates booked at end of Sprints 1, 3 and 4 on the project board | Privacy Officer | Open |
| D-04 | Dependency | Ethics-approved offer catalogue and budget from Marketing for the optimizer | Table 4 ER3, Sec 4 | 12 | Draft catalogue (5 actions) reviewed in Sprint 3; budget set in params.yaml | Marketing Manager | Open |
