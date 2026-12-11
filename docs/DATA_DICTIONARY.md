# RetainRight Preliminary Data Dictionary (Cell2Cell, 58 fields)

Sources: `cell2celltrain.csv` (51,047 rows, labelled) and `cell2cellholdout.csv` (20,000 rows, `Churn` blank). Profiles computed from the actual files (jpacse, 2018). Full version with formulas: `RetainRight_RAID_Log_and_Data_Dictionary.xlsx`.


> **Module 3 update (Dec 11, 2026):** rules below are now implemented in code. Two were tightened after building against the data:
> (1) "winsorize 1%/99%" is replaced by an upper cap at the training 99.9th percentile on `MonthlyRevenue`, `MonthlyMinutes`, `OverageMinutes` and `TotalRecurringCharge` only; scaling moves to the Module 4 model pipeline;
> (2) `AgeHH1 = 0` (13,917 train rows) and `IncomeGroup = 0` (12,835) are treated as Unknown, not as values.
> Derived fields, lineage and anonymization outputs are documented in `docs/DATA_LINEAGE.md` and `docs/ANONYMIZATION_PLAN.md`.

| # | Field | Group | Type | Missing (train) | Privacy class | Model role | Preprocessing rule |
|---|---|---|---|---|---|---|---|
| 1 | `CustomerID` | Identifier | Integer | 0 | Direct identifier | Identifier | Pseudonymize (salted SHA-256); never a feature |
| 2 | `Churn` | Target | Binary (Yes/No) | 0 | Customer account data | Target | Map Yes/No to 1/0; stratify splits; blank in holdout |
| 3 | `MonthlyRevenue` | Billing & Revenue | Numeric | 156 | Financial | Model feature | Median impute + missing flag; winsorize 1%/99% |
| 4 | `MonthlyMinutes` | Usage (CPNI) | Numeric | 156 | CPNI | Model feature | Median impute + missing flag; winsorize 1%/99% |
| 5 | `TotalRecurringCharge` | Billing & Revenue | Numeric | 156 | Financial | Model feature | Median impute + missing flag; winsorize 1%/99% |
| 6 | `DirectorAssistedCalls` | Usage (CPNI) | Numeric | 156 | CPNI | Model feature | Median impute + missing flag; winsorize 1%/99% |
| 7 | `OverageMinutes` | Billing & Revenue | Numeric | 156 | Financial | Model feature | Median impute + missing flag; winsorize 1%/99% |
| 8 | `RoamingCalls` | Usage (CPNI) | Numeric | 156 | CPNI | Model feature | Median impute + missing flag; winsorize 1%/99% |
| 9 | `PercChangeMinutes` | Usage (CPNI) | Numeric | 367 | CPNI | Model feature | Median impute; derive usage-decline flag |
| 10 | `PercChangeRevenues` | Billing & Revenue | Numeric | 367 | Financial | Model feature | Median impute + missing flag; winsorize 1%/99% |
| 11 | `DroppedCalls` | Network Quality (CPNI) | Numeric | 0 | CPNI | Model feature | Winsorize 1%/99%; scale for logistic regression |
| 12 | `BlockedCalls` | Network Quality (CPNI) | Numeric | 0 | CPNI | Model feature | Winsorize 1%/99%; scale for logistic regression |
| 13 | `UnansweredCalls` | Usage (CPNI) | Numeric | 0 | CPNI | Model feature | Winsorize 1%/99%; scale for logistic regression |
| 14 | `CustomerCareCalls` | Care & Retention | Numeric | 0 | Customer account data | Model feature | Winsorize 1%/99%; scale for logistic regression |
| 15 | `ThreewayCalls` | Usage (CPNI) | Numeric | 0 | CPNI | Model feature | Winsorize 1%/99%; scale for logistic regression |
| 16 | `ReceivedCalls` | Usage (CPNI) | Numeric | 0 | CPNI | Model feature | Winsorize 1%/99%; scale for logistic regression |
| 17 | `OutboundCalls` | Usage (CPNI) | Numeric | 0 | CPNI | Model feature | Winsorize 1%/99%; scale for logistic regression |
| 18 | `InboundCalls` | Usage (CPNI) | Numeric | 0 | CPNI | Model feature | Winsorize 1%/99%; scale for logistic regression |
| 19 | `PeakCallsInOut` | Usage (CPNI) | Numeric | 0 | CPNI | Model feature | Winsorize 1%/99%; scale for logistic regression |
| 20 | `OffPeakCallsInOut` | Usage (CPNI) | Numeric | 0 | CPNI | Model feature | Winsorize 1%/99%; scale for logistic regression |
| 21 | `DroppedBlockedCalls` | Network Quality (CPNI) | Numeric | 0 | CPNI | Model feature | Winsorize 1%/99%; scale for logistic regression |
| 22 | `CallForwardingCalls` | Usage (CPNI) | Numeric | 0 | CPNI | Model feature | Winsorize 1%/99%; scale for logistic regression |
| 23 | `CallWaitingCalls` | Usage (CPNI) | Numeric | 0 | CPNI | Model feature | Winsorize 1%/99%; scale for logistic regression |
| 24 | `MonthsInService` | Account & Tenure | Integer | 0 | Customer account data | Model feature | Derive contract-window band (11-16 months) |
| 25 | `UniqueSubs` | Account & Tenure | Integer | 0 | Customer account data | Model feature | Winsorize 1%/99%; scale for logistic regression |
| 26 | `ActiveSubs` | Account & Tenure | Integer | 0 | Customer account data | Model feature | Winsorize 1%/99%; scale for logistic regression |
| 27 | `ServiceArea` | Household Demographic | Categorical | 24 | Sensitive demographic | Excluded (proxy test) | Excluded from X; test correlation with churn score |
| 28 | `Handsets` | Handset | Numeric | 1 | Customer account data | Model feature | Median impute + missing flag; winsorize 1%/99% |
| 29 | `HandsetModels` | Handset | Numeric | 1 | Customer account data | Model feature | Median impute + missing flag; winsorize 1%/99% |
| 30 | `CurrentEquipmentDays` | Handset | Numeric | 1 | Customer account data | Model feature | Clip negatives to 0; derive handset-age band |
| 31 | `AgeHH1` | Protected / Proxy | Numeric | 909 | Sensitive demographic | Fairness audit only | Hold out of X; band for Fairlearn audit |
| 32 | `AgeHH2` | Protected / Proxy | Numeric | 909 | Sensitive demographic | Fairness audit only | Hold out of X; band for Fairlearn audit |
| 33 | `ChildrenInHH` | Household Demographic | Binary (Yes/No) | 0 | Sensitive demographic | Excluded (proxy test) | Excluded from X; test correlation with churn score |
| 34 | `HandsetRefurbished` | Handset | Binary (Yes/No) | 0 | Customer account data | Model feature | One-hot encode |
| 35 | `HandsetWebCapable` | Handset | Binary (Yes/No) | 0 | Customer account data | Model feature | One-hot encode |
| 36 | `TruckOwner` | Household Demographic | Binary (Yes/No) | 0 | Sensitive demographic | Excluded (proxy test) | Excluded from X; test correlation with churn score |
| 37 | `RVOwner` | Household Demographic | Binary (Yes/No) | 0 | Sensitive demographic | Excluded (proxy test) | Excluded from X; test correlation with churn score |
| 38 | `Homeownership` | Household Demographic | Categorical | 0 | Sensitive demographic | Excluded (proxy test) | Excluded from X; test correlation with churn score |
| 39 | `BuysViaMailOrder` | Household Demographic | Binary (Yes/No) | 0 | Sensitive demographic | Excluded (proxy test) | Excluded from X; test correlation with churn score |
| 40 | `RespondsToMailOffers` | Household Demographic | Binary (Yes/No) | 0 | Sensitive demographic | Excluded (proxy test) | Excluded from X; test correlation with churn score |
| 41 | `OptOutMailings` | Consent / Contact | Binary (Yes/No) | 0 | Consent | Contact constraint | Remove opted-out customers from mail contact list |
| 42 | `NonUSTravel` | Household Demographic | Binary (Yes/No) | 0 | Sensitive demographic | Excluded (proxy test) | Excluded from X; test correlation with churn score |
| 43 | `OwnsComputer` | Household Demographic | Binary (Yes/No) | 0 | Sensitive demographic | Excluded (proxy test) | Excluded from X; test correlation with churn score |
| 44 | `HasCreditCard` | Household Demographic | Binary (Yes/No) | 0 | Sensitive demographic | Excluded (proxy test) | Excluded from X; test correlation with churn score |
| 45 | `RetentionCalls` | Care & Retention | Integer | 0 | Customer account data | Model feature (leakage check) | Confirm timing vs churn date before use (RAID R-03) |
| 46 | `RetentionOffersAccepted` | Care & Retention | Integer | 0 | Customer account data | Model feature (leakage check) | Confirm timing vs churn date before use (RAID R-03) |
| 47 | `NewCellphoneUser` | Account & Tenure | Binary (Yes/No) | 0 | Customer account data | Model feature | One-hot encode |
| 48 | `NotNewCellphoneUser` | Account & Tenure | Binary (Yes/No) | 0 | Customer account data | Model feature | One-hot encode |
| 49 | `ReferralsMadeBySubscriber` | Care & Retention | Integer | 0 | Customer account data | Model feature | Winsorize 1%/99%; scale for logistic regression |
| 50 | `IncomeGroup` | Protected / Proxy | Integer | 0 | Sensitive demographic | Fairness audit only | Hold out of X; band for Fairlearn audit |
| 51 | `OwnsMotorcycle` | Household Demographic | Binary (Yes/No) | 0 | Sensitive demographic | Excluded (proxy test) | Excluded from X; test correlation with churn score |
| 52 | `AdjustmentsToCreditRating` | Billing & Revenue | Integer | 0 | Financial | Model feature | Winsorize 1%/99%; scale for logistic regression |
| 53 | `HandsetPrice` | Handset | Categorical | 0 | Customer account data | Model feature | Keep "Unknown" as category + missing flag |
| 54 | `MadeCallToRetentionTeam` | Care & Retention | Binary (Yes/No) | 0 | Customer account data | Model feature (leakage check) | Confirm timing vs churn date before use (RAID R-03) |
| 55 | `CreditRating` | Protected / Proxy | Categorical | 0 | Sensitive demographic | Fairness audit only | Hold out of X; band for Fairlearn audit |
| 56 | `PrizmCode` | Protected / Proxy | Categorical | 0 | Sensitive demographic | Fairness audit only | Hold out of X; band for Fairlearn audit |
| 57 | `Occupation` | Household Demographic | Categorical | 0 | Sensitive demographic | Excluded (proxy test) | Excluded from X; test correlation with churn score |
| 58 | `MaritalStatus` | Household Demographic | Categorical | 0 | Sensitive demographic | Excluded (proxy test) | Excluded from X; test correlation with churn score |
