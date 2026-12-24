# Ethical Risk Register

Module 1 Table 4 risks (ER1 to ER7), closed out for the final release. Delivery risks are in `RAID_LOG.md`.

| ID | Risk | Owner | Control | Evidence | Status, December 24, 2026 |
|---|---|---|---|---|---|
| ER1 | Proxy bias | Analytics Lead | Protected and metro fields excluded; proxy check; fairness gate | Demographics explain at most 1.0% of score variance, yet only 1 of 4 attributes pass | **Open, high.** Blocks live use |
| ER2 | CPNI misuse | Privacy Officer | Zones, default-deny roles, salted keys, audit log | `configs/access_policy.yaml`; 2 denied attempts logged in Module 3 | Controlled |
| ER3 | Manipulative offers | Marketing Manager | An offer is allowed only if the problem exists | Optimizer eligibility test | Controlled in code; catalogue not yet approved |
| ER4 | Opacity | Analytics Lead | SHAP reasons, model card, explanation store | 100% of flags have three reasons | Controlled |
| ER5 | Automation bias | Retention Lead | Agent decides; overrides logged with coded reasons | `/override` endpoint and test | Built; needs agent training |
| ER6 | Regulatory non-compliance | Compliance Officer | Opted-out customers excluded; compliance report | Optimizer consent test | **Open.** CPNI approval field missing |
| ER7 | Model drift | Data Scientist | PSI, AUC and fairness monitoring; retraining job | Highest real PSI below 0.01; stress test fires | Controlled; validity on current data unknown |

New risks found during integration:
| ID | Risk | Response |
|---|---|---|
| ER8 | Bias fix uses a protected attribute (credit-group cut-offs) | Switched off; Charter exception needed |
| ER9 | Credit-adjacent input `AdjustmentsToCreditRating` | 6 of 10,210 decisions affected; remove at next retrain |
