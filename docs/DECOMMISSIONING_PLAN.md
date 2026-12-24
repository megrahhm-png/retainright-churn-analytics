# Decommissioning Plan

## When to retire the model
- Fairness gate still failing 6 months after the first escalation.
- AUC below 0.62 for two labelled batches: this is no longer clearly better than simple rules.
- The pilot shows no churn reduction, or negative net value.
- The law or the Charter no longer allows the use, or a better system replaces it.

## Steps
| Step | Action | Owner | By |
|---|---|---|---|
| 1 | Committee records the decision and reason | Analytics Lead | Day 0 |
| 2 | Tell agents and return to the current rule (highest bill) | Head of Retention | Day 5 |
| 3 | Turn off the API, both dashboards and scheduled jobs; revoke keys and the hashing salt | Data Engineer | Day 10 |
| 4 | Archive in MLflow: set the model to archived, keep the model card and final reports | Data Scientist | Day 15 |
| 5 | Delete raw and interim data now; processed and fairness data after 730 days | Data Engineer | Day 30 |
| 6 | Keep audit log and explanation store for 1,095 days, then run `explanation_store.purge()` | Privacy Officer | Year 3 |
| 7 | Update the Public Trust Statement and publish the lessons learned | Privacy Officer | Day 30 |

Deleting the salt makes customer keys impossible to link back, which supports the final deletion. Check that no other
system still calls `/predict` before step 3. A certificate of deletion is signed by the Privacy Officer.
