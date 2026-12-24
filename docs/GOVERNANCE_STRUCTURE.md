# Ethical Governance Structure

```mermaid
flowchart TD
  B[Executive sponsor: Chief Customer Officer] --> C[AI Ethics and Data Privacy Committee<br/>Chair: Chief Privacy and Compliance Officer<br/>Legal, Risk, customer advocate, analytics lead]
  C -->|approve, limit or stop| M[Model owner: Analytics Lead]
  M --> D[Data Scientist: model, drift, retraining]
  M --> E[Data Engineer: pipeline, API, stores]
  C --> A[Fairness Auditor: restricted attributes, audit only]
  M --> R[Head of Customer Retention: agents, overrides]
  R -->|override reasons| A
  A -->|monthly report| C
```

## Decision rights
| Decision | Prepares | Decides | Must be consulted |
|---|---|---|---|
| Move from shadow to pilot, or pilot to roll-out | Analytics Lead | Committee | Legal, Retention, Finance |
| Promote a retrained model | Data Scientist | Committee | Fairness Auditor |
| Use a protected attribute in any decision | Analytics Lead | Committee, by written Charter exception | Legal |
| Pause the model at once | Anyone in the structure | Analytics Lead or Privacy Officer, alone | Committee told within one business day |
| Add an offer type | Marketing Manager | Committee | Customer advocate |
| Decommission | Analytics Lead | Executive sponsor and Committee | Data Engineer |

## Rhythm
- Monthly: monitoring results, override reasons and complaints.
- Quarterly: retraining result, risk register, access review.
- Yearly: impact assessment, compliance report and this structure.

## Independence
The Fairness Auditor does not report to the model owner. Only that role can read protected attributes
(`configs/access_policy.yaml`). The data scientist cannot read them, and the pipeline can write but not read them.

## Current status
Roles are defined for a simulated client. No committee has been appointed, so the decisions in
`DECISION_LOG.md` marked "Committee" remain open.
