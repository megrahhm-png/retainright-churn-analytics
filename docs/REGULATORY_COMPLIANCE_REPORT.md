# Regulatory Compliance Report

This is a student's readiness review, not legal advice or a certification. The data is a public, de-identified U.S.
telecom file (Kaggle, jpacse, 2018), so most duties below would start only when RetainRight uses its own customers' data.

## 1. Summary
| Law | Does it apply? | Position |
|---|---|---|
| FCC CPNI rules, 47 CFR 64 Subpart U | Yes, main U.S. rule for a carrier's call and usage data | Partly ready |
| CCPA / CPRA (California) | Yes, if RetainRight meets a threshold and has California customers | Partly ready |
| GDPR (EU 2016/679) | Only if people in the EU are served or monitored; used here as a design standard | Design aligned |
| HIPAA | **No.** RetainRight is not a health plan, clearinghouse, provider or business associate | Not applicable |
| Tanzania PDPA 2022 | Only if processing takes place in Tanzania or by a Tanzanian controller | Checked for a local roll-out |

## 2. FCC CPNI
| Rule | What the system does | Gap |
|---|---|---|
| Approval for marketing use, s. 64.2007 | The optimizer skips customers with `OptOutMailings = 1` | That field is a mailing preference, **not** CPNI approval. A real approval status is needed before a pilot |
| Approval status known before use, s. 64.2009(a) | Consent check runs before selection | Same gap |
| Campaign records for one year, s. 64.2009(c) | Audit zone keeps records 1,095 days | Record the offer made, once offers are live |
| Notice within five business days if opt-out fails, s. 64.2009(f) | In the incident plan | None |

## 3. GDPR
| Article | Requirement | Evidence |
|---|---|---|
| 5 | Purpose limitation, minimisation, storage limits | Access policy, dropped fields, retention days per zone |
| 13-15 | Tell people about the processing and give access | Public Trust Statement; explanation store by pseudonymous key |
| 17, 21 | Erasure; objection to direct marketing | Deletion by `customer_key`; opted-out customers excluded |
| 22 | Limits on solely automated decisions with legal or similarly significant effects | An agent decides. An offer call is unlikely to be such an effect, but human review is kept |
| 25 | Data protection by design | API refuses protected fields; salted keys; k-anonymity of 5 |
| 33 | Report a breach within 72 hours | Incident Response Plan |
| 35 | Impact assessment | Algorithmic Impact Assessment |

## 4. CCPA / CPRA
| Requirement | Position |
|---|---|
| Know, delete, correct, opt out of sale or sharing | Data is not sold. Deletion by key is designed; a request channel is still to be built |
| Automated decision rules (compliance from January 1, 2027) | They cover "significant decisions" on finance, housing, education, employment and healthcare. A retention offer is outside that list, and an agent decides. Review again if use changes |
| Risk assessment (from January 1, 2026) | Needed if sensitive personal information is processed. The impact assessment is written so it can be reused |

## 5. HIPAA
HHS states that an entity that is neither a covered entity nor a business associate does not have to comply. The data has
no health information. The access, audit-log and breach controls are similar to those HIPAA expects, but **no HIPAA
compliance is claimed**. Selling to a health plan as a business associate would change this.

## 6. Tanzania PDPA 2022
Section 14 requires registration before processing. Section 35 lets people stop direct marketing. Section 36 covers
solely automated decisions with significant effects. Registration would be needed before any use in Tanzania.

## 7. Open actions before a pilot
1. Obtain a CPNI approval field. Owner: Chief Privacy and Compliance Officer.
2. Get legal advice on any credit-group cut-offs. Owner: Legal.
3. Build a customer request channel (access, deletion, objection). Owner: Privacy Officer.
4. Move the explanation store to a managed, access-controlled database. Owner: Data Engineering.

## Sources
- FCC CPNI rules: https://www.ecfr.gov/current/title-47/part-64/subpart-U
- CCPA regulations: https://cppa.ca.gov/regulations/ccpa_updates and statute summary https://oag.ca.gov/privacy/ccpa
- GDPR: https://eur-lex.europa.eu/eli/reg/2016/679/oj/eng
- HIPAA: https://www.hhs.gov/hipaa/for-professionals/covered-entities/index.html
- PDPA: https://pdpc.go.tz/documents/3/PERSONAL_DATA_PROTECTION_ACT_2022.pdf
