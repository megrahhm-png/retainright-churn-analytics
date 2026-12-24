# Incident Response Plan for Ethical and Technical Failures

## Levels
| Level | Examples | First action | Decision-maker |
|---|---|---|---|
| 1 Critical | Data breach; opted-out customers contacted; protected field used in scoring; explanation chain broken | Stop scoring within 1 hour | Privacy Officer |
| 2 High | Fairness ratio below 0.80 twice in a row; PSI above 0.20; reasons shown are wrong | Freeze the call list within 1 business day | Analytics Lead |
| 3 Moderate | One fairness warning; live check fails; override rate outside range | Investigate within 5 business days | Data Scientist |

## Steps
1. **Detect.** Monitoring alert, daily live check, agent override, complaint or audit.
2. **Contain.** Pause the API service on the host. The call list falls back to the current rule (highest bill), which
   needs no model.
3. **Preserve.** Copy the explanation store and audit log. Run `GET /audit/verify` and save the result.
4. **Assess.** Who was affected, for how long, and was anyone treated worse? The Fairness Auditor leads.
5. **Notify.** GDPR breach: authority within 72 hours. FCC opt-out failure: written notice within five business days.
   CPNI breach: follow 47 CFR 64.2011. Customers: plain-language notice, with a remedy such as making the missed offer.
6. **Fix.** Correct, add a test that would have caught it, retrain if needed, and pass the model gate again.
7. **Learn.** Review within 10 business days. Update the risk register. No blame for the person who raised it.

## Drill
The simulated stress batch S1 exercises steps 1 and 2: phones 240 days older, minutes down 40% and dropped calls doubled.
The rules flagged score drift, five input drifts and a 72.5% call list. Repeat every six months.

## Open incident at release
| ID | Finding | Level | Status |
|---|---|---|---|
| INC-01 | Credit-rating selection ratio below 0.80 in all six real batches (pooled 0.64, n = 20,000) | 2 | Contained: scores are not acted on. Waiting for a Committee decision |
