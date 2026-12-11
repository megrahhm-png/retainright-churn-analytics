# Data Lineage: raw extracts to analysis-ready tables

```mermaid
flowchart LR
  A[cell2celltrain.csv<br/>51,047 x 58] --> C
  B[cell2cellholdout.csv<br/>20,000 x 58] --> C
  C[ingest<br/>71,047 x 59] --> D[anonymize<br/>71,047 x 46]
  D --> E[clean<br/>71,047 x 52]
  E --> F[transform<br/>71,047 x 60]
  F --> G[integrate<br/>71,047 x 64]
  G --> H[churn_features.parquet<br/>71,047 x 60]
  G --> I[fairness_attributes.parquet<br/>71,040 x 5, restricted]
  H --> J[dashboard_segment_feed.parquet<br/>334 segments x 6]
```

| Stage | Rows | Columns | Change in columns |
|---|---|---|---|
| ingest | 71,047 | 59 | + `source_file` |
| anonymize | 71,047 | 46 | - `CustomerID`, `ServiceArea`, `AgeHH1`, `AgeHH2`, `IncomeGroup`, `PrizmCode`, 12 other excluded fields; + `customer_key`, `service_metro`, `hh_age_band`, `income_band`, `area_type` |
| clean | 71,047 | 52 | + 3 `*_was_negative`, `handset_price_unknown`, `usage_missing`, `change_missing` |
| transform | 71,047 | 60 | + 8 engineered drivers |
| integrate | 71,047 | 60 | + 3 metro aggregates, `split`; protected attributes (4) moved to the restricted table |

Every stage writes a `transform` record with input/output counts, removed/added columns and the output SHA-256 to
`logs/privacy_audit.jsonl`; `reports/pipeline_manifest.json` stores the same chain for each run.

## Derived fields added in Module 3

| Field | Rule | Source | Why (Module 2 root cause) |
|---|---|---|---|
| `customer_key` | first 16 hex of SHA-256(salt:CustomerID) | CustomerID | Pseudonymous join key |
| `service_metro` | first 3 letters of ServiceArea; metros < 100 customers -> OTH | ServiceArea | Network ops aggregates without exact location |
| `hh_age_band` | 18-34 / 35-49 / 50-64 / 65+ / Unknown (0 or blank) | AgeHH1 | Fairness audit only |
| `income_band` | 1-3 Low, 4-6 Middle, 7-9 High, 0 Unknown | IncomeGroup | Fairness audit only |
| `area_type` | PrizmCode | PrizmCode | Fairness audit only |
| `handset_over_1yr` | CurrentEquipmentDays > 365 | CurrentEquipmentDays | Ageing handsets (33.4% vs 25.3% churn) |
| `contract_window_11_16` | MonthsInService 11-16 | MonthsInService | Contract-window spike (35.1%) |
| `tenure_band` | 0-10, 11-16, 17-24, 25-36, 37+ | MonthsInService | Dashboard segment |
| `minutes_falling_sharply` | PercChangeMinutes <= -83 (lowest quartile) | PercChangeMinutes | Usage decline (32.1%) |
| `any_care_call` | CustomerCareCalls > 0 | CustomerCareCalls | Reactive retention |
| `drop_block_per_100_min` | 100 x DroppedBlockedCalls / (MonthlyMinutes + 1) | Network fields | Tests the network hypothesis on a rate basis |
| `overage_share`, `revenue_per_minute` | ratios to MonthlyMinutes + 1 | Billing fields | Plan fit |
| `usage_missing`, `change_missing`, `handset_price_unknown`, `*_was_negative` | 0/1 flags | Cleaning | Missingness kept as signal |
| `metro_customers`, `metro_avg_dropped_calls`, `metro_avg_revenue` | per-metro aggregates, no target used | Integration | Network context |
| `split` | stratified 60/20/20 (seed 42); holdout -> holdout_scoring | Churn | RAID I-01 |
