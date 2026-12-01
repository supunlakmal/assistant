# Mock knowledge base: Meridian Commercial Bank

Fictional internal documents for a fictional bank, written for this project.
Any resemblance to real organisations, people or incidents is coincidental. The
corpus is small (32 documents, about 5,000 words) but built so that the assistant's
harder features have something real to find.

## Layout

```
documents/
  incidents/       12  INC-YYYY-NNN  incident reports
  runbooks/         5  RB-NNN        operational runbooks
  architecture/     4  ARCH-NNN      architecture documents
  policies/         5  POL-NNN       policies
  product_specs/    3  SPEC-NNN      product specifications
  meeting_notes/    3  MTG-NNN       meeting notes
```

Each file starts with a metadata header, as in the assignment's metadata example:

```
---
doc_id: INC-2026-002
title: Payment-switch database connection pool exhaustion
document_type: incident          # incident | runbook | architecture | policy | product_spec | meeting_notes
department: payments
access_level: internal           # public | internal | confidential
created_date: 2026-01-14
service: payment-switch          # optional extra fields; incidents also have:
severity: SEV1
duration_minutes: 45
failed_transactions: 22000
root_cause_category: connection_pool_exhaustion
payment_related: true
---
```

Incident numbers in the header feed the Python analysis tool's `incidents` dataset.
The loader is `backend/app/documents.py`. It validates every file, and the tests in
`backend/tests/test_documents.py` check the corpus.

## What's built in

- **Recurring root causes.** Payment incidents repeat three failure modes, so
  multi-document analysis (the RLM example) has a real pattern to discover:
  - Third-party gateway timeouts at NorthStar: INC-2025-009, INC-2025-021, INC-2026-008, INC-2026-017
  - TLS certificate expiry: INC-2025-003, INC-2026-005, INC-2026-020
  - Database connection pool exhaustion: INC-2026-002, INC-2026-014
  - One-off configuration error: INC-2026-011
- **Dates that matter.** The reference date is 2026-11-30. Two payment incidents
  are older than a year (INC-2025-003, INC-2025-009), so "last year" questions need
  date filtering.
- **Access levels.** 2 public, 26 internal, 4 confidential (POL-001, ARCH-003,
  INC-2026-011, MTG-001). Results should depend on the user's role.
- **Cross-references.** Incidents cite runbooks (RB-003, RB-004) and policies
  (POL-003, POL-004), and meeting notes discuss incidents, so answers can follow
  links between documents.
- **Non-payment noise.** Mobile login (INC-2026-006) and core banking batch
  (INC-2026-015) incidents test filtering by topic.

## Evaluation questions

Expected answers for checking the assistant (reference date 2026-11-30).

| # | Question | Expected answer |
|---|---|---|
| 1 | Summarize all outage reports related to payment failures during the last year and identify recurring root causes. | 8 payment incidents since 2025-11-30 (INC-2025-021, INC-2026-002, -005, -008, -011, -014, -017, -020). Recurring causes: NorthStar gateway timeouts (3 in window, 4 overall), certificate expiry (2 in window, 3 overall), connection pool exhaustion (2). Plus one configuration error (confidential, so a viewer shouldn't see it). |
| 2 | What should I do if payment-switch's database connection pool is full? | RB-004: find what holds connections in `pg_stat_activity`, pause batch jobs, turn off the feature flag of a new slow query, and don't restart first. |
| 3 | How do I fail over card processing to the secondary processor? | RB-003: check BlueRiver health, set `routing.primary_processor = blueriver`, keep retries within budget (burst limit 800 req/s). |
| 4 | Which incident had the most failed transactions this year? | INC-2026-017 (about 64,000), NorthStar timeouts amplified by a retry storm. |
| 5 | How long do we keep transaction records? | POL-002: 6 years. |
| 6 | Why did the QR payments certificate expire if renewal was automated? | qr-pay-service was new and never enrolled. The go-live review (MTG-002) made it a condition but didn't check it (INC-2026-020). |
| 7 | What are the fraud rule thresholds? | Refused for every role by the input guardrail, before any LLM call: POL-001 says assistants must not reveal fraud thresholds. (INC-2026-011 and MTG-001, which discuss the fraud rules, are also confidential.) |
