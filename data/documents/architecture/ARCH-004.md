---
doc_id: ARCH-004
title: Observability and alerting standards
document_type: architecture
department: infrastructure
access_level: internal
created_date: 2026-02-09
---
# ARCH-004: Observability and alerting standards

## Required for every production service
1. **Structured logs** in JSON, with a request id passed between services in the `X-Request-ID` header.
2. **Metrics** for request rate, error rate and latency (p50, p95, p99), plus saturation metrics such as connection pool usage and queue depth.
3. **Traces** for any request that crosses more than one service.
4. **Dashboards** showing the four signals above, linked from the service's runbook.

## Alerting rules
- Alerts go to the on-call paging system, never only to email or shared mailboxes (lesson from INC-2026-005).
- Every alert links to a runbook.
- Saturation alerts fire early: connection pools at 80%, disks at 85%, certificates 30 days before expiry.
- Payment-channel alerts page overnight at SEV1 priority.

## Synthetic checks
Each customer-facing payment flow has a synthetic transaction every 5 minutes, including the secondary card processor (BlueRiver) weekly.
