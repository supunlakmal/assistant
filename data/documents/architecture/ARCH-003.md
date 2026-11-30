---
doc_id: ARCH-003
title: Core banking and integration hub architecture
document_type: architecture
department: core_banking
access_level: confidential
created_date: 2025-03-18
---
# ARCH-003: Core banking and integration hub

## CoreLedger
CoreLedger is the bank's core banking system: customer accounts, balances, loans and the general ledger. It runs on dedicated servers in the primary data centre, with a warm standby in the secondary data centre (recovery point objective 5 minutes, recovery time objective 2 hours).

## End-of-day (EOD) batch
- Runs nightly from 23:30, normally finishing by 04:00.
- Applies interest, fees and standing orders, and produces regulatory reports.
- If EOD is not finished by 07:30, branches open with previous-day balances (see INC-2026-015).

## Integration hub
All channels reach CoreLedger through the integration hub, never directly. The hub provides:
- Request validation and transformation between REST/JSON and CoreLedger's message format.
- Rate limiting per channel to protect CoreLedger.
- Audit logging of every account-changing request.

## Network zones
CoreLedger sits in the restricted zone. Only the integration hub and the EOD batch servers can reach it; access requires a change ticket and Security approval.

This document is confidential because it describes internal network zones.
