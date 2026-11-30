---
doc_id: ARCH-001
title: Payments platform architecture
document_type: architecture
department: payments
access_level: internal
created_date: 2025-05-12
---
# ARCH-001: Payments platform architecture

## Overview
The payments platform handles card payments, instant transfers (InstaPay), QR merchant payments and internal fund transfers. It runs on the bank's Kubernetes cluster in two data centres (active-active).

## Components
- **payment-switch**: routes and records all payments; owns the payments PostgreSQL database. Connection pools: `realtime` (50 connections, 2 s statement timeout) and `batch` (20 connections, for reconciliation and reporting).
- **card-auth-service**: sends card authorizations to third-party processors. Primary: NorthStar Payment Gateway. Secondary: BlueRiver Processing. Automatic failover on sustained timeouts since July 2026.
- **instapay-gateway**: connects to the national instant payment network.
- **qr-pay-service**: merchant QR payments (launched June 2026).
- **fraud-engine**: scores every card transaction; rules are managed by Fraud Operations.

## Request flow (card payment)
1. Channel (POS, e-commerce, mobile) → API gateway → payment-switch.
2. payment-switch calls fraud-engine (budget: 150 ms).
3. payment-switch calls card-auth-service, which calls the processor (timeout: 5 s).
4. Result recorded in the payments database; response returned.

## Known weaknesses (2026 review)
- Heavy dependence on a single primary processor; see recurring NorthStar incidents.
- Certificates on many services; expiry has caused several outages.
- Shared database is a bottleneck at peak (salary days, holidays).
