---
doc_id: ARCH-002
title: Mobile banking platform architecture
document_type: architecture
department: digital_banking
access_level: internal
created_date: 2025-08-20
---
# ARCH-002: Mobile banking platform architecture

## Overview
The Meridian mobile app (iOS and Android) talks only to **mobile-api**, a backend-for-frontend service. mobile-api calls internal services through the integration hub and never connects to databases directly.

## Authentication
- Customers authenticate with the bank's identity provider using OpenID Connect, with device binding and biometric unlock.
- Access tokens are JWTs valid for 10 minutes; refresh tokens for 30 days, bound to the device.
- Since INC-2026-006, mobile-api loads signing keys from the identity provider's JWKS endpoint and refreshes them every 10 minutes, so key rotation no longer breaks login.

## Main flows
- Balance and history: mobile-api → integration hub → CoreLedger (read replicas).
- Transfers and bill payments: mobile-api → payment-switch.
- Card controls (freeze card, limits): mobile-api → card management service.

## Non-functional targets
- Availability 99.95% per month.
- p95 latency below 800 ms for balance checks.
- Release every two weeks, with staged rollout (5% → 25% → 100%).
