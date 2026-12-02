---
doc_id: SPEC-003
title: Mahaweli Rewards credit card - product specification
document_type: product_spec
department: cards
access_level: internal
created_date: 2026-03-02
---
# SPEC-003: Mahaweli Rewards credit card

Product manager: Priya Rajapakse. Planned launch: Q1 2027.

## Proposition
A credit card that earns reward points on everyday spending, redeemable for statement credit, air miles or partner vouchers.

## Earning
- 1 point per LKR 100 spent; 3 points per LKR 100 at supermarkets and fuel stations.
- No points on cash advances, fees or balance transfers.
- Points expire 24 months after they are earned.

## Pricing
- Annual fee: LKR 5,000, waived if yearly spending is above LKR 600,000.
- Interest-free period: up to 50 days.

## Technical requirements
- Points calculated by a new rewards service from settled transactions in the card system, daily.
- Real-time points balance shown in the mobile app.
- Fraud-engine must score card-not-present transactions before points are granted, to stop points abuse.

## Open questions
- Partner for air miles conversion not yet selected.
- Whether existing cardholders can upgrade without a new credit check.
