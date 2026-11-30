---
doc_id: SPEC-001
title: InstaPay instant transfers - product specification
document_type: product_spec
department: payments
access_level: internal
created_date: 2025-09-15
service: instapay-gateway
---
# SPEC-001: InstaPay instant transfers

Product manager: Priya Rajapakse.

## Purpose
Let customers send money to any account at a participating bank in under 10 seconds, at any time of day.

## Features
- Send by account number or by registered mobile number.
- Limits: LKR 200,000 per transaction and LKR 500,000 per day by default; customers can lower their limits in the app.
- Fee: free for transfers below LKR 50,000; LKR 30 above.
- Confirmation by push notification to sender and recipient.

## Requirements
- 95% of transfers complete within 5 seconds; 99.9% within 10 seconds.
- Available 24/7, with at most 30 minutes of planned maintenance per month, announced 3 days ahead.
- Failed transfers are reversed automatically within 1 hour, and the customer is notified.

## Dependencies
instapay-gateway (national instant payment network), payment-switch, fraud-engine, notification service.
