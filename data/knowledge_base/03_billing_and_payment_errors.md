# Billing & Payment Error Resolution Guide (SOP-BIL-03)

## 1. Billing Error Codes
- `ERR-402-AUTH`: Card issuer declined authorization (insufficient funds or 3DS challenge failed). Ask customer to re-verify 3DS in Billing Portal.
- `INV-DUP-09`: Duplicate charge caused by payment gateway timeout retry. Verify duplicate order in DB and issue immediate 100% refund.
- `ERR-409-TAX`: VAT/GST tax ID mismatch on EU/UK Enterprise invoice. Collect valid VAT ID and reissue credit note.

## 2. Dunning & Retry Schedule
Failed renewals retry automatically on Day 1, Day 3, Day 7, and Day 10. Suspension occurs on Day 14 (Starter/Pro) or Day 21 (Enterprise).
