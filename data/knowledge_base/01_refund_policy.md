# OpsMind Refund & Credit Policy (SOP-REF-01)

## 1. Standard Refund Windows by Plan Tier
| Plan Tier | Full Refund Window | Partial Prorated Refund | Max Auto-Approved Amount |
| :--- | :--- | :--- | :--- |
| Free | N/A | N/A | $0 |
| Starter | Within 14 days of charge | Not eligible after 14 days | $100 |
| Pro | Within 30 days of charge | Days 31-60 (prorated unused days) | $500 |
| Enterprise | Within 45 days of charge | Custom per MSA (prorated) | $2,500 (above requires VP Finance) |

## 2. Partial Refund Formula
For eligible Pro/Enterprise prorated refunds:
`refund_amount = amount_paid * (remaining_days / billing_cycle_days)`
Billing cycle is 30 days for monthly plans and 365 days for annual plans.

## 3. Non-Refundable Exceptions
- Dedicated onboarding fees are non-refundable once kickoff is completed.
- Duplicate charges (error code `INV-DUP-09`) are ALWAYS 100% refunded regardless of plan tier or window within 3 business days.
