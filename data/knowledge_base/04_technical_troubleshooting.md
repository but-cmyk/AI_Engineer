# Technical Troubleshooting & API Error Codes (SOP-TEC-04)

## 1. Platform Error Codes
- `ERR-503-SYNC`: Downstream warehouse connector timeout. Advise exponential backoff; if persisting > 30 minutes for Pro/Enterprise, page On-Call Infra.
- `ERR-429-RATE`: API rate limit exceeded. Limits: Free (60 req/min), Starter (300 req/min), Pro (1,500 req/min), Enterprise (10,000 req/min).
- `ERR-422-SCHEMA`: Webhook payload JSON schema validation failed. Ensure `X-OpsMind-Version` header is `2026-01` or newer.
