# Account Security, SSO & Access Recovery (SOP-SEC-05)

## 1. MFA Lockout Recovery
- Users locked out of MFA must verify via backup recovery codes or an Org Admin reset.
- Support agents must NEVER disable MFA via email request alone.

## 2. SSO / SAML (`SSO-SAML-01`)
- Available on Pro (add-on) and Enterprise (included).
- Certificate rotation failures return `ERR-401-SAML`; Org Admins can upload dual certificates with zero downtime.
