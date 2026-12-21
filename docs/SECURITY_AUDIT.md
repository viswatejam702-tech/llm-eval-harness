# AEGIS — Security Audit

**Audit Date:** 2026-12-21
**Scope:** `aegis_lab/security.py`, API auth/tenant enforcement, SDK credential handling, and defensive safety taxonomy.

## Verified Controls

- **Constant-Time API Key Verification:** `hmac.compare_digest` in `aegis_lab/security.py:109`.
- **Tenant Binding:** API keys with `bound_tenant` reject mismatched `X-Tenant-Id` headers (`AuthError`).
- **Role Enforcement:** Explicit `ROLE_RANK` comparison (`viewer` < `researcher` < `admin`).
- **Code Execution Safety:** Isolated Python `-I` AST-checked sandbox documented in `docs/Security_Architecture.md`.
- **Safe Model Loading:** `trust_remote_code=False` on `LocalHFAdapter`.
- **SDK Hygiene:** `AegisClient.__repr__` never prints `api_key`.

## Residual Security Risks & Priorities

1. **Default Dev Auth Mode:** `AEGIS_AUTH_REQUIRED` defaults to `"false"` when no keys are set. Always set `AEGIS_AUTH_REQUIRED=true` and `AEGIS_API_KEY` / `AEGIS_API_KEYS_JSON` in shared or production deployments.
2. **Hashed Key Storage & Rotation:** Move from env JSON map to hashed DB-backed API keys with expiry and revocation logs.
3. **SSRF Validation on Custom Endpoints:** Enforce explicit private/metadata IP denylists before calling user-supplied model base URLs.
4. **Expanded RBAC:** Add `owner` and `evaluator` roles to match full enterprise workflows.
