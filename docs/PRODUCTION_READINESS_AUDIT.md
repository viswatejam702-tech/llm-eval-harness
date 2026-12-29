# Aegis Harness Production Readiness Audit

**Repository:** `llm-eval-harness` (`VTR/llm-eval-harness`)  
**Product boundary:** Independent open-source LLM evaluation & red-teaming platform. Does not depend on VISHVION services.

## Confirmed Findings & Repairs

| # | Severity | File / Symbol | Finding | Fix Applied |
|---|----------|---------------|---------|-------------|
| 1 | **HIGH** | `render.yaml` (`AEGIS_AUTH_REQUIRED: "false"`) | Default web UI opens directly with no user Sign In / Create Account / Google Sign-In gate. | Added independent `serving/auth.py` (PBKDF2-SHA256 + HMAC-SHA256 + verified Google ID token check via `oauth2.googleapis.com/tokeninfo`) and full-screen login gate in `web/index.html`. |
| 2 | **MEDIUM** | Missing chaotic prompt compiler & live web research | No `/api/v2/intent/parse` or SSRF-safe `/api/v2/research/search` endpoints or floating Autopilot Agent drawer. | Added `serving/autopilot.py` with Pydantic v2 `EvaluationIntent`, `ResearchBrief`, `WebSourceRecord`, SSRF validation, SearXNG JSON integration (`SEARXNG_BASE_URL`), and honest unconfigured fallback (zero fabricated scores/citations). |
| 3 | **MEDIUM** | `.env.example` | Missing explicit placeholders for `AEGIS_AUTH_SECRET`, `AEGIS_GOOGLE_CLIENT_ID`, `SEARXNG_BASE_URL`, `CRAWL4AI_BASE_URL`, `QDRANT_URL`. | Updated `.env.example` (placeholder-only). |

## Preserved Architecture
- Existing `aegis_lab/` registry, Parquet analytics store, worker pool, OWASP Top 10 taxonomy, calibration suite, Arena router, and provider key isolation tests preserved untouched.
