# AEGIS — Feature Inventory

| Feature | Status | Location | Notes |
|---|---|---|---|
| FastAPI Server & `/api/v2/*` | Implemented & Tested | `serving/server.py`, `aegis_lab/api/router.py` | Verified via `test_research_lab_api_db.py` |
| LLM Arena & Model Catalog | Implemented & Tested | `aegis_lab/api/arena_router.py`, `model_catalog.py` | Verified via `test_arena_and_catalog.py` |
| RBAC & Tenant-Bound API Keys | Implemented & Tested | `aegis_lab/security.py` | 3 roles (`viewer`, `researcher`, `admin`) |
| 12 Evaluation Dimensions | Implemented & Tested | `aegis_lab/dimensions/evaluators.py` | Factuality → Multi-Turn |
| Statistical Science Engine | Implemented & Tested | `aegis_lab/stats/science.py` | Bootstrap CI, McNemar, Holm-Bonferroni, ECE, AUROC |
| Regression Engine | Implemented & Tested | `aegis_lab/regression/engine.py` | Paired DuckDB join |
| Datasets & Quality Checks | Implemented & Tested | `aegis_lab/datasets/catalog.py`, `quality.py` | Hashing, quality controls |
| Async Workers & Recovery | Implemented & Tested | `aegis_lab/workers/runner.py`, `redis_queue.py` | Verified via `test_workers_recovery_security.py` |
| Red-Team Runner | Implemented & Tested | `redteam/attacks.py`, `runner.py` | Benign defensive tests |
| Research Observatory UI (10 screens) | Implemented & Tested | `web/index.html` | Playwright E2E passed |
| CLI (`aegis`) | Implemented & Tested | `aegis_lab/cli.py` | Verified via `test_cli_and_quality_controls.py` |
| Python SDK (`AegisClient`) | **Added in this pass** | `aegis_lab/sdk/client.py` | Covered by `test_sdk_and_owasp_taxonomy.py` |
| OWASP LLM Top 10 Taxonomy | **Added in this pass** | `aegis_lab/safety/owasp_taxonomy.py` | Versioned `2025.1`, 10/10 categories |
| OIDC / SSO / MFA | Not Implemented | — | Roadmap Phase |
| Hosted S3 Object Storage Adapter | Not Implemented | — | Local Parquet store active |
