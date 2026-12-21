# AEGIS — Architecture Audit

**Repository:** `VTR/llm-eval-harness` (`aegis-research-lab` v3.1.0)
**Audit Date:** 2026-12-21
**Baseline Test Suite:** `59 passed, 0 failed` (`python -m pytest tests -v` in 64.26s)

## Actual Implemented Architecture

- **API Layer:** FastAPI (`serving/server.py`, `aegis_lab/api/router.py`, `aegis_lab/api/arena_router.py`)
- **Security & RBAC:** `aegis_lab/security.py` (constant-time `hmac.compare_digest`, tenant-bound API keys, `viewer` / `researcher` / `admin` role ranking, AST sandbox)
- **Storage:** SQLAlchemy ORM (`aegis_lab/storage/models.py`, `database.py`) + Apache Parquet (`parquet_store.py`) + DuckDB analytics + Alembic `migrations/`
- **Execution & Workers:** `aegis_lab/workers/runner.py`, `cli.py`, optional `redis_queue.py`
- **Model Adapters:** `aegis_lab/adapters/runtime.py`, `model_catalog.py` (lazy-loaded PyTorch)
- **Evaluation & Stats:** `aegis_lab/dimensions/evaluators.py` (12 dimensions), `aegis_lab/stats/science.py`, `error_analysis.py`, `judge_audit.py`, `reliability_plots.py`
- **Regression Engine:** `aegis_lab/regression/engine.py`
- **Red-Team:** `redteam/attacks.py`, `redteam/runner.py`
- **CLI:** `aegis_lab/cli.py` (`aegis` entrypoint in `pyproject.toml`)
- **Dashboard:** `web/index.html` (10 screens verified via Playwright E2E)

## Key Gaps Identified

1. **Missing Python SDK:** No `aegis_lab/sdk/` client package existed (`AegisClient` with `.evaluations`, `.datasets`, `.models`, `.safety`).
2. **Missing Explicit OWASP LLM Top 10 Registry Module:** Safety evaluators existed inside `dimensions/evaluators.py` and `redteam/`, without a standalone versioned `OWASP LLM Top 10` taxonomy module mapping all 10 categories defensively.
3. **Auth Role Granularity:** Existing `aegis_lab/security.py` has 3 roles (`viewer`, `researcher`, `admin`); `owner` and `evaluator` roles are roadmap additions.
4. **Deprecation Warnings:** `websockets.legacy` warnings from `uvicorn` during Playwright E2E (non-blocking).
