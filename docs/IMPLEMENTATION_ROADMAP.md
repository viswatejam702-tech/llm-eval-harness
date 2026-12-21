# AEGIS — Implementation Roadmap

## Completed Baseline (Verified `59 passed`)
- FastAPI service, Arena, Model Catalog, SQLAlchemy/Parquet/DuckDB storage, Alembic migrations
- 12 evaluation dimensions, Measurement Science stats, Regression Engine
- Bounded async workers, optional Redis queue, AST sandbox, RBAC + tenant-bound keys
- 10-screen Research Observatory UI (`web/index.html`) + CLI (`aegis`)

## Shipped in This Upgrade Pass
1. Phase 0 Audit Documentation (`ARCHITECTURE_AUDIT.md`, `FEATURE_INVENTORY.md`, `SECURITY_AUDIT.md`, `IMPLEMENTATION_ROADMAP.md`, `TECHNICAL_DECISIONS.md`)
2. Python SDK (`aegis_lab/sdk/client.py` — `AegisClient` with `.evaluations`, `.datasets`, `.models`, `.safety`)
3. Versioned OWASP LLM Top 10 Safety Taxonomy (`aegis_lab/safety/owasp_taxonomy.py` — `2025.1`, defensive only)
4. Unit & contract tests (`tests/test_sdk_and_owasp_taxonomy.py`)

## Next Engineering Priorities
1. DB-backed hashed API keys with expiration, rotation, and usage auditing
2. Expand RBAC to 5 roles (`owner`, `admin`, `researcher`, `evaluator`, `viewer`)
3. Wire SDK CLI subcommands directly to `AegisClient`
4. Upgrade `uvicorn` / `websockets` to remove deprecation warnings
5. Add S3-compatible artifact backend for multi-node cloud deployments
