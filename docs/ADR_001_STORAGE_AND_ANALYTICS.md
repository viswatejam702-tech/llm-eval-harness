# ADR-001: Hybrid Metadata (PostgreSQL/SQLAlchemy) + Columnar Analytics (Parquet + DuckDB)

## Status
Accepted (2026-12-10)

## Context
Post-training LLM evaluations generate two very different data profiles:
1. Low-volume, high-integrity transactional records: experiment definitions, model/tokenizer/seed configs, run lifecycle states, worker heartbeats, RBAC audit logs, and regression alerts.
2. High-volume, wide analytical records: per-item prompts, responses, logprobs, token counts, latency, slice tags, and 12-dimension sub-scores across multiple checkpoints and repeated seeds.

Storing millions of long text completions inside transactional rows bloats OLTP tables and slows analytical cohort queries, while using files alone breaks ACID state transitions for idempotent job queueing and worker crash recovery.

## Decision
1. **Transactional Plane (SQLAlchemy 2.0 + Alembic):** PostgreSQL in production (`DATABASE_URL=postgresql+psycopg://...`) and SQLite for zero-dependency single-node / CI runs. Stores normalized `Experiment`, `EvalRun`, `Dataset`, `WorkerHeartbeat`, `RegressionAlert`, and `AuditLog`.
2. **Analytical Plane (PyArrow Parquet + DuckDB):** Every completed or checkpointed `EvalRun` persists per-item outputs cleanly to content-addressed Parquet files under `AEGIS_ARTIFACTS_DIR/parquet/runs/<run_id>.parquet`. `DuckDB` queries those Parquet files directly using parameterized SQL (`read_parquet(?)`) for cohort slicing, paired McNemar contingency extraction, and failure filtering.
3. **Worker Queue Abstraction:** A repository-level `WorkerPool` claims queued runs via atomic DB lease transitions (`status = QUEUED -> RUNNING` with `lease_expires_at`), optionally accelerated by Redis Streams/Lists when `REDIS_URL` is configured.

## Consequences
- Fresh local installation works cleanly with zero external services (`SQLite + Local Parquet + DuckDB + Async Worker`), while Docker Compose wires the exact same interfaces to `PostgreSQL` + `Redis`.
- Schema evolution is tracked via Alembic migrations (`migrations/`).
