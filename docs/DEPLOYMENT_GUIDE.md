# Deployment, Migrations & Backup Guide

## 1. Environment Variables

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./data/aegis_lab.db` | PostgreSQL (`postgresql+psycopg://...`) or SQLite URL. |
| `AEGIS_ARTIFACTS_DIR` | `./artifacts` | Directory storing Parquet run artifacts and immutable dataset JSON files. |
| `AEGIS_EMBEDDED_WORKER` | `true` | Run worker loop inside FastAPI process (`false` in multi-container Docker Compose). |
| `AEGIS_AUTH_REQUIRED` | `false` | Set `true` in production to enforce RBAC API keys. |
| `AEGIS_API_KEY` | unset | Single admin key fallback. |
| `AEGIS_API_KEYS_JSON` | unset | JSON map `{ "key": { "actor_id": "...", "role": "viewer|researcher|admin", "tenant_id": "..." } }`. |
| `AEGIS_ALLOWED_ORIGINS` | `http://localhost:8000,http://127.0.0.1:8000` | Comma-separated CORS origin allowlist. |
| `REDIS_URL` | unset | Optional Redis Streams endpoint (`redis://redis:6379/0`). |
| `OTEL_SERVICE_NAME` | `aegis-research-lab` | OpenTelemetry service identifier. |

---

## 2. Docker Compose Production Deployment

```bash
docker compose up --build -d
```

This launches:
1. `postgres` (PostgreSQL 16 + persistent volume `aegis_pgdata`)
2. `redis` (Redis 7 queue broker)
3. `api` (Runs `alembic upgrade head`, then serves FastAPI + UI on port `8000`)
4. `worker` (Runs `python -m aegis_lab.workers.cli --concurrency 4`)

Verify health:
```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/api/v2/overview
```

---

## 3. Render Cloud Deployment
`render.yaml` configures a managed PostgreSQL database (`aegis-research-db`) and web service (`aegis-research-lab`):
- Build: `pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt`
- Start: `alembic upgrade head && uvicorn serving.server:app --host 0.0.0.0 --port $PORT`
- Healthcheck: `/health`

---

## 4. Database Migrations & Backups

### Schema Migrations
```bash
alembic upgrade head      # Apply pending migrations
alembic current           # Inspect active revision
alembic downgrade -1      # Roll back one step (verify before production rollback)
```

### Backup & Restore Strategy
1. **PostgreSQL Metadata:** Schedule `pg_dump -Fc "$DATABASE_URL" > aegis_meta_$(date +%F).dump` before schema migrations and nightly.
2. **Parquet Artifacts (`AEGIS_ARTIFACTS_DIR`):** Sync `artifacts/parquet/` and `artifacts/datasets/` to object storage (S3/GCS/R2) preserving filenames and verify SHA-256 checksums stored in `eval_runs.artifact_sha256`.
3. **Restore verification:** Periodically restore into staging and run `GET /api/v2/runs/{run_id}` + `GET /api/v2/compare` to verify DuckDB Parquet joins resolve cleanly.
