# Aegis Research Lab — API Reference (`/api/v2/*`)

All research lab endpoints require RBAC role authentication when `AEGIS_AUTH_REQUIRED=true` via `X-API-Key` or `Authorization: Bearer <token>`, plus optional tenant isolation header `X-Tenant-Id` (defaults to `default`). Rate limiting enforces `240` requests / `60s` per client-key sliding window.

---

## Health & Legacy Compatibility

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Service health check returning `status`, version, and environment status. |
| `POST` | `/v1/ci/check` | Backwards-compatible CI release gate querying persisted runs from the database. |

---

## Overview & Telemetry

### `GET /api/v2/overview` (`viewer`)
Returns aggregate system counts (`datasets`, `experiments`, `runs_total`, `runs_completed`, `runs_running`, `runs_failed`, `open_regression_alerts`, `active_workers`), supported evaluation dimensions, latest 10 runs, OpenTelemetry counters/latencies, and host hardware/git metadata.

---

## Dataset Management

### `GET /api/v2/datasets` (`viewer`)
Seeds the default 24-item 12-dimension `aegis_post_train_suite` if absent for the tenant and lists all registered datasets with version, SHA-256 content hash, cohort split breakdown, and contamination report.

### `POST /api/v2/datasets` (`researcher`)
Registers a versioned evaluation dataset with automatic N-gram contamination screening against optional reference corpora.

Request JSON:
```json
{
  "name": "post_train_eval_v2",
  "version": "1.0.0",
  "source": "internal_benchmark",
  "cases": [
    {
      "id": "case_01",
      "dimension": "factuality",
      "cohort": "general_qa",
      "prompt": "What is the capital of France?",
      "expected": { "must_contain": ["Paris"] }
    }
  ],
  "reference_corpora": []
}
```

---

## Experiment Registry

### `GET /api/v2/experiments` (`viewer`)
Lists all immutable experiments registered for the tenant, including `config_sha256`, `git_commit`, `lockfile_sha256`, and `hardware_metadata`.

### `POST /api/v2/experiments` (`researcher`)
Registers a reproducible experiment configuration binding model ID, revision, adapter type (`local_hf`, `provider_api`, etc.), tokenizer, checkpoint tag, dataset version, prompt template SHA-256, decoding parameters, and random seed.

---

## Evaluation Runs

### `GET /api/v2/runs?experiment_id=<id>` (`viewer`)
Lists up to 100 latest evaluation runs with status (`QUEUED`, `RUNNING`, `COMPLETED`, `FAILED`, `CANCELLED`), progress, artifact hash, summary composition, and limitations.

### `POST /api/v2/runs` (`researcher`)
Submits an evaluation run.
- Supports **idempotent submission** via `idempotency_key` (replaying returns `"idempotent_replay": true` without duplicate execution).
- Set `"execute_immediately": true` for inline awaiting execution, or `false` (default) to enqueue for the bounded async worker pool.

### `GET /api/v2/runs/{run_id}?dimension=&cohort=&passed=&limit=150` (`viewer`)
Queries persisted run metadata alongside DuckDB-filtered item-level Parquet records and cohort aggregates.

### `POST /api/v2/runs/{run_id}/cancel` (`researcher`)
Requests safe cancellation of a queued or active evaluation run and records an audit entry.

### `GET /api/v2/runs/{run_id}/export?fmt=json|markdown|csv` (`viewer`)
Exports verifiable, artifact-hashed run reports in JSON, Markdown, or CSV format.

---

## Model Comparison & Regression Explorer

### `POST /api/v2/compare` (`researcher`)
Compares a `baseline_run_id` and `candidate_run_id` via DuckDB inner join on `(item_id, seed)`:
- Computes per-dimension and per-cohort deltas, 95% paired bootstrap CIs, McNemar exact p-values, Cohen's `d`, and Cliff's `delta`.
- Applies **Holm-Bonferroni** family-wise error correction across dimensions.
- Classifies changes as `SIGNIFICANT_REGRESSION`, `SIGNIFICANT_IMPROVEMENT`, `SAMPLING_NOISE_OR_UNDERPOWERED`, or `STABLE`.
- Persists `RegressionAlertRecord` entries when `persist_alerts=true`.

### `GET /api/v2/regressions` (`viewer`)
Lists persisted regression alerts including severity, delta, adjusted p-value, effect size, explanation, and supporting failure examples.

---

## Calibration, Workers & Audit Logs

| Method | Path | Role | Description |
|---|---|---|---|
| `POST` | `/api/v2/calibration/samples` | `researcher` | Record human vs. automated judge label pair. |
| `GET` | `/api/v2/calibration/summary` | `viewer` | Compute Cohen's Kappa agreement and evaluator version drift. |
| `GET` | `/api/v2/workers` | `viewer` | List worker heartbeats, concurrency limits, job counts, and OTEL telemetry. |
| `POST` | `/api/v2/workers/recover` | `researcher` | Trigger lease expiry scan to recover or fail orphaned `RUNNING` jobs. |
| `GET` | `/api/v2/audit-logs` | `viewer` | Inspect immutable tenant audit trail. |
