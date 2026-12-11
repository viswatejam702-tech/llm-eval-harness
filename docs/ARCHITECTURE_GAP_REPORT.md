# Aegis Research Lab — Architecture & Implementation Gap Report

**Repository:** `VTR/llm-eval-harness`  
**Audit Date:** 2026-12-10  
**Scope:** Transforming Aegis Harness from an in-memory safety showcase into **Aegis Research Lab**, a reproducible post-training evaluation and observability platform.

---

## 1. Current State Inspection vs Target Requirements

| Area | Existing Implementation (Observed) | Identified Gaps | Target Aegis Research Lab Resolution |
|---|---|---|---|
| **Experiment Registry & Reproducibility** | No experiment registry; `/v1/*` routes do not record seeds, git SHA, dependency hashes, tokenizer metadata, or immutable experiment configs. | Cannot reproduce runs or attribute score changes to model vs prompt/dataset/seed changes. | `aegis_lab/storage/models.py`: Immutable `ExperimentRecord` + `EvalRun` capturing git commit, Python/Torch versions, `requirements.txt` SHA-256, dataset checksum, tokenizer ID, prompt template digest, and deterministic random seeds. |
| **Persistence & Analytics** | In-memory lists (`_eval_history`, `_bias_history`, `_consistency_history` in `serving/server.py`). Zero database, zero migrations, zero columnar analytical queries. | All history lost on restart; impossible to slice thousands of evaluation items or compare checkpoints cleanly. | PostgreSQL / SQLAlchemy 2.0 metadata + Alembic migrations + PyArrow Parquet per-item result artifacts + DuckDB SQL analytical engine (`aegis_lab/storage/parquet_store.py`). |
| **Model Adapters & Execution** | HTTP API adapters in `core/providers.py` only. No local PyTorch / HuggingFace weights inference adapter, no retries/circuit breaker, no token logprob capture. | Cannot evaluate local fine-tuned Hugging Face checkpoints or compute true token uncertainty/calibration. | `aegis_lab/adapters/runtime.py`: Common async `ModelAdapter` with `LocalHFAdapter` (`AutoModelForCausalLM`, deterministic seeds, `output_scores=True` entropy/confidence), retry + circuit breaker + cancellation, wrapping existing API providers cleanly. |
| **Benchmark Truthfulness** | Hardcoded metrics in `scripts/aegis_ci_gate.py` (`88.2`, `93.3`, `84.0`) and fallback stubs in `serving/server.py` (`/v1/factuality/run`, `/v1/bias/run`, `/v1/redteam/run`, `/v1/consistency/run`, `/v1/leaderboard`). | Presents synthetic/hardcoded scores as benchmark output; hides run uncertainty and item-level provenance. | Eliminate fabricated CI defaults; back all `/api/v2/*` views and CI regression gates strictly by persisted real runs with explicit sample composition, 95% bootstrap CIs, and limitations. |
| **Evaluation Dimensions** | 5 dimensions focused heavily on safety/red-teaming (`factuality`, `bias`, `robustness`, `consistency`, `agent_safety`). | Missing `instruction_following`, `reasoning_math`, `coding`, `tool_use`, `refusal_accuracy`, `calibration_uncertainty`, `long_context_retrieval`. | Modular evaluator suite covering all 12 required dimensions, including AST + timeout-sandboxed subprocess execution for Python coding verification. |
| **Statistical & Regression Science** | `core/regression.py` checks raw point-estimate thresholds without statistical significance, confidence intervals, multiple-comparison correction, or noise/drift separation. | Cannot separate post-training signal from finite-sample variance, dataset drift, or judge drift. | `aegis_lab/stats/metrics.py` & `aegis_lab/regression/engine.py`: Accuracy/Precision/Recall/F1/AUROC/ECE, bootstrap CIs, McNemar & paired bootstrap tests, Cohen's `d` / Cliff's delta, Holm-Bonferroni / BH-FDR correction, n-gram contamination checks, and slice/trade-off explanations. |
| **Workers, Recovery & Observability** | Single-process synchronous FastAPI route handlers; basic Python text logging only. | Long eval jobs block HTTP requests, drop on crash, lack backpressure/idempotency, and emit zero traces. | Bounded async `WorkerPool` (`aegis_lab/workers/runner.py`) with DB/Redis queue abstraction, idempotency keys, lease heartbeats, cancellation, crash recovery, OpenTelemetry spans/metrics, and structured JSON logs. |
| **Security & Access Control** | No auth on routes, wide `allow_origins=["*"]`, no rate limiting or audit log. | Unauthenticated execution/mutation risk; no tenant or role boundaries. | Env-backed API-key RBAC (`admin`/`researcher`/`viewer`), sliding-window rate limiter, safe HF repo/path checks, sandboxed code runner, and immutable `AuditLog`. |
| **Research Dashboard UI** | `web/index.html` ("Red-Team HQ") focused on safety certificates & static leaderboard metrics. | Missing Experiment Registry, Comparison, Regression Explorer, Statistical Analysis, Worker Monitor, Failure Investigation, and live DB-backed charts. | Rebuilt dark observatory UI (`web/index.html`) serving all 10 required research screens strictly backed by `/api/v2/*` persisted telemetry. |

---

## 2. Dependency & Compatibility Matrix (Verified in Local Runtime)

All packages below were verified against the active Python `3.10.11` environment and `transformers v5.2.0` / `duckdb` Context7 APIs:

| Package | Verified Version | Role in Aegis Research Lab | Compatibility Notes |
|---|---|---|---|
| `python` | `3.10.11` | Core runtime (matches `render.yaml` `3.10.14`) | Native UTF-8 Windows & Linux Docker support |
| `fastapi` | `0.162.5` (req `>=0.110.0`) | Async REST API & OpenAPI schemas | Pydantic v2 native serialization |
| `pydantic` | `2.14.4` (req `>=2.7.0,<3.0.0`) | Typed request/response & config contracts | Strict schema validation |
| `sqlalchemy` | `2.0.31` | ORM & PostgreSQL/SQLite persistence | Declarative `Mapped` 2.0 style |
| `alembic` | `1.13.1` | Schema migrations & rollback history | Configured for PostgreSQL & SQLite |
| `torch` | `2.14.1+cpu` | Local HF tensor execution & deterministic seeds | Auto-detects CUDA when GPU available |
| `transformers` | `5.20.2` | Local open-weight HF causal LM inference & token scores | Uses `dtype=` / `output_scores=True` cleanly |
| `datasets` | `5.2.0` | Standardized HuggingFace dataset ingestion | Validated via schema adapter |
| `pyarrow` | `25.0.1` | Columnar Parquet serialization of item-level eval results | Zstd/Snappy compression, fixed schema |
| `duckdb` | `1.5.6` | Parameterized SQL analytical slicing over Parquet artifacts | Verified `con.execute(..., [params])` API |
| `scipy` / `scikit-learn` | `1.15.3` / `1.7.2` | AUROC, exact binomial/McNemar/Wilcoxon tests, calibration | Pure numerical backend |
| `redis` | `5.0.5` | Optional distributed job queue & rate-limit backend | Graceful DB-backed fallback locally |
| `opentelemetry-api/sdk` | Installed | Distributed spans & metric counters (`eval_item`, `worker_job`) | Non-blocking exporter configuration |
| `ruff` / `mypy` / `pytest` | Installed (`pytest 9.1.1`) | CI lint, static typing, unit/integration/E2E gates | Run in `.github/workflows/aegis.yml` |
| `Docker` | `29.6.2` | Multi-service containerization (`app`, `worker`, `postgres`, `redis`) | `Dockerfile` + `docker-compose.yml` |
