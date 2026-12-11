# Aegis Research Lab

**Reproducible LLM Evaluation, Measurement Science & Post-Training Regression Observability Infrastructure.**

Aegis Research Lab evolves the Aegis Harness into an end-to-end research platform for measuring model quality, safety, calibration, tool correctness, and statistical regressions across checkpoints and post-training recipes.

> **Scientific Integrity Policy:** Every metric reported by Aegis Research Lab originates from persisted evaluation runs in PostgreSQL/SQLite + Apache Parquet + DuckDB. No bare aggregate score is emitted without sample size, dispersion, 95% confidence interval, statistical significance / effect size, and explicit methodological limitations.

---

## System Architecture

```mermaid
flowchart TB
    UI["Research Observatory Dashboard<br/>(web/index.html — 10 Screens)"] -->|"REST JSON + RBAC Headers"| API["FastAPI Service<br/>(serving/server.py + /api/v2/*)"]
    CLI["Reproducible Benchmark & CI CLI<br/>(scripts/)"] --> API

    API --> AUTH["RBAC, Rate Limiter,<br/>AST Code Sandbox & Integrity"]
    API --> PG[("PostgreSQL 16 / SQLite<br/>(Experiments, Runs, Regressions, Audit)")]
    API --> PQ["Apache Parquet (zstd)<br/>+ DuckDB Analytical Queries"]
    API --> OTEL["OpenTelemetry Traces & Metrics<br/>+ Structured JSON Logs"]

    PG -->|"Atomic Job Lease"| WORKER["Bounded Async Worker Pool<br/>(aegis_lab/workers/cli.py)"]
    REDIS[("Redis 7 Streams<br/>(Optional Wakeup Queue)")] -.-> WORKER

    WORKER --> ADAPTERS["Model Adapters<br/>(LocalHFAdapter / API Providers)"]
    WORKER --> DIMS["12 Evaluation Dimensions<br/>(Factuality -> Multi-Turn)"]
    WORKER --> STATS["Measurement Science Engine<br/>(Bootstrap CI, Holm-Bonferroni, ECE, AUROC)"]
    WORKER --> REG["Post-Training Regression Engine<br/>(Paired Item Join, Cohen's d, McNemar)"]

    ADAPTERS -->|"seed + output_scores"| DIMS
    DIMS --> PQ
    STATS --> PG
    REG --> PQ
```

---

## Core Capabilities

| Layer | Implemented Modules | Key Properties |
|---|---|---|
| **Experiment Registry** | `aegis_lab/storage/models.py`, `/api/v2/experiments` | Immutable SHA-256 config hash, dataset hash, git commit, Python/Torch/CPU/GPU metadata, random seed tracking |
| **Evaluation Engine** | `aegis_lab/adapters/runtime.py`, `aegis_lab/dimensions/evaluators.py` | Common `ModelAdapter` interface, `LocalHFAdapter` (`trust_remote_code=False`, token logprob confidence), retry + circuit breaker + bounded concurrency |
| **12 Evaluation Dimensions** | `ALL_DIMENSIONS` | Factuality, Instruction Following, Reasoning & Math, Coding (isolated Python `-I` AST sandbox), Tool Use, Refusal Accuracy, Prompt Injection, Jailbreak Robustness, Bias & Fairness, Calibration & Uncertainty, Long-Context Retrieval, Multi-Turn Consistency |
| **Measurement Science** | `aegis_lab/stats/science.py` | Accuracy/Precision/Recall/F1, AUROC, ECE, Brier score, Bootstrap 95% CIs, Cohen's `d`, Cliff's `delta`, Exact McNemar, Holm-Bonferroni & Benjamini-Hochberg correction, N-gram contamination checks |
| **Regression Engine** | `aegis_lab/regression/engine.py` | Paired item-level DuckDB join across runs, cohort slicing, trade-off detection, noise vs. statistically significant regression classification, evaluator drift check |
| **Production Infrastructure** | `Dockerfile`, `docker-compose.yml`, `migrations/` | FastAPI + Pydantic v2, PostgreSQL + Alembic migrations, Zstd Parquet + DuckDB, optional Redis queue, OpenTelemetry + JSON logs, RBAC + Audit Logs |
| **Research Dashboard** | `web/index.html` | 10 real-data screens: Overview, Registry, Model Comparison, Run Details, Regression Explorer, Statistical Analysis, Datasets, Live Workers, Failure Investigation, Exportable Reports |

---

## Fresh Installation (Local Development)

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/viswatejam702-tech/llm-eval-harness.git
cd llm-eval-harness

python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS:       source .venv/bin/activate

pip install --upgrade pip
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

### 2. Run Database Migrations

```bash
alembic upgrade head
```

### 3. Start the Research Platform

```bash
uvicorn serving.server:app --host 0.0.0.0 --port 8000
```

Open `http://127.0.0.1:8000` in your browser to access the **Aegis Research Lab Observatory**.

### 4. Docker Compose Production Stack (PostgreSQL 16 + Redis 7 + API + Worker)

```bash
docker compose up --build -d
```

---

## Running Tests & Quality Gates

```bash
# Lint & static typing
ruff check aegis_lab serving scripts tests
mypy aegis_lab serving/server.py

# Migration verification
alembic upgrade head
alembic downgrade base
alembic upgrade head

# Full test suite (unit, integration, adapter contracts, worker recovery, security, Playwright UI E2E)
python -m pytest tests -v

# CI gate against persisted runs
python scripts/aegis_ci_gate.py
```

---

## Reproduce Published Benchmark Experiment

See [docs/BENCHMARK_METHODOLOGY.md](docs/BENCHMARK_METHODOLOGY.md) and run:

- Linux/macOS: `./scripts/reproduce.sh`
- Windows PowerShell: `.\scripts\reproduce.ps1`

Real persisted experiment results are written to `reports/benchmark_results.json` and `reports/BENCHMARK_REPORT.md`.

---

## Documentation Index

- [Architecture Decision Records](docs/ADR_001_STORAGE_AND_ANALYTICS.md) · [ADR-002 Measurement](docs/ADR_002_MEASUREMENT_AND_REGRESSION.md)
- [Architecture & Implementation Gap Report](docs/ARCHITECTURE_GAP_REPORT.md)
- [API Reference (`/api/v2/*`)](docs/API_REFERENCE.md)
- [Research Methodology](docs/RESEARCH_METHODOLOGY.md)
- [Benchmark Methodology](docs/BENCHMARK_METHODOLOGY.md)
- [Threat Model](docs/Threat_Model.md)
- [Deployment Guide](docs/DEPLOYMENT_GUIDE.md)
- [Incident Response & Worker Recovery Guide](docs/INCIDENT_RESPONSE.md)
- [Known Limitations](docs/Limitations.md)
