# Aegis Research Lab — System Architecture

## 1. Design Principle
Aegis Research Lab is a **CLI-first, database- and Parquet-backed post-training evaluation and regression platform**. Rather than coupling scoring to a browser dashboard or fabricating aggregate percentages, every run produces immutable item-level records (`Parquet` + `SQLite`/`PostgreSQL`), documented estimands (`BenchmarkSpec`), and reproducible statistical comparisons (`DuckDB` + `research-core`).

## 2. Layered Components
- **CLI Layer (`aegis_lab/cli.py`, `aegis`)**: Primary entry point supporting `evaluate`, `check-dataset`, `compare`, `failures`, `audit-judge`, and `report`.
- **Specifications (`aegis_lab/specs/benchmark_spec.py`, `benchmarks/specs/*.yaml`)**: Versioned YAML/JSON `BenchmarkSpec` definitions mapped cleanly to `research_core.specs.ExperimentSpec`.
- **Model Adapters (`aegis_lab/adapters/runtime.py`)**:
  - `LocalHFAdapter` (CPU/GPU PyTorch + HF Transformers with `trust_remote_code=False`, token logprob confidence)
  - `ProviderBackedAdapter` (OpenAI, Anthropic, Gemini, Ollama, OpenAI-compatible HTTP providers with circuit breakers & retries)
  - `DeterministicMockAdapter` & `DegradedRegressionMockAdapter` (explicitly labeled `is_mock=True` for unit tests and deterministic CI regression demonstrations)
- **Evaluators & Sandbox (`aegis_lab/dimensions/evaluators.py`, `aegis_lab/security.py`)**: 12 evaluation dimensions including AST-checked isolated `python -I` unit-test execution for `coding` and structured schema validation for `tool_use`.
- **Measurement Science & Quality Controls (`aegis_lab/stats/`, `aegis_lab/datasets/quality.py`)**:
  - Backed by `research_core.metrics` (classification + confusion matrix, ECE/MCE/Brier/AUROC calibration, ranking, Cohen's kappa, cluster bootstrap CIs, paired comparisons, Holm-Bonferroni & Benjamini-Hochberg)
  - Dataset quality: exact/near-duplicate detection, cross-split leakage, contamination screening
  - Judge auditing: Cohen's/Fleiss' kappa, prevalence/bias paradox diagnostics, order/phrasing/irrelevant-context sensitivity probes
  - Failure taxonomy (`error_analysis.py`) and pure-SVG reliability curves (`reliability_plots.py`)
- **Storage & Serving (`aegis_lab/storage/`, `aegis_lab/api/router.py`, `serving/server.py`)**: Hybrid transactional metadata (`SQLAlchemy 2.0` + `Alembic`) and analytical item stores (`Zstd Parquet` + `DuckDB`), exposed via optional FastAPI `/api/v2/*` routes and lightweight observatory UI. Legacy `/v1/*` routes remain available for backwards compatibility with explicit `LEGACY_STATIC_EXAMPLE` markers on unpersisted fixtures.
