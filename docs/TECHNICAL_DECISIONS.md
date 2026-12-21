# AEGIS — Technical Decisions (ADR Summary)

## ADR-003: Extend Existing `aegis-research-lab` v3.1.0 Instead of Rewriting
- **Decision:** Keep and extend `VTR/llm-eval-harness` (`FastAPI`, `SQLAlchemy`, `DuckDB`, `Parquet`, `web/index.html`).
- **Context:** Baseline already passes `59/59` tests including worker recovery, migrations, and Playwright UI E2E.
- **Rationale:** Zero regression risk, preserves all real measurement science and Arena infrastructure.

## ADR-004: Lightweight `httpx` Python SDK (`aegis_lab/sdk/`)
- **Decision:** Build `AegisClient` on `httpx` (already installed, supports `MockTransport` for zero-network unit testing).
- **Security:** Redacts `api_key` in `__repr__`, enforces explicit timeouts, and normalizes HTTP errors into `AegisAPIError`.

## ADR-005: Versioned Defensive OWASP LLM Top 10 Taxonomy (`2025.1`)
- **Decision:** Maintain a standalone, read-only registry in `aegis_lab/safety/owasp_taxonomy.py` mapping `LLM01`–`LLM10` strictly to benign defensive evaluation descriptions and remediation controls.
- **Rationale:** Decouples safety taxonomy versioning from individual evaluator implementations so experiment reproducibility records can pin exact taxonomy versions.
