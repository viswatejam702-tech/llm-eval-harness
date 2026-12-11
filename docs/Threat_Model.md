# Aegis Research Lab — Threat Model & Security Architecture

## 1. Scope & Trust Boundaries
Aegis Research Lab executes untrusted LLM outputs, evaluates adversarial prompts, loads open-weight HuggingFace artifacts, and persists multi-tenant research records.

```
[Untrusted UI / API Clients]
       |  (SlidingWindowRateLimiter + RBAC API Key / Tenant Isolation + Pydantic Validation)
       v
[FastAPI Control Plane (/api/v2/*)]  ---> [Audit Logs + OTEL Structured JSON]
       |
       +--> [PostgreSQL / SQLite Metadata + Parquet Artifacts]
       |        (validate_safe_path + SHA-256 artifact integrity)
       v
[Bounded Worker Pool]
       |
       +--> [Model Adapter]  (validate_hf_model_id; trust_remote_code=False STRICTLY ENFORCED)
       +--> [Coding Evaluator] (AST blocklist + python -I isolated subprocess + memory/time cap)
```

## 2. Mitigated Threats

| Threat | Control Implemented (`aegis_lab/security.py`) |
|---|---|
| **Arbitrary Code Execution via HF Hub** (`trust_remote_code=True`) | `validate_hf_model_id` rejects shell/path traversal characters; `LocalHFAdapter` hardcodes `trust_remote_code=False`. |
| **Untrusted Generated Code Execution in Coding Eval** | `sandbox_run_python` parses candidate code with Python `ast.parse`, rejects disallowed imports (`os`, `subprocess`, `socket`, `ctypes`, `shutil`, `pathlib`, etc.) and builtins (`eval`, `exec`, `open`, `__import__`), and executes inside an isolated `python -I` subprocess under strict timeout (`3.0s`). |
| **Cross-Tenant Data Exfiltration** | Every SQL query filters by authenticated `actor.tenant_id`; `X-Tenant-Id` is validated against `^[a-zA-Z0-9_-]{1,64}$`. |
| **Privilege Escalation on Mutation Endpoints** | RBAC hierarchy (`viewer` < `researcher` < `admin`) guards run submission, cancellation, dataset uploads, comparisons, and worker recovery. |
| **Path Traversal in Parquet / Dataset Reads** | `validate_safe_path` resolves canonical paths and asserts containment within `ARTIFACTS_DIR` before DuckDB or file access. |
| **Abuse & DoS** | `SlidingWindowRateLimiter` (`240 req / 60s`), bounded worker semaphore concurrency, and adapter retry caps + circuit breaker. |
| **Artifact Tampering** | SHA-256 checksums recorded for datasets (`content_sha256`), experiment configs (`config_sha256`), and output Parquet files (`artifact_sha256`). |

## 3. Residual Risks & Operational Guidance
- `sandbox_run_python` uses Python AST allow/block filtering + `python -I` subprocess isolation on single-host deployments; high-risk untrusted code workloads in shared multi-tenant production should additionally place the worker container in gVisor, Kata Containers, or seccomp-restricted microVMs with `--network=none`.
- Enable `AEGIS_AUTH_REQUIRED=true` and inject strong keys via `AEGIS_API_KEYS_JSON` in any non-local deployment (see `docs/DEPLOYMENT_GUIDE.md`).
