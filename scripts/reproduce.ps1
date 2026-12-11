$ErrorActionPreference = "Stop"

Write-Host "=== Aegis Research Lab: Reproducible Benchmark Pipeline ==="
alembic upgrade head
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

python scripts/run_benchmark_experiment.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

python scripts/aegis_ci_gate.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== Reproduction complete. See reports/BENCHMARK_REPORT.md and reports/benchmark_results.json ==="
