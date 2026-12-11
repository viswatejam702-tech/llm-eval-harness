#!/usr/bin/env bash
set -euo pipefail

echo "=== Aegis Research Lab: Reproducible Benchmark Pipeline ==="
python -m pip install --upgrade pip
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

alembic upgrade head
python scripts/run_benchmark_experiment.py
python scripts/aegis_ci_gate.py
echo "=== Reproduction complete. See reports/BENCHMARK_REPORT.md and reports/benchmark_results.json ==="
