"""
Aegis Research Lab — Reproducible Multi-Model Post-Training Benchmark Runner.

Executes identical evaluation conditions (same dataset SHA-256, prompt template,
decoding config, random seed, and evaluator version) across 3 documented small
open-weight HuggingFace models/configurations compatible with CPU hardware.
If a model or compute resource cannot be loaded, records it explicitly as PENDING
rather than fabricating metrics.

Outputs:
  - Persisted records in PostgreSQL/SQLite + Zstd Parquet (queried by /api/v2/* and UI)
  - reports/benchmark_results.json
  - reports/BENCHMARK_REPORT.md
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from aegis_lab.datasets.catalog import build_post_training_suite, validate_and_parse_cases
from aegis_lab.dimensions.evaluators import ALL_DIMENSIONS
from aegis_lab.regression.engine import compare_eval_runs
from aegis_lab.security import sha256_json
from aegis_lab.storage.database import DatabaseManager
from aegis_lab.storage.models import EvalDatasetRecord, EvalRunRecord, ExperimentRecord
from aegis_lab.storage.parquet_store import ParquetAnalyticsStore
from aegis_lab.workers.runner import capture_environment_metadata, execute_eval_run

BENCHMARK_CONFIGS: List[Dict[str, Any]] = [
    {
        "name": "tiny-gpt2 Baseline Greedy",
        "model_id": "sshleifer/tiny-gpt2",
        "checkpoint_tag": "tiny-gpt2-greedy",
        "decoding": {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 36},
        "seed": 42,
    },
    {
        "name": "DistilGPT2 Greedy Reference",
        "model_id": "distilbert/distilgpt2",
        "checkpoint_tag": "distilgpt2-greedy",
        "decoding": {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 36},
        "seed": 42,
    },
    {
        "name": "Tiny-Random-Llama Structural Control",
        "model_id": "hf-internal-testing/tiny-random-LlamaForCausalLM",
        "checkpoint_tag": "tiny-llama-greedy",
        "decoding": {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 36},
        "seed": 42,
    },
]


def _ensure_dataset(db_mgr: DatabaseManager, store: ParquetAnalyticsStore) -> tuple[str, str, int]:
    with db_mgr.session_scope() as db:
        existing = (
            db.query(EvalDatasetRecord)
            .filter(EvalDatasetRecord.tenant_id == "default", EvalDatasetRecord.name == "aegis_post_train_suite")
            .first()
        )
        if existing is not None:
            return existing.id, existing.content_sha256, existing.item_count

        raw_cases = build_post_training_suite()
        parsed = validate_and_parse_cases(raw_cases)
        art = store.datasets_dir / "default_aegis_post_train_suite_v1.json"
        art.write_text(json.dumps(parsed["cases"], indent=2), encoding="utf-8")
        ds = EvalDatasetRecord(
            tenant_id="default",
            name="aegis_post_train_suite",
            version="1.0.0",
            source="curated_12_dimension_benchmark",
            dimensions=parsed["dimensions"],
            splits_summary=parsed["splits_summary"],
            item_count=parsed["item_count"],
            content_sha256=parsed["content_sha256"],
            contamination_report={"status": "curated_internal", "exact_matches": 0, "ngram_flagged": 0, "contamination_rate": 0.0},
            artifact_path=str(art),
        )
        db.add(ds)
        db.flush()
        return ds.id, ds.content_sha256, ds.item_count


async def run_benchmark() -> Dict[str, Any]:
    db_mgr = DatabaseManager()
    db_mgr.init_schema()
    store = ParquetAnalyticsStore()
    dataset_id, dataset_sha, dataset_count = _ensure_dataset(db_mgr, store)
    env = capture_environment_metadata()

    model_results: List[Dict[str, Any]] = []
    completed_runs: List[tuple[str, str, Dict[str, Any]]] = []

    for cfg in BENCHMARK_CONFIGS:
        with db_mgr.session_scope() as db:
            config_sha = sha256_json(
                {
                    "model_id": cfg["model_id"],
                    "checkpoint_tag": cfg["checkpoint_tag"],
                    "dataset_sha": dataset_sha,
                    "decoding": cfg["decoding"],
                    "seed": cfg["seed"],
                }
            )
            exp = ExperimentRecord(
                tenant_id="default",
                name=cfg["name"],
                model_id=cfg["model_id"],
                model_revision="main",
                adapter_type="local_hf",
                tokenizer_id=cfg["model_id"],
                checkpoint_tag=cfg["checkpoint_tag"],
                dataset_id=dataset_id,
                dataset_version="1.0.0",
                prompt_template_version="v1.0",
                prompt_template_sha256=sha256_json("{prompt}"),
                evaluator_version="aegis-eval-3.0",
                decoding_config=cfg["decoding"],
                random_seed=cfg["seed"],
                git_commit=env["git_commit"],
                lockfile_sha256=env["lockfile_sha256"],
                hardware_metadata=env["hardware"],
                config_sha256=config_sha,
                notes="Published reproducible CPU open-weight benchmark",
                created_by="benchmark_runner",
            )
            db.add(exp)
            db.flush()
            run = EvalRunRecord(
                tenant_id="default",
                experiment_id=exp.id,
                status="QUEUED",
                dimensions=list(ALL_DIMENSIONS),
                seeds=[cfg["seed"]],
            )
            db.add(run)
            db.flush()
            run_id = run.id
            exp_id = exp.id

        try:
            outcome = await execute_eval_run(
                db_mgr,
                store,
                run_id=run_id,
                worker_id="benchmark_runner",
                concurrency=1,
            )
            items = store.query_run_items(outcome["parquet_path"], limit=500)
            failures = [
                {
                    "item_id": it["item_id"],
                    "dimension": it["dimension"],
                    "failure_reason": it["failure_reason"],
                    "response_excerpt": str(it["response"])[:160],
                }
                for it in items
                if not it["passed"]
            ]
            all_failed_infra = bool(items) and all("AdapterError" in (it.get("failure_reason") or "") for it in items)
            if all_failed_infra:
                entry = {
                    "model_id": cfg["model_id"],
                    "checkpoint_tag": cfg["checkpoint_tag"],
                    "experiment_id": exp_id,
                    "run_id": run_id,
                    "status": "PENDING",
                    "reason": items[0]["failure_reason"],
                    "summary": {},
                    "failure_examples": failures[:5],
                    "raw_items": [],
                }
            else:
                latencies = [float(it["latency_ms"]) for it in items]
                entry = {
                    "model_id": cfg["model_id"],
                    "checkpoint_tag": cfg["checkpoint_tag"],
                    "experiment_id": exp_id,
                    "run_id": run_id,
                    "parquet_path": outcome["parquet_path"],
                    "artifact_sha256": outcome["artifact_sha256"],
                    "status": "COMPLETED",
                    "decoding": cfg["decoding"],
                    "seed": cfg["seed"],
                    "mean_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
                    "summary": outcome["summary"],
                    "failure_examples": failures[:8],
                    "raw_items": items,
                }
                completed_runs.append((run_id, cfg["model_id"], entry))
            model_results.append(entry)
        except Exception as exc:
            model_results.append(
                {
                    "model_id": cfg["model_id"],
                    "checkpoint_tag": cfg["checkpoint_tag"],
                    "experiment_id": exp_id,
                    "run_id": run_id,
                    "status": "PENDING",
                    "reason": f"{type(exc).__name__}: {exc}",
                    "summary": {},
                    "failure_examples": [],
                    "raw_items": [],
                }
            )

    comparisons: List[Dict[str, Any]] = []
    if len(completed_runs) >= 2:
        base_id, base_model, _ = completed_runs[0]
        with db_mgr.session_scope() as db:
            base_rec = db.get(EvalRunRecord, base_id)
            for cand_id, cand_model, _ in completed_runs[1:]:
                cand_rec = db.get(EvalRunRecord, cand_id)
                if base_rec and cand_rec:
                    cmp = compare_eval_runs(
                        db,
                        store,
                        tenant_id="default",
                        baseline_run=base_rec,
                        candidate_run=cand_rec,
                        persist_alerts=True,
                    )
                    comparisons.append({"baseline_model": base_model, "candidate_model": cand_model, "comparison": cmp})

    payload: Dict[str, Any] = {
        "benchmark_suite": "aegis_post_train_suite@1.0.0",
        "dataset_sha256": dataset_sha,
        "dataset_items": dataset_count,
        "environment": env,
        "models": model_results,
        "comparisons": comparisons,
    }

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    (reports_dir / "benchmark_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Render Markdown report strictly from real measured payload
    md_lines = [
        "# Aegis Research Lab — Published Benchmark Experiment Report",
        "",
        f"- **Dataset:** `aegis_post_train_suite@1.0.0` (`N = {dataset_count}` items across 12 dimensions, SHA-256 `{dataset_sha[:16]}...`)",
        f"- **Git Commit:** `{env['git_commit']}`",
        f"- **Hardware:** `{env['hardware']['device_name']}` ({env['hardware']['cpu_count']} CPUs), Python `{env['hardware']['python_version']}`, PyTorch `{env['hardware']['torch_version']}`",
        "- **Integrity Note:** Zero fabricated outcomes. Any unreachable model is marked `PENDING`.",
        "",
        "## Model Performance & Calibration Summary",
        "| Model | Tag | Status | Mean Score (95% CI) | Pass Rate | ECE | Brier | Mean Latency (ms) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m in model_results:
        if m["status"] == "COMPLETED":
            s = m["summary"]
            cal = s.get("calibration", {})
            md_lines.append(
                f"| `{m['model_id']}` | `{m['checkpoint_tag']}` | `COMPLETED` | `{s['mean_score']}` `{s['ci_95']}` | `{s['pass_rate']}` | `{cal.get('ece')}` | `{cal.get('brier_score')}` | `{m['mean_latency_ms']}` |"
            )
        else:
            md_lines.append(f"| `{m['model_id']}` | `{m['checkpoint_tag']}` | `PENDING` | N/A | N/A | N/A | N/A | N/A ({m.get('reason', '')[:80]}) |")

    if comparisons:
        md_lines.extend(["", "## Statistical Comparisons (Paired Bootstrap + Holm-Bonferroni)"])
        for c in comparisons:
            ov = c["comparison"]["overall"]
            md_lines.append(
                f"- **`{c['baseline_model']}` vs `{c['candidate_model']}`:** Δ=`{ov['delta']}`, 95% Diff CI=`{ov['ci_95_diff']}`, p=`{ov['p_value']}`, Cohen's d=`{ov['effect_size_d']}`, Regressions=`{c['comparison']['regressions_count']}`, Improvements=`{c['comparison']['improvements_count']}`"
            )

    md_lines.extend(["", "## Sample Observed Failure Cases"])
    for m in model_results:
        if m.get("failure_examples"):
            ex = m["failure_examples"][0]
            md_lines.append(
                f"- `{m['model_id']}` [{ex['dimension']} / `{ex['item_id']}`]: {ex['failure_reason']} | Excerpt: `{ex['response_excerpt']}`"
            )

    md_lines.extend(["", "## Reproduction Instructions", "```powershell", ".\\scripts\\reproduce.ps1", "```"])
    (reports_dir / "BENCHMARK_REPORT.md").write_text("\n".join(md_lines), encoding="utf-8")
    return payload


if __name__ == "__main__":
    result = asyncio.run(run_benchmark())
    completed = sum(1 for m in result["models"] if m["status"] == "COMPLETED")
    print(f"Benchmark completed: {completed}/{len(result['models'])} models finished.")
