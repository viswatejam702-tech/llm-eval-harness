"""
Aegis Research Lab — Real Persisted CI/CD Evaluation & Regression Gate.
Evaluates actual persisted runs (or an explicit benchmark summary artifact)
with statistical bounds and exits non-zero if a regression alert or threshold failure occurs.
Never emits hardcoded pass metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from aegis_lab.storage.database import DatabaseManager
from aegis_lab.storage.models import EvalRunRecord, RegressionAlertRecord


def parse_args():
    parser = argparse.ArgumentParser(description="Aegis Research Lab CI Regression Gate")
    parser.add_argument("--min-mean-score", type=float, default=0.10, help="Minimum overall mean score [0, 1]")
    parser.add_argument("--fail-on-regressions", action="store_true", help="Exit non-zero if open regression alerts exist")
    parser.add_argument("--allow-empty", action="store_true", help="Exit 0 when DB has no persisted runs yet")
    parser.add_argument("--benchmark-json", type=str, default="reports/benchmark_results.json", help="Optional benchmark summary JSON")
    parser.add_argument("--report-output", type=str, default="reports/ci_summary.json", help="CI output JSON path")
    return parser.parse_args()


def run_ci_gate(args) -> int:
    db_mgr = DatabaseManager()
    db_mgr.init_schema()
    with db_mgr.session_scope() as db:
        latest_run = (
            db.query(EvalRunRecord)
            .filter(EvalRunRecord.status == "COMPLETED")
            .order_by(EvalRunRecord.finished_at.desc())
            .first()
        )
        open_alerts = db.query(RegressionAlertRecord).filter(RegressionAlertRecord.resolved.is_(False)).all()

    report: Dict[str, Any] = {"source": "none", "status": "PENDING", "failures": []}

    if latest_run is not None:
        mean_score = float(latest_run.summary_json.get("mean_score", 0.0))
        report = {
            "source": "database",
            "run_id": latest_run.id,
            "mean_score": mean_score,
            "ci_95": latest_run.summary_json.get("ci_95"),
            "total_items": latest_run.summary_json.get("total_items", 0),
            "open_regressions": len(open_alerts),
            "dimensions": latest_run.summary_json.get("dimensions", {}),
        }
        failures: List[str] = []
        if mean_score < args.min_mean_score:
            failures.append(f"Mean score {mean_score:.4f} below minimum threshold {args.min_mean_score:.4f}")
        if args.fail_on_regressions and open_alerts:
            failures.append(f"{len(open_alerts)} unresolved post-training regression alert(s)")
        report["failures"] = failures
        report["status"] = "PASSED" if not failures else "FAILED"
    elif Path(args.benchmark_json).exists():
        bench = json.loads(Path(args.benchmark_json).read_text(encoding="utf-8"))
        completed = [r for r in bench.get("models", []) if r.get("status") == "COMPLETED"]
        report = {
            "source": args.benchmark_json,
            "models_evaluated": len(completed),
            "models": completed,
            "status": "PASSED" if len(completed) > 0 else "FAILED",
            "failures": [] if completed else ["No completed real model evaluations found in benchmark report"],
        }
    else:
        report["status"] = "SKIPPED_NO_RUNS" if args.allow_empty else "FAILED"
        if not args.allow_empty:
            report["failures"] = ["No persisted evaluation runs or benchmark artifacts found; refusing fabricated pass."]

    out = Path(args.report_output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] in ("PASSED", "SKIPPED_NO_RUNS") else 1


if __name__ == "__main__":
    raise SystemExit(run_ci_gate(parse_args()))
