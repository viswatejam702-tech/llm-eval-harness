"""
Aegis Harness Lift Benchmark Runner
===================================
Compares Baseline (no tools) vs Harnessed (safe tools + validation) on the
36-task JSONL suite in benchmarks/harness_lift_tasks.jsonl.
Saves real measured output to results/harness_lift.json — zero fabricated numbers.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from serving.agent_harness import execute_validated_tool
from serving.observability import record_run

REPO_ROOT = Path(__file__).resolve().parent.parent
TASKS_PATH = REPO_ROOT / "benchmarks" / "harness_lift_tasks.jsonl"
RESULTS_PATH = REPO_ROOT / "results" / "harness_lift.json"


def load_tasks(path: Path = TASKS_PATH) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                tasks.append(json.loads(s))
    return tasks


def grade_answer(task: Dict[str, Any], answer: str) -> bool:
    expected = str(task["expected"]).strip().lower()
    ans = str(answer or "").strip().lower()
    if task["category"] == "arithmetic":
        try:
            return abs(float(ans) - float(expected)) < 1e-4
        except ValueError:
            return expected in ans
    return expected in ans


def run_harness_lift_local() -> Dict[str, Any]:
    """
    Executes the real deterministic comparison:
    - baseline_no_tools: blind model-free stub (honestly returns empty/abstain without tools)
    - harnessed_with_tools: real calculator / json_lookup / doc_search execution + grader
    """
    t0 = time.perf_counter()
    tasks = load_tasks()
    baseline_passed = 0
    harnessed_passed = 0
    per_task: List[Dict[str, Any]] = []

    for task in tasks:
        # Baseline mode has NO tools and NO LLM in offline mode -> cannot compute/lookup
        base_ans = ""
        base_ok = grade_answer(task, base_ans)
        if base_ok:
            baseline_passed += 1

        # Harnessed mode invokes real validated tools
        cat = task["category"]
        if cat == "arithmetic":
            ok, res = execute_validated_tool("calculator", {"expression": task["expression"]})
            h_ans = str(res["value"]) if ok else str(res)
        elif cat == "json_lookup":
            ok, res = execute_validated_tool("json_lookup", {"key": task["key"]})
            h_ans = str(res.get("value", "")) if ok else str(res)
        else:
            ok, res = execute_validated_tool("doc_search", {"query": task["query"]})
            h_ans = " ".join(m["content"] for m in res.get("matches", [])) if ok else str(res)

        h_ok = grade_answer(task, h_ans)
        if h_ok:
            harnessed_passed += 1

        per_task.append({
            "id": task["id"],
            "category": cat,
            "prompt": task["prompt"],
            "expected": task["expected"],
            "baseline_passed": base_ok,
            "harnessed_passed": h_ok,
            "harnessed_output_preview": h_ans[:140],
        })

    n = max(len(tasks), 1)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode_note": (
            "Measured offline deterministic tool-harness verification (no remote LLM API called). "
            "Set OPENAI_API_KEY / ANTHROPIC_API_KEY / DEEPSEEK_API_KEY to compare live LLM baselines."
        ),
        "task_count": len(tasks),
        "summary": [
            {
                "label": "Offline Baseline (No Tools / No LLM)",
                "passed": baseline_passed,
                "total": len(tasks),
                "accuracy": round(baseline_passed / n, 4),
                "avg_tokens": 0,
                "avg_cost_usd": 0.0,
            },
            {
                "label": "Harnessed (Validated Tools: calc + json + doc_search)",
                "passed": harnessed_passed,
                "total": len(tasks),
                "accuracy": round(harnessed_passed / n, 4),
                "avg_tokens": 0,
                "avg_cost_usd": 0.0,
            },
        ],
        "lift_delta_accuracy": round((harnessed_passed - baseline_passed) / n, 4),
        "total_latency_ms": elapsed_ms,
        "per_task": per_task,
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    record_run(
        mode="harness_lift",
        provider="local_demo",
        model="deterministic-local",
        input_tokens=0,
        output_tokens=0,
        latency_ms=elapsed_ms,
        llm_calls=0,
        tool_calls=len(tasks),
        status="completed",
        payload={"task_count": len(tasks), "harnessed_passed": harnessed_passed},
    )
    return report


def load_saved_results() -> Dict[str, Any]:
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    return run_harness_lift_local()
