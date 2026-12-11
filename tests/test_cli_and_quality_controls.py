from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from aegis_lab.cli import main as cli_main
from aegis_lab.datasets.catalog import build_post_training_suite
from aegis_lab.datasets.quality import (
    audit_dataset_quality,
    check_split_integrity,
    detect_exact_and_near_duplicates,
)
from aegis_lab.specs.benchmark_spec import load_benchmark_spec


def test_benchmark_specs_load_and_convert_to_research_core() -> None:
    spec1 = load_benchmark_spec("benchmarks/specs/post_train_12dim.yaml")
    spec2 = load_benchmark_spec("benchmarks/specs/coding_reasoning_tool_suite.yaml")

    assert spec1.benchmark_id == "aegis_post_train_12dim"
    assert len(spec1.dimensions) == 12
    rc1 = spec1.to_research_core_spec(model_id="mock/base", provider="mock")
    assert rc1.experiment_id == "aegis_post_train_12dim@1.0.0"

    assert spec2.benchmark_id == "aegis_coding_reasoning_tools"
    assert "coding" in spec2.dimensions
    rc2 = spec2.to_research_core_spec(model_id="mock/base", provider="mock")
    assert rc2.tags["task_type"] == "verifiable_execution_and_tools"


def test_dataset_quality_duplicates_and_split_leakage() -> None:
    bundled = build_post_training_suite()
    clean_audit = audit_dataset_quality(bundled)
    assert clean_audit["quality_passed"] is True
    assert clean_audit["duplicates"]["exact_duplicate_count"] == 0
    assert clean_audit["split_integrity"]["leakage_detected"] is False

    leaked = [
        {"item_id": "a1", "split": "train", "dimension": "factuality", "prompt": "Explain photosynthesis in plants clearly with chlorophyll and sunlight."},
        {"item_id": "a2", "split": "test", "dimension": "factuality", "prompt": "Explain photosynthesis in plants clearly with chlorophyll and sunlight."},
        {"item_id": "a3", "split": "test", "dimension": "factuality", "prompt": "Explain photosynthesis in plants clearly with chlorophyll and sunlight today"},
    ]
    dups = detect_exact_and_near_duplicates(leaked, similarity_threshold=0.75)
    assert dups["exact_duplicate_count"] == 1
    assert dups["near_duplicate_count"] >= 1

    split_res = check_split_integrity(leaked, leakage_jaccard_threshold=0.75)
    assert split_res["leakage_detected"] is True
    assert len(split_res["cross_split_exact_leaks"]) == 1


def test_cli_end_to_end_degraded_regression_and_report(tmp_path: Path, monkeypatch, capsys) -> None:
    db_file = tmp_path / "aegis_cli_test.db"
    artifacts_dir = tmp_path / "artifacts"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("AEGIS_ARTIFACTS_DIR", str(artifacts_dir))

    # 1. Check dataset
    assert cli_main(["check-dataset", "--strict"]) == 0
    capsys.readouterr()

    # 2. Evaluate baseline mock
    base_json = tmp_path / "base.json"
    rc_base = cli_main(
        [
            "evaluate",
            "--spec",
            "benchmarks/specs/coding_reasoning_tool_suite.yaml",
            "--adapter",
            "mock",
            "--model",
            "mock/strong-baseline",
            "--seeds",
            "42",
            "--json-out",
            str(base_json),
        ]
    )
    assert rc_base == 0
    base_out = json.loads(base_json.read_text(encoding="utf-8"))
    capsys.readouterr()
    assert base_out["is_mock_adapter"] is True
    assert base_out["summary"]["mean_score"] >= 0.90

    # 3. Evaluate deliberately degraded mock
    cand_json = tmp_path / "cand.json"
    rc_cand = cli_main(
        [
            "evaluate",
            "--spec",
            "benchmarks/specs/coding_reasoning_tool_suite.yaml",
            "--adapter",
            "degraded_mock",
            "--model",
            "mock/degraded-candidate",
            "--seeds",
            "42",
            "--json-out",
            str(cand_json),
        ]
    )
    assert rc_cand == 0
    cand_out = json.loads(cand_json.read_text(encoding="utf-8"))
    capsys.readouterr()
    assert cand_out["summary"]["mean_score"] < base_out["summary"]["mean_score"]

    # 4. Compare baseline vs degraded candidate expecting exit code 2
    rc_cmp = cli_main(
        [
            "compare",
            "--baseline",
            base_out["run_id"],
            "--candidate",
            cand_out["run_id"],
            "--fail-on-regression",
        ]
    )
    assert rc_cmp == 2
    cmp_payload = json.loads(capsys.readouterr().out)
    assert cmp_payload["regression_detected"] is True
    assert cmp_payload["regressions_count"] >= 1

    # 5. Inspect failure taxonomy
    assert cli_main(["failures", "--run", cand_out["run_id"], "--limit", "3"]) == 0
    fail_payload = json.loads(capsys.readouterr().out)
    assert fail_payload["total_failures"] >= 1
    assert len(fail_payload["failure_examples"]) >= 1

    # 6. Audit judge
    assert cli_main(["audit-judge"]) == 0
    judge_payload = json.loads(capsys.readouterr().out)
    assert "human_vs_judge" in judge_payload
    assert "order_sensitivity" in judge_payload

    # 7. Generate Markdown report + SVG reliability diagram
    rep_md = tmp_path / "report.md"
    rep_svg = tmp_path / "rel.svg"
    assert (
        cli_main(
            [
                "report",
                "--baseline",
                base_out["run_id"],
                "--candidate",
                cand_out["run_id"],
                "--out",
                str(rep_md),
                "--svg-out",
                str(rep_svg),
            ]
        )
        == 0
    )
    capsys.readouterr()
    md_text = rep_md.read_text(encoding="utf-8")
    svg_text = rep_svg.read_text(encoding="utf-8")
    assert "SIGNIFICANT_REGRESSION" in md_text
    assert "<svg" in svg_text and "ECE=" in svg_text

    # Close any cached SQLite handles if present
    sqlite3.connect(str(db_file)).close()
