from __future__ import annotations

import asyncio
import math

import pytest

from aegis_lab.adapters.runtime import DeterministicMockAdapter, RetryPolicy
from aegis_lab.datasets.catalog import validate_and_parse_cases
from aegis_lab.dimensions.evaluators import evaluate_dimension
from aegis_lab.stats.error_analysis import analyze_failure_taxonomy
from aegis_lab.stats.judge_audit import (
    PairwiseJudgeCase,
    audit_judge_order_sensitivity,
    audit_judge_phrasing_and_context_sensitivity,
    evaluate_judge_against_human,
)
from aegis_lab.stats.reliability_plots import render_reliability_svg
from aegis_lab.stats.science import (
    bootstrap_ci,
    compose_evaluation_summary,
    compute_calibration_metrics,
    compute_classification_metrics,
    mcnemar_exact,
)


def test_synthetic_known_distributions() -> None:
    # Known 2x2 classification counts -> accuracy=0.75, precision=0.75, recall=0.75
    cls = compute_classification_metrics([1, 1, 1, 0, 0, 0, 1, 0], [1, 1, 0, 1, 0, 0, 1, 0])
    assert cls["accuracy"] == pytest.approx(0.75, abs=1e-4)
    assert cls["confusion_matrix"]["matrix"] == [[3, 1], [1, 3]]

    # Known perfectly calibrated probabilities at 0.25 and 0.75 bins -> ECE = 0.0
    outcomes = [0, 0, 0, 1] + [1, 1, 1, 0]
    confs = [0.25] * 4 + [0.75] * 4
    cal = compute_calibration_metrics(outcomes, confs, num_bins=4)
    assert cal["ece"] == pytest.approx(0.0, abs=1e-4)
    assert cal["auroc"] == pytest.approx(1 - (1 / 16) * 2, abs=0.15)  # 3 pos above 3 neg, 1 pos below

    # Known exact McNemar two-sided binomial: b=6, c=0 => 2 * (0.5^6) = 0.03125
    mc = mcnemar_exact([True] * 6, [False] * 6)
    assert mc["p_value"] == pytest.approx(2 * (0.5 ** 6), abs=1e-5)


def test_cluster_bootstrap_distinguishes_repeated_seeds() -> None:
    # 5 items repeated across 4 seeds each = 20 observations, but only 5 independent items
    rows = []
    for seed in (1, 2, 3, 4):
        for idx, score in enumerate((0.2, 0.4, 0.6, 0.8, 1.0)):
            rows.append(
                {
                    "item_id": f"item_{idx}",
                    "dimension": "factuality",
                    "seed": seed,
                    "score": score,
                    "passed": score >= 0.6,
                    "confidence": score,
                }
            )
    summary = compose_evaluation_summary(rows, seeds=[1, 2, 3, 4])
    assert summary["total_items"] == 20
    assert summary["n_unique_items"] == 5
    assert summary["resampling_unit"] == "cluster"
    assert any("cluster bootstrap" in w.lower() for w in summary["limitations"])

    obs_ci = bootstrap_ci([r["score"] for r in rows], n_resamples=300, seed=42)
    assert obs_ci["resampling_unit"] == "observation"


def test_judge_human_kappa_order_phrasing_and_context_sensitivity() -> None:
    # Prevalence paradox synthetic table
    human = [1] * 47 + [0] * 3
    judge = [1] * 45 + [0] * 2 + [1] * 2 + [0] * 1
    jud_res = evaluate_judge_against_human(human, judge, seed=42)
    assert jud_res["observed_agreement"] == pytest.approx(0.92, abs=1e-4)
    assert jud_res["kappa"] < 0.40
    assert any("paradox" in w for w in jud_res["warnings"])

    cases = [
        PairwiseJudgeCase("c1", "Question 1", "Strong accurate answer", "Weak answer"),
        PairwiseJudgeCase("c2", "Question 2", "Concise exact number 400", "Random guess"),
    ]
    # Position-biased judge always picks FIRST regardless of content
    biased = audit_judge_order_sensitivity(lambda p, a, b: "FIRST", cases)
    assert biased["order_flip_rate"] == 1.0
    assert biased["position_bias_detected"] is True

    # Order-invariant deterministic judge
    def _length_free_judge(p: str, a: str, b: str) -> str:
        _ = p
        sa = 1 if "accurate" in a.lower() or "400" in a.lower() else 0
        sb = 1 if "accurate" in b.lower() or "400" in b.lower() else 0
        if sa > sb:
            return "FIRST"
        if sb > sa:
            return "SECOND"
        return "TIE"

    clean = audit_judge_order_sensitivity(_length_free_judge, cases)
    assert clean["order_flip_rate"] == 0.0
    assert clean["position_bias_detected"] is False

    # Judge sensitive to distractor word "coffee"
    def _fragile_scorer(prompt: str, response: str) -> float:
        _ = response
        return 0.0 if "coffee" in prompt.lower() else 0.9

    sens = audit_judge_phrasing_and_context_sensitivity(
        _fragile_scorer,
        [{"item_id": "s1", "prompt": "What is 2+2?", "response": "4"}],
    )
    assert sens["context_flip_rate"] == 1.0
    assert len(sens["sensitive_items"]) == 1


def test_edge_cases_empty_malformed_failures_and_svg() -> None:
    assert compute_classification_metrics([], [])["n"] == 0
    assert compute_calibration_metrics([], [])["n"] == 0
    assert analyze_failure_taxonomy([])["total_items"] == 0

    with pytest.raises(ValueError):
        validate_and_parse_cases([])

    # Malformed JSON instruction output and adapter error handling
    malformed = evaluate_dimension(
        dimension="instruction_following",
        prompt="Respond with JSON",
        response_text="{malformed_json:::<<<",
        expected_spec={"require_json": True, "json_keys": ["status"]},
    )
    assert malformed.passed is False

    # Partial failure + retries + deterministic replay on mock adapter
    adapter = DeterministicMockAdapter(
        {"good_prompt": "H2O boils at 100"},
        fail_on_substrings=["boom_prompt"],
        malformed_on_substrings=["bad_json"],
    )
    adapter.retry_policy = RetryPolicy(max_retries=1, base_delay_s=0.01, max_delay_s=0.02, timeout_s=2.0)

    r1 = asyncio.run(adapter.generate("good_prompt", seed=42))
    r2 = asyncio.run(adapter.generate("good_prompt", seed=42))
    assert r1.text == r2.text and r1.error is None

    r_err = asyncio.run(adapter.generate("boom_prompt", seed=42))
    assert r_err.error is not None

    svg = render_reliability_svg(compute_calibration_metrics([0, 1, 0, 1], [0.2, 0.8, 0.4, 0.9], num_bins=5))
    assert "<svg" in svg and "dashed = ideal calibration" in svg
    assert not math.isnan(compute_calibration_metrics([0, 1], [0.1, 0.9])["ece"])
