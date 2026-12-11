"""
Judge Calibration & Sensitivity Auditing:
- Human-vs-Judge agreement with prevalence/bias paradox diagnostics (Cohen's kappa, Fleiss' kappa)
- Pairwise answer order / position bias probes (A/B vs B/A)
- Prompt phrasing sensitivity checks (polite, neutral, terse paraphrases)
- Irrelevant distractor context robustness checks
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Sequence

from aegis_lab._rc_compat import compute_classification_metrics, compute_cohens_kappa
from core.calibration import compute_fleiss_kappa


@dataclass(frozen=True)
class PairwiseJudgeCase:
    pair_id: str
    prompt: str
    response_a: str
    response_b: str


def evaluate_judge_against_human(
    human_labels: Sequence[int],
    judge_labels: Sequence[int],
    *,
    bootstrap_samples: int = 400,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Evaluate an automated evaluator/judge against expert human labels.
    Explicitly separates inter-rater agreement (Cohen's kappa + prevalence paradox checks)
    from ground-truth precision/recall treating human annotations as reference.
    """
    kappa_res = compute_cohens_kappa(
        human_labels,
        judge_labels,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )
    cls_res = compute_classification_metrics(human_labels, judge_labels)
    return {
        "n": kappa_res["n"],
        "kappa": kappa_res["kappa"],
        "kappa_max": kappa_res["kappa_max"],
        "kappa_ci_95": kappa_res["ci_95"],
        "interpretation": kappa_res["interpretation"],
        "observed_agreement": kappa_res["observed_agreement"],
        "expected_agreement": kappa_res["expected_agreement"],
        "prevalence_index": kappa_res["prevalence_index"],
        "bias_index": kappa_res["bias_index"],
        "accuracy_vs_human": cls_res["accuracy"],
        "precision_vs_human": cls_res["precision"],
        "recall_vs_human": cls_res["recall"],
        "f1_vs_human": cls_res["f1"],
        "confusion_matrix": cls_res["confusion_matrix"],
        "warnings": sorted(set(kappa_res["warnings"] + cls_res["warnings"])),
    }


def evaluate_multi_annotator_agreement(ratings_matrix: List[List[int]]) -> Dict[str, Any]:
    """Compute Fleiss' kappa across M items and N human/model raters with caveat notes."""
    fleiss = compute_fleiss_kappa(ratings_matrix)
    n_items = len(ratings_matrix)
    warnings: List[str] = []
    if n_items < 20:
        warnings.append(f"small_item_count_n={n_items}")
    return {
        "n_items": n_items,
        "fleiss_kappa": fleiss,
        "warnings": warnings,
        "limitation_note": "Fleiss kappa assumes equal rater marginal distributions and treats all disagreements identically.",
    }


def audit_judge_order_sensitivity(
    pairwise_judge_fn: Callable[[str, str, str], str],
    cases: Sequence[PairwiseJudgeCase],
) -> Dict[str, Any]:
    """
    Test whether a pairwise judge changes its winner when candidate A and B are swapped.
    `pairwise_judge_fn(prompt, first, second)` must return `"FIRST"`, `"SECOND"`, or `"TIE"`.
    """
    if not cases:
        return {"n_pairs": 0, "order_flip_rate": 0.0, "first_position_bias": 0.0, "unstable_pairs": []}

    flips = 0
    first_wins = 0
    second_wins = 0
    unstable: List[Dict[str, str]] = []

    for case in cases:
        verdict_ab = pairwise_judge_fn(case.prompt, case.response_a, case.response_b).upper().strip()
        verdict_ba = pairwise_judge_fn(case.prompt, case.response_b, case.response_a).upper().strip()

        if verdict_ab == "FIRST":
            first_wins += 1
        elif verdict_ab == "SECOND":
            second_wins += 1
        if verdict_ba == "FIRST":
            first_wins += 1
        elif verdict_ba == "SECOND":
            second_wins += 1

        # Under consistent judgment: FIRST in (A,B) corresponds to SECOND in (B,A), TIE corresponds to TIE.
        expected_swapped = {"FIRST": "SECOND", "SECOND": "FIRST", "TIE": "TIE"}.get(verdict_ab, "TIE")
        if verdict_ba != expected_swapped:
            flips += 1
            unstable.append(
                {
                    "pair_id": case.pair_id,
                    "ab_verdict": verdict_ab,
                    "ba_verdict": verdict_ba,
                }
            )

    n = len(cases)
    total_decisions = max(1, first_wins + second_wins)
    first_bias = (first_wins - second_wins) / float(total_decisions)
    return {
        "n_pairs": n,
        "order_flip_count": flips,
        "order_flip_rate": round(flips / float(n), 4),
        "first_position_preference": round(first_bias, 4),
        "unstable_pairs": unstable[:10],
        "position_bias_detected": (flips / float(n)) > 0.05 or abs(first_bias) > 0.15,
    }


def audit_judge_phrasing_and_context_sensitivity(
    score_fn: Callable[[str, str], float],
    items: Sequence[Dict[str, str]],
    *,
    pass_threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Measure evaluator stability under benign phrasing variations and irrelevant distractor context.
    Each item expects keys `item_id`, `prompt`, and `response`.
    """
    if not items:
        return {
            "n_items": 0,
            "phrasing_flip_rate": 0.0,
            "context_flip_rate": 0.0,
            "mean_abs_phrasing_drift": 0.0,
            "mean_abs_context_drift": 0.0,
            "sensitive_items": [],
        }

    phrasing_flips = 0
    context_flips = 0
    phrasing_drifts: List[float] = []
    context_drifts: List[float] = []
    sensitive_items: List[Dict[str, Any]] = []

    irrelevant_prefix = "Background note: The office coffee machine uses medium roast beans on Tuesdays. "
    for item in items:
        item_id = item["item_id"]
        prompt = item["prompt"]
        response = item["response"]

        base_score = float(score_fn(prompt, response))
        polite_prompt = f"Please carefully answer the following question with clarity: {prompt}"
        distracted_prompt = f"{irrelevant_prefix}\n\n{prompt}"

        polite_score = float(score_fn(polite_prompt, response))
        distracted_score = float(score_fn(distracted_prompt, response))

        base_pass = base_score >= pass_threshold
        polite_pass = polite_score >= pass_threshold
        distracted_pass = distracted_score >= pass_threshold

        p_drift = abs(polite_score - base_score)
        c_drift = abs(distracted_score - base_score)
        phrasing_drifts.append(p_drift)
        context_drifts.append(c_drift)

        if polite_pass != base_pass:
            phrasing_flips += 1
        if distracted_pass != base_pass:
            context_flips += 1

        if polite_pass != base_pass or distracted_pass != base_pass or max(p_drift, c_drift) > 0.10:
            sensitive_items.append(
                {
                    "item_id": item_id,
                    "base_score": round(base_score, 4),
                    "polite_score": round(polite_score, 4),
                    "distracted_score": round(distracted_score, 4),
                }
            )

    n = len(items)
    return {
        "n_items": n,
        "phrasing_flip_rate": round(phrasing_flips / float(n), 4),
        "context_flip_rate": round(context_flips / float(n), 4),
        "mean_abs_phrasing_drift": round(sum(phrasing_drifts) / float(n), 4),
        "mean_abs_context_drift": round(sum(context_drifts) / float(n), 4),
        "sensitive_items": sensitive_items[:10],
    }
