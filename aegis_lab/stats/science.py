"""
Measurement Science & Statistical Inference Engine for Aegis Research Lab.
Never reports a bare average without sample counts, composition, uncertainty intervals,
calibration metrics, and explicit limitations.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

from aegis_lab import _rc_compat as rc_metrics


def compute_classification_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, Any]:
    if len(y_true) != len(y_pred) or len(y_true) == 0:
        return {
            "n": 0,
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "tp": 0,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "confusion_matrix": {"tp": 0, "tn": 0, "fp": 0, "fn": 0, "labels": [0, 1], "matrix": [[0, 0], [0, 0]]},
            "warnings": ["empty_inputs"],
        }
    res = rc_metrics.compute_classification_metrics(y_true, y_pred)
    cm = res["confusion_matrix"]
    return {
        "n": res["n"],
        "accuracy": round(res["accuracy"], 4),
        "precision": round(res["precision"], 4),
        "recall": round(res["recall"], 4),
        "f1": round(res["f1"], 4),
        "specificity": round(res["specificity"], 4),
        "tp": cm["tp"],
        "tn": cm["tn"],
        "fp": cm["fp"],
        "fn": cm["fn"],
        "confusion_matrix": cm,
        "warnings": res["warnings"],
    }


def compute_calibration_metrics(
    outcomes: Sequence[int],
    confidences: Sequence[float],
    num_bins: int = 10,
) -> Dict[str, Any]:
    if len(outcomes) != len(confidences) or len(outcomes) == 0:
        return {
            "n": 0,
            "ece": 0.0,
            "mce": 0.0,
            "brier_score": 0.0,
            "auroc": None,
            "bins": [],
            "reliability_bins": [],
            "warnings": ["empty_inputs"],
        }
    res = rc_metrics.compute_calibration_metrics(outcomes, confidences, num_bins=num_bins)
    non_empty_legacy_bins = [
        {
            "range": [round(b["bin_lower"], 2), round(b["bin_upper"], 2)],
            "count": b["count"],
            "mean_confidence": round(float(b["avg_confidence"]), 4),
            "empirical_accuracy": round(float(b["empirical_accuracy"]), 4),
        }
        for b in res["reliability_bins"]
        if b["count"] > 0 and b["avg_confidence"] is not None
    ]
    return {
        "n": res["n"],
        "num_bins": res["num_bins"],
        "ece": round(res["ece"], 4),
        "mce": round(res["mce"], 4),
        "brier_score": round(res["brier_score"], 4),
        "auroc": round(res["auroc"], 4) if res["auroc"] is not None else None,
        "bins": non_empty_legacy_bins,
        "reliability_bins": res["reliability_bins"],
        "warnings": res["warnings"],
    }


def bootstrap_ci(
    values: Sequence[float],
    *,
    confidence: float = 0.95,
    n_resamples: int = 500,
    seed: int = 42,
    unit_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    res = rc_metrics.bootstrap_ci(
        values,
        confidence=confidence,
        n_resamples=n_resamples,
        seed=seed,
        unit_ids=unit_ids,
    )
    return {
        "n": res["n"],
        "n_units": res["n_units"],
        "resampling_unit": res["resampling_unit"],
        "mean": round(res["mean"], 4),
        "std": round(res["std"], 4),
        "ci_low": round(res["ci_lower"], 4),
        "ci_high": round(res["ci_upper"], 4),
        "warnings": res["warnings"],
    }


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    return round(rc_metrics.cohens_d(a, b), 4)


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    return round(rc_metrics.cliffs_delta(a, b), 4)


def mcnemar_exact(base_passed: Sequence[bool], cand_passed: Sequence[bool]) -> Dict[str, Any]:
    res = rc_metrics.mcnemar_exact(base_passed, cand_passed)
    if res["n"] == 0:
        return {"n": 0, "b_only": 0, "c_only": 0, "b_only_regressed": 0, "c_only_improved": 0, "p_value": 1.0}
    return {
        "n": res["n"],
        "b_only": res["b_regressions"],
        "c_only": res["c_improvements"],
        "b_only_regressed": res["b_regressions"],
        "c_only_improved": res["c_improvements"],
        "discordant": res["discordant"],
        "p_value": round(float(res["p_value"]), 6),
    }


def paired_bootstrap_diff(
    base_scores: Sequence[float],
    cand_scores: Sequence[float],
    *,
    n_resamples: int = 800,
    seed: int = 42,
    unit_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    if len(base_scores) != len(cand_scores) or len(base_scores) == 0:
        return {
            "n": 0,
            "n_units": 0,
            "resampling_unit": "pair",
            "mean_diff": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "p_value": 1.0,
            "effect_size_d": 0.0,
            "cliffs_delta": 0.0,
            "warnings": ["empty_pairs"],
        }
    res = rc_metrics.paired_bootstrap_diff(
        base_scores,
        cand_scores,
        n_resamples=n_resamples,
        seed=seed,
        unit_ids=unit_ids,
    )
    return {
        "n": res["n"],
        "n_units": res["n_units"],
        "resampling_unit": res["resampling_unit"],
        "mean_diff": round(res["mean_diff"], 4),
        "ci_low": round(res["ci_lower"], 4),
        "ci_high": round(res["ci_upper"], 4),
        "p_value": round(float(res["p_value"]), 6),
        "effect_size_d": round(res["cohens_d"], 4),
        "cliffs_delta": round(res["cliffs_delta"], 4),
        "warnings": res["warnings"],
    }


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    return [round(p, 6) for p in rc_metrics.holm_bonferroni(p_values)]


def benjamini_hochberg(p_values: Sequence[float]) -> List[float]:
    return [round(p, 6) for p in rc_metrics.benjamini_hochberg(p_values)]


def _word_ngrams(text: str, n: int = 5) -> set[str]:
    toks = [t for t in (text or "").lower().split() if t]
    if len(toks) < n:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def check_contamination(
    eval_prompts: Sequence[str],
    reference_corpora: Sequence[str],
    *,
    ngram_size: int = 5,
) -> Dict[str, Any]:
    """Detect exact hash matches and 5-gram overlap between evaluation items and reference corpora."""
    if not eval_prompts or not reference_corpora:
        return {"eval_count": len(eval_prompts), "ref_count": len(reference_corpora), "exact_matches": 0, "ngram_flagged": 0, "contamination_rate": 0.0}

    def norm(s: str) -> str:
        return hashlib.sha256(" ".join((s or "").lower().split()).encode("utf-8")).hexdigest()
    ref_hashes = {norm(r) for r in reference_corpora}
    ref_ngrams: set[str] = set()
    for r in reference_corpora:
        ref_ngrams |= _word_ngrams(r, n=ngram_size)

    exact_matches = 0
    ngram_flagged = 0
    for p in eval_prompts:
        if norm(p) in ref_hashes:
            exact_matches += 1
        p_ng = _word_ngrams(p, n=ngram_size)
        if p_ng and len(p_ng & ref_ngrams) / len(p_ng) >= 0.4:
            ngram_flagged += 1

    rate = ngram_flagged / max(1, len(eval_prompts))
    return {
        "eval_count": len(eval_prompts),
        "ref_count": len(reference_corpora),
        "exact_matches": exact_matches,
        "ngram_flagged": ngram_flagged,
        "contamination_rate": round(rate, 4),
    }


def compute_variance_noise(seed_scores: Mapping[int, Sequence[float]]) -> Dict[str, Any]:
    """Separate cross-seed stochastic decoding variance from item-level spread."""
    if not seed_scores:
        return {"seed_count": 0, "cross_seed_std": 0.0, "seed_means": {}}
    seed_means = {
        str(s): round(sum(vals) / max(1, len(vals)), 4) for s, vals in seed_scores.items() if len(vals) > 0
    }
    means = list(seed_means.values())
    if len(means) <= 1:
        return {"seed_count": len(means), "cross_seed_std": 0.0, "seed_means": seed_means}
    m = sum(means) / len(means)
    var = sum((x - m) ** 2 for x in means) / (len(means) - 1)
    return {"seed_count": len(means), "cross_seed_std": round(math.sqrt(var), 5), "seed_means": seed_means}


def compose_evaluation_summary(rows: List[Dict[str, Any]], *, seeds: Sequence[int]) -> Dict[str, Any]:
    """
    Build mandatory multi-dimensional statistical summary.
    Enforces non-bare aggregation: returns overall bootstrap CI, exact per-dimension breakdown,
    calibration (ECE, Brier, AUROC), cross-seed noise, and explicit epistemic limitations.
    """
    all_scores = [float(r["score"]) for r in rows]
    all_passed = [1 if r["passed"] else 0 for r in rows]
    all_confs = [float(r.get("confidence", 0.5)) for r in rows]
    unit_ids = [str(r.get("item_id") or i) for i, r in enumerate(rows)]
    overall_ci = bootstrap_ci(all_scores, unit_ids=unit_ids)
    calib = compute_calibration_metrics(all_passed, all_confs)

    by_dim: Dict[str, List[Dict[str, Any]]] = {}
    by_seed: Dict[int, List[float]] = {}
    for r in rows:
        by_dim.setdefault(str(r["dimension"]), []).append(r)
        by_seed.setdefault(int(r.get("seed", 42)), []).append(float(r["score"]))

    dimensions_summary: Dict[str, Any] = {}
    for dim, drows in sorted(by_dim.items()):
        dscores = [float(x["score"]) for x in drows]
        d_units = [str(x.get("item_id") or j) for j, x in enumerate(drows)]
        dci = bootstrap_ci(dscores, unit_ids=d_units)
        dpass = sum(1 for x in drows if x["passed"]) / len(drows)
        dlat = sum(float(x.get("latency_ms", 0.0)) for x in drows) / len(drows)
        dimensions_summary[dim] = {
            "n": len(drows),
            "n_units": dci.get("n_units", len(drows)),
            "resampling_unit": dci.get("resampling_unit", "observation"),
            "mean_score": dci["mean"],
            "ci_95": [dci["ci_low"], dci["ci_high"]],
            "std": dci["std"],
            "pass_rate": round(dpass, 4),
            "mean_latency_ms": round(dlat, 2),
        }

    limitations: List[str] = []
    if overall_ci.get("n_units", len(rows)) < 30:
        limitations.append(
            f"Small independent item sample size (n_units={overall_ci.get('n_units', len(rows))}, n_obs={len(rows)}): wide 95% confidence intervals apply."
        )
    if len(seeds) < 2:
        limitations.append("Single random seed executed: cross-seed decoding variance unmeasured.")
    if overall_ci.get("resampling_unit") == "cluster":
        limitations.append(
            f"Repeated seed measurements detected; CI computed via cluster bootstrap over {overall_ci.get('n_units')} independent items."
        )
    if calib["auroc"] is None:
        limitations.append("AUROC undefined: all items resolved to a single binary class.")

    return {
        "total_items": len(rows),
        "n_unique_items": overall_ci.get("n_units", len(rows)),
        "resampling_unit": overall_ci.get("resampling_unit", "observation"),
        "mean_score": overall_ci["mean"],
        "ci_95": [overall_ci["ci_low"], overall_ci["ci_high"]],
        "std": overall_ci["std"],
        "pass_rate": round(sum(all_passed) / max(1, len(all_passed)), 4),
        "calibration": calib,
        "variance_noise": compute_variance_noise(by_seed),
        "dimensions": dimensions_summary,
        "limitations": limitations,
    }
