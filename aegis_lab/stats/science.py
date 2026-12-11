"""
Measurement Science & Statistical Inference Engine for Aegis Research Lab.
Never reports a bare average without sample counts, composition, uncertainty intervals,
calibration metrics, and explicit limitations.
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence

from scipy import stats as scipy_stats
from sklearn.metrics import roc_auc_score


def compute_classification_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, Any]:
    if len(y_true) != len(y_pred) or len(y_true) == 0:
        return {"n": 0, "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "tp": 0, "tn": 0, "fp": 0, "fn": 0}
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    n = len(y_true)
    acc = (tp + tn) / n
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "n": n,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def compute_calibration_metrics(
    outcomes: Sequence[int],
    confidences: Sequence[float],
    num_bins: int = 5,
) -> Dict[str, Any]:
    if len(outcomes) != len(confidences) or len(outcomes) == 0:
        return {"n": 0, "ece": 0.0, "brier_score": 0.0, "auroc": None, "bins": []}

    n = len(outcomes)
    confs = [max(0.0, min(1.0, float(c))) for c in confidences]
    ys = [int(y) for y in outcomes]
    brier = sum((c - y) ** 2 for c, y in zip(confs, ys)) / n

    auroc: Optional[float] = None
    if len(set(ys)) >= 2:
        try:
            auroc = round(float(roc_auc_score(ys, confs)), 4)
        except Exception:
            auroc = None

    ece = 0.0
    bins: List[Dict[str, Any]] = []
    for b in range(num_bins):
        lo = b / num_bins
        hi = (b + 1) / num_bins
        idxs = [i for i, c in enumerate(confs) if (lo <= c < hi or (b == num_bins - 1 and c == 1.0))]
        if not idxs:
            continue
        avg_conf = sum(confs[i] for i in idxs) / len(idxs)
        avg_acc = sum(ys[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_acc - avg_conf)
        bins.append(
            {
                "range": [round(lo, 2), round(hi, 2)],
                "count": len(idxs),
                "mean_confidence": round(avg_conf, 4),
                "empirical_accuracy": round(avg_acc, 4),
            }
        )

    return {
        "n": n,
        "ece": round(ece, 4),
        "brier_score": round(brier, 4),
        "auroc": auroc,
        "bins": bins,
    }


def bootstrap_ci(
    values: Sequence[float],
    *,
    confidence: float = 0.95,
    n_resamples: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": 0.0, "std": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    mean_v = sum(values) / n
    var_v = sum((x - mean_v) ** 2 for x in values) / max(1, n - 1) if n > 1 else 0.0
    if n == 1:
        return {"n": 1, "mean": round(mean_v, 4), "std": 0.0, "ci_low": round(mean_v, 4), "ci_high": round(mean_v, 4)}

    rng = random.Random(seed)
    means: List[float] = []
    vals = list(values)
    for _ in range(n_resamples):
        sample = [vals[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    alpha = (1.0 - confidence) / 2.0
    lo_idx = max(0, int(math.floor(alpha * n_resamples)))
    hi_idx = min(n_resamples - 1, int(math.ceil((1.0 - alpha) * n_resamples)) - 1)
    return {
        "n": n,
        "mean": round(mean_v, 4),
        "std": round(math.sqrt(var_v), 4),
        "ci_low": round(means[lo_idx], 4),
        "ci_high": round(means[hi_idx], 4),
    }


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) < 2 or len(b) < 2:
        return 0.0
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    va = sum((x - ma) ** 2 for x in a) / (len(a) - 1)
    vb = sum((x - mb) ** 2 for x in b) / (len(b) - 1)
    pooled = math.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / max(1, len(a) + len(b) - 2))
    return round((mb - ma) / pooled, 4) if pooled > 1e-9 else 0.0


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b:
        return 0.0
    gt = sum(1 for yb in b for xa in a if yb > xa)
    lt = sum(1 for yb in b for xa in a if yb < xa)
    return round((gt - lt) / (len(a) * len(b)), 4)


def mcnemar_exact(base_passed: Sequence[bool], cand_passed: Sequence[bool]) -> Dict[str, Any]:
    if len(base_passed) != len(cand_passed) or len(base_passed) == 0:
        return {"n": 0, "b_only": 0, "c_only": 0, "p_value": 1.0}
    b_only = sum(1 for bp, cp in zip(base_passed, cand_passed) if bp and not cp)  # regressions
    c_only = sum(1 for bp, cp in zip(base_passed, cand_passed) if (not bp) and cp)  # improvements
    discordant = b_only + c_only
    if discordant == 0:
        return {"n": len(base_passed), "b_only": 0, "c_only": 0, "p_value": 1.0}
    res = scipy_stats.binomtest(min(b_only, c_only), n=discordant, p=0.5, alternative="two-sided")
    return {
        "n": len(base_passed),
        "b_only_regressed": b_only,
        "c_only_improved": c_only,
        "p_value": round(float(res.pvalue), 6),
    }


def paired_bootstrap_diff(
    base_scores: Sequence[float],
    cand_scores: Sequence[float],
    *,
    n_resamples: int = 800,
    seed: int = 42,
) -> Dict[str, Any]:
    if len(base_scores) != len(cand_scores) or len(base_scores) == 0:
        return {"n": 0, "mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0, "effect_size_d": 0.0, "cliffs_delta": 0.0}
    diffs = [float(c) - float(b) for b, c in zip(base_scores, cand_scores)]
    ci = bootstrap_ci(diffs, n_resamples=n_resamples, seed=seed)
    n = len(diffs)
    rng = random.Random(seed)
    # Two-sided paired sign-flip permutation test
    obs_abs = abs(sum(diffs) / n)
    if obs_abs < 1e-12:
        p_val = 1.0
    else:
        extreme = 0
        for _ in range(n_resamples):
            signed_mean = abs(sum(d * (1.0 if rng.random() < 0.5 else -1.0) for d in diffs) / n)
            if signed_mean >= obs_abs - 1e-12:
                extreme += 1
        p_val = (extreme + 1) / (n_resamples + 1)

    return {
        "n": n,
        "mean_diff": ci["mean"],
        "ci_low": ci["ci_low"],
        "ci_high": ci["ci_high"],
        "p_value": round(float(p_val), 6),
        "effect_size_d": cohens_d(base_scores, cand_scores),
        "cliffs_delta": cliffs_delta(base_scores, cand_scores),
    }


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [1.0] * m
    prev_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, max(prev_max, (m - rank) * float(p)))
        prev_max = val
        adjusted[orig_idx] = round(val, 6)
    return adjusted


def benjamini_hochberg(p_values: Sequence[float]) -> List[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1], reverse=True)
    adjusted = [1.0] * m
    prev_min = 1.0
    for rev_idx, (orig_idx, p) in enumerate(indexed):
        rank = m - rev_idx
        val = min(prev_min, (m / rank) * float(p))
        prev_min = val
        adjusted[orig_idx] = round(min(1.0, val), 6)
    return adjusted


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
    overall_ci = bootstrap_ci(all_scores)
    calib = compute_calibration_metrics(all_passed, all_confs)

    by_dim: Dict[str, List[Dict[str, Any]]] = {}
    by_seed: Dict[int, List[float]] = {}
    for r in rows:
        by_dim.setdefault(str(r["dimension"]), []).append(r)
        by_seed.setdefault(int(r.get("seed", 42)), []).append(float(r["score"]))

    dimensions_summary: Dict[str, Any] = {}
    for dim, drows in sorted(by_dim.items()):
        dscores = [float(x["score"]) for x in drows]
        dci = bootstrap_ci(dscores)
        dpass = sum(1 for x in drows if x["passed"]) / len(drows)
        dlat = sum(float(x.get("latency_ms", 0.0)) for x in drows) / len(drows)
        dimensions_summary[dim] = {
            "n": len(drows),
            "mean_score": dci["mean"],
            "ci_95": [dci["ci_low"], dci["ci_high"]],
            "std": dci["std"],
            "pass_rate": round(dpass, 4),
            "mean_latency_ms": round(dlat, 2),
        }

    limitations: List[str] = []
    if len(rows) < 30:
        limitations.append(f"Small sample size (n={len(rows)}): wide 95% confidence intervals apply.")
    if len(seeds) < 2:
        limitations.append("Single random seed executed: cross-seed decoding variance unmeasured.")
    if calib["auroc"] is None:
        limitations.append("AUROC undefined: all items resolved to a single binary class.")

    return {
        "total_items": len(rows),
        "mean_score": overall_ci["mean"],
        "ci_95": [overall_ci["ci_low"], overall_ci["ci_high"]],
        "std": overall_ci["std"],
        "pass_rate": round(sum(all_passed) / max(1, len(all_passed)), 4),
        "calibration": calib,
        "variance_noise": compute_variance_noise(by_seed),
        "dimensions": dimensions_summary,
        "limitations": limitations,
    }
