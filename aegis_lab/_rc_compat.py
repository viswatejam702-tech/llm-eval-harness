"""
Runtime compatibility bridge for `research_core`.
Delegates to `research_core` when installed in the multi-repo workspace,
and provides pure-Python fallbacks so standalone container/Render/CI builds
never fail if sibling `research-core` is absent.
"""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from research_core import metrics as rc_metrics
    HAS_RESEARCH_CORE = True
except ImportError:  # pragma: no cover - exercised on standalone cloud builds
    HAS_RESEARCH_CORE = False
    rc_metrics = None  # type: ignore[assignment]


def compute_classification_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, Any]:
    if HAS_RESEARCH_CORE:
        return rc_metrics.compute_classification_metrics(y_true, y_pred)
    n = len(y_true)
    if n == 0 or len(y_pred) != n:
        return {
            "n": 0, "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "specificity": 0.0,
            "confusion_matrix": {"tp": 0, "tn": 0, "fp": 0, "fn": 0, "labels": [0, 1], "matrix": [[0, 0], [0, 0]]},
            "warnings": ["empty_inputs"],
        }
    tp = sum(1 for t, p in zip(y_true, y_pred) if int(t) == 1 and int(p) == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if int(t) == 0 and int(p) == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if int(t) == 0 and int(p) == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if int(t) == 1 and int(p) == 0)
    acc = (tp + tn) / n
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "n": n, "accuracy": round(acc, 6), "precision": round(prec, 6), "recall": round(rec, 6),
        "f1": round(f1, 6), "specificity": round(spec, 6),
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "labels": [0, 1], "matrix": [[tn, fp], [fn, tp]]},
        "warnings": [f"small_sample_n={n}"] if n < 30 else [],
    }


def compute_calibration_metrics(outcomes: Sequence[int], confidences: Sequence[float], *, num_bins: int = 10) -> Dict[str, Any]:
    if HAS_RESEARCH_CORE:
        return rc_metrics.compute_calibration_metrics(outcomes, confidences, num_bins=num_bins)
    n = len(outcomes)
    if n == 0 or len(confidences) != n:
        return {"n": 0, "num_bins": num_bins, "ece": 0.0, "mce": 0.0, "brier_score": 0.0, "auroc": None, "reliability_bins": [], "warnings": ["empty_inputs"]}
    clipped = [max(0.0, min(1.0, float(c))) for c in confidences]
    targets = [1 if int(o) == 1 else 0 for o in outcomes]
    brier = sum((p - y) ** 2 for p, y in zip(clipped, targets)) / float(n)
    bins: List[List[Tuple[int, float]]] = [[] for _ in range(num_bins)]
    for y, p in zip(targets, clipped):
        bins[min(num_bins - 1, int(p * num_bins))].append((y, p))
    ece = 0.0
    mce = 0.0
    rel_bins: List[Dict[str, Any]] = []
    for idx, items in enumerate(bins):
        lo, hi = round(idx / num_bins, 6), round((idx + 1) / num_bins, 6)
        if not items:
            rel_bins.append({"bin_index": idx, "bin_lower": lo, "bin_upper": hi, "count": 0, "avg_confidence": None, "empirical_accuracy": None, "calibration_gap": None})
            continue
        avg_c = sum(p for _, p in items) / len(items)
        emp_a = sum(y for y, _ in items) / len(items)
        gap = abs(emp_a - avg_c)
        ece += (len(items) / float(n)) * gap
        mce = max(mce, gap)
        rel_bins.append({"bin_index": idx, "bin_lower": lo, "bin_upper": hi, "count": len(items), "avg_confidence": round(avg_c, 6), "empirical_accuracy": round(emp_a, 6), "calibration_gap": round(gap, 6)})
    n_pos = sum(targets)
    n_neg = n - n_pos
    auroc = None
    if n_pos > 0 and n_neg > 0:
        paired = sorted(zip(clipped, targets), key=lambda pr: pr[0])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i + 1
            while j < n and paired[j][0] == paired[i][0]:
                j += 1
            ar = (i + 1 + j) / 2.0
            for k in range(i, j):
                ranks[k] = ar
            i = j
        u_stat = sum(r for r, (_, lbl) in zip(ranks, paired) if lbl == 1) - (n_pos * (n_pos + 1)) / 2.0
        auroc = round(u_stat / float(n_pos * n_neg), 6)
    return {"n": n, "num_bins": num_bins, "ece": round(ece, 6), "mce": round(mce, 6), "brier_score": round(brier, 6), "auroc": auroc, "reliability_bins": rel_bins, "warnings": ["single_class_auroc_undefined"] if auroc is None else []}


def bootstrap_ci(values: Sequence[float], *, confidence: float = 0.95, n_resamples: int = 500, seed: int = 42, unit_ids: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    if HAS_RESEARCH_CORE:
        return rc_metrics.bootstrap_ci(values, confidence=confidence, n_resamples=n_resamples, seed=seed, unit_ids=unit_ids)
    n = len(values)
    if n == 0:
        return {"n": 0, "n_units": 0, "resampling_unit": "observation", "mean": 0.0, "std": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "warnings": ["empty_values"]}
    vals = [float(v) for v in values]
    mean_v = sum(vals) / n
    std_v = statistics.stdev(vals) if n > 1 else 0.0
    buckets: Dict[str, List[float]] = defaultdict(list)
    if unit_ids is not None and len(unit_ids) == n:
        for uid, v in zip(unit_ids, vals):
            buckets[str(uid)].append(v)
    grouped = list(buckets.values()) if buckets and len(buckets) < n else None
    res_unit = "cluster" if grouped is not None else "observation"
    n_units = len(buckets) if buckets else n
    rng = random.Random(seed)
    means: List[float] = []
    for _ in range(max(1, n_resamples)):
        if grouped is not None:
            tot, cnt = 0.0, 0
            for _ in range(len(grouped)):
                cl = grouped[rng.randrange(len(grouped))]
                tot += sum(cl)
                cnt += len(cl)
            means.append(tot / max(1, cnt))
        else:
            means.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    alpha = 1.0 - confidence
    return {"n": n, "n_units": n_units, "resampling_unit": res_unit, "mean": round(mean_v, 6), "std": round(std_v, 6), "ci_lower": round(means[int((alpha / 2) * len(means))], 6), "ci_upper": round(means[min(len(means) - 1, int((1 - alpha / 2) * len(means)))], 6), "warnings": []}


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    if HAS_RESEARCH_CORE:
        return float(rc_metrics.cohens_d(a, b))
    if len(a) == len(b) and len(a) > 1:
        diffs = [float(y) - float(x) for x, y in zip(a, b)]
        sd = statistics.stdev(diffs)
        return round((sum(diffs) / len(diffs)) / sd, 6) if sd > 1e-12 else 0.0
    return 0.0


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    if HAS_RESEARCH_CORE:
        return float(rc_metrics.cliffs_delta(a, b))
    if not a or not b:
        return 0.0
    gt = sum(1 for y in b for x in a if y > x)
    lt = sum(1 for y in b for x in a if y < x)
    return round((gt - lt) / float(len(a) * len(b)), 6)


def mcnemar_exact(base_passed: Sequence[bool], cand_passed: Sequence[bool]) -> Dict[str, Any]:
    if HAS_RESEARCH_CORE:
        return rc_metrics.mcnemar_exact(base_passed, cand_passed)
    b = sum(1 for x, y in zip(base_passed, cand_passed) if x and not y)
    c = sum(1 for x, y in zip(base_passed, cand_passed) if not x and y)
    disc = b + c
    if disc == 0:
        return {"n": len(base_passed), "b_regressions": 0, "c_improvements": 0, "discordant": 0, "p_value": 1.0}
    k = min(b, c)
    p = min(1.0, 2.0 * sum(math.comb(disc, i) * (0.5 ** disc) for i in range(0, k + 1)))
    return {"n": len(base_passed), "b_regressions": b, "c_improvements": c, "discordant": disc, "p_value": round(p, 8)}


def paired_bootstrap_diff(base_scores: Sequence[float], cand_scores: Sequence[float], *, n_resamples: int = 800, seed: int = 42, unit_ids: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    if HAS_RESEARCH_CORE:
        return rc_metrics.paired_bootstrap_diff(base_scores, cand_scores, n_resamples=n_resamples, seed=seed, unit_ids=unit_ids)
    diffs = [float(c) - float(b) for b, c in zip(base_scores, cand_scores)]
    ci = bootstrap_ci(diffs, n_resamples=n_resamples, seed=seed, unit_ids=unit_ids)
    obs = abs(ci["mean"])
    rng = random.Random(seed + 17)
    centered = [d - (sum(diffs) / max(1, len(diffs))) for d in diffs]
    p_val = 1.0 if obs <= 1e-12 else min(1.0, (sum(1 for _ in range(n_resamples) if abs(sum(centered[rng.randrange(len(diffs))] for _ in diffs) / len(diffs)) >= obs - 1e-12) + 1.0) / (n_resamples + 1.0))
    return {"n": len(diffs), "n_units": ci["n_units"], "resampling_unit": "pair", "mean_diff": ci["mean"], "ci_lower": ci["ci_lower"], "ci_upper": ci["ci_upper"], "p_value": round(p_val, 6), "cohens_d": cohens_d(base_scores, cand_scores), "cliffs_delta": cliffs_delta(base_scores, cand_scores), "warnings": ci["warnings"]}


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    if HAS_RESEARCH_CORE:
        return list(rc_metrics.holm_bonferroni(p_values))
    m = len(p_values)
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda x: x[1])
    out = [0.0] * m
    run_max = 0.0
    for r, (idx, p) in enumerate(indexed):
        run_max = max(run_max, min(1.0, p * (m - r)))
        out[idx] = round(run_max, 6)
    return out


def benjamini_hochberg(p_values: Sequence[float]) -> List[float]:
    if HAS_RESEARCH_CORE:
        return list(rc_metrics.benjamini_hochberg(p_values))
    m = len(p_values)
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda x: x[1])
    raw = [min(1.0, p * m / float(r + 1)) for r, (_, p) in enumerate(indexed)]
    for i in range(m - 2, -1, -1):
        raw[i] = min(raw[i], raw[i + 1])
    out = [0.0] * m
    for (idx, _), val in zip(indexed, raw):
        out[idx] = round(val, 6)
    return out


def compute_cohens_kappa(rater1: Sequence[int], rater2: Sequence[int], *, bootstrap_samples: int = 400, seed: int = 42) -> Dict[str, Any]:
    if HAS_RESEARCH_CORE:
        return rc_metrics.compute_cohens_kappa(rater1, rater2, bootstrap_samples=bootstrap_samples, seed=seed)
    from core.calibration import compute_cohens_kappa as legacy_kappa
    res = legacy_kappa(list(rater1), list(rater2), bootstrap_samples=bootstrap_samples, seed=seed)
    n = res["total_items"]
    cm = res["confusion_matrix"]
    tp, tn = cm["true_positive"], cm["true_negative"]
    fp, fn = cm["false_positive"], cm["false_negative"]
    p_o = res["observed_agreement_pct"] / 100.0
    p_e = res["expected_agreement_pct"] / 100.0
    kappa = float(res["kappa"])
    prevalence_index = abs(tp - tn) / float(max(1, n))
    bias_index = abs(fp - fn) / float(max(1, n))
    p_max = (min(tp + fp, tp + fn) + min(tn + fn, tn + fp)) / float(max(1, n))
    kappa_max = 1.0 if (1.0 - p_e) <= 1e-12 else (p_max - p_e) / (1.0 - p_e)
    warnings: List[str] = []
    if prevalence_index >= 0.70 and p_o >= 0.80 and kappa < 0.40:
        warnings.append("high_prevalence_kappa_paradox_low_kappa_despite_high_agreement")
    if bias_index >= 0.20:
        warnings.append(f"rater_marginal_bias_index={round(bias_index, 4)}")
    if n < 30:
        warnings.append(f"small_sample_n={n}")
    return {
        "n": n,
        "kappa": kappa,
        "kappa_max": round(kappa_max, 6),
        "observed_agreement": round(p_o, 6),
        "expected_agreement": round(p_e, 6),
        "prevalence_index": round(prevalence_index, 6),
        "bias_index": round(bias_index, 6),
        "interpretation": res["interpretation"],
        "ci_95": res["confidence_interval_95"],
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "warnings": warnings,
    }
