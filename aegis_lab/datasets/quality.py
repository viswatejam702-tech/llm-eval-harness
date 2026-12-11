"""
Dataset Quality Controls: exact duplicates, n-gram Jaccard near-duplicates,
cross-split leakage detection, cohort coverage, and corpus contamination screening.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from aegis_lab.stats.science import check_contamination


def _normalize_text(text: str) -> str:
    return " ".join((text or "").lower().split())


def _token_ngrams(text: str, n: int = 5) -> Set[str]:
    tokens = _normalize_text(text).split()
    if not tokens:
        return set()
    if len(tokens) < n:
        return {" ".join(tokens)}
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / float(union) if union > 0 else 0.0


def detect_exact_and_near_duplicates(
    cases: Sequence[Dict[str, Any]],
    *,
    similarity_threshold: float = 0.80,
    ngram_n: int = 5,
) -> Dict[str, Any]:
    """Detect exact prompt collisions and pairwise n-gram Jaccard near-duplicates."""
    seen_norm: Dict[str, List[str]] = defaultdict(list)
    gram_sets: List[Tuple[str, str, Set[str]]] = []

    for idx, case in enumerate(cases):
        item_id = str(case.get("item_id") or f"item_{idx}")
        split = str(case.get("split") or "test").lower()
        norm_prompt = _normalize_text(str(case.get("prompt") or ""))
        seen_norm[norm_prompt].append(item_id)
        gram_sets.append((item_id, split, _token_ngrams(norm_prompt, n=ngram_n)))

    exact_duplicate_groups: List[Dict[str, Any]] = [
        {"item_ids": ids, "count": len(ids)}
        for norm_p, ids in seen_norm.items()
        if norm_p and len(ids) > 1
    ]

    near_duplicates: List[Dict[str, Any]] = []
    for i in range(len(gram_sets)):
        id_a, split_a, grams_a = gram_sets[i]
        for j in range(i + 1, len(gram_sets)):
            id_b, split_b, grams_b = gram_sets[j]
            sim = _jaccard(grams_a, grams_b)
            if sim >= similarity_threshold:
                near_duplicates.append(
                    {
                        "item_a": id_a,
                        "item_b": id_b,
                        "split_a": split_a,
                        "split_b": split_b,
                        "jaccard": round(sim, 4),
                        "cross_split": split_a != split_b,
                    }
                )

    return {
        "total_items": len(cases),
        "exact_duplicate_groups": exact_duplicate_groups,
        "exact_duplicate_count": sum(g["count"] - 1 for g in exact_duplicate_groups),
        "near_duplicates": near_duplicates,
        "near_duplicate_count": len(near_duplicates),
        "similarity_threshold": similarity_threshold,
        "ngram_n": ngram_n,
    }


def check_split_integrity(
    cases: Sequence[Dict[str, Any]],
    *,
    leakage_jaccard_threshold: float = 0.75,
    ngram_n: int = 5,
) -> Dict[str, Any]:
    """Verify split isolation: check for prompt/near-duplicate leakage across train/val/test/held_out splits."""
    by_split: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for idx, case in enumerate(cases):
        split = str(case.get("split") or "test").lower()
        by_split[split].append(
            {
                "item_id": str(case.get("item_id") or f"item_{idx}"),
                "norm": _normalize_text(str(case.get("prompt") or "")),
                "grams": _token_ngrams(str(case.get("prompt") or ""), n=ngram_n),
            }
        )

    split_names = sorted(by_split.keys())
    cross_split_exact: List[Dict[str, Any]] = []
    cross_split_near: List[Dict[str, Any]] = []

    for idx_a in range(len(split_names)):
        for idx_b in range(idx_a + 1, len(split_names)):
            sa, sb = split_names[idx_a], split_names[idx_b]
            for row_a in by_split[sa]:
                for row_b in by_split[sb]:
                    if row_a["norm"] == row_b["norm"] and row_a["norm"]:
                        cross_split_exact.append(
                            {
                                "split_a": sa,
                                "item_a": row_a["item_id"],
                                "split_b": sb,
                                "item_b": row_b["item_id"],
                            }
                        )
                    else:
                        sim = _jaccard(row_a["grams"], row_b["grams"])
                        if sim >= leakage_jaccard_threshold:
                            cross_split_near.append(
                                {
                                    "split_a": sa,
                                    "item_a": row_a["item_id"],
                                    "split_b": sb,
                                    "item_b": row_b["item_id"],
                                    "jaccard": round(sim, 4),
                                }
                            )

    return {
        "splits_counts": {k: len(v) for k, v in sorted(by_split.items())},
        "cross_split_exact_leaks": cross_split_exact,
        "cross_split_near_leaks": cross_split_near,
        "leakage_detected": bool(cross_split_exact or cross_split_near),
    }


def audit_dataset_quality(
    cases: Sequence[Dict[str, Any]],
    *,
    reference_corpora: Optional[Sequence[str]] = None,
    similarity_threshold: float = 0.80,
) -> Dict[str, Any]:
    """Run complete dataset quality, split integrity, subgroup coverage, and contamination audit."""
    dup_report = detect_exact_and_near_duplicates(cases, similarity_threshold=similarity_threshold)
    split_report = check_split_integrity(cases, leakage_jaccard_threshold=similarity_threshold)
    contam_report = check_contamination(
        [str(c.get("prompt") or "") for c in cases],
        list(reference_corpora or []),
    )

    dim_counts = dict(sorted(Counter(str(c.get("dimension") or "unknown") for c in cases).items()))
    cohort_counts = dict(sorted(Counter(str(c.get("cohort") or "overall") for c in cases).items()))
    warnings: List[str] = []
    if dup_report["exact_duplicate_count"] > 0:
        warnings.append(f"Found {dup_report['exact_duplicate_count']} exact duplicate prompt(s).")
    if dup_report["near_duplicate_count"] > 0:
        warnings.append(f"Found {dup_report['near_duplicate_count']} near-duplicate prompt pair(s).")
    if split_report["leakage_detected"]:
        warnings.append("Cross-split leakage detected between evaluation splits.")
    if contam_report["contamination_rate"] > 0.0:
        warnings.append(f"Reference corpus contamination rate={contam_report['contamination_rate']:.2%}.")
    underpowered_dims = [d for d, cnt in dim_counts.items() if cnt < 5]
    if underpowered_dims:
        warnings.append(f"Low item count (<5) in dimensions: {', '.join(underpowered_dims)}")

    return {
        "total_items": len(cases),
        "dimension_counts": dim_counts,
        "cohort_counts": cohort_counts,
        "duplicates": dup_report,
        "split_integrity": split_report,
        "contamination": contam_report,
        "quality_passed": (
            dup_report["exact_duplicate_count"] == 0
            and not split_report["leakage_detected"]
            and contam_report["exact_matches"] == 0
        ),
        "warnings": warnings,
    }
