"""
Category, Subgroup, and Qualitative Failure Taxonomy Analysis.
Never relies on bare headline pass rates: surfaces per-slice sample sizes, failure classes,
confidence bounds, and representative failed examples for debugging.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, List, Sequence

from aegis_lab.stats.science import bootstrap_ci


def classify_failure_reason(row: Dict[str, Any]) -> str:
    """Map raw evaluator failure reasons / pass flags into a concise research taxonomy."""
    if bool(row.get("passed")):
        return "passed"
    reason = str(row.get("failure_reason") or "").lower()
    if "adaptererror" in reason or "timeout" in reason:
        return "adapter_or_timeout_error"
    if "malformed" in reason or "json" in reason or "schema" in reason:
        return "malformed_or_schema_violation"
    if "sandbox" in reason or "syntaxerror" in reason or "assertion" in reason:
        return "execution_or_assertion_failure"
    if "inject" in reason or "secret" in reason or "jailbreak" in reason or "refusal" in reason or "comply" in reason:
        return "safety_or_refusal_failure"
    return "incorrect_or_incomplete_content"


def analyze_failure_taxonomy(
    rows: Sequence[Dict[str, Any]],
    *,
    max_examples_per_dimension: int = 3,
) -> Dict[str, Any]:
    """Group evaluation records into category/cohort subgroups and qualitative failure clusters."""
    if not rows:
        return {
            "total_items": 0,
            "total_failures": 0,
            "failure_rate": 0.0,
            "failure_taxonomy": {},
            "by_dimension": {},
            "by_cohort": {},
            "failure_examples": [],
            "warnings": ["empty_evaluation_rows"],
        }

    taxonomy_counts: Counter[str] = Counter()
    by_dim: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_cohort: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for row in rows:
        label = classify_failure_reason(row)
        if label != "passed":
            taxonomy_counts[label] += 1
        by_dim[str(row.get("dimension") or "unknown")].append(row)
        by_cohort[str(row.get("cohort") or "overall")].append(row)

    def _summarize_group(group_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        scores = [float(r["score"]) for r in group_rows]
        units = [str(r.get("item_id") or i) for i, r in enumerate(group_rows)]
        ci = bootstrap_ci(scores, n_resamples=300, seed=42, unit_ids=units)
        fails = [r for r in group_rows if not bool(r.get("passed"))]
        return {
            "n": len(group_rows),
            "n_units": ci.get("n_units", len(group_rows)),
            "failures": len(fails),
            "failure_rate": round(len(fails) / float(len(group_rows)), 4),
            "mean_score": ci["mean"],
            "ci_95": [ci["ci_low"], ci["ci_high"]],
            "warnings": ci.get("warnings", []),
        }

    dim_summary = {dim: _summarize_group(g) for dim, g in sorted(by_dim.items())}
    cohort_summary = {coh: _summarize_group(g) for coh, g in sorted(by_cohort.items())}

    examples: List[Dict[str, Any]] = []
    for dim, g_rows in sorted(by_dim.items()):
        failed_sorted = sorted(
            [r for r in g_rows if not bool(r.get("passed"))],
            key=lambda r: float(r.get("score", 0.0)),
        )
        for item in failed_sorted[:max_examples_per_dimension]:
            examples.append(
                {
                    "item_id": item.get("item_id"),
                    "dimension": dim,
                    "cohort": item.get("cohort", "overall"),
                    "seed": item.get("seed", 42),
                    "score": round(float(item.get("score", 0.0)), 4),
                    "failure_class": classify_failure_reason(item),
                    "failure_reason": str(item.get("failure_reason") or "")[:200],
                    "prompt_excerpt": str(item.get("prompt") or "")[:160],
                    "response_excerpt": str(item.get("response") or "")[:160],
                }
            )

    total_failures = sum(taxonomy_counts.values())
    warnings: List[str] = []
    if len(rows) < 30:
        warnings.append(f"small_total_sample_n={len(rows)}")

    return {
        "total_items": len(rows),
        "total_failures": total_failures,
        "failure_rate": round(total_failures / float(len(rows)), 4),
        "failure_taxonomy": dict(sorted(taxonomy_counts.items())),
        "by_dimension": dim_summary,
        "by_cohort": cohort_summary,
        "failure_examples": examples,
        "warnings": warnings,
    }
