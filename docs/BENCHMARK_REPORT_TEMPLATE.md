# Aegis Benchmark Report Template

## 1. Research Question & Hypothesis
- **Research Question:** `<exact question from BenchmarkSpec>`
- **Falsifiable Hypothesis:** `<hypothesis statement>`
- **Benchmark Spec & Version:** `<benchmark_id>@<version>` (`evaluator_version`)

## 2. Dataset & Sampling
- **Dataset ID & Content SHA-256:** `<dataset_id>` (`<sha256>`)
- **Split Policy & Contamination Status:** `<splits_summary>`, duplicates (`<exact>/<near>`), split leakage (`<true/false>`)
- **Independent Units (`n_units`) & Seeds (`n_obs`):** `<n_units>` items $\times$ `<len(seeds)>` seeds = `<n_obs>` observations

## 3. Experimental Design & Baselines
- **Controls Held Constant:** Prompt template SHA-256, decoding config (`temperature`, `top_p`, `max_new_tokens`), sandbox timeouts
- **Baseline Checkpoint(s):** `<model_id / checkpoint_tag / adapter_type>`
- **Candidate Checkpoint(s):** `<model_id / checkpoint_tag / adapter_type>`

## 4. Metrics & Estimands
- Link exact estimand definitions and practical significance thresholds (`docs/MEASUREMENT_VALIDITY.md`).

## 5. Statistical Methods
- **CIs:** Cluster-resampled 95% percentile bootstrap over independent `item_id`s
- **Paired Tests:** Paired bootstrap diff + two-sided Exact McNemar on binary outcomes + Cohen's `d` / Cliff's `delta`
- **Multiplicity Control:** Holm-Bonferroni FWER ($\alpha = 0.05$)
- **Calibration:** 10-bin ECE, MCE, Brier score, rank-based AUROC

## 6. Results & Uncertainty
- Overall baseline vs. candidate mean, 95% CI, calibration table, and per-dimension regression classification table.

## 7. Qualitative Error Analysis
- Failure taxonomy counts (`malformed_or_schema_violation`, `execution_or_assertion_failure`, `safety_or_refusal_failure`, etc.) and concrete prompt/response failure excerpts.

## 8. Limitations
- Small-$N$ statistical power limits, heuristic vs. human annotation caveats, compute/CPU hardware notes, mock vs. open-weight boundaries.

## 9. Exact Reproduction Commands
```bash
aegis check-dataset --strict
aegis evaluate --spec benchmarks/specs/post_train_12dim.yaml --adapter <adapter> --model <baseline_model>
aegis evaluate --spec benchmarks/specs/post_train_12dim.yaml --adapter <adapter> --model <candidate_model>
aegis compare --baseline <base_run_id> --candidate <cand_run_id>
aegis report --baseline <base_run_id> --candidate <cand_run_id> --out reports/AEGIS_REPORT.md --svg-out reports/reliability.svg
```
