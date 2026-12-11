# ADR-002: Statistical Measurement & Post-Training Regression Gate Policy

## Status
Accepted (2026-12-10)

## Context
Post-training changes (SFT, DPO, GRPO, LoRA merging, quantization) rarely move all capabilities monotonically. Improving reasoning or coding accuracy often trades off against over-refusal, latency, calibration, or prompt-injection resilience. Raw single-number percentage averages mask sampling noise (`N < 100`), slice regressions, and LLM-judge calibration drift.

## Decision
1. **No Unqualified Aggregates:** Every `EvalSummary` exposes:
   - Point estimate alongside stratified 95% bootstrap confidence interval (`bootstrap_ci`).
   - Exact per-dimension composition, sample counts (`n`), token logprob calibration (`ECE`, `Brier score`), and cross-seed evaluation variance.
2. **Paired Comparison & Multiple-Testing Control:** Checkpoint A vs B comparisons compute paired permutation/bootstrap differences, McNemar exact test on binary outcomes, Cohen's `d` / Cliff's `delta` effect sizes, and **Holm-Bonferroni** / **Benjamini-Hochberg FDR** adjusted `p`-values across slices/dimensions.
3. **Noise vs Real Regression:** A slice/dimension triggers a regression alert ONLY when both the configured drop threshold AND statistical separation checks (`CI_upper(curr) < CI_lower(base)` or `p_adj < 0.05` when paired samples exist) hold, distinguishing systematic model degradation from finite-sample jitter. Safety dimensions optionally retain strict zero-drop policy gates.
