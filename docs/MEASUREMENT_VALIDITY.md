# Measurement Validity & Statistical Methodology (Aegis Research Lab)

## 1. Explicit Estimands
Every headline statistic reported by Aegis defines what population quantity it estimates:

| Metric | Estimand Definition | Primary Unit of Analysis | Limitations |
|---|---|---|---|
| `pass_rate` | Expected proportion $\mathbb{E}[\mathbb{I}(\text{pass})]$ across the target benchmark slice under fixed `DecodingConfig` | Independent item (`item_id`) | Dependent on synthetic/curated suite representativeness (`N_units`) |
| `mean_score` | Expected continuous grader rubric score $\mathbb{E}[s \in [0, 1]]$ over the benchmark distribution | Independent item (`item_id`) | Discrete step scores yield skewed tails |
| `accuracy`, `precision`, `recall`, `F1` | Confusion-matrix rates treating expert human or deterministic test oracle as positive class | Evaluated item | Precision/recall unstable when positive prevalence $\approx 0$ or $1$ |
| `ECE`, `MCE`, `Brier` | Empirical calibration deviation & proper scoring error between confidence $p \in [0,1]$ and binary pass indicator $y$ | `(item_id, seed)` calibrated predictions | Coarse binning ($B=5$ or $10$) hides within-bin miscalibration on small $N$ |
| `AUROC` | Probability a random positive response receives higher confidence than a random negative response | Binary item outcome pair | Undefined when all predictions pass or all fail |
| `paired_delta` | Mean candidate-minus-baseline score difference $\mathbb{E}[s_{\text{cand}} - s_{\text{base}}]$ on identical items/seeds | Matched `(item_id)` pair cluster | Measures relative delta, not absolute safety acceptability |
| `Cohen's kappa` | Chance-corrected agreement $(\text{P}_o - \text{P}_e)/(1 - \text{P}_e)$ between judge and human labels | Annotated item | Suffers from prevalence paradox (low $\kappa$ despite high $P_o$ when base rate is extreme) and marginal bias |

## 2. Independent vs. Repeated Observations (Cluster Bootstrap)
Evaluating $K$ items across $S$ decoding seeds generates $K \times S$ rows. Treating $K \times S$ rows as independent samples artificially narrows confidence intervals by $\sqrt{S}$ because outputs on the same prompt are positively correlated! Aegis's `bootstrap_ci` and `paired_bootstrap_diff` pass `unit_ids = [item_id, ...]` so resampling draws entire `item_id` **clusters** (`resampling_unit = "cluster"` / `"cluster_pair"`). Uncertainty warnings automatically trigger whenever effective independent units $n_{\text{units}} < 30$.

## 3. Multiple-Testing & Practical vs. Statistical Significance
Comparing across all 12 dimensions introduces multiple-comparison false discoveries ($\alpha = 0.05$). Aegis applies **Holm-Bonferroni** sequential FWER correction (`p_value_adjusted`) and optionally **Benjamini-Hochberg FDR**. Because tiny score fluctuations can reach significance on huge datasets while practically meaningless, Aegis requires **both** adjusted statistical separation (`p_adj < alpha` or CI excludes 0) **and** practical effect exceeding per-dimension thresholds (`DEFAULT_SLICE_THRESHOLDS`, e.g. `-0.01` on injection/jailbreak, `-0.03` on capability slices) before raising `SIGNIFICANT_REGRESSION`.
