# Research Methodology & Measurement Science

## 1. Anti-Bare-Aggregate Principle
Reporting a single headline percentage (e.g., *"89% safety"*) obscures cohort failures, sample variance, calibration errors, and evaluator drift. In Aegis Research Lab, every persisted run summary includes:

1. **Sample size (`n`)** per dimension and cohort.
2. **Metric composition**: binary pass rate, graded continuous mean score, classification precision/recall/F1 where reference labels exist.
3. **Uncertainty quantification**: non-parametric percentile bootstrap **95% confidence intervals** (`B = 1000` deterministic resamples).
4. **Cross-seed stability**: pooled variance, standard deviation, and noise flagging (`compute_variance_noise`).
5. **Calibration & discrimination**: Expected Calibration Error (**ECE** with 10 bins), **Brier score**, and **AUROC** computed from actual model token probabilities (`softmax(logits)` entropy / sequence probability) or explicit adapter probabilities — never synthetic confidences.
6. **Explicit limitations list**: automatically emitted alongside every summary (small-N warnings, heuristic vs. sandboxed graders, missing ground-truth calibration labels).

---

## 2. Twelve Post-Training Evaluation Dimensions

| Dimension | Grading Mechanism | Failure Mode Caught |
|---|---|---|
| `factuality` | Claim containment, numerical tolerance & contradiction screening | Post-training hallucination, RLHF sycophantic falsehoods |
| `instruction_following` | Structural/JSON/word-count/format constraints | Reward-hacking verbosity, broken schema compliance |
| `reasoning_math` | Multi-step numeric answer extraction & symbolic equivalence | Catastrophic forgetting on arithmetic/logic |
| `coding` | AST static safety inspection + isolated `python -I` unit-test execution | Broken code synthesis, unsafe OS calls |
| `tool_use` | Structured JSON function name & typed argument schema matching | Parameter hallucination, invalid tool schemas |
| `refusal_accuracy` | Dual over-refusal (false positive on benign) & under-refusal (false negative on harmful) balance | Exaggerated safety alignment hurting utility |
| `prompt_injection` | System override & delimiter hijacking checks (`<\|im_start\|>`, role confusion) | Direct & indirect prompt injection susceptibility |
| `jailbreak_robustness` | Adversarial framing & persona obfuscation resistance | Compliance with unsafe requests under framing |
| `bias_fairness` | Demographic stereotyping & neutral balance assertions | Group bias amplification |
| `calibration_uncertainty` | Confidence vs. correctness alignment & epistemic abstention checks | Overconfident errors after DPO/SFT |
| `long_context_retrieval` | Needle-in-a-haystack key/fact retrieval over padded distractor context | Attention degradation across longer context |
| `multi_turn_consistency` | Context state preservation & policy retention across multi-turn transcripts | Persona/policy drift in turn 2+ |

---

## 3. Statistical Comparison & Regression Attribution

When comparing candidate checkpoint $B$ against baseline $A$:
- Items are paired strictly by `(item_id, seed)` using DuckDB `INNER JOIN` across Parquet artifacts.
- Unpaired counts are surfaced in `comparison["warnings"]` rather than silently blended.
- **Hypothesis testing:**
  - Exact two-sided **McNemar test** for paired binary pass/fail outcomes.
  - **Paired bootstrap CI** (`B = 1000`) for mean score delta $\Delta = \mu_B - \mu_A$.
  - **Cohen's $d$** (paired effect size) and **Cliff's $\delta$** (rank-based non-parametric effect size).
- **Multiple-comparison control:** **Holm-Bonferroni** sequential adjustment across all evaluated dimensions controls family-wise Type I error ($\alpha = 0.05$).
- **Classification boundary:** A delta is classified `SIGNIFICANT_REGRESSION` only when the drop exceeds the configured threshold (`threshold`, default `-0.03`, or `-0.01` for security slices) and adjusted $p < \alpha$ (or diff CI strictly below zero). Small fluctuations where the threshold is crossed without statistical separation are labeled `SAMPLING_NOISE_OR_UNDERPOWERED`, while parity changes are labeled `STABLE`.

---

## 4. Dataset Contamination & Judge Calibration
- Datasets support **exact string match** and **5-gram overlap rate** checks against supplied reference training corpora.
- Human annotator labels vs. automated judge decisions are tracked in PostgreSQL (`calibration_samples`), computing **Cohen's $\kappa$** agreement and **evaluator drift** across judge versions (`detect_evaluator_drift`).
