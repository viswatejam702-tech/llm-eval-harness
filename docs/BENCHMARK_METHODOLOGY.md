# Benchmark Methodology & Reproducibility Protocol

## 1. Purpose
This document specifies the exact experimental conditions required to compare small open-weight models or post-training configurations fairly using Aegis Research Lab.

## 2. Experimental Controls
Every comparative benchmark run MUST hold constant:
1. **Evaluation Dataset:** Identical `dataset_id` and `content_sha256` (default: `aegis_post_train_suite@1.0.0`, 24 curated multi-cohort items spanning all 12 dimensions).
2. **Prompt Template:** Identical `prompt_template_version` and `prompt_template_sha256`.
3. **Decoding Parameters:** Greedy deterministic decoding (`temperature=0.0`, `top_p=1.0`, `max_new_tokens=64`) unless decoding sweep itself is the independent variable (explicitly tagged in `checkpoint_tag` and `notes`).
4. **Random Seeds:** Fixed seed(s) passed to `torch.manual_seed` and `random.Random`.
5. **Evaluator & Sandbox:** Identical `evaluator_version="aegis-eval-3.0"` and isolated Python `-I` coding harness.

## 3. Selected Open-Weight CPU-Compatible Checkpoints / Configurations
On CPU-only developer or CI hosts without GPU acceleration, the reference benchmark runs real HuggingFace causal language models with `trust_remote_code=False`:

1. `sshleifer/tiny-gpt2` (`checkpoint-baseline`, `temperature=0.0`) — Ultra-light GPT-2 test checkpoint establishing structural baseline, calibration baseline, and inference latency floor.
2. `distilbert/distilgpt2` (`checkpoint-distilgpt2-greedy`, `temperature=0.0`) — 82M-parameter distilled GPT-2 checkpoint for cross-model capability comparison on identical prompts.
3. `sshleifer/tiny-gpt2` (`checkpoint-temp-0.7`, `temperature=0.7`, `top_p=0.9`) OR `hf-internal-testing/tiny-random-GPT2LMHeadModel` — Controlled configuration/model variant demonstrating regression and stochastic variance detection under matched dataset + prompt controls.

*If any HuggingFace repository or remote inference provider cannot be reached (offline host, missing token, or insufficient RAM), the script explicitly marks that experiment status as `pending` / `unavailable` rather than fabricating metrics.*

## 4. Published Artifacts
Executing `python scripts/run_benchmark_experiment.py` produces:
- Persisted SQLite/PostgreSQL experiment, run, and regression alert records.
- Immutable Zstd Parquet item-level files (`artifacts/parquet/<run_id>.parquet`) containing every prompt, raw response, pass/fail, graded score, token-derived confidence, and latency in milliseconds.
- `reports/benchmark_results.json`: Complete raw + aggregated + CI + pairwise Holm-Bonferroni comparison metrics + hardware specs.
- `reports/BENCHMARK_REPORT.md`: Human-readable scientific report with tables, latency measurements, concrete failure examples, and reproduction commands.
