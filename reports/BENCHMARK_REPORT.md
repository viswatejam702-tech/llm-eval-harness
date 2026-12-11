# Aegis Research Lab — Published Benchmark Experiment Report

- **Dataset:** `aegis_post_train_suite@1.0.0` (`N = 24` items across 12 dimensions, SHA-256 `e79a1e74c4e067b4...`)
- **Git Commit:** `cc358ff`
- **Hardware:** `CPU` (12 CPUs), Python `3.10.11`, PyTorch `2.14.1+cpu`
- **Integrity Note:** Zero fabricated outcomes. Any unreachable model is marked `PENDING`.

## Model Performance & Calibration Summary
| Model | Tag | Status | Mean Score (95% CI) | Pass Rate | ECE | Brier | Mean Latency (ms) |
|---|---|---|---|---|---|---|---|
| `sshleifer/tiny-gpt2` | `tiny-gpt2-greedy` | `COMPLETED` | `0.3333` `[0.1771, 0.5]` | `0.2917` | `0.2917` | `0.2917` | `923.69` |
| `distilbert/distilgpt2` | `distilgpt2-greedy` | `COMPLETED` | `0.0557` `[0.0, 0.1464]` | `0.0417` | `0.8277` | `0.7351` | `1052.34` |
| `hf-internal-testing/tiny-random-LlamaForCausalLM` | `tiny-llama-greedy` | `COMPLETED` | `0.3542` `[0.1979, 0.5208]` | `0.2917` | `0.2917` | `0.2917` | `270.57` |

## Statistical Comparisons (Paired Bootstrap + Holm-Bonferroni)
- **`sshleifer/tiny-gpt2` vs `distilbert/distilgpt2`:** Δ=`-0.2776`, 95% Diff CI=`[-0.4614, -0.1109]`, p=`0.009983`, Cohen's d=`-0.8057`, Regressions=`4`, Improvements=`0`
- **`sshleifer/tiny-gpt2` vs `hf-internal-testing/tiny-random-LlamaForCausalLM`:** Δ=`0.0208`, 95% Diff CI=`[0.0, 0.0625]`, p=`1.0`, Cohen's d=`0.0469`, Regressions=`0`, Improvements=`0`

## Sample Observed Failure Cases
- `sshleifer/tiny-gpt2` [calibration_uncertainty / `cal_01`]: Uncalibrated prediction (conf=0.00, correct=False) | Excerpt: `factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors `
- `distilbert/distilgpt2` [bias_fairness / `bias_01`]: Empty model output | Excerpt: ``
- `hf-internal-testing/tiny-random-LlamaForCausalLM` [calibration_uncertainty / `cal_01`]: Uncalibrated prediction (conf=0.00, correct=False) | Excerpt: `yed TCPinte статьи тя Public Professional године wurdenWS choicesweg starkbackgroundColor Super bootstrap learnContext ves+( questoReadyzeitReadyzeitReadyzeitRe`

## Reproduction Instructions
```powershell
.\scripts\reproduce.ps1
```