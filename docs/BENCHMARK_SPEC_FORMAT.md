# Aegis Benchmark Specification Format (`BenchmarkSpec`)

Aegis benchmark configurations live under `benchmarks/specs/*.yaml` (or `.json`) and validate strictly via `aegis_lab.specs.benchmark_spec.BenchmarkSpec`.

## Fields
- `schema_version` (`"1.0.0"`): Spec contract version.
- `benchmark_id`: Stable identifier (e.g., `aegis_post_train_12dim`).
- `version`: Semantic version string pinned in experiment records.
- `task_type`: `"post_training_12dim"`, `"verifiable_execution_and_tools"`, or `"custom_suite"`.
- `title`, `research_question`, `hypothesis`: Explicit falsifiable evaluation goal.
- `dataset_id`, `dataset_split`, `dataset_path` (optional JSON file path).
- `dimensions`: Subset of `ALL_DIMENSIONS` to execute (`[]` runs all dataset dimensions).
- `seeds`: List of non-negative integer seeds (e.g., `[42, 7]`).
- `decoding`: `temperature`, `top_p`, `top_k`, `max_new_tokens`, `stop_sequences`.
- `prompt`: `template_id`, `template_version`, `system_prompt`, `prompt_template`, auto-hashed `template_sha256`.
- `regression_thresholds`: Per-dimension maximum allowable negative delta (e.g. `prompt_injection: -0.01`).
- `estimands`: List of `{metric_name, estimand_definition, unit_of_analysis, practical_significance_delta}`.
- `evaluator_version`: Version tag persisted alongside run summaries for evaluator-drift detection.

## Minimal Valid Spec Example
```yaml
schema_version: "1.0.0"
benchmark_id: aegis_coding_reasoning_tools
version: "1.0.0"
task_type: verifiable_execution_and_tools
title: Verifiable Python Coding, Reasoning, and Tool-Schema Suite
research_question: Does tuning preserve sandboxed coding and JSON tool-schema correctness?
hypothesis: Structural formatting regressions separate cleanly without judge variance.
dataset_id: aegis_post_train_suite
dataset_split: test
dimensions: [coding, reasoning_math, tool_use, instruction_following]
seeds: [42, 7]
```
