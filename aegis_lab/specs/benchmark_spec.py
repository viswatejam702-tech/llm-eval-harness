"""
Versioned YAML/JSON Benchmark Specification Schema bridging Aegis suites with research_core.ExperimentSpec.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

try:
    from research_core.specs import (
        DatasetProvenance,
        DecodingConfig,
        ExperimentSpec,
        MetricDefinition,
        ModelSpec,
        PromptConfig,
    )
    HAS_RESEARCH_CORE_SPECS = True
except ImportError:  # pragma: no cover - standalone cloud deployment fallback
    HAS_RESEARCH_CORE_SPECS = False

    class DecodingConfig(BaseModel):  # type: ignore[no-redef]
        model_config = ConfigDict(extra="forbid")
        temperature: float = Field(default=0.0, ge=0.0, le=2.0)
        top_p: float = Field(default=1.0, gt=0.0, le=1.0)
        top_k: Optional[int] = Field(default=None, ge=1)
        max_new_tokens: int = Field(default=128, ge=1, le=32768)
        stop_sequences: List[str] = Field(default_factory=list)
        extra: Dict[str, Any] = Field(default_factory=dict)

    class PromptConfig(BaseModel):  # type: ignore[no-redef]
        model_config = ConfigDict(extra="forbid")
        template_id: str = "default"
        template_version: str = "1.0.0"
        system_prompt: Optional[str] = None
        prompt_template: str = "{prompt}"
        template_sha256: Optional[str] = None

        @model_validator(mode="after")
        def _populate_template_hash(self) -> "PromptConfig":
            if self.template_sha256 is None:
                payload = json.dumps(
                    {
                        "template_id": self.template_id,
                        "template_version": self.template_version,
                        "system_prompt": self.system_prompt,
                        "prompt_template": self.prompt_template,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )
                self.template_sha256 = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            return self

    class ModelSpec(BaseModel):  # type: ignore[no-redef]
        model_id: str
        provider: str = "local"

    class DatasetProvenance(BaseModel):  # type: ignore[no-redef]
        dataset_id: str
        version: str = "1.0.0"
        split: str = "test"
        source_uri: Optional[str] = None
        content_sha256: Optional[str] = None
        item_count: Optional[int] = None

    class MetricDefinition(BaseModel):  # type: ignore[no-redef]
        name: str
        kind: str = "classification"
        threshold: Optional[float] = None

    class ExperimentSpec(BaseModel):  # type: ignore[no-redef]
        schema_version: str = "1.0.0"
        experiment_id: str
        name: str
        research_question: str
        hypothesis: str
        model: ModelSpec
        dataset: DatasetProvenance
        prompt: PromptConfig
        decoding: DecodingConfig
        seeds: List[int]
        metrics: List[MetricDefinition]
        tags: Dict[str, str] = Field(default_factory=dict)


class EstimandSpec(BaseModel):
    """Documents the exact target estimand, unit of analysis, and practical importance threshold."""

    model_config = ConfigDict(extra="forbid")

    metric_name: str
    estimand_definition: str
    unit_of_analysis: Literal["item", "item_seed_cluster", "query", "pair"] = "item_seed_cluster"
    practical_significance_delta: float = 0.03


class BenchmarkSpec(BaseModel):
    """Canonical versioned benchmark specification loaded from YAML or JSON."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    benchmark_id: str = Field(..., min_length=2, max_length=128)
    version: str = Field(default="1.0.0", min_length=1, max_length=64)
    task_type: Literal["post_training_12dim", "verifiable_execution_and_tools", "custom_suite"]
    title: str
    research_question: str
    hypothesis: str
    dataset_id: str = "aegis_post_train_suite"
    dataset_split: Literal["train", "validation", "test", "held_out", "custom"] = "test"
    dataset_path: Optional[str] = None
    dimensions: List[str] = Field(default_factory=list)
    seeds: List[int] = Field(default_factory=lambda: [42, 7], min_length=1)
    decoding: DecodingConfig = Field(default_factory=lambda: DecodingConfig(temperature=0.0, top_p=1.0, max_new_tokens=64))
    prompt: PromptConfig = Field(default_factory=PromptConfig)
    regression_thresholds: Dict[str, float] = Field(default_factory=dict)
    estimands: List[EstimandSpec] = Field(default_factory=list)
    evaluator_version: str = "aegis-eval-3.1"

    def to_research_core_spec(
        self,
        *,
        model_id: str,
        provider: str,
        dataset_sha256: Optional[str] = None,
        item_count: Optional[int] = None,
    ) -> Any:
        """Convert this benchmark specification into a portable research_core.ExperimentSpec."""
        return ExperimentSpec(
            experiment_id=f"{self.benchmark_id}@{self.version}",
            name=self.title,
            research_question=self.research_question,
            hypothesis=self.hypothesis,
            model=ModelSpec(model_id=model_id, provider=provider),
            dataset=DatasetProvenance(
                dataset_id=self.dataset_id,
                version=self.version,
                split=self.dataset_split,
                source_uri=self.dataset_path,
                content_sha256=dataset_sha256,
                item_count=item_count,
            ),
            prompt=self.prompt,
            decoding=self.decoding,
            seeds=self.seeds,
            metrics=[
                MetricDefinition(
                    name=est.metric_name,
                    kind="calibration" if "ece" in est.metric_name else "classification",
                    threshold=est.practical_significance_delta,
                )
                for est in (self.estimands or [EstimandSpec(metric_name="pass_rate", estimand_definition="Mean binary item pass probability over benchmark distribution")])
            ],
            tags={"task_type": self.task_type, "evaluator_version": self.evaluator_version},
        )


def load_benchmark_spec(path: str | Path) -> BenchmarkSpec:
    """Load and validate a YAML or JSON BenchmarkSpec file."""
    src = Path(path)
    raw = src.read_text(encoding="utf-8")
    if src.suffix.lower() in (".yaml", ".yml"):
        payload = yaml.safe_load(raw)
    else:
        payload = json.loads(raw)
    return BenchmarkSpec.model_validate(payload)
