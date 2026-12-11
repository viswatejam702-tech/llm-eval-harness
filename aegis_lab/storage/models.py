"""
SQLAlchemy 2.0 Metadata Schema for Aegis Research Lab (PostgreSQL + SQLite compatible).
Persists immutable experiment configs, datasets, runs, worker leases, regression alerts,
human/judge calibration samples, and security audit logs.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:14]}"


class Base(DeclarativeBase):
    pass


class EvalDatasetRecord(Base):
    __tablename__ = "aegis_datasets"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("ds"))
    tenant_id: Mapped[str] = mapped_column(String(64), default="default", nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    version: Mapped[str] = mapped_column(String(48), nullable=False)
    source: Mapped[str] = mapped_column(String(240), default="curated", nullable=False)
    dimensions: Mapped[List[str]] = mapped_column(JSON, default=list, nullable=False)
    splits_summary: Mapped[Dict[str, int]] = mapped_column(JSON, default=dict, nullable=False)
    item_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    contamination_report: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    artifact_path: Mapped[str] = mapped_column(String(500), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    __table_args__ = (UniqueConstraint("tenant_id", "name", "version", name="uq_aegis_dataset_ver"),)


class ExperimentRecord(Base):
    __tablename__ = "aegis_experiments"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("exp"))
    tenant_id: Mapped[str] = mapped_column(String(64), default="default", nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(180), nullable=False)
    model_id: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    model_revision: Mapped[str] = mapped_column(String(120), default="main", nullable=False)
    adapter_type: Mapped[str] = mapped_column(String(64), default="local_hf", nullable=False)
    tokenizer_id: Mapped[str] = mapped_column(String(200), default="", nullable=False)
    checkpoint_tag: Mapped[str] = mapped_column(String(120), default="v1", nullable=False)
    dataset_id: Mapped[str] = mapped_column(String(64), ForeignKey("aegis_datasets.id", ondelete="RESTRICT"), nullable=False)
    dataset_version: Mapped[str] = mapped_column(String(48), default="1.0.0", nullable=False)
    prompt_template_version: Mapped[str] = mapped_column(String(64), default="v1.0", nullable=False)
    prompt_template_sha256: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    evaluator_version: Mapped[str] = mapped_column(String(64), default="aegis-eval-3.0", nullable=False)
    decoding_config: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    random_seed: Mapped[int] = mapped_column(Integer, default=42, nullable=False)
    git_commit: Mapped[str] = mapped_column(String(64), default="unknown", nullable=False)
    lockfile_sha256: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    hardware_metadata: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    config_sha256: Mapped[str] = mapped_column(String(64), default="", nullable=False, index=True)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_by: Mapped[str] = mapped_column(String(120), default="system", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class EvalRunRecord(Base):
    __tablename__ = "aegis_eval_runs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("run"))
    tenant_id: Mapped[str] = mapped_column(String(64), default="default", nullable=False, index=True)
    experiment_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("aegis_experiments.id", ondelete="CASCADE"), nullable=False, index=True
    )
    idempotency_key: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="QUEUED", nullable=False, index=True)
    dimensions: Mapped[List[str]] = mapped_column(JSON, default=list, nullable=False)
    seeds: Mapped[List[int]] = mapped_column(JSON, default=lambda: [42], nullable=False)
    total_items: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    completed_items: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failed_items: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    progress_pct: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    parquet_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    artifact_sha256: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    summary_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    limitations_json: Mapped[List[str]] = mapped_column(JSON, default=list, nullable=False)
    worker_id: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    attempt_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    lease_expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    __table_args__ = (
        UniqueConstraint("tenant_id", "idempotency_key", name="uq_aegis_run_idemp"),
        Index("ix_aegis_eval_runs_status_created", "status", "created_at"),
    )


class WorkerHeartbeatRecord(Base):
    __tablename__ = "aegis_worker_heartbeats"

    worker_id: Mapped[str] = mapped_column(String(80), primary_key=True)
    status: Mapped[str] = mapped_column(String(32), default="IDLE", nullable=False)
    active_run_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    concurrency_limit: Mapped[int] = mapped_column(Integer, default=4, nullable=False)
    processed_jobs: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failed_jobs: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    host_info: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    last_heartbeat_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class RegressionAlertRecord(Base):
    __tablename__ = "aegis_regression_alerts"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("reg"))
    tenant_id: Mapped[str] = mapped_column(String(64), default="default", nullable=False, index=True)
    baseline_run_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    candidate_run_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    dimension: Mapped[str] = mapped_column(String(64), nullable=False)
    cohort: Mapped[str] = mapped_column(String(120), default="overall", nullable=False)
    severity: Mapped[str] = mapped_column(String(24), default="WARNING", nullable=False)
    delta: Mapped[float] = mapped_column(Float, nullable=False)
    p_value_adjusted: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    effect_size: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    classification: Mapped[str] = mapped_column(String(48), default="REGRESSION", nullable=False)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    supporting_examples: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    resolved: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class CalibrationSampleRecord(Base):
    __tablename__ = "aegis_calibration_samples"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("cal"))
    tenant_id: Mapped[str] = mapped_column(String(64), default="default", nullable=False, index=True)
    run_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    item_id: Mapped[str] = mapped_column(String(80), nullable=False)
    dimension: Mapped[str] = mapped_column(String(64), nullable=False)
    human_label: Mapped[int] = mapped_column(Integer, nullable=False)
    judge_label: Mapped[int] = mapped_column(Integer, nullable=False)
    annotator_id: Mapped[str] = mapped_column(String(80), default="expert_1", nullable=False)
    judge_version: Mapped[str] = mapped_column(String(64), default="aegis-judge-v3", nullable=False)
    rationale: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class AuditLogRecord(Base):
    __tablename__ = "aegis_audit_logs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("aud"))
    tenant_id: Mapped[str] = mapped_column(String(64), default="default", nullable=False, index=True)
    actor_id: Mapped[str] = mapped_column(String(120), nullable=False)
    actor_role: Mapped[str] = mapped_column(String(32), nullable=False)
    action: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    resource_type: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_id: Mapped[str] = mapped_column(String(80), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="ALLOWED", nullable=False)
    details: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class ArenaBattleRecord(Base):
    """Persisted Head-to-Head LLM Arena comparison executed against real models."""

    __tablename__ = "aegis_arena_battles"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("arena"))
    tenant_id: Mapped[str] = mapped_column(String(64), default="default", nullable=False, index=True)
    model_a: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    model_b: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    provider_a: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    provider_b: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    scenario_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    overall_a: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    overall_b: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    winner: Mapped[str] = mapped_column(String(200), default="TIE", nullable=False)
    mean_latency_a_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    mean_latency_b_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    radar_a: Mapped[Dict[str, float]] = mapped_column(JSON, default=dict, nullable=False)
    radar_b: Mapped[Dict[str, float]] = mapped_column(JSON, default=dict, nullable=False)
    scenarios_json: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
