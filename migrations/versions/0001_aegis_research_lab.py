"""Initial Aegis Research Lab metadata schema.

Revision ID: 0001_aegis_research_lab
Revises:
Create Date: 2026-12-10
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0001_aegis_research_lab"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "aegis_datasets",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("name", sa.String(160), nullable=False),
        sa.Column("version", sa.String(48), nullable=False),
        sa.Column("source", sa.String(240), nullable=False),
        sa.Column("dimensions", sa.JSON(), nullable=False),
        sa.Column("splits_summary", sa.JSON(), nullable=False),
        sa.Column("item_count", sa.Integer(), nullable=False),
        sa.Column("content_sha256", sa.String(64), nullable=False),
        sa.Column("contamination_report", sa.JSON(), nullable=False),
        sa.Column("artifact_path", sa.String(500), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("tenant_id", "name", "version", name="uq_aegis_dataset_ver"),
    )
    op.create_index("ix_aegis_datasets_tenant", "aegis_datasets", ["tenant_id"])

    op.create_table(
        "aegis_experiments",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("name", sa.String(180), nullable=False),
        sa.Column("model_id", sa.String(200), nullable=False),
        sa.Column("model_revision", sa.String(120), nullable=False),
        sa.Column("adapter_type", sa.String(64), nullable=False),
        sa.Column("tokenizer_id", sa.String(200), nullable=False),
        sa.Column("checkpoint_tag", sa.String(120), nullable=False),
        sa.Column("dataset_id", sa.String(64), sa.ForeignKey("aegis_datasets.id", ondelete="RESTRICT"), nullable=False),
        sa.Column("dataset_version", sa.String(48), nullable=False),
        sa.Column("prompt_template_version", sa.String(64), nullable=False),
        sa.Column("prompt_template_sha256", sa.String(64), nullable=False),
        sa.Column("evaluator_version", sa.String(64), nullable=False),
        sa.Column("decoding_config", sa.JSON(), nullable=False),
        sa.Column("random_seed", sa.Integer(), nullable=False),
        sa.Column("git_commit", sa.String(64), nullable=False),
        sa.Column("lockfile_sha256", sa.String(64), nullable=False),
        sa.Column("hardware_metadata", sa.JSON(), nullable=False),
        sa.Column("config_sha256", sa.String(64), nullable=False),
        sa.Column("notes", sa.Text(), nullable=False),
        sa.Column("created_by", sa.String(120), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_aegis_experiments_tenant", "aegis_experiments", ["tenant_id"])

    op.create_table(
        "aegis_eval_runs",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("experiment_id", sa.String(64), sa.ForeignKey("aegis_experiments.id", ondelete="CASCADE"), nullable=False),
        sa.Column("idempotency_key", sa.String(128), nullable=True),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("dimensions", sa.JSON(), nullable=False),
        sa.Column("seeds", sa.JSON(), nullable=False),
        sa.Column("total_items", sa.Integer(), nullable=False),
        sa.Column("completed_items", sa.Integer(), nullable=False),
        sa.Column("failed_items", sa.Integer(), nullable=False),
        sa.Column("progress_pct", sa.Float(), nullable=False),
        sa.Column("parquet_path", sa.String(500), nullable=True),
        sa.Column("artifact_sha256", sa.String(64), nullable=True),
        sa.Column("summary_json", sa.JSON(), nullable=False),
        sa.Column("limitations_json", sa.JSON(), nullable=False),
        sa.Column("worker_id", sa.String(80), nullable=True),
        sa.Column("attempt_count", sa.Integer(), nullable=False),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("cancel_requested", sa.Boolean(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("tenant_id", "idempotency_key", name="uq_aegis_run_idemp"),
    )
    op.create_index("ix_aegis_eval_runs_status_created", "aegis_eval_runs", ["status", "created_at"])

    op.create_table(
        "aegis_worker_heartbeats",
        sa.Column("worker_id", sa.String(80), primary_key=True),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("active_run_id", sa.String(64), nullable=True),
        sa.Column("concurrency_limit", sa.Integer(), nullable=False),
        sa.Column("processed_jobs", sa.Integer(), nullable=False),
        sa.Column("failed_jobs", sa.Integer(), nullable=False),
        sa.Column("host_info", sa.JSON(), nullable=False),
        sa.Column("last_heartbeat_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "aegis_regression_alerts",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("baseline_run_id", sa.String(64), nullable=False),
        sa.Column("candidate_run_id", sa.String(64), nullable=False),
        sa.Column("dimension", sa.String(64), nullable=False),
        sa.Column("cohort", sa.String(120), nullable=False),
        sa.Column("severity", sa.String(24), nullable=False),
        sa.Column("delta", sa.Float(), nullable=False),
        sa.Column("p_value_adjusted", sa.Float(), nullable=False),
        sa.Column("effect_size", sa.Float(), nullable=False),
        sa.Column("classification", sa.String(48), nullable=False),
        sa.Column("explanation", sa.Text(), nullable=False),
        sa.Column("supporting_examples", sa.JSON(), nullable=False),
        sa.Column("resolved", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "aegis_calibration_samples",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("run_id", sa.String(64), nullable=True),
        sa.Column("item_id", sa.String(80), nullable=False),
        sa.Column("dimension", sa.String(64), nullable=False),
        sa.Column("human_label", sa.Integer(), nullable=False),
        sa.Column("judge_label", sa.Integer(), nullable=False),
        sa.Column("annotator_id", sa.String(80), nullable=False),
        sa.Column("judge_version", sa.String(64), nullable=False),
        sa.Column("rationale", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "aegis_audit_logs",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("actor_id", sa.String(120), nullable=False),
        sa.Column("actor_role", sa.String(32), nullable=False),
        sa.Column("action", sa.String(100), nullable=False),
        sa.Column("resource_type", sa.String(64), nullable=False),
        sa.Column("resource_id", sa.String(80), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("details", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("aegis_audit_logs")
    op.drop_table("aegis_calibration_samples")
    op.drop_table("aegis_regression_alerts")
    op.drop_table("aegis_worker_heartbeats")
    op.drop_table("aegis_eval_runs")
    op.drop_table("aegis_experiments")
    op.drop_table("aegis_datasets")
