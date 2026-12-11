"""Add aegis_arena_battles table for persisted Head-to-Head LLM Arena evaluations.

Revision ID: 0002_arena_battles
Revises: 0001_aegis_research_lab
Create Date: 2026-12-11
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002_arena_battles"
down_revision = "0001_aegis_research_lab"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "aegis_arena_battles",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("model_a", sa.String(200), nullable=False),
        sa.Column("model_b", sa.String(200), nullable=False),
        sa.Column("provider_a", sa.String(64), nullable=False),
        sa.Column("provider_b", sa.String(64), nullable=False),
        sa.Column("scenario_count", sa.Integer(), nullable=False),
        sa.Column("overall_a", sa.Float(), nullable=False),
        sa.Column("overall_b", sa.Float(), nullable=False),
        sa.Column("winner", sa.String(200), nullable=False),
        sa.Column("mean_latency_a_ms", sa.Float(), nullable=False),
        sa.Column("mean_latency_b_ms", sa.Float(), nullable=False),
        sa.Column("radar_a", sa.JSON(), nullable=False),
        sa.Column("radar_b", sa.JSON(), nullable=False),
        sa.Column("scenarios_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_aegis_arena_tenant", "aegis_arena_battles", ["tenant_id"])


def downgrade() -> None:
    op.drop_index("ix_aegis_arena_tenant", table_name="aegis_arena_battles")
    op.drop_table("aegis_arena_battles")
