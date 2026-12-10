"""Persist owner-scoped research runs and validated result pages."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB


revision = "0010_durable_research_runs"
down_revision = "0009_verified_knowledge"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "research_runs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("owner_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("session_id", sa.Integer(), nullable=False),
        sa.Column("idempotency_key", sa.Uuid(), nullable=True),
        sa.Column("request_fingerprint", sa.String(64), nullable=False),
        sa.Column("request", JSONB(), nullable=False),
        sa.Column("state", sa.String(32), nullable=False),
        sa.Column("revision", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("events", JSONB(), nullable=False),
        sa.Column("sequence", sa.Integer(), nullable=False),
        sa.Column("commands", JSONB(), nullable=False),
        sa.Column("preview", JSONB()),
        sa.Column("preview_proof", JSONB()),
        sa.Column("preview_plan", JSONB()),
        sa.Column("pages", JSONB(), nullable=False),
        sa.Column("page_proofs", JSONB(), nullable=False),
        sa.Column("page_plans", JSONB(), nullable=False),
        sa.Column("answer_status", sa.String(32)),
        sa.Column("error", JSONB()),
        sa.Column("restart_count", sa.Integer(), nullable=False, server_default="0"),
        sa.CheckConstraint("revision > 0", name="ck_research_runs_revision"),
        sa.CheckConstraint("restart_count >= 0", name="ck_research_runs_restart_count"),
    )
    op.create_index("ix_research_runs_owner_expiry", "research_runs", ["owner_id", "expires_at"])
    op.create_index(
        "uq_research_runs_owner_idempotency", "research_runs", ["owner_id", "idempotency_key"],
        unique=True, postgresql_where=sa.text("idempotency_key IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index("uq_research_runs_owner_idempotency", table_name="research_runs")
    op.drop_index("ix_research_runs_owner_expiry", table_name="research_runs")
    op.drop_table("research_runs")
