"""Persist the execution cursor needed to resume multi-step research."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB


revision = "0011_research_continuations"
down_revision = "0010_durable_research_runs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE research_runs ADD COLUMN IF NOT EXISTS purpose VARCHAR(16)")
    op.execute("ALTER TABLE research_runs ADD COLUMN IF NOT EXISTS work_purpose VARCHAR(16)")
    op.execute("ALTER TABLE research_runs ADD COLUMN IF NOT EXISTS continuation_token VARCHAR(64)")
    op.execute("ALTER TABLE research_runs ADD COLUMN IF NOT EXISTS plan JSONB")
    op.execute("ALTER TABLE research_runs ADD COLUMN IF NOT EXISTS pending_result JSONB")
    op.execute("""
        CREATE TABLE IF NOT EXISTS research_continuations (
            token VARCHAR(64) PRIMARY KEY,
            owner_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            plan_fingerprint VARCHAR(64) NOT NULL,
            state JSONB NOT NULL,
            created_at TIMESTAMPTZ NOT NULL,
            expires_at TIMESTAMPTZ NOT NULL
        )
    """)
    op.execute("""
        CREATE INDEX IF NOT EXISTS ix_research_continuations_expiry
        ON research_continuations (expires_at)
    """)


def downgrade() -> None:
    op.drop_index("ix_research_continuations_expiry", table_name="research_continuations")
    op.drop_table("research_continuations")
    op.drop_column("research_runs", "pending_result")
    op.drop_column("research_runs", "plan")
    op.drop_column("research_runs", "continuation_token")
    op.drop_column("research_runs", "work_purpose")
    op.drop_column("research_runs", "purpose")
