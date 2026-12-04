"""Persist processing-job retry eligibility.

Revision ID: 0005_processing_retry_schedule
Revises: 0004_processing_jobs
"""

from alembic import op
import sqlalchemy as sa


revision = "0005_processing_retry_schedule"
down_revision = "0004_processing_jobs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "processing_jobs",
        sa.Column("next_attempt_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "ix_processing_jobs_pending_eligibility",
        "processing_jobs",
        ["next_attempt_at", "created_at"],
        postgresql_where=sa.text("status = 'pending'"),
    )


def downgrade() -> None:
    bind = op.get_bind()
    bind.exec_driver_sql(
        "LOCK TABLE processing_jobs IN ACCESS EXCLUSIVE MODE"
    )
    has_scheduled_retries = bind.scalar(
        sa.text(
            """
            SELECT EXISTS (
                SELECT 1
                FROM processing_jobs
                WHERE next_attempt_at IS NOT NULL
            )
            """
        )
    )
    if has_scheduled_retries:
        raise RuntimeError(
            "Cannot downgrade processing retry scheduling while retry "
            "eligibility timestamps exist. Preserve or clear them explicitly "
            "before downgrading."
        )

    op.drop_index(
        "ix_processing_jobs_pending_eligibility",
        table_name="processing_jobs",
    )
    op.drop_column("processing_jobs", "next_attempt_at")
