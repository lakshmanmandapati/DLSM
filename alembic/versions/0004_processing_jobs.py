"""Add processing jobs and page-wise extracted text.

Revision ID: 0004_processing_jobs
Revises: 0003_users_ownership
"""

from alembic import op
import sqlalchemy as sa


revision = "0004_processing_jobs"
down_revision = "0003_users_ownership"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "processing_jobs",
        sa.Column("id", sa.Integer(), sa.Identity(), primary_key=True),
        sa.Column("version_id", sa.Integer(), nullable=False),
        sa.Column(
            "status",
            sa.String(length=20),
            server_default="pending",
            nullable=False,
        ),
        sa.Column(
            "attempt_count",
            sa.Integer(),
            server_default="0",
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("claim_token", sa.String(length=64), nullable=True),
        sa.Column("error_summary", sa.String(length=1000), nullable=True),
        sa.CheckConstraint(
            "status IN ('pending', 'processing', 'completed', 'failed')",
            name="ck_processing_jobs_status",
        ),
        sa.CheckConstraint(
            "attempt_count >= 0",
            name="ck_processing_jobs_attempt_count",
        ),
        sa.CheckConstraint(
            "error_summary IS NULL OR length(error_summary) <= 1000",
            name="ck_processing_jobs_error_summary_length",
        ),
        sa.CheckConstraint(
            "status != 'processing' OR "
            "(claim_token IS NOT NULL AND lease_expires_at IS NOT NULL)",
            name="ck_processing_jobs_claim",
        ),
        sa.ForeignKeyConstraint(
            ["version_id"],
            ["versions.id"],
            name="fk_processing_jobs_version_id_versions",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint("version_id", name="uq_processing_jobs_version_id"),
    )
    op.create_index(
        "ix_processing_jobs_pending_created_at",
        "processing_jobs",
        ["created_at"],
        postgresql_where=sa.text("status = 'pending'"),
    )
    op.create_index(
        "ix_processing_jobs_expired_lease",
        "processing_jobs",
        ["lease_expires_at"],
        postgresql_where=sa.text("status = 'processing'"),
    )
    op.create_table(
        "extracted_pages",
        sa.Column("id", sa.Integer(), sa.Identity(), primary_key=True),
        sa.Column("version_id", sa.Integer(), nullable=False),
        sa.Column("page_number", sa.Integer(), nullable=False),
        sa.Column("extracted_text", sa.Text(), nullable=True),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("error_description", sa.String(length=500), nullable=True),
        sa.CheckConstraint(
            "page_number > 0",
            name="ck_extracted_pages_page_number",
        ),
        sa.CheckConstraint(
            "status IN ('extracted', 'ocr_extracted', 'unreadable')",
            name="ck_extracted_pages_status",
        ),
        sa.CheckConstraint(
            "error_description IS NULL OR length(error_description) <= 500",
            name="ck_extracted_pages_error_description_length",
        ),
        sa.ForeignKeyConstraint(
            ["version_id"],
            ["versions.id"],
            name="fk_extracted_pages_version_id_versions",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint(
            "version_id",
            "page_number",
            name="uq_extracted_pages_version_page",
        ),
    )


def downgrade() -> None:
    bind = op.get_bind()
    bind.exec_driver_sql(
        "LOCK TABLE processing_jobs, extracted_pages IN ACCESS EXCLUSIVE MODE"
    )
    state = bind.execute(
        sa.text(
            """
            SELECT
                EXISTS (SELECT 1 FROM processing_jobs) AS has_jobs,
                EXISTS (SELECT 1 FROM extracted_pages) AS has_pages
            """
        )
    ).mappings().one()
    if state["has_jobs"] or state["has_pages"]:
        raise RuntimeError(
            "Cannot downgrade Stage 8 database foundation while processing jobs "
            "or extracted page data exist. Preserve or explicitly migrate this "
            "data before downgrading."
        )

    op.drop_table("extracted_pages")
    op.drop_table("processing_jobs")
