"""Rename projects to documents repositories without losing existing data."""

from alembic import op
import sqlalchemy as sa

revision = "ad64e0f213b5"
down_revision = "ab42c91e70d3"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.rename_table("projects", "documents_repositories")

    for table_name in ("documents", "chat_sessions", "share_links"):
        op.alter_column(
            table_name,
            "project_id",
            new_column_name="documents_repository_id",
        )

    op.execute(
        "ALTER INDEX uq_documents_project_hash "
        "RENAME TO uq_documents_documents_repository_hash"
    )
    op.alter_column(
        "share_links",
        "kind",
        existing_type=sa.String(length=16),
        type_=sa.String(length=32),
        existing_nullable=False,
    )
    op.execute(
        "UPDATE share_links SET kind = 'documents_repository' WHERE kind = 'project'"
    )


def downgrade() -> None:
    op.execute(
        "UPDATE share_links SET kind = 'project' WHERE kind = 'documents_repository'"
    )
    op.alter_column(
        "share_links",
        "kind",
        existing_type=sa.String(length=32),
        type_=sa.String(length=16),
        existing_nullable=False,
    )
    op.execute(
        "ALTER INDEX uq_documents_documents_repository_hash "
        "RENAME TO uq_documents_project_hash"
    )

    for table_name in ("share_links", "chat_sessions", "documents"):
        op.alter_column(
            table_name,
            "documents_repository_id",
            new_column_name="project_id",
        )

    op.rename_table("documents_repositories", "projects")
