"""Preserve cited passages when a document is reindexed."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "f2e8c4a6b1d0"
down_revision = "ad64e0f213b5"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "archived_chunks",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("document_id", sa.Uuid(), sa.ForeignKey("documents.id", ondelete="CASCADE"), nullable=False),
        sa.Column("generation_id", sa.Uuid(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("page_number", sa.Integer(), nullable=True),
        sa.Column("meta_data", postgresql.JSONB(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "ix_archived_chunks_document_generation_order", "archived_chunks",
        ["document_id", "generation_id", "chunk_index"],
    )


def downgrade() -> None:
    op.drop_table("archived_chunks")
