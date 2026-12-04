"""Add per-owner document display numbers.

Revision ID: 0006_owner_document_numbers
Revises: 0005_processing_retry_schedule
"""

from alembic import op
import sqlalchemy as sa


revision = "0006_owner_document_numbers"
down_revision = "0005_processing_retry_schedule"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "documents",
        sa.Column("owner_document_number", sa.Integer(), nullable=True),
    )
    op.execute(
        """
        WITH numbered_documents AS (
            SELECT
                id,
                row_number() OVER (
                    PARTITION BY owner_id
                    ORDER BY id
                ) AS display_number
            FROM documents
            WHERE owner_id IS NOT NULL
        )
        UPDATE documents
        SET owner_document_number = numbered_documents.display_number
        FROM numbered_documents
        WHERE documents.id = numbered_documents.id
        """
    )
    op.create_unique_constraint(
        "uq_documents_owner_document_number",
        "documents",
        ["owner_id", "owner_document_number"],
    )


def downgrade() -> None:
    op.drop_constraint(
        "uq_documents_owner_document_number",
        "documents",
        type_="unique",
    )
    op.drop_column("documents", "owner_document_number")
