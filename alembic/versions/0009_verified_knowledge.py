"""Retain validated, source-bound research observations."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB


revision = "0009_verified_knowledge"
down_revision = "0008_provider_quota"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "verified_knowledge",
        sa.Column("key", sa.String(64), primary_key=True),
        sa.Column("owner_id", sa.Integer(), nullable=False),
        sa.Column("document_id", sa.Integer(), nullable=False),
        sa.Column("version_id", sa.Integer(), sa.ForeignKey("versions.id", ondelete="CASCADE",
                  name="fk_verified_knowledge_version"), nullable=False),
        sa.Column("source_signature", sa.BigInteger(), nullable=False),
        sa.Column("source_pages", sa.Integer(), nullable=False),
        sa.Column("source_rows", sa.Integer(), nullable=False),
        sa.Column("record_id", sa.String(64), nullable=False),
        sa.Column("field_key", sa.String(160), nullable=False),
        sa.Column("field_label", sa.String(120), nullable=False),
        sa.Column("field_metadata", JSONB(none_as_null=True), nullable=False),
        sa.Column("observation", JSONB(none_as_null=True), nullable=False),
        sa.Column("producer_revision", sa.String(80), nullable=False),
        sa.Column("validation_revision", sa.Integer(), nullable=False),
        sa.Column("coverage_complete", sa.Boolean(), nullable=False),
        sa.Column("unresolved_fields", JSONB(none_as_null=True), nullable=False),
        sa.CheckConstraint("source_signature IS NOT NULL", name="ck_verified_knowledge_source"),
    )
    op.create_index("ix_verified_knowledge_lookup", "verified_knowledge",
                    ["owner_id", "version_id", "field_key"])


def downgrade() -> None:
    op.drop_index("ix_verified_knowledge_lookup", table_name="verified_knowledge")
    op.drop_table("verified_knowledge")
