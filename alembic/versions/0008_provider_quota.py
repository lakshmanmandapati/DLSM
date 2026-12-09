"""Persist shared provider quota and in-flight reservations."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import DOUBLE_PRECISION, JSONB


revision = "0008_provider_quota"
down_revision = "0007_document_intelligence"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "provider_quota_scopes",
        sa.Column("scope", sa.String(100), primary_key=True),
        sa.Column("allowances", JSONB()),
        sa.Column("cooldown_until", DOUBLE_PRECISION(), nullable=False, server_default="0"),
    )
    op.create_table(
        "provider_quota_reservations",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("scope", sa.String(100), sa.ForeignKey("provider_quota_scopes.scope"), nullable=False),
        sa.Column("prompt", sa.BigInteger(), nullable=False),
        sa.Column("completion", sa.BigInteger(), nullable=False),
        sa.Column("total", sa.BigInteger(), nullable=False),
        sa.Column("accounted_at", DOUBLE_PRECISION(), nullable=False),
        sa.Column("settled", sa.Boolean(), nullable=False),
        sa.CheckConstraint(
            "prompt >= 0 AND completion >= 0 AND total >= prompt + completion",
            name="ck_provider_quota_tokens",
        ),
    )
    op.create_index(
        "ix_provider_quota_scope_accounted_at", "provider_quota_reservations", ["scope", "accounted_at"],
    )


def downgrade() -> None:
    op.drop_table("provider_quota_reservations")
    op.drop_table("provider_quota_scopes")
