"""Add an optional description to documents.

Revision ID: 0002_description
Revises: 0001_initial
"""

from alembic import op
import sqlalchemy as sa


revision = "0002_description"
down_revision = "0001_initial"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("description", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("documents", "description")
