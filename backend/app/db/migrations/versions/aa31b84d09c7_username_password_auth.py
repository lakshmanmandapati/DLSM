"""Add usernames and make email optional for password-only sign-in."""

from alembic import op
import sqlalchemy as sa

revision = "aa31b84d09c7"
down_revision = "c9e1a3b5d7f0"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("users", sa.Column("username", sa.String(64), nullable=True))
    op.execute(
        """
        WITH candidates AS (
            SELECT id,
                   COALESCE(
                       NULLIF(regexp_replace(lower(split_part(email, '@', 1)), '[^a-z0-9_.-]', '_', 'g'), ''),
                       'user'
                   ) AS base_name
            FROM users
        ), ranked AS (
            SELECT id, base_name,
                   row_number() OVER (PARTITION BY base_name ORDER BY id) AS duplicate_no
            FROM candidates
        )
        UPDATE users AS target
        SET username = CASE
            WHEN ranked.duplicate_no = 1 THEN left(ranked.base_name, 64)
            ELSE left(ranked.base_name, 51) || '_' || left(ranked.id::text, 12)
        END
        FROM ranked
        WHERE target.id = ranked.id
        """
    )
    op.alter_column("users", "username", nullable=False)
    op.create_index("ix_users_username", "users", ["username"], unique=True)
    op.alter_column("users", "email", existing_type=sa.String(255), nullable=True)


def downgrade() -> None:
    op.alter_column("users", "email", existing_type=sa.String(255), nullable=False)
    op.drop_index("ix_users_username", table_name="users")
    op.drop_column("users", "username")
