"""Remove multi-user administration and API key creation."""

from alembic import op

revision = "ab42c91e70d3"
down_revision = "aa31b84d09c7"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_table("invites")
    op.drop_table("api_keys")
    op.drop_table("user_tokens")
    op.drop_column("users", "role")
    op.drop_column("users", "is_verified")
    op.drop_column("users", "email")
    op.execute("UPDATE prompt_templates SET scope = 'personal' WHERE scope = 'org'")


def downgrade() -> None:
    raise RuntimeError("Single-user accounts and removed API keys cannot be restored automatically.")
