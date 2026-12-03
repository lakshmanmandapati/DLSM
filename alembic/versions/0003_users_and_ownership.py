"""Add user accounts, expiring sessions, and document ownership.

Revision ID: 0003_users_ownership
Revises: 0002_description
"""

from alembic import op
import sqlalchemy as sa


revision = "0003_users_ownership"
down_revision = "0002_description"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), sa.Identity(), primary_key=True),
        sa.Column("username", sa.String(length=64), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "length(username) BETWEEN 3 AND 64",
            name="ck_users_username_length",
        ),
        sa.CheckConstraint(
            "username = lower(username) AND username ~ '^[a-z0-9._-]+$'",
            name="ck_users_username_normalized",
        ),
        sa.UniqueConstraint("username", name="uq_users_username"),
    )
    op.create_table(
        "user_sessions",
        sa.Column("id", sa.Integer(), sa.Identity(), primary_key=True),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("token_hash", sa.String(length=64), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "expires_at > created_at",
            name="ck_user_sessions_expiration",
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name="fk_user_sessions_user_id_users",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint("token_hash", name="uq_user_sessions_token_hash"),
    )
    op.create_index(
        "ix_user_sessions_user_expires",
        "user_sessions",
        ["user_id", "expires_at"],
    )
    op.drop_constraint("uq_documents_sha256", "documents", type_="unique")
    op.add_column(
        "documents",
        sa.Column("owner_id", sa.Integer(), nullable=True),
    )
    op.create_foreign_key(
        "fk_documents_owner_id_users",
        "documents",
        "users",
        ["owner_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_index("ix_documents_owner_id", "documents", ["owner_id"])
    op.create_unique_constraint(
        "uq_documents_owner_sha256",
        "documents",
        ["owner_id", "sha256"],
    )


def downgrade() -> None:
    bind = op.get_bind()
    bind.exec_driver_sql(
        "LOCK TABLE users, user_sessions, documents IN ACCESS EXCLUSIVE MODE"
    )
    state = bind.execute(
        sa.text(
            """
            SELECT
                EXISTS (SELECT 1 FROM users) AS has_users,
                EXISTS (SELECT 1 FROM user_sessions) AS has_sessions,
                EXISTS (
                    SELECT 1 FROM documents WHERE owner_id IS NOT NULL
                ) AS has_owned_documents,
                EXISTS (
                    SELECT 1
                    FROM documents
                    WHERE sha256 IS NOT NULL
                    GROUP BY sha256
                    HAVING count(*) > 1
                ) AS has_duplicate_hashes
            """
        )
    ).mappings().one()
    reasons = []
    if state["has_users"]:
        reasons.append("registered users or sessions would be lost")
    if state["has_sessions"]:
        reasons.append("active or revoked sessions would be lost")
    if state["has_owned_documents"]:
        reasons.append("document ownership would be lost")
    if state["has_duplicate_hashes"]:
        reasons.append("document hashes are not globally unique")
    if reasons:
        raise RuntimeError(
            "Cannot downgrade Stage 7: "
            + "; ".join(reasons)
            + ". Preserve or explicitly migrate this data before downgrading."
        )

    op.drop_constraint("uq_documents_owner_sha256", "documents", type_="unique")
    op.drop_index("ix_documents_owner_id", table_name="documents")
    op.drop_constraint("fk_documents_owner_id_users", "documents", type_="foreignkey")
    op.drop_column("documents", "owner_id")
    op.create_unique_constraint("uq_documents_sha256", "documents", ["sha256"])
    op.drop_index("ix_user_sessions_user_expires", table_name="user_sessions")
    op.drop_table("user_sessions")
    op.drop_table("users")
