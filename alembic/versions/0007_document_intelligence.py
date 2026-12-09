"""Store version-scoped intelligence and invalidate it when its source changes."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0007_document_intelligence"
down_revision = "0006_owner_document_numbers"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "document_intelligence",
        sa.Column("version_id", sa.Integer(), primary_key=True),
        sa.Column("owner_id", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("attempt_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("queued_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("completed_at", sa.DateTime(timezone=True)),
        sa.Column("next_attempt_at", sa.DateTime(timezone=True)),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True)),
        sa.Column("claim_token", sa.String(64)),
        sa.Column("failure_reason", sa.String(40)),
        sa.Column("profile", postgresql.JSONB()),
        sa.Column("schema_revision", sa.Integer()),
        sa.Column("producer_revision", sa.String(80)),
        sa.Column("source_fingerprint", sa.String(64)),
        sa.Column("coverage_status", sa.String(24)),
        sa.Column("search_vector", postgresql.TSVECTOR()),
        sa.Column("search_metadata", postgresql.JSONB()),
        sa.ForeignKeyConstraint(
            ["version_id"], ["versions.id"], ondelete="CASCADE",
            name="fk_document_intelligence_version",
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'processing', 'completed', 'no_usable_content', 'failed', 'stale')",
            name="ck_document_intelligence_status",
        ),
        sa.CheckConstraint("attempt_count >= 0", name="ck_document_intelligence_attempt_count"),
        sa.CheckConstraint(
            "(status = 'processing' AND claim_token IS NOT NULL AND lease_expires_at IS NOT NULL) "
            "OR (status <> 'processing' AND claim_token IS NULL AND lease_expires_at IS NULL)",
            name="ck_document_intelligence_claim",
        ),
        sa.CheckConstraint(
            "(status IN ('pending', 'stale')) = (next_attempt_at IS NOT NULL)",
            name="ck_document_intelligence_retry",
        ),
        sa.CheckConstraint(
            "(status IN ('completed', 'no_usable_content', 'failed')) = (completed_at IS NOT NULL)",
            name="ck_document_intelligence_completion",
        ),
        sa.CheckConstraint(
            """(profile IS NULL AND schema_revision IS NULL AND producer_revision IS NULL
                AND source_fingerprint IS NULL AND coverage_status IS NULL
                AND search_vector IS NULL AND search_metadata IS NULL AND status <> 'completed')
            OR (profile IS NOT NULL AND schema_revision IS NOT NULL AND producer_revision IS NOT NULL
                AND source_fingerprint IS NOT NULL AND coverage_status IS NOT NULL
                AND ((status = 'completed' AND coverage_status IN ('complete', 'partial')
                      AND search_vector IS NOT NULL AND search_metadata IS NOT NULL)
                     OR (status = 'no_usable_content' AND coverage_status = 'no_usable_content'
                         AND search_vector IS NULL AND search_metadata IS NULL)))""",
            name="ck_document_intelligence_publication",
        ),
        sa.CheckConstraint(
            "source_fingerprint IS NULL OR source_fingerprint ~ '^[0-9a-f]{64}$'",
            name="ck_document_intelligence_fingerprint",
        ),
    )
    op.create_index(
        "ix_document_intelligence_eligible", "document_intelligence",
        ["next_attempt_at", "version_id"], postgresql_where=sa.text("status IN ('pending', 'stale')"),
    )
    op.create_index(
        "ix_document_intelligence_expired", "document_intelligence",
        ["lease_expires_at", "version_id"], postgresql_where=sa.text("status = 'processing'"),
    )
    op.create_index(
        "ix_document_intelligence_search", "document_intelligence", ["search_vector"],
        postgresql_using="gin",
    )
    op.create_index(
        "ix_document_intelligence_metadata", "document_intelligence", ["search_metadata"],
        postgresql_using="gin", postgresql_ops={"search_metadata": "jsonb_path_ops"},
    )

    # Lock the same parent rows as publication. The source mutation and removal
    # of its old search representation are visible at the same commit.
    op.execute("""
        CREATE FUNCTION mark_document_intelligence_stale(affected_versions integer[])
        RETURNS void LANGUAGE plpgsql AS $$
        BEGIN
            PERFORM id FROM versions WHERE id = ANY(affected_versions)
                ORDER BY id FOR NO KEY UPDATE;
            UPDATE document_intelligence SET
                status = 'stale', attempt_count = 0, queued_at = clock_timestamp(),
                started_at = NULL, completed_at = NULL, next_attempt_at = clock_timestamp(),
                lease_expires_at = NULL, claim_token = NULL, failure_reason = NULL,
                profile = NULL, schema_revision = NULL, producer_revision = NULL,
                source_fingerprint = NULL, coverage_status = NULL,
                search_vector = NULL, search_metadata = NULL
            WHERE version_id = ANY(affected_versions) AND status <> 'stale';
        END;
        $$;
    """)
    op.execute("""
        CREATE FUNCTION invalidate_intelligence_for_extracted_page()
        RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            IF TG_OP = 'UPDATE' THEN
                IF (OLD.version_id, OLD.page_number, OLD.status, OLD.extracted_text)
                    IS DISTINCT FROM
                   (NEW.version_id, NEW.page_number, NEW.status, NEW.extracted_text) THEN
                    PERFORM mark_document_intelligence_stale(ARRAY[OLD.version_id, NEW.version_id]);
                END IF;
            ELSIF TG_OP = 'INSERT' THEN
                PERFORM mark_document_intelligence_stale(ARRAY[NEW.version_id]);
            ELSE
                PERFORM mark_document_intelligence_stale(ARRAY[OLD.version_id]);
            END IF;
            RETURN NULL;
        END;
        $$;
    """)
    op.execute("""
        CREATE TRIGGER extracted_pages_invalidate_intelligence
        AFTER INSERT OR UPDATE OR DELETE ON extracted_pages
        FOR EACH ROW EXECUTE FUNCTION invalidate_intelligence_for_extracted_page()
    """)
    op.execute("""
        CREATE FUNCTION invalidate_intelligence_for_version()
        RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            PERFORM mark_document_intelligence_stale(ARRAY[NEW.id]);
            RETURN NULL;
        END;
        $$;
    """)
    op.execute("""
        CREATE TRIGGER versions_invalidate_intelligence
        AFTER UPDATE OF page_count, document_id ON versions FOR EACH ROW
        WHEN (OLD.page_count IS DISTINCT FROM NEW.page_count
              OR OLD.document_id IS DISTINCT FROM NEW.document_id)
        EXECUTE FUNCTION invalidate_intelligence_for_version()
    """)
    op.execute("""
        CREATE FUNCTION clear_intelligence_for_owner_change()
        RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            DELETE FROM document_intelligence
            USING versions
            WHERE version_id = versions.id AND versions.document_id = NEW.id;
            RETURN NULL;
        END;
        $$;
    """)
    op.execute("""
        CREATE TRIGGER documents_clear_intelligence
        AFTER UPDATE OF owner_id ON documents FOR EACH ROW
        WHEN (OLD.owner_id IS DISTINCT FROM NEW.owner_id)
        EXECUTE FUNCTION clear_intelligence_for_owner_change()
    """)


def downgrade() -> None:
    op.execute("DROP TRIGGER documents_clear_intelligence ON documents")
    op.execute("DROP TRIGGER versions_invalidate_intelligence ON versions")
    op.execute("DROP TRIGGER extracted_pages_invalidate_intelligence ON extracted_pages")
    op.execute("DROP FUNCTION clear_intelligence_for_owner_change()")
    op.execute("DROP FUNCTION invalidate_intelligence_for_version()")
    op.execute("DROP FUNCTION invalidate_intelligence_for_extracted_page()")
    op.execute("DROP FUNCTION mark_document_intelligence_stale(integer[])")
    op.drop_table("document_intelligence")
