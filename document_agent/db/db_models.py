"""SQLAlchemy models for the shared PostgreSQL schema."""

from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import DOUBLE_PRECISION, JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class ProviderQuotaScopeModel(Base):
    __tablename__ = "provider_quota_scopes"

    scope: Mapped[str] = mapped_column(String(100), primary_key=True)
    allowances: Mapped[dict[str, int] | None] = mapped_column(JSONB)
    cooldown_until: Mapped[float] = mapped_column(DOUBLE_PRECISION, server_default="0")


class ProviderQuotaReservationModel(Base):
    __tablename__ = "provider_quota_reservations"
    __table_args__ = (
        CheckConstraint(
            "prompt >= 0 AND completion >= 0 AND total >= prompt + completion",
            name="ck_provider_quota_tokens",
        ),
        Index("ix_provider_quota_scope_accounted_at", "scope", "accounted_at"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    scope: Mapped[str] = mapped_column(String(100), ForeignKey("provider_quota_scopes.scope"))
    prompt: Mapped[int] = mapped_column(BigInteger)
    completion: Mapped[int] = mapped_column(BigInteger)
    total: Mapped[int] = mapped_column(BigInteger)
    accounted_at: Mapped[float] = mapped_column(DOUBLE_PRECISION)
    settled: Mapped[bool] = mapped_column(Boolean)


class ResearchRunModel(Base):
    """Durable public run state; private execution continuations remain server-side."""

    __tablename__ = "research_runs"
    __table_args__ = (
        CheckConstraint("revision > 0", name="ck_research_runs_revision"),
        CheckConstraint("restart_count >= 0", name="ck_research_runs_restart_count"),
        Index("ix_research_runs_owner_expiry", "owner_id", "expires_at"),
        Index(
            "uq_research_runs_owner_idempotency", "owner_id", "idempotency_key", unique=True,
            postgresql_where=text("idempotency_key IS NOT NULL"),
        ),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    owner_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    session_id: Mapped[int] = mapped_column(Integer, nullable=False)
    idempotency_key: Mapped[UUID | None] = mapped_column()
    request_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    request: Mapped[dict] = mapped_column(JSONB, nullable=False)
    state: Mapped[str] = mapped_column(String(32), nullable=False)
    revision: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    events: Mapped[list] = mapped_column(JSONB, nullable=False)
    sequence: Mapped[int] = mapped_column(Integer, nullable=False)
    commands: Mapped[list] = mapped_column(JSONB, nullable=False)
    purpose: Mapped[str | None] = mapped_column(String(16))
    work_purpose: Mapped[str | None] = mapped_column(String(16))
    continuation_token: Mapped[str | None] = mapped_column(String(64))
    plan: Mapped[dict | None] = mapped_column(JSONB)
    pending_result: Mapped[dict | None] = mapped_column(JSONB)
    preview: Mapped[dict | None] = mapped_column(JSONB)
    preview_proof: Mapped[dict | None] = mapped_column(JSONB)
    preview_plan: Mapped[dict | None] = mapped_column(JSONB)
    pages: Mapped[list] = mapped_column(JSONB, nullable=False)
    page_proofs: Mapped[list] = mapped_column(JSONB, nullable=False)
    page_plans: Mapped[list] = mapped_column(JSONB, nullable=False)
    answer_status: Mapped[str | None] = mapped_column(String(32))
    error: Mapped[dict | None] = mapped_column(JSONB)
    restart_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")


class ResearchContinuationModel(Base):
    __tablename__ = "research_continuations"
    __table_args__ = (
        Index("ix_research_continuations_expiry", "expires_at"),
    )

    token: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    plan_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    state: Mapped[dict] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class UserModel(Base):
    __tablename__ = "users"
    __table_args__ = (
        CheckConstraint(
            "length(username) BETWEEN 3 AND 64",
            name="ck_users_username_length",
        ),
        CheckConstraint(
            "username = lower(username) AND username ~ '^[a-z0-9._-]+$'",
            name="ck_users_username_normalized",
        ),
        UniqueConstraint("username", name="uq_users_username"),
    )

    id: Mapped[int] = mapped_column(Integer, Identity(), primary_key=True)
    username: Mapped[str] = mapped_column(String(64), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    documents: Mapped[list["DocumentModel"]] = relationship(back_populates="owner")
    sessions: Mapped[list["UserSessionModel"]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class UserSessionModel(Base):
    __tablename__ = "user_sessions"
    __table_args__ = (
        CheckConstraint(
            "expires_at > created_at",
            name="ck_user_sessions_expiration",
        ),
        Index("ix_user_sessions_user_expires", "user_id", "expires_at"),
        UniqueConstraint("token_hash", name="uq_user_sessions_token_hash"),
    )

    id: Mapped[int] = mapped_column(Integer, Identity(), primary_key=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey(
            "users.id",
            ondelete="CASCADE",
            name="fk_user_sessions_user_id_users",
        ),
        nullable=False,
    )
    token_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    user: Mapped[UserModel] = relationship(back_populates="sessions")


class CollectionModel(Base):
    __tablename__ = "collections"
    __table_args__ = (
        CheckConstraint("length(name) > 0", name="ck_collections_name"),
        UniqueConstraint("name", name="uq_collections_name"),
    )

    id: Mapped[int] = mapped_column(Integer, Identity(), primary_key=True)
    name: Mapped[str] = mapped_column(String(150), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    documents: Mapped[list["DocumentModel"]] = relationship(
        back_populates="collection"
    )


class DocumentModel(Base):
    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint(
            "file_type IN ('TXT', 'PDF', 'CSV', 'MD')",
            name="ck_documents_file_type",
        ),
        CheckConstraint("length(name) > 0", name="ck_documents_name"),
        CheckConstraint("file_size >= 0", name="ck_documents_file_size"),
        CheckConstraint(
            "sha256 IS NULL OR length(sha256) = 64",
            name="ck_documents_sha256",
        ),
        CheckConstraint(
            "status IN ('available', 'archived', 'processing')",
            name="ck_documents_status",
        ),
        CheckConstraint(
            "page_count IS NULL OR page_count >= 0",
            name="ck_documents_page_count",
        ),
        Index("ix_documents_owner_id", "owner_id"),
        UniqueConstraint("owner_id", "sha256", name="uq_documents_owner_sha256"),
        UniqueConstraint(
            "owner_id",
            "owner_document_number",
            name="uq_documents_owner_document_number",
        ),
        UniqueConstraint("storage_path", name="uq_documents_storage_path"),
    )

    id: Mapped[int] = mapped_column(Integer, Identity(), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    file_type: Mapped[str] = mapped_column(String(10), nullable=False)
    file_size: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    sha256: Mapped[str | None] = mapped_column(String(64))
    imported_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="available"
    )
    page_count: Mapped[int | None] = mapped_column(Integer)
    storage_path: Mapped[str | None] = mapped_column(Text)
    owner_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            "users.id",
            ondelete="SET NULL",
            name="fk_documents_owner_id_users",
        )
    )
    owner_document_number: Mapped[int | None] = mapped_column(Integer)
    collection_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            "collections.id",
            ondelete="SET NULL",
            name="fk_documents_collection_id_collections",
        )
    )
    description: Mapped[str | None] = mapped_column(Text)

    collection: Mapped[CollectionModel | None] = relationship(
        back_populates="documents"
    )
    owner: Mapped[UserModel | None] = relationship(back_populates="documents")
    versions: Mapped[list["VersionModel"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class VersionModel(Base):
    __tablename__ = "versions"
    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "version_number",
            name="uq_versions_document_version",
        ),
        CheckConstraint("version_number > 0", name="ck_versions_number"),
        CheckConstraint("file_size >= 0", name="ck_versions_file_size"),
        CheckConstraint(
            "page_count IS NULL OR page_count >= 0",
            name="ck_versions_page_count",
        ),
        CheckConstraint(
            "sha256 IS NULL OR length(sha256) = 64",
            name="ck_versions_sha256",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, Identity(), primary_key=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey(
            "documents.id",
            ondelete="CASCADE",
            name="fk_versions_document_id_documents",
        ),
        nullable=False,
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    file_size: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    sha256: Mapped[str | None] = mapped_column(String(64))
    imported_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    page_count: Mapped[int | None] = mapped_column(Integer)
    storage_path: Mapped[str | None] = mapped_column(Text)

    document: Mapped[DocumentModel] = relationship(back_populates="versions")
    processing_job: Mapped["ProcessingJobModel | None"] = relationship(
        back_populates="version",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    extracted_pages: Mapped[list["ExtractedPageModel"]] = relationship(
        back_populates="version",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class DocumentIntelligenceModel(Base):
    """The current publication and independent processing state for one version."""

    __tablename__ = "document_intelligence"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'processing', 'completed', 'no_usable_content', 'failed', 'stale')",
            name="ck_document_intelligence_status",
        ),
        CheckConstraint("attempt_count >= 0", name="ck_document_intelligence_attempt_count"),
        CheckConstraint(
            "(status = 'processing' AND claim_token IS NOT NULL AND lease_expires_at IS NOT NULL) "
            "OR (status <> 'processing' AND claim_token IS NULL AND lease_expires_at IS NULL)",
            name="ck_document_intelligence_claim",
        ),
        CheckConstraint(
            "(status IN ('pending', 'stale')) = (next_attempt_at IS NOT NULL)",
            name="ck_document_intelligence_retry",
        ),
        CheckConstraint(
            "(status IN ('completed', 'no_usable_content', 'failed')) = (completed_at IS NOT NULL)",
            name="ck_document_intelligence_completion",
        ),
        CheckConstraint(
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
        CheckConstraint(
            "source_fingerprint IS NULL OR source_fingerprint ~ '^[0-9a-f]{64}$'",
            name="ck_document_intelligence_fingerprint",
        ),
        Index(
            "ix_document_intelligence_eligible", "next_attempt_at", "version_id",
            postgresql_where=text("status IN ('pending', 'stale')"),
        ),
        Index(
            "ix_document_intelligence_expired", "lease_expires_at", "version_id",
            postgresql_where=text("status = 'processing'"),
        ),
        Index("ix_document_intelligence_search", "search_vector", postgresql_using="gin"),
        Index(
            "ix_document_intelligence_metadata", "search_metadata", postgresql_using="gin",
            postgresql_ops={"search_metadata": "jsonb_path_ops"},
        ),
    )

    version_id: Mapped[int] = mapped_column(
        ForeignKey("versions.id", ondelete="CASCADE", name="fk_document_intelligence_version"),
        primary_key=True,
    )
    owner_id: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    queued_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    next_attempt_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    claim_token: Mapped[str | None] = mapped_column(String(64))
    failure_reason: Mapped[str | None] = mapped_column(String(40))
    profile: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))
    schema_revision: Mapped[int | None] = mapped_column(Integer)
    producer_revision: Mapped[str | None] = mapped_column(String(80))
    source_fingerprint: Mapped[str | None] = mapped_column(String(64))
    coverage_status: Mapped[str | None] = mapped_column(String(24))
    search_vector: Mapped[str | None] = mapped_column(TSVECTOR)
    search_metadata: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))


class VerifiedKnowledgeModel(Base):
    """Source-bound observations published after canonical evidence validation."""

    __tablename__ = "verified_knowledge"
    __table_args__ = (
        CheckConstraint("source_signature IS NOT NULL", name="ck_verified_knowledge_source"),
        Index("ix_verified_knowledge_lookup", "owner_id", "version_id", "field_key"),
    )

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[int] = mapped_column(Integer, nullable=False)
    document_id: Mapped[int] = mapped_column(Integer, nullable=False)
    version_id: Mapped[int] = mapped_column(
        ForeignKey("versions.id", ondelete="CASCADE", name="fk_verified_knowledge_version"), nullable=False,
    )
    source_signature: Mapped[int] = mapped_column(BigInteger, nullable=False)
    source_pages: Mapped[int] = mapped_column(Integer, nullable=False)
    source_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    record_id: Mapped[str] = mapped_column(String(64), nullable=False)
    field_key: Mapped[str] = mapped_column(String(160), nullable=False)
    field_label: Mapped[str] = mapped_column(String(120), nullable=False)
    field_metadata: Mapped[dict] = mapped_column(JSONB(none_as_null=True), nullable=False)
    observation: Mapped[dict] = mapped_column(JSONB(none_as_null=True), nullable=False)
    producer_revision: Mapped[str] = mapped_column(String(80), nullable=False)
    validation_revision: Mapped[int] = mapped_column(Integer, nullable=False)
    coverage_complete: Mapped[bool] = mapped_column(Boolean, nullable=False)
    unresolved_fields: Mapped[list[str]] = mapped_column(JSONB(none_as_null=True), nullable=False)


class ProcessingJobModel(Base):
    __tablename__ = "processing_jobs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'processing', 'completed', 'failed')",
            name="ck_processing_jobs_status",
        ),
        CheckConstraint(
            "attempt_count >= 0",
            name="ck_processing_jobs_attempt_count",
        ),
        CheckConstraint(
            "error_summary IS NULL OR length(error_summary) <= 1000",
            name="ck_processing_jobs_error_summary_length",
        ),
        CheckConstraint(
            "status != 'processing' OR "
            "(claim_token IS NOT NULL AND lease_expires_at IS NOT NULL)",
            name="ck_processing_jobs_claim",
        ),
        Index(
            "ix_processing_jobs_pending_created_at",
            "created_at",
            postgresql_where=text("status = 'pending'"),
        ),
        Index(
            "ix_processing_jobs_pending_eligibility",
            "next_attempt_at",
            "created_at",
            postgresql_where=text("status = 'pending'"),
        ),
        Index(
            "ix_processing_jobs_expired_lease",
            "lease_expires_at",
            postgresql_where=text("status = 'processing'"),
        ),
        UniqueConstraint("version_id", name="uq_processing_jobs_version_id"),
    )

    id: Mapped[int] = mapped_column(Integer, Identity(), primary_key=True)
    version_id: Mapped[int] = mapped_column(
        ForeignKey(
            "versions.id",
            ondelete="CASCADE",
            name="fk_processing_jobs_version_id_versions",
        ),
        nullable=False,
    )
    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="pending",
    )
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )
    next_attempt_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    claim_token: Mapped[str | None] = mapped_column(String(64))
    error_summary: Mapped[str | None] = mapped_column(String(1000))

    version: Mapped["VersionModel"] = relationship(back_populates="processing_job")


class ExtractedPageModel(Base):
    __tablename__ = "extracted_pages"
    __table_args__ = (
        CheckConstraint("page_number > 0", name="ck_extracted_pages_page_number"),
        CheckConstraint(
            "status IN ('extracted', 'ocr_extracted', 'unreadable')",
            name="ck_extracted_pages_status",
        ),
        CheckConstraint(
            "error_description IS NULL OR length(error_description) <= 500",
            name="ck_extracted_pages_error_description_length",
        ),
        UniqueConstraint(
            "version_id",
            "page_number",
            name="uq_extracted_pages_version_page",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, Identity(), primary_key=True)
    version_id: Mapped[int] = mapped_column(
        ForeignKey(
            "versions.id",
            ondelete="CASCADE",
            name="fk_extracted_pages_version_id_versions",
        ),
        nullable=False,
    )
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    extracted_text: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    error_description: Mapped[str | None] = mapped_column(String(500))

    version: Mapped["VersionModel"] = relationship(back_populates="extracted_pages")
