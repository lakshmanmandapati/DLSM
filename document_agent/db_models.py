"""SQLAlchemy models for the shared PostgreSQL schema."""

from datetime import datetime, timezone

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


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
