"""Idempotently import a Stage 3 JSON catalogue into PostgreSQL."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from document_agent.documents.catalogue import load_json_documents
from document_agent.db.database import DatabaseConfigurationError, session_scope
from document_agent.db.db_models import DocumentModel, VersionModel
from document_agent.documents.file_storage import (
    CATALOGUE_PATH,
    STORAGE_DIR,
    StorageError,
    ensure_directory,
)
from document_agent.db.postgres_catalogue import (
    PostgresCatalogueError,
    reset_document_identity,
)


class JSONMigrationError(RuntimeError):
    """Raised when JSON records cannot be safely migrated."""


@dataclass(frozen=True)
class JSONMigrationResult:
    imported: int
    already_present: int
    total: int


def _validate_storage_reference(storage_path: str, storage_dir: Path) -> None:
    if not storage_path:
        return
    if (
        Path(storage_path).name != storage_path
        or PureWindowsPath(storage_path).name != storage_path
    ):
        raise JSONMigrationError(
            f"Unsafe stored-file reference in JSON catalogue: {storage_path}"
        )
    try:
        root = ensure_directory(storage_dir)
        candidate = root / storage_path
        if candidate.is_symlink() or not candidate.is_file():
            raise JSONMigrationError(
                f"Referenced managed file is missing or unsafe: {storage_path}"
            )
        candidate.resolve(strict=True).relative_to(root)
    except (OSError, StorageError, ValueError) as error:
        raise JSONMigrationError(
            f"Could not validate managed file reference {storage_path}."
        ) from error


def _as_datetime(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _matches_existing(
    existing: DocumentModel,
    record: dict[str, Any],
    imported_at: datetime,
) -> bool:
    return (
        existing.id == record["id"]
        and existing.name == record["name"]
        and existing.file_type == record["file_type"]
        and existing.file_size == record.get("file_size", 0)
        and existing.sha256 == (record.get("sha256") or None)
        and existing.imported_at == imported_at
        and existing.status == record.get("status", "available")
        and existing.page_count == record.get("page_count")
        and existing.storage_path == (record.get("storage_path") or None)
    )


def migrate_json_catalogue(
    json_path: Path = CATALOGUE_PATH,
    *,
    storage_dir: Path = STORAGE_DIR,
) -> JSONMigrationResult:
    """Copy JSON metadata into PostgreSQL without changing or deleting the backup."""
    source = Path(json_path)
    if source.is_symlink() or not source.is_file():
        raise JSONMigrationError(
            f"JSON catalogue backup does not exist or is unsafe: {source}"
        )
    records = load_json_documents(source)
    for record in records:
        _validate_storage_reference(record.get("storage_path", ""), storage_dir)

    imported = 0
    already_present = 0
    try:
        with session_scope() as session:
            for record in records:
                imported_at = _as_datetime(record["imported_at"])
                existing = session.get(DocumentModel, record["id"])
                if existing is not None:
                    if not _matches_existing(existing, record, imported_at):
                        raise JSONMigrationError(
                            f"Document ID {record['id']} exists with different data."
                        )
                    already_present += 1
                    continue

                document = DocumentModel(
                    id=record["id"],
                    name=record["name"],
                    file_type=record["file_type"],
                    file_size=record.get("file_size", 0),
                    sha256=record.get("sha256") or None,
                    imported_at=imported_at,
                    status=record.get("status", "available"),
                    page_count=record.get("page_count"),
                    storage_path=record.get("storage_path") or None,
                )
                session.add(document)
                session.flush()
                if document.sha256 or document.storage_path:
                    session.add(
                        VersionModel(
                            document_id=document.id,
                            version_number=1,
                            file_size=document.file_size,
                            sha256=document.sha256,
                            imported_at=document.imported_at,
                            page_count=document.page_count,
                            storage_path=document.storage_path,
                        )
                    )
                imported += 1
            session.commit()

        reset_document_identity()
        with session_scope() as session:
            for record in records:
                existing = session.scalar(
                    select(DocumentModel).where(DocumentModel.id == record["id"])
                )
                if existing is None or not _matches_existing(
                    existing,
                    record,
                    _as_datetime(record["imported_at"]),
                ):
                    raise JSONMigrationError(
                        f"PostgreSQL verification failed for document {record['id']}."
                    )
    except (
        DatabaseConfigurationError,
        SQLAlchemyError,
        PostgresCatalogueError,
        OSError,
        ValueError,
    ) as error:
        if isinstance(error, JSONMigrationError):
            raise
        raise JSONMigrationError(
            f"Could not migrate JSON catalogue to PostgreSQL: {error}"
        ) from error

    return JSONMigrationResult(
        imported=imported,
        already_present=already_present,
        total=len(records),
    )
