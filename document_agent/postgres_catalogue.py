"""PostgreSQL-backed catalogue operations shared by both interfaces."""

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import func, select, text
from sqlalchemy.exc import SQLAlchemyError

from document_agent.database import session_context, session_scope
from document_agent.db_models import (
    CollectionModel,
    DocumentModel,
    ExtractedPageModel,
    ProcessingJobModel,
    UserModel,
    VersionModel,
)
from sqlalchemy.orm import Session


class PostgresCatalogueError(RuntimeError):
    """Raised when a PostgreSQL catalogue operation fails."""


def _enqueue_owned_version(
    session: Session,
    version: VersionModel,
    owner_id: int | None,
) -> None:
    if owner_id is not None and version.storage_path:
        session.add(ProcessingJobModel(version_id=version.id))


def _allocate_owner_document_number(session: Session, owner_id: int) -> int:
    locked_owner_id = session.scalar(
        select(UserModel.id)
        .where(UserModel.id == owner_id)
        .with_for_update()
    )
    if locked_owner_id is None:
        raise PostgresCatalogueError("Could not allocate a document number for owner.")

    current_max = session.scalar(
        select(func.max(DocumentModel.owner_document_number)).where(
            DocumentModel.owner_id == owner_id
        )
    )
    return (current_max or 0) + 1


def _record(document: DocumentModel) -> dict[str, Any]:
    return {
        "id": document.id,
        "name": document.name,
        "file_type": document.file_type,
        "file_size": document.file_size,
        "sha256": document.sha256 or "",
        "imported_at": document.imported_at.isoformat(),
        "status": document.status,
        "page_count": document.page_count,
        "storage_path": document.storage_path or "",
        "collection_id": document.collection_id,
        "collection_name": (
            document.collection.name if document.collection is not None else None
        ),
        "description": document.description,
        "owner_id": document.owner_id,
        "owner_document_number": document.owner_document_number,
    }


def list_documents(
    *,
    file_type: str | None = None,
    limit: int | None = None,
    session: Session | None = None,
    owner_id: int | None = None,
) -> list[dict[str, Any]]:
    try:
        with session_context(session) as active_session:
            statement = select(DocumentModel).order_by(DocumentModel.id)
            if owner_id is not None:
                statement = statement.where(DocumentModel.owner_id == owner_id)
            if file_type is not None:
                statement = statement.where(DocumentModel.file_type == file_type)
            if limit is not None:
                statement = statement.limit(limit)
            documents = active_session.scalars(statement).all()
            return [_record(document) for document in documents]
    except SQLAlchemyError as error:
        raise PostgresCatalogueError("Could not list PostgreSQL documents.") from error


def get_document(
    document_id: int,
    *,
    session: Session | None = None,
    owner_id: int | None = None,
) -> dict[str, Any] | None:
    try:
        with session_context(session) as active_session:
            statement = select(DocumentModel).where(DocumentModel.id == document_id)
            if owner_id is not None:
                statement = statement.where(DocumentModel.owner_id == owner_id)
            document = active_session.scalar(statement)
            return _record(document) if document is not None else None
    except SQLAlchemyError as error:
        raise PostgresCatalogueError("Could not inspect PostgreSQL document.") from error


def get_processing_status(
    document_id: int,
    *,
    owner_id: int,
    session: Session | None = None,
) -> dict[str, Any] | None:
    """Return the latest owned document version's processing state."""
    try:
        with session_context(session) as active_session:
            row = active_session.execute(
                select(
                    DocumentModel.id.label("document_id"),
                    VersionModel.version_number.label("version_number"),
                    ProcessingJobModel.status.label("job_status"),
                    ProcessingJobModel.attempt_count,
                    ProcessingJobModel.created_at,
                    ProcessingJobModel.started_at,
                    ProcessingJobModel.completed_at,
                )
                .outerjoin(
                    VersionModel,
                    VersionModel.document_id == DocumentModel.id,
                )
                .outerjoin(
                    ProcessingJobModel,
                    ProcessingJobModel.version_id == VersionModel.id,
                )
                .where(
                    DocumentModel.id == document_id,
                    DocumentModel.owner_id == owner_id,
                )
                .order_by(VersionModel.version_number.desc().nullslast())
                .limit(1)
            ).mappings().one_or_none()
            return dict(row) if row is not None else None
    except SQLAlchemyError as error:
        raise PostgresCatalogueError(
            "Could not retrieve PostgreSQL processing status."
        ) from error


def get_extracted_pages(
    document_id: int,
    *,
    owner_id: int,
    limit: int,
    offset: int,
    session: Session | None = None,
) -> dict[str, Any] | None:
    """Return a bounded page of extraction results for the latest owned version."""
    try:
        with session_context(session) as active_session:
            version = active_session.execute(
                select(
                    DocumentModel.id.label("document_id"),
                    VersionModel.id.label("version_id"),
                    VersionModel.version_number.label("version_number"),
                )
                .outerjoin(
                    VersionModel,
                    VersionModel.document_id == DocumentModel.id,
                )
                .where(
                    DocumentModel.id == document_id,
                    DocumentModel.owner_id == owner_id,
                )
                .order_by(VersionModel.version_number.desc().nullslast())
                .limit(1)
            ).mappings().one_or_none()
            if version is None:
                return None

            version_id = version["version_id"]
            if version_id is None:
                return {
                    "document_id": version["document_id"],
                    "version_number": None,
                    "total": 0,
                    "pages": [],
                }

            page_filter = ExtractedPageModel.version_id == version_id
            total = active_session.scalar(
                select(func.count()).select_from(ExtractedPageModel).where(page_filter)
            )
            pages = active_session.scalars(
                select(ExtractedPageModel)
                .where(page_filter)
                .order_by(ExtractedPageModel.page_number)
                .limit(limit)
                .offset(offset)
            ).all()
            return {
                "document_id": version["document_id"],
                "version_number": version["version_number"],
                "total": total or 0,
                "pages": [
                    {
                        "page_number": page.page_number,
                        "extracted_text": page.extracted_text,
                        "status": page.status,
                        "error_description": page.error_description,
                    }
                    for page in pages
                ],
            }
    except SQLAlchemyError as error:
        raise PostgresCatalogueError(
            "Could not retrieve PostgreSQL extracted pages."
        ) from error


def insert_document(
    name: str,
    file_type: str,
    *,
    file_size: int = 0,
    sha256: str | None = None,
    imported_at: datetime | None = None,
    status: str = "available",
    page_count: int | None = None,
    storage_path: str | None = None,
    collection_id: int | None = None,
    document_id: int | None = None,
    description: str | None = None,
    create_version: bool = False,
    session: Session | None = None,
    owner_id: int | None = None,
) -> dict[str, Any]:
    try:
        with session_context(session) as active_session:
            owner_document_number = (
                _allocate_owner_document_number(active_session, owner_id)
                if owner_id is not None
                else None
            )
            document = DocumentModel(
                id=document_id,
                name=name,
                file_type=file_type,
                file_size=file_size,
                sha256=sha256 or None,
                imported_at=imported_at or datetime.now(timezone.utc),
                status=status,
                page_count=page_count,
                storage_path=storage_path or None,
                collection_id=collection_id,
                description=description,
                owner_id=owner_id,
                owner_document_number=owner_document_number,
            )
            active_session.add(document)
            active_session.flush()
            if create_version:
                version = VersionModel(
                    document_id=document.id,
                    version_number=1,
                    file_size=file_size,
                    sha256=sha256 or None,
                    imported_at=document.imported_at,
                    page_count=page_count,
                    storage_path=storage_path or None,
                )
                active_session.add(version)
                active_session.flush()
                _enqueue_owned_version(active_session, version, owner_id)
            active_session.commit()
            active_session.refresh(document)
            return _record(document)
    except SQLAlchemyError as error:
        raise PostgresCatalogueError("Could not save PostgreSQL document.") from error


def update_document(document_id: int, **changes: Any) -> dict[str, Any] | None:
    allowed_fields = {
        "name",
        "file_type",
        "file_size",
        "status",
        "page_count",
        "storage_path",
        "collection_id",
        "description",
    }
    if not changes or changes.keys() - allowed_fields:
        raise ValueError("Provide only supported document fields to update.")
    try:
        with session_scope() as session:
            document = session.get(DocumentModel, document_id)
            if document is None:
                return None
            for field, value in changes.items():
                setattr(document, field, value)
            session.commit()
            session.refresh(document)
            return _record(document)
    except SQLAlchemyError as error:
        raise PostgresCatalogueError("Could not update PostgreSQL document.") from error


def delete_document(document_id: int) -> bool:
    try:
        with session_scope() as session:
            document = session.get(DocumentModel, document_id)
            if document is None:
                return False
            session.delete(document)
            session.commit()
            return True
    except SQLAlchemyError as error:
        raise PostgresCatalogueError("Could not delete PostgreSQL document.") from error


def create_collection(name: str, description: str | None = None) -> dict[str, Any]:
    try:
        with session_scope() as session:
            collection = CollectionModel(name=name, description=description)
            session.add(collection)
            session.commit()
            session.refresh(collection)
            return {
                "id": collection.id,
                "name": collection.name,
                "description": collection.description,
                "created_at": collection.created_at.isoformat(),
            }
    except SQLAlchemyError as error:
        raise PostgresCatalogueError("Could not save PostgreSQL collection.") from error


def add_version(
    document_id: int,
    *,
    file_size: int,
    sha256: str | None,
    page_count: int | None,
    storage_path: str | None,
) -> dict[str, Any]:
    try:
        with session_scope() as session:
            document = session.get(DocumentModel, document_id)
            owner_id = document.owner_id if document is not None else None
            version_number = (
                session.scalar(
                    select(func.max(VersionModel.version_number)).where(
                        VersionModel.document_id == document_id
                    )
                )
                or 0
            ) + 1
            version = VersionModel(
                document_id=document_id,
                version_number=version_number,
                file_size=file_size,
                sha256=sha256,
                page_count=page_count,
                storage_path=storage_path,
            )
            session.add(version)
            session.flush()
            _enqueue_owned_version(session, version, owner_id)
            session.commit()
            session.refresh(version)
            return {
                "id": version.id,
                "document_id": version.document_id,
                "version_number": version.version_number,
                "file_size": version.file_size,
                "sha256": version.sha256,
                "imported_at": version.imported_at.isoformat(),
                "page_count": version.page_count,
                "storage_path": version.storage_path,
            }
    except SQLAlchemyError as error:
        raise PostgresCatalogueError("Could not save PostgreSQL version.") from error


def list_versions(
    document_id: int,
    *,
    session: Session | None = None,
) -> list[dict[str, Any]]:
    try:
        with session_context(session) as active_session:
            versions = active_session.scalars(
                select(VersionModel)
                .where(VersionModel.document_id == document_id)
                .order_by(VersionModel.version_number)
            ).all()
            return [
                {
                    "id": version.id,
                    "document_id": version.document_id,
                    "version_number": version.version_number,
                    "file_size": version.file_size,
                    "sha256": version.sha256,
                    "imported_at": version.imported_at.isoformat(),
                    "page_count": version.page_count,
                    "storage_path": version.storage_path,
                }
                for version in versions
            ]
    except SQLAlchemyError as error:
        raise PostgresCatalogueError("Could not list PostgreSQL versions.") from error


def storage_path_is_referenced(storage_path: str) -> bool:
    """Return whether a document or version still refers to a managed file."""
    try:
        with session_scope() as session:
            document_reference = (
                select(DocumentModel.id)
                .where(DocumentModel.storage_path == storage_path)
                .exists()
            )
            version_reference = (
                select(VersionModel.id)
                .where(VersionModel.storage_path == storage_path)
                .exists()
            )
            return bool(
                session.scalar(select(document_reference | version_reference))
            )
    except SQLAlchemyError as error:
        raise PostgresCatalogueError(
            "Could not check PostgreSQL managed-file references."
        ) from error


def count_documents_by_collection() -> list[dict[str, Any]]:
    try:
        with session_scope() as session:
            rows = session.execute(
                select(
                    CollectionModel.id,
                    CollectionModel.name,
                    func.count(DocumentModel.id).label("document_count"),
                )
                .outerjoin(DocumentModel, DocumentModel.collection_id == CollectionModel.id)
                .group_by(CollectionModel.id, CollectionModel.name)
                .order_by(CollectionModel.name)
            ).all()
            return [
                {
                    "id": row.id,
                    "name": row.name,
                    "document_count": row.document_count,
                }
                for row in rows
            ]
    except SQLAlchemyError as error:
        raise PostgresCatalogueError(
            "Could not count PostgreSQL documents by collection."
        ) from error


def reset_document_identity() -> None:
    """Move the document identity sequence past IDs preserved from JSON."""
    try:
        with session_scope() as session:
            session.execute(
                text(
                    """
                    SELECT setval(
                        pg_get_serial_sequence('documents', 'id'),
                        COALESCE(MAX(id), 1),
                        MAX(id) IS NOT NULL
                    )
                    FROM documents
                    """
                )
            )
            session.commit()
    except SQLAlchemyError as error:
        raise PostgresCatalogueError(
            "Could not synchronize the document ID sequence."
        ) from error
