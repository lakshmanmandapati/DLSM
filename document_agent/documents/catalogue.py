"""JSON-backed document catalogue operations."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TypedDict

from sqlalchemy.orm import Session

from document_agent.documents.file_storage import (
    CATALOGUE_PATH,
    StorageError,
    ensure_directory,
)
from document_agent.db.database import DatabaseConfigurationError
from document_agent.db.postgres_catalogue import PostgresCatalogueError


SUPPORTED_FILE_TYPES = ("TXT", "PDF", "CSV", "MD")
DEFAULT_CATALOGUE_PATH = CATALOGUE_PATH


def _uses_legacy_json(catalogue_path: Path | None) -> bool:
    return catalogue_path is not None or DEFAULT_CATALOGUE_PATH != CATALOGUE_PATH


class DocumentRecord(TypedDict, total=False):
    """Metadata stored for an imported or sample document."""

    id: int
    name: str
    file_type: str
    file_size: int
    sha256: str
    imported_at: str
    status: str
    page_count: int | None
    storage_path: str
    collection_id: int | None
    collection_name: str | None
    description: str | None
    owner_id: int | None
    owner_document_number: int | None


class CatalogueError(ValueError):
    """Raised when catalogue metadata cannot be loaded or saved safely."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sample_records() -> list[DocumentRecord]:
    """Return the original Stage 1 examples with Stage 3 metadata fields."""
    imported_at = _now()
    return [
        {
            "id": 1,
            "name": "Meeting Notes",
            "file_type": "TXT",
            "file_size": 0,
            "sha256": "",
            "imported_at": imported_at,
            "status": "available",
            "page_count": None,
            "storage_path": "",
        },
        {
            "id": 2,
            "name": "Expense Report",
            "file_type": "CSV",
            "file_size": 0,
            "sha256": "",
            "imported_at": imported_at,
            "status": "available",
            "page_count": None,
            "storage_path": "",
        },
        {
            "id": 3,
            "name": "Project Brief",
            "file_type": "PDF",
            "file_size": 0,
            "sha256": "",
            "imported_at": imported_at,
            "status": "available",
            "page_count": None,
            "storage_path": "",
        },
    ]


def _normalize_record(value: object) -> DocumentRecord:
    """Validate a JSON record and fill metadata fields from earlier stages."""
    if not isinstance(value, dict):
        raise CatalogueError("Catalogue contains a record that is not an object.")
    try:
        document_id = value["id"]
        name = value["name"]
        file_type = value["file_type"]
    except KeyError as error:
        raise CatalogueError("Catalogue record is missing a required field.") from error
    if (
        not isinstance(document_id, int)
        or isinstance(document_id, bool)
        or not isinstance(name, str)
        or not isinstance(file_type, str)
    ):
        raise CatalogueError("Catalogue record has invalid required fields.")

    record = {
        "id": document_id,
        "name": name,
        "file_type": file_type,
        "file_size": value.get("file_size", 0),
        "sha256": value.get("sha256", ""),
        "imported_at": value.get("imported_at", _now()),
        "status": value.get("status", "available"),
        "page_count": value.get("page_count"),
        "storage_path": value.get("storage_path", ""),
    }
    if (
        not isinstance(record["file_size"], int)
        or isinstance(record["file_size"], bool)
        or not isinstance(record["sha256"], str)
        or not isinstance(record["imported_at"], str)
        or not isinstance(record["status"], str)
        or record["page_count"] is not None
        and not isinstance(record["page_count"], int)
        or not isinstance(record["storage_path"], str)
    ):
        raise CatalogueError("Catalogue record has invalid metadata fields.")
    try:
        timestamp = datetime.fromisoformat(record["imported_at"])
    except ValueError as error:
        raise CatalogueError("Catalogue timestamp is invalid.") from error
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise CatalogueError("Catalogue timestamp must include a timezone.")
    return record


def load_json_documents(
    catalogue_path: Path | None = None,
) -> list[DocumentRecord]:
    """Load the legacy JSON catalogue for migration or compatibility tests."""
    path = catalogue_path or DEFAULT_CATALOGUE_PATH
    try:
        parent = ensure_directory(path.parent)
    except StorageError as error:
        raise CatalogueError(f"Unsafe catalogue directory: {error}") from error
    path = parent / path.name
    if path.is_symlink():
        raise CatalogueError("Catalogue file cannot be a symbolic link.")
    if not path.exists():
        return _sample_records()
    if not path.is_file():
        raise CatalogueError("Catalogue path is not a regular file.")

    try:
        with path.open("r", encoding="utf-8") as catalogue_file:
            data = json.load(catalogue_file)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise CatalogueError(f"Could not load catalogue: {error}") from error

    if not isinstance(data, list):
        raise CatalogueError("Catalogue JSON must contain a list of records.")
    records = [_normalize_record(record) for record in data]
    ids = [record["id"] for record in records]
    if len(ids) != len(set(ids)):
        raise CatalogueError("Catalogue contains duplicate document IDs.")
    return records


def save_json_documents(
    documents: list[DocumentRecord],
    catalogue_path: Path | None = None,
) -> None:
    """Atomically save the legacy JSON catalogue without truncating on failure."""
    path = catalogue_path or DEFAULT_CATALOGUE_PATH
    try:
        parent = ensure_directory(path.parent)
        if path.is_symlink():
            raise CatalogueError("Catalogue file cannot be a symbolic link.")
        with NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=parent,
            prefix=".catalogue-",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(documents, temporary_file, ensure_ascii=False, indent=2)
            temporary_file.write("\n")
        os.replace(temporary_path, path)
    except (OSError, TypeError, ValueError) as error:
        if "temporary_path" in locals():
            temporary_path.unlink(missing_ok=True)
        if isinstance(error, CatalogueError):
            raise
        raise CatalogueError(f"Could not save catalogue: {error}") from error


def load_documents(
    catalogue_path: Path | None = None,
    *,
    session: Session | None = None,
    owner_id: int | None = None,
) -> list[DocumentRecord]:
    """Load documents from PostgreSQL, or an explicitly selected legacy JSON file."""
    if _uses_legacy_json(catalogue_path):
        return load_json_documents(catalogue_path)
    try:
        from document_agent.db.postgres_catalogue import list_documents as read_records

        return read_records(session=session, owner_id=owner_id)
    except (DatabaseConfigurationError, PostgresCatalogueError) as error:
        raise CatalogueError(f"Could not load PostgreSQL catalogue: {error}") from error


def save_documents(
    documents: list[DocumentRecord],
    catalogue_path: Path | None = None,
) -> None:
    """Save legacy records only when a JSON path is explicitly selected."""
    if not _uses_legacy_json(catalogue_path):
        raise CatalogueError(
            "Bulk replacement is disabled for PostgreSQL; use catalogue operations."
        )
    save_json_documents(documents, catalogue_path)


def _new_record(
    document_id: int,
    name: str,
    file_type: str,
    *,
    file_size: int = 0,
    sha256: str = "",
    page_count: int | None = None,
    storage_path: str = "",
) -> DocumentRecord:
    return {
        "id": document_id,
        "name": name,
        "file_type": file_type,
        "file_size": file_size,
        "sha256": sha256,
        "imported_at": _now(),
        "status": "available",
        "page_count": page_count,
        "storage_path": storage_path,
    }


def add_document(
    name: str,
    file_type: str,
    documents: list[DocumentRecord] | None = None,
    *,
    catalogue_path: Path | None = None,
) -> tuple[DocumentRecord | None, str | None]:
    """Add a metadata-only record, preserving Stage 1's list-based test API."""
    document_name = name.strip() if isinstance(name, str) else ""
    normalized_type = file_type.strip().upper() if isinstance(file_type, str) else ""

    if not document_name:
        return None, "Document name cannot be empty."
    if normalized_type not in SUPPORTED_FILE_TYPES:
        supported_types = ", ".join(SUPPORTED_FILE_TYPES)
        return None, f"File type must be one of: {supported_types}."

    if documents is not None:
        next_id = max((document["id"] for document in documents), default=0) + 1
        legacy_record = {
            "id": next_id,
            "name": document_name,
            "file_type": normalized_type,
        }
        documents.append(legacy_record)
        return legacy_record.copy(), None

    try:
        if _uses_legacy_json(catalogue_path):
            records = load_json_documents(catalogue_path)
            document = _new_record(
                max((record["id"] for record in records), default=0) + 1,
                document_name,
                normalized_type,
            )
            records.append(document)
            save_json_documents(records, catalogue_path)
            return document.copy(), None

        from document_agent.db.postgres_catalogue import insert_document

        return insert_document(document_name, normalized_type), None
    except (DatabaseConfigurationError, PostgresCatalogueError) as error:
        raise CatalogueError(f"Could not add document: {error}") from error


def add_imported_record(
    name: str,
    file_type: str,
    *,
    file_size: int,
    sha256: str,
    page_count: int | None,
    storage_path: str,
    catalogue_path: Path | None = None,
    session: Session | None = None,
    owner_id: int | None = None,
) -> DocumentRecord:
    """Append and persist metadata for a successfully copied document."""
    if not _uses_legacy_json(catalogue_path):
        try:
            from document_agent.db.postgres_catalogue import insert_document

            return insert_document(
                name,
                file_type,
                file_size=file_size,
                sha256=sha256,
                page_count=page_count,
                storage_path=storage_path,
                owner_id=owner_id,
                create_version=True,
                session=session,
            )
        except (DatabaseConfigurationError, PostgresCatalogueError) as error:
            raise CatalogueError(f"Could not add imported document: {error}") from error

    records = load_json_documents(catalogue_path)
    document = _new_record(
        max((record["id"] for record in records), default=0) + 1,
        name,
        file_type,
        file_size=file_size,
        sha256=sha256,
        page_count=page_count,
        storage_path=storage_path,
    )
    records.append(document)
    save_json_documents(records, catalogue_path)
    return document.copy()


def list_documents(
    documents: list[DocumentRecord] | None = None,
    *,
    catalogue_path: Path | None = None,
    file_type: str | None = None,
    limit: int | None = None,
    session: Session | None = None,
    owner_id: int | None = None,
) -> list[DocumentRecord]:
    """Return copies of records from a list, PostgreSQL, or explicit JSON file."""
    records = (
        documents
        if documents is not None
        else load_documents(catalogue_path, session=session, owner_id=owner_id)
    )
    if owner_id is not None:
        records = [record for record in records if record.get("owner_id") == owner_id]
    if file_type is not None:
        records = [record for record in records if record["file_type"] == file_type]
    if limit is not None:
        records = records[:limit]
    return [record.copy() for record in records]


def get_document_by_id(
    document_id: int,
    documents: list[DocumentRecord] | None = None,
    *,
    catalogue_path: Path | None = None,
    session: Session | None = None,
    owner_id: int | None = None,
) -> DocumentRecord | None:
    """Return the requested record, or ``None`` if it is absent."""
    if documents is None and not _uses_legacy_json(catalogue_path):
        try:
            from document_agent.db.postgres_catalogue import get_document

            return get_document(
                document_id,
                session=session,
                owner_id=owner_id,
            )
        except (DatabaseConfigurationError, PostgresCatalogueError) as error:
            raise CatalogueError(
                f"Could not inspect PostgreSQL document: {error}"
            ) from error

    records = (
        documents
        if documents is not None
        else load_json_documents(catalogue_path)
    )
    for record in records:
        if record["id"] == document_id and (
            owner_id is None or record.get("owner_id") == owner_id
        ):
            return record.copy()
    return None


def get_processing_status(
    document_id: int,
    *,
    owner_id: int,
    session: Session | None = None,
) -> dict[str, object] | None:
    """Read processing status for one owned PostgreSQL document."""
    try:
        from document_agent.db.postgres_catalogue import (
            get_processing_status as read_status,
        )

        return read_status(document_id, owner_id=owner_id, session=session)
    except (DatabaseConfigurationError, PostgresCatalogueError) as error:
        raise CatalogueError(
            f"Could not retrieve document processing status: {error}"
        ) from error


def get_extracted_pages(
    document_id: int,
    *,
    owner_id: int,
    limit: int,
    offset: int,
    session: Session | None = None,
) -> dict[str, object] | None:
    """Read a bounded page of extracted results for one owned document."""
    try:
        from document_agent.db.postgres_catalogue import (
            get_extracted_pages as read_pages,
        )

        return read_pages(
            document_id,
            owner_id=owner_id,
            limit=limit,
            offset=offset,
            session=session,
        )
    except (DatabaseConfigurationError, PostgresCatalogueError) as error:
        raise CatalogueError(
            f"Could not retrieve document extracted pages: {error}"
        ) from error


def update_document(document_id: int, **changes: object) -> DocumentRecord | None:
    """Update an allow-listed document field in PostgreSQL."""
    try:
        from document_agent.db.postgres_catalogue import update_document as update_record

        return update_record(document_id, **changes)
    except (DatabaseConfigurationError, PostgresCatalogueError, ValueError) as error:
        if isinstance(error, CatalogueError):
            raise
        raise CatalogueError(f"Could not update document: {error}") from error


def delete_document(document_id: int) -> bool:
    """Delete one PostgreSQL document and its related versions."""
    try:
        from document_agent.db.postgres_catalogue import delete_document as delete_record

        return delete_record(document_id)
    except (DatabaseConfigurationError, PostgresCatalogueError) as error:
        raise CatalogueError(f"Could not delete document: {error}") from error


def create_collection(name: str, description: str | None = None) -> dict[str, object]:
    """Create a PostgreSQL collection."""
    try:
        from document_agent.db.postgres_catalogue import create_collection as create_record

        return create_record(name, description)
    except (DatabaseConfigurationError, PostgresCatalogueError) as error:
        raise CatalogueError(f"Could not create collection: {error}") from error


def add_version(
    document_id: int,
    *,
    file_size: int,
    sha256: str | None,
    page_count: int | None,
    storage_path: str | None,
) -> dict[str, object]:
    """Append a PostgreSQL document version."""
    try:
        from document_agent.db.postgres_catalogue import add_version as add_record_version

        return add_record_version(
            document_id,
            file_size=file_size,
            sha256=sha256,
            page_count=page_count,
            storage_path=storage_path,
        )
    except (DatabaseConfigurationError, PostgresCatalogueError) as error:
        raise CatalogueError(f"Could not add document version: {error}") from error


def list_versions(
    document_id: int,
    *,
    session: Session | None = None,
) -> list[dict[str, object]]:
    """List a document's PostgreSQL versions."""
    try:
        from document_agent.db.postgres_catalogue import list_versions as read_versions

        return read_versions(document_id, session=session)
    except (DatabaseConfigurationError, PostgresCatalogueError) as error:
        raise CatalogueError(f"Could not list document versions: {error}") from error


def storage_path_is_referenced(
    storage_path: str,
    *,
    catalogue_path: Path | None = None,
) -> bool:
    """Check whether a managed file is referenced by a document or version."""
    if _uses_legacy_json(catalogue_path):
        return any(
            record.get("storage_path") == storage_path
            for record in load_json_documents(catalogue_path)
        )
    try:
        from document_agent.db.postgres_catalogue import (
            storage_path_is_referenced as check_reference,
        )

        return check_reference(storage_path)
    except (DatabaseConfigurationError, PostgresCatalogueError) as error:
        raise CatalogueError(
            f"Could not check managed-file references: {error}"
        ) from error


def count_documents_by_collection() -> list[dict[str, object]]:
    """Return collection document counts from PostgreSQL."""
    try:
        from document_agent.db.postgres_catalogue import (
            count_documents_by_collection as read_counts,
        )

        return read_counts()
    except (DatabaseConfigurationError, PostgresCatalogueError) as error:
        raise CatalogueError(
            f"Could not count documents by collection: {error}"
        ) from error
