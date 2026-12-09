"""Safe importing of user documents into app-managed storage."""

import hashlib
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfileobj
from typing import BinaryIO, Iterable, Literal
from uuid import uuid4

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from document_agent.documents.catalogue import (
    CatalogueError,
    DocumentRecord,
    add_imported_record,
    list_documents,
    storage_path_is_referenced,
)
from document_agent.db.database import session_scope
from document_agent.documents.file_storage import (
    IMPORT_DIR,
    STORAGE_DIR,
    StorageError,
    copy_into_storage,
    ensure_directory,
    resolve_import_path,
)
from document_agent.documents.readers import (
    NoExtractableTextError,
    PDFReader,
    ReadResult,
    ReaderError,
    reader_for_path,
)


class DocumentImportError(ValueError):
    """Raised when an import cannot be safely completed."""


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ImportOutcome:
    status: Literal["imported", "skipped", "failed"]
    name: str
    message: str
    document: DocumentRecord | None = None
    reason: Literal["duplicate", "no_extractable_text"] | None = None


def _content_hash(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as source_file:
            for chunk in iter(lambda: source_file.read(64 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        raise DocumentImportError(f"Could not read {path.name} for hashing.") from error
    return digest.hexdigest()


def _read_document(path: Path, import_dir: Path) -> ReadResult:
    reader = reader_for_path(path, import_dir)
    try:
        if isinstance(reader, PDFReader):
            return reader.read_for_import()
        return reader.read()
    except NoExtractableTextError:
        raise
    except ReaderError as error:
        raise DocumentImportError(str(error)) from error


def _remove_unreferenced_copy(
    stored_file: Path,
    *,
    catalogue_path: Path | None,
) -> None:
    try:
        if storage_path_is_referenced(
            stored_file.name,
            catalogue_path=catalogue_path,
        ):
            return
        stored_file.unlink(missing_ok=True)
    except (CatalogueError, OSError, StorageError):
        logger.warning(
            "Preserving a copied file because its catalogue references "
            "could not be checked."
        )


def _has_duplicate_content(
    content_hash: str,
    *,
    catalogue_path: Path | None,
    session: Session | None,
    owner_id: int | None,
) -> bool:
    return any(
        document.get("sha256") == content_hash
        for document in list_documents(
            catalogue_path=catalogue_path,
            session=session,
            owner_id=owner_id,
        )
        if document.get("sha256")
    )


def _lock_owner_content(
    session: Session,
    *,
    owner_id: int,
    content_hash: str,
) -> None:
    try:
        session.execute(
            text(
                "SELECT pg_advisory_xact_lock("
                ":owner_id, hashtext(:content_hash))"
            ),
            {"owner_id": owner_id, "content_hash": content_hash},
        )
    except SQLAlchemyError as error:
        session.rollback()
        raise CatalogueError(
            "Could not safely check owner-scoped duplicate content."
        ) from error


def _persist_validated_document(
    source: Path,
    read_result: ReadResult,
    content_hash: str,
    *,
    storage_dir: Path,
    catalogue_path: Path | None,
    session: Session | None,
    owner_id: int | None,
) -> ImportOutcome:
    owner_scoped_import = owner_id is not None and catalogue_path is None
    if owner_scoped_import:
        assert owner_id is not None
        if session is None:
            with session_scope() as active_session:
                return _persist_validated_document(
                    source,
                    read_result,
                    content_hash,
                    storage_dir=storage_dir,
                    catalogue_path=catalogue_path,
                    session=active_session,
                    owner_id=owner_id,
                )
        _lock_owner_content(
            session,
            owner_id=owner_id,
            content_hash=content_hash,
        )
        try:
            is_duplicate = _has_duplicate_content(
                content_hash,
                catalogue_path=catalogue_path,
                session=session,
                owner_id=owner_id,
            )
            session.commit()
        except SQLAlchemyError as error:
            session.rollback()
            raise CatalogueError(
                "Could not safely check owner-scoped duplicate content."
            ) from error
    else:
        is_duplicate = _has_duplicate_content(
            content_hash,
            catalogue_path=catalogue_path,
            session=session,
            owner_id=owner_id,
        )
        if catalogue_path is None and session is not None:
            session.commit()

    if is_duplicate:
        return ImportOutcome(
            "skipped",
            source.name,
            "Identical content is already in the catalogue.",
            reason="duplicate",
        )

    extension = source.suffix.lower()
    owner_prefix = f"user-{owner_id}-" if owner_id is not None else ""
    unique_suffix = f"-{uuid4().hex}" if owner_scoped_import else ""
    stored_name = f"{owner_prefix}{content_hash}{unique_suffix}{extension}"
    try:
        stored_file = copy_into_storage(source, stored_name, storage_dir)
    except (OSError, StorageError) as error:
        raise DocumentImportError(
            f"Could not copy {source.name} into managed storage."
        ) from error

    persistence_succeeded = False
    try:
        if owner_scoped_import:
            assert owner_id is not None
            _lock_owner_content(
                session,
                owner_id=owner_id,
                content_hash=content_hash,
            )
            try:
                is_duplicate = _has_duplicate_content(
                    content_hash,
                    catalogue_path=catalogue_path,
                    session=session,
                    owner_id=owner_id,
                )
                if is_duplicate:
                    session.commit()
                    return ImportOutcome(
                        "skipped",
                        source.name,
                        "Identical content is already in the catalogue.",
                        reason="duplicate",
                    )
            except SQLAlchemyError as error:
                session.rollback()
                raise CatalogueError(
                    "Could not safely check owner-scoped duplicate content."
                ) from error

        try:
            document = add_imported_record(
                source.name,
                extension[1:].upper(),
                file_size=source.stat().st_size,
                sha256=content_hash,
                page_count=read_result.page_count,
                storage_path=stored_file.name,
                catalogue_path=catalogue_path,
                session=session,
                owner_id=owner_id,
            )
        except OSError as error:
            raise DocumentImportError(
                f"Could not save catalogue record: {error}"
            ) from error
        persistence_succeeded = True
    finally:
        if not persistence_succeeded:
            _remove_unreferenced_copy(
                stored_file,
                catalogue_path=catalogue_path,
            )

    display_number = document.get("owner_document_number")
    imported_message = (
        f"Imported as Document No. {display_number}."
        if display_number is not None
        else f"Imported as document ID {document['id']}."
    )
    return ImportOutcome(
        "imported",
        source.name,
        imported_message,
        document,
    )


def import_file(
    source_path: Path,
    *,
    import_dir: Path = IMPORT_DIR,
    storage_dir: Path = STORAGE_DIR,
    catalogue_path: Path | None = None,
    session: Session | None = None,
    owner_id: int | None = None,
) -> ImportOutcome:
    """Validate, read, deduplicate, copy, and catalogue one input file."""
    try:
        source = resolve_import_path(source_path, import_dir)
        read_result = _read_document(source, import_dir)
    except NoExtractableTextError as error:
        return ImportOutcome(
            "skipped",
            source_path.name,
            str(error),
            reason="no_extractable_text",
        )
    except (OSError, StorageError, ReaderError, DocumentImportError) as error:
        raise DocumentImportError(
            f"Could not import {source_path.name}: {error}"
        ) from error

    content_hash = _content_hash(source)
    return _persist_validated_document(
        source,
        read_result,
        content_hash,
        storage_dir=storage_dir,
        catalogue_path=catalogue_path,
        session=session,
        owner_id=owner_id,
    )


def import_files(
    source_paths: Iterable[Path],
    *,
    import_dir: Path = IMPORT_DIR,
    storage_dir: Path = STORAGE_DIR,
    catalogue_path: Path | None = None,
    owner_id: int | None = None,
) -> list[ImportOutcome]:
    """Import a batch independently so one failed file does not stop the rest."""
    outcomes = []
    for source_path in source_paths:
        try:
            outcomes.append(
                import_file(
                    source_path,
                    import_dir=import_dir,
                    storage_dir=storage_dir,
                    catalogue_path=catalogue_path,
                    owner_id=owner_id,
                )
            )
        except (DocumentImportError, CatalogueError, StorageError) as error:
            outcomes.append(
                ImportOutcome("failed", source_path.name, str(error))
            )
    return outcomes


def import_uploaded_file(
    filename: str,
    content: bytes | BinaryIO,
    *,
    import_dir: Path = IMPORT_DIR,
    storage_dir: Path = STORAGE_DIR,
    catalogue_path: Path | None = None,
    session: Session | None = None,
    owner_id: int | None = None,
) -> ImportOutcome:
    """Stage an upload temporarily, then use the same validated import path."""
    safe_name = Path(filename.replace("\\", "/")).name
    if safe_name in {"", ".", ".."}:
        raise DocumentImportError("Uploaded file must have a valid filename.")
    try:
        root = ensure_directory(import_dir)
        with tempfile.TemporaryDirectory(prefix="upload-", dir=root) as temp_dir:
            staged_file = Path(temp_dir) / safe_name
            with staged_file.open("wb") as staged_stream:
                if isinstance(content, bytes):
                    staged_stream.write(content)
                else:
                    copyfileobj(content, staged_stream)
            return import_file(
                staged_file,
                import_dir=root,
                storage_dir=storage_dir,
                catalogue_path=catalogue_path,
                session=session,
                owner_id=owner_id,
            )
    except (OSError, StorageError) as error:
        raise DocumentImportError(
            f"Could not stage uploaded file {safe_name}."
        ) from error
