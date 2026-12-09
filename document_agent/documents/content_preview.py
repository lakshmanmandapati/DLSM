"""Bounded previews for files in application-managed storage."""

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from document_agent.documents.file_storage import STORAGE_DIR, StorageError, resolve_import_path
from document_agent.documents.readers import (
    NoExtractableTextError,
    ReaderError,
    UnsupportedFileTypeError,
    reader_for_path,
)


MAX_PREVIEW_CHARS = 1000


@dataclass(frozen=True)
class ContentPreview:
    content: str | None
    message: str | None = None
    truncated: bool = False


def read_document_preview(
    document: Mapping[str, object],
    *,
    storage_dir: Path = STORAGE_DIR,
    max_chars: int = MAX_PREVIEW_CHARS,
) -> ContentPreview:
    """Read a bounded preview without exposing managed filesystem paths."""
    if max_chars < 1:
        raise ValueError("max_chars must be greater than zero.")

    storage_path = document.get("storage_path")
    if not isinstance(storage_path, str) or not storage_path:
        return ContentPreview(None, "No managed file is available for preview.")

    try:
        path = resolve_import_path(Path(storage_path), storage_dir)
        result = reader_for_path(path, storage_dir).read()
    except NoExtractableTextError:
        return ContentPreview(
            None,
            "No selectable text is available; OCR may be required.",
        )
    except UnsupportedFileTypeError:
        return ContentPreview(None, "This file type cannot be previewed.")
    except (OSError, StorageError, ReaderError):
        return ContentPreview(None, "The managed file is missing or unreadable.")

    if not result.content.strip():
        return ContentPreview(None, "The managed file contains no previewable text.")

    return ContentPreview(
        result.content[:max_chars],
        truncated=len(result.content) > max_chars,
    )
