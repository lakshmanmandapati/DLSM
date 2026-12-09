"""UTF-8, CSV, and selectable-text PDF readers for imported documents."""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from document_agent.documents.file_storage import IMPORT_DIR, resolve_import_path


class ReaderError(ValueError):
    """Raised when a supported file cannot be read."""


class UnsupportedFileTypeError(ReaderError):
    """Raised when an import uses an unsupported format."""


class NoExtractableTextError(ReaderError):
    """Raised when a PDF has no selectable text and needs OCR."""


@dataclass(frozen=True)
class ReadResult:
    content: str
    page_count: int | None = None


class DocumentReader:
    def __init__(self, path: Path, import_dir: Path = IMPORT_DIR) -> None:
        self.path = path
        self.import_dir = import_dir
        self.last_read_finished = False

    def read(self) -> ReadResult:
        raise NotImplementedError

    def _checked_path(self) -> Path:
        try:
            return resolve_import_path(self.path, self.import_dir)
        except (OSError, ValueError) as error:
            raise ReaderError(f"Cannot access input file: {error}") from error


class TextReader(DocumentReader):
    """Read plain text or Markdown as UTF-8."""

    def read(self) -> ReadResult:
        path = self._checked_path()
        try:
            with path.open("r", encoding="utf-8") as document_file:
                content = document_file.read()
        except (OSError, UnicodeError) as error:
            raise ReaderError(f"Could not read text file {path.name}.") from error
        else:
            return ReadResult(content)
        finally:
            self.last_read_finished = True


class MarkdownReader(TextReader):
    """Read Markdown text as UTF-8."""


class CSVReader(DocumentReader):
    """Yield rows lazily; exhausting or closing the generator closes the file."""

    def iter_rows(self) -> Iterator[list[str]]:
        path = self._checked_path()
        try:
            with path.open("r", encoding="utf-8", newline="") as document_file:
                yield from csv.reader(document_file, strict=True)
        except (OSError, UnicodeError, csv.Error) as error:
            raise ReaderError(f"Could not read CSV file {path.name}.") from error

    def read(self) -> ReadResult:
        rows = list(self.iter_rows())
        content = "\n".join(", ".join(row) for row in rows)
        return ReadResult(content)


class PDFReader(DocumentReader):
    """Extract selectable PDF text while retaining nonblank pages."""

    def read(self) -> ReadResult:
        return self._read(allow_no_text=False)

    def read_for_import(self) -> ReadResult:
        """Validate a PDF for queuing even when its pages require OCR."""
        return self._read(allow_no_text=True)

    def _read(self, *, allow_no_text: bool) -> ReadResult:
        path = self._checked_path()
        try:
            pdf = PdfReader(path)
            page_text = [page.extract_text() or "" for page in pdf.pages]
        except (OSError, ValueError, PdfReadError) as error:
            raise ReaderError(f"Could not read PDF file {path.name}.") from error

        content = "\n".join(text for text in page_text if text.strip())
        if not content and not allow_no_text:
            raise NoExtractableTextError(
                f"No selectable text found in {path.name}; OCR may be required."
            )
        return ReadResult(content, page_count=len(page_text))


def reader_for_path(path: Path, import_dir: Path = IMPORT_DIR) -> DocumentReader:
    """Choose a reader by extension and explicitly reject image formats."""
    extension = path.suffix.lower()
    reader_types: dict[str, type[DocumentReader]] = {
        ".txt": TextReader,
        ".md": MarkdownReader,
        ".csv": CSVReader,
        ".pdf": PDFReader,
    }
    image_extensions = {
        ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tif", ".tiff"
    }
    if extension in image_extensions:
        raise UnsupportedFileTypeError("Image files are not supported.")
    try:
        reader_type = reader_types[extension]
    except KeyError as error:
        raise UnsupportedFileTypeError(
            f"Unsupported file type: {extension or '(no extension)'}."
        ) from error
    return reader_type(path, import_dir)
