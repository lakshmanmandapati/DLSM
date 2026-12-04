"""Extract supported documents into page-oriented text results."""

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pypdfium2 as pdfium
import pytesseract
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from document_agent.file_storage import IMPORT_DIR, StorageError, resolve_import_path
from document_agent.readers import (
    ReaderError,
    UnsupportedFileTypeError,
    reader_for_path,
)


PageExtractionStatus = Literal["extracted", "ocr_extracted", "unreadable"]
MAX_ERROR_DESCRIPTION_LENGTH = 500
OCR_TIMEOUT_SECONDS = 30
MIN_COMPLETE_TEXT_CHARACTERS = 100
MIN_COMPLETE_TEXT_WORDS = 12
TESSERACT_MISSING_MESSAGE = (
    "Tesseract was not found. Install it with `brew install tesseract` on macOS "
    "and ensure the `tesseract` executable is on PATH."
)


class PageExtractionError(ValueError):
    """Raised when a document cannot be opened for page extraction."""


@dataclass(frozen=True)
class PageExtractionResult:
    page_number: int
    extracted_text: str | None
    status: PageExtractionStatus
    error_description: str | None = None

    def __post_init__(self) -> None:
        if self.page_number < 1:
            raise ValueError("Page numbers must start at 1.")
        if self.error_description is not None:
            object.__setattr__(
                self,
                "error_description",
                self.error_description[:MAX_ERROR_DESCRIPTION_LENGTH],
            )


def _has_usable_text(value: str | None) -> bool:
    return value is not None and bool(value.strip())


def _text_completeness(value: str | None) -> tuple[int, int]:
    if not value:
        return 0, 0

    words = [word for word in value.split() if any(char.isalnum() for char in word)]
    meaningful_characters = sum(
        char.isalnum() for word in words for char in word
    )
    return meaningful_characters, len(words)


def _has_complete_text(value: str | None) -> bool:
    meaningful_characters, meaningful_words = _text_completeness(value)
    return (
        meaningful_characters >= MIN_COMPLETE_TEXT_CHARACTERS
        and meaningful_words >= MIN_COMPLETE_TEXT_WORDS
    )


def _error_description(stage: str, error: BaseException) -> str:
    return f"{stage} failed ({type(error).__name__})."[
        :MAX_ERROR_DESCRIPTION_LENGTH
    ]


def _unreadable_page(
    page_number: int,
    error_description: str,
) -> PageExtractionResult:
    return PageExtractionResult(
        page_number=page_number,
        extracted_text=None,
        status="unreadable",
        error_description=error_description,
    )


def _ocr_page(
    renderer: pdfium.PdfDocument,
    page_index: int,
    *,
    language: str,
    timeout: int,
) -> tuple[str | None, str | None]:
    try:
        with ExitStack() as resources:
            page = renderer[page_index]
            resources.callback(page.close)
            bitmap = page.render(scale=2)
            resources.callback(bitmap.close)
            image = bitmap.to_pil()
            resources.callback(image.close)

            try:
                return (
                    pytesseract.image_to_string(
                        image,
                        lang=language,
                        timeout=timeout,
                    ),
                    None,
                )
            except pytesseract.TesseractNotFoundError:
                return None, TESSERACT_MISSING_MESSAGE
            except pytesseract.TesseractError as error:
                return None, _error_description("Tesseract OCR", error)
            except RuntimeError as error:
                if "timeout" in str(error).casefold():
                    return None, f"OCR timed out after {timeout} seconds."
                return None, _error_description("OCR", error)
            except (OSError, ValueError) as error:
                return None, _error_description("OCR", error)
    except (pdfium.PdfiumError, OSError, ValueError, IndexError) as error:
        return None, _error_description("PDF page rendering", error)


def _extract_pdf_pages(
    path: Path,
    *,
    language: str,
    timeout: int,
) -> list[PageExtractionResult]:
    try:
        pdf = PdfReader(path)
        page_count = len(pdf.pages)
    except (OSError, PdfReadError, ValueError, KeyError, TypeError) as error:
        raise PageExtractionError(_error_description("PDF reading", error)) from error
    if page_count == 0:
        raise PageExtractionError("PDF contains no pages.")

    results: list[PageExtractionResult] = []
    renderer = None
    renderer_error: str | None = None
    try:
        for page_index in range(page_count):
            page_number = page_index + 1
            page_error: str | None = None
            try:
                selectable_text = pdf.pages[page_index].extract_text()
            except (PdfReadError, ValueError, KeyError, IndexError, TypeError) as error:
                selectable_text = None
                page_error = _error_description("Selectable-text extraction", error)

            if _has_complete_text(selectable_text):
                results.append(
                    PageExtractionResult(
                        page_number=page_number,
                        extracted_text=selectable_text,
                        status="extracted",
                    )
                )
                continue

            if renderer is None and renderer_error is None:
                try:
                    renderer = pdfium.PdfDocument(str(path))
                except (pdfium.PdfiumError, OSError, ValueError) as error:
                    renderer_error = _error_description("Opening PDF renderer", error)

            if renderer_error is not None:
                ocr_text, ocr_error = None, renderer_error
            else:
                ocr_text, ocr_error = _ocr_page(
                    renderer,
                    page_index,
                    language=language,
                    timeout=timeout,
                )

            if _has_usable_text(ocr_text) and (
                not _has_usable_text(selectable_text)
                or _text_completeness(ocr_text) > _text_completeness(selectable_text)
            ):
                results.append(
                    PageExtractionResult(
                        page_number=page_number,
                        extracted_text=ocr_text,
                        status="ocr_extracted",
                    )
                )
            elif _has_usable_text(selectable_text):
                results.append(
                    PageExtractionResult(
                        page_number=page_number,
                        extracted_text=selectable_text,
                        status="extracted",
                    )
                )
            else:
                errors = [error for error in (page_error, ocr_error) if error]
                if not errors:
                    errors.append("OCR completed but returned no usable text.")
                results.append(
                    _unreadable_page(page_number, " ".join(errors))
                )
    finally:
        if renderer is not None:
            renderer.close()

    return results


def extract_document_pages(
    path: Path,
    *,
    import_dir: Path = IMPORT_DIR,
    language: str = "eng",
    timeout: int = OCR_TIMEOUT_SECONDS,
) -> list[PageExtractionResult]:
    """Read a supported document and return page-numbered extraction results.

    The ``import_dir`` argument is the allowed root for the input path. Callers
    processing managed files can pass the managed storage directory as this root.
    """
    try:
        checked_path = resolve_import_path(path, import_dir)
    except (OSError, StorageError, ValueError) as error:
        raise PageExtractionError(
            _error_description("Input file validation", error)
        ) from error

    try:
        reader = reader_for_path(checked_path, import_dir)
    except UnsupportedFileTypeError as error:
        raise PageExtractionError(str(error)) from error

    if checked_path.suffix.lower() == ".pdf":
        return _extract_pdf_pages(
            checked_path,
            language=language,
            timeout=timeout,
        )

    try:
        content = reader.read().content
    except ReaderError as error:
        raise PageExtractionError(str(error)) from error

    if _has_usable_text(content):
        return [
            PageExtractionResult(
                page_number=1,
                extracted_text=content,
                status="extracted",
            )
        ]
    return [_unreadable_page(1, "Document contains no usable text.")]
