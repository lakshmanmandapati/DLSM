"""Extract supported documents into page-oriented text results."""

import logging
import time
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import pypdfium2 as pdfium
import pytesseract
from PIL import Image
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from document_agent.documents.file_storage import IMPORT_DIR, StorageError, resolve_import_path
from document_agent.ocr_engine import (
    IntelligentOCREngine,
    OCRConfig,
    OCREngineError,
    PageAnalyzer,
    PageAnalysisResult,
)
from document_agent.documents.readers import (
    ReaderError,
    UnsupportedFileTypeError,
    reader_for_path,
)
from document_agent.processing.pdf_classifier import (
    PDFExtractionMethod,
    PDFPageClassification,
    PDFPageClassifier,
    PDFPageSignals,
)


PageExtractionStatus = Literal["extracted", "ocr_extracted", "unreadable"]
MAX_ERROR_DESCRIPTION_LENGTH = 500
OCR_TIMEOUT_SECONDS = 30
TESSERACT_MISSING_MESSAGE = (
    "Tesseract was not found. Install it with `brew install tesseract` on macOS "
    "and ensure the `tesseract` executable is on PATH."
)
logger = logging.getLogger(__name__)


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


def _render_page(
    renderer: pdfium.PdfDocument,
    page_index: int,
    resources: ExitStack,
) -> tuple[pdfium.PdfPage, Image.Image]:
    page = renderer[page_index]
    resources.callback(page.close)
    bitmap = page.render(scale=2)
    resources.callback(bitmap.close)
    image = bitmap.to_pil()
    resources.callback(image.close)
    return page, image


def _ocr_image(
    image: Image.Image,
    *,
    language: str,
    timeout: int,
    intelligent_ocr_engine: IntelligentOCREngine | None,
) -> tuple[str | None, str | None]:
    if intelligent_ocr_engine is not None:
        try:
            result = intelligent_ocr_engine.process(image)
        except (OCREngineError, OSError, ValueError) as error:
            return None, _error_description("Intelligent OCR", error)
        return result.recognition.text, None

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


def _page_image_count(page: object) -> int | None:
    try:
        return len(page.images)
    except (PdfReadError, ValueError, KeyError, TypeError, AttributeError) as error:
        logger.warning(
            "Could not inspect PDF image objects (%s).",
            type(error).__name__,
        )
        return None


def _page_image_metadata(page: pdfium.PdfPage) -> tuple[int, float]:
    image_objects = list(
        page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE])
    )
    width = page.get_width()
    height = page.get_height()
    if width <= 0 or height <= 0:
        return len(image_objects), 0.0
    page_area = width * height
    image_area = 0.0
    for image in image_objects:
        left, bottom, right, top = image.get_bounds()
        clipped_width = max(0.0, min(right, width) - max(left, 0.0))
        clipped_height = max(0.0, min(top, height) - max(bottom, 0.0))
        image_area += clipped_width * clipped_height
    return len(image_objects), min(1.0, image_area / page_area)


def _native_text_block_count(
    page: pdfium.PdfPage,
    resources: ExitStack,
) -> int | None:
    text_page = page.get_textpage()
    resources.callback(text_page.close)
    return text_page.count_rects()


def _image_text_is_uncovered(
    *,
    image_count: int | None,
    native_text_block_count: int | None,
    analysis: PageAnalysisResult | None,
) -> bool | None:
    if not image_count:
        return False if image_count == 0 else None
    if analysis is None:
        return None
    if analysis.is_blank and (
        analysis.luminance_stddev > 0 or analysis.foreground_density > 0
    ):
        return None
    native_blocks = native_text_block_count or 0
    return (
        analysis.estimated_line_count >= 2
        and analysis.estimated_line_count > native_blocks
        and analysis.foreground_density <= 0.2
    )


def _extract_pdf_pages(
    path: Path,
    *,
    language: str,
    timeout: int,
    intelligent_ocr_enabled: bool = False,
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
    intelligent_ocr_engine: IntelligentOCREngine | None = None
    intelligent_ocr_configuration_error: str | None = None
    page_analyzer: PageAnalyzer | None = None
    page_analyzer_configuration_error: str | None = None
    classifier = PDFPageClassifier()
    extraction_started = time.perf_counter()
    native_page_count = 0
    ocr_page_count = 0
    skipped_page_count = 0
    unreadable_page_count = 0
    ocr_fallback_page_count = 0
    ocr_failure_count = 0
    try:
        for page_index in range(page_count):
            page_number = page_index + 1
            page_error: str | None = None
            try:
                pdf_page = pdf.pages[page_index]
                selectable_text = pdf_page.extract_text()
            except (
                PdfReadError,
                ValueError,
                KeyError,
                IndexError,
                TypeError,
            ) as error:
                pdf_page = None
                selectable_text = None
                page_error = _error_description("Selectable-text extraction", error)

            image_count = (
                _page_image_count(pdf_page) if pdf_page is not None else None
            )
            try:
                page_rotation = (
                    int(pdf_page.get("/Rotate", 0) or 0)
                    if pdf_page is not None
                    else None
                )
            except (TypeError, ValueError):
                page_rotation = None
            signals = PDFPageSignals(
                native_text=selectable_text,
                native_extraction_failed=page_error is not None,
                page_rotation=page_rotation,
                image_count=image_count,
            )
            classification: PDFPageClassification
            ocr_text: str | None = None
            ocr_error: str | None = None
            rendering_error: str | None = None

            needs_page_analysis = (
                not signals.native_text_is_credible or image_count != 0
            )
            if not needs_page_analysis:
                classification = classifier.classify(signals)
            else:
                if renderer is None and renderer_error is None:
                    try:
                        renderer = pdfium.PdfDocument(str(path))
                    except (pdfium.PdfiumError, OSError, ValueError) as error:
                        renderer_error = _error_description(
                            "Opening PDF renderer",
                            error,
                        )

                if renderer_error is not None:
                    rendering_error = renderer_error
                    signals = replace(
                        signals,
                        image_text_uncovered=(image_count != 0),
                        render_failed=True,
                    )
                    classification = classifier.classify(signals)
                else:
                    with ExitStack() as resources:
                        try:
                            rendered_page, image = _render_page(
                                renderer,
                                page_index,
                                resources,
                            )
                        except (
                            pdfium.PdfiumError,
                            OSError,
                            ValueError,
                            IndexError,
                        ) as error:
                            rendering_error = _error_description(
                                "PDF page rendering",
                                error,
                            )
                            signals = replace(
                                signals,
                                image_text_uncovered=(image_count != 0),
                                render_failed=True,
                            )
                            classification = classifier.classify(signals)
                        else:
                            native_block_count: int | None = None
                            try:
                                pdfium_image_count, image_coverage = (
                                    _page_image_metadata(rendered_page)
                                )
                                if image_count is None:
                                    image_count = pdfium_image_count
                                else:
                                    image_count = max(image_count, pdfium_image_count)
                            except (
                                pdfium.PdfiumError,
                                OSError,
                                ValueError,
                                TypeError,
                            ) as error:
                                image_coverage = None
                                logger.warning(
                                    "Could not inspect image geometry for PDF page "
                                    "%d (%s).",
                                    page_number,
                                    type(error).__name__,
                                )
                            try:
                                native_block_count = _native_text_block_count(
                                    rendered_page,
                                    resources,
                                )
                            except (
                                pdfium.PdfiumError,
                                OSError,
                                ValueError,
                                TypeError,
                            ) as error:
                                logger.warning(
                                    "Could not inspect native text geometry for PDF "
                                    "page %d (%s).",
                                    page_number,
                                    type(error).__name__,
                                )

                            analysis: PageAnalysisResult | None = None
                            if (
                                page_analyzer is None
                                and page_analyzer_configuration_error is None
                            ):
                                try:
                                    page_analyzer = PageAnalyzer(
                                        OCRConfig.from_profile("standard")
                                    )
                                except (TypeError, ValueError) as error:
                                    page_analyzer_configuration_error = (
                                        _error_description(
                                            "Page analysis configuration",
                                            error,
                                        )
                                    )
                            if page_analyzer is not None:
                                try:
                                    analysis = page_analyzer.analyze(image)
                                except (OSError, ValueError) as error:
                                    logger.warning(
                                        "Page analysis failed for PDF page %d (%s).",
                                        page_number,
                                        type(error).__name__,
                                    )
                            elif page_analyzer_configuration_error is not None:
                                logger.warning(
                                    "Page analysis unavailable for PDF page %d (%s).",
                                    page_number,
                                    page_analyzer_configuration_error,
                                )

                            signals = replace(
                                signals,
                                image_count=image_count,
                                image_coverage=image_coverage,
                                native_text_block_count=native_block_count,
                                image_text_uncovered=_image_text_is_uncovered(
                                    image_count=image_count,
                                    native_text_block_count=native_block_count,
                                    analysis=analysis,
                                ),
                                visual_analysis=analysis,
                            )
                            classification = classifier.classify(signals)
                            if (
                                classification.method
                                is PDFExtractionMethod.INTELLIGENT_OCR
                            ):
                                if (
                                    intelligent_ocr_enabled
                                    and intelligent_ocr_engine is None
                                    and intelligent_ocr_configuration_error is None
                                ):
                                    try:
                                        intelligent_ocr_engine = IntelligentOCREngine(
                                            OCRConfig.from_profile(
                                                "standard",
                                                language=language,
                                                timeout_seconds=timeout,
                                            )
                                        )
                                    except (TypeError, ValueError) as error:
                                        intelligent_ocr_configuration_error = (
                                            _error_description(
                                                "Intelligent OCR configuration",
                                                error,
                                            )
                                        )

                                if intelligent_ocr_configuration_error is not None:
                                    ocr_error = intelligent_ocr_configuration_error
                                else:
                                    ocr_text, ocr_error = _ocr_image(
                                        image,
                                        language=language,
                                        timeout=timeout,
                                        intelligent_ocr_engine=(
                                            intelligent_ocr_engine
                                        ),
                                    )

            logger.debug(
                "PDF page %d classified as %s; selected method=%s (%s).",
                page_number,
                classification.kind.value,
                classification.method.value,
                ", ".join(classification.reason_codes),
            )
            if classification.method is PDFExtractionMethod.NATIVE:
                if not _has_usable_text(selectable_text):
                    unreadable_page_count += 1
                    results.append(
                        _unreadable_page(
                            page_number,
                            "Classifier selected native extraction without usable "
                            "native text.",
                        )
                    )
                    continue
                native_page_count += 1
                results.append(
                    PageExtractionResult(
                        page_number=page_number,
                        extracted_text=selectable_text,
                        status="extracted",
                    )
                )
                continue

            if classification.method is PDFExtractionMethod.SKIP:
                skipped_page_count += 1
                results.append(
                    PageExtractionResult(
                        page_number=page_number,
                        extracted_text=None,
                        status="extracted",
                    )
                )
                continue

            if classification.method is PDFExtractionMethod.FAILURE:
                unreadable_page_count += 1
                errors = [
                    error
                    for error in (page_error, rendering_error or renderer_error)
                    if error
                ]
                if not errors:
                    errors.append(
                        "PDF page could not be processed: "
                        + ", ".join(classification.reason_codes)
                        + "."
                    )
                results.append(_unreadable_page(page_number, " ".join(errors)))
                continue

            ocr_fallback_page_count += 1
            if ocr_error is not None:
                ocr_failure_count += 1
                logger.warning(
                    "OCR failed for PDF page %d (%s).",
                    page_number,
                    ocr_error,
                )
            elif not _has_usable_text(ocr_text):
                ocr_failure_count += 1
                logger.warning(
                    "OCR returned no usable text for PDF page %d.",
                    page_number,
                )

            if _has_usable_text(ocr_text) and ocr_error is None:
                ocr_page_count += 1
                logger.debug(
                    "PDF page %d extracted using %s OCR.",
                    page_number,
                    "intelligent" if intelligent_ocr_engine is not None else "legacy",
                )
                results.append(
                    PageExtractionResult(
                        page_number=page_number,
                        extracted_text=ocr_text,
                        status="ocr_extracted",
                    )
                )
            else:
                unreadable_page_count += 1
                errors = [error for error in (page_error, ocr_error) if error]
                if rendering_error is not None:
                    errors.append(rendering_error)
                if not errors:
                    errors.append("OCR completed but returned no usable text.")
                results.append(_unreadable_page(page_number, " ".join(errors)))
    finally:
        if renderer is not None:
            renderer.close()

    logger.info(
        "PDF extraction completed: pages=%d native=%d OCR=%d unreadable=%d "
        "blank_skipped=%d OCR_fallback_pages=%d OCR_failures=%d OCR_mode=%s "
        "duration=%.3fs.",
        len(results),
        native_page_count,
        ocr_page_count,
        unreadable_page_count,
        skipped_page_count,
        ocr_fallback_page_count,
        ocr_failure_count,
        "intelligent" if intelligent_ocr_enabled else "legacy",
        time.perf_counter() - extraction_started,
    )
    return results


def extract_document_pages(
    path: Path,
    *,
    import_dir: Path = IMPORT_DIR,
    language: str = "eng",
    timeout: int = OCR_TIMEOUT_SECONDS,
    intelligent_ocr_enabled: bool = False,
) -> list[PageExtractionResult]:
    """Read a supported document and return page-numbered extraction results.

    The ``import_dir`` argument is the allowed root for the input path. Callers
    processing managed files can pass the managed storage directory as this root.
    ``intelligent_ocr_enabled`` opts PDFs into the intelligent OCR engine; when
    false, the existing Tesseract fallback remains unchanged.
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
            intelligent_ocr_enabled=intelligent_ocr_enabled,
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
