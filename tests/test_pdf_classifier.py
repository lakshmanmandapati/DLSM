import pytest
from PIL import Image, ImageDraw

from document_agent.ocr.analysis import PageAnalyzer
from document_agent.ocr.config import OCRConfig, PageLayout, TesseractPSM
from document_agent.ocr.models import PageAnalysisResult
from document_agent.processing.pdf_classifier import (
    PDFExtractionMethod,
    PDFPageCertainty,
    PDFPageClassification,
    PDFPageClassifier,
    PDFPageKind,
    PDFPageSignals,
)


def _analysis(
    *,
    is_blank: bool,
    luminance_stddev: float,
    foreground_density: float,
    line_count: int = 0,
) -> PageAnalysisResult:
    return PageAnalysisResult(
        image_width=600,
        image_height=800,
        image_dpi=(144.0, 144.0),
        mean_luminance=255.0,
        luminance_stddev=luminance_stddev,
        percentile_05_luminance=255.0,
        percentile_95_luminance=255.0,
        contrast=0.0,
        foreground_density=foreground_density,
        isolated_pixel_ratio=0.0,
        estimated_line_count=line_count,
        estimated_region_count=1 if line_count else 0,
        layout=PageLayout.BLANK if is_blank else PageLayout.SINGLE_COLUMN,
        layout_confidence=0.9,
        recommended_psm=TesseractPSM.AUTO,
        is_blank=is_blank,
    )


def _classify(signals: PDFPageSignals) -> PDFPageClassification:
    result = PDFPageClassifier().classify(signals)
    assert isinstance(result.method, PDFExtractionMethod)
    assert result.reason_codes
    return result


def test_digital_page_with_credible_native_text_uses_native_extraction() -> None:
    result = _classify(
        PDFPageSignals(
            native_text="Quarterly report with embedded searchable text.",
            native_text_block_count=2,
            native_text_coverage=0.24,
            image_count=0,
        )
    )

    assert result.kind is PDFPageKind.DIGITAL
    assert result.method is PDFExtractionMethod.NATIVE
    assert "credible_native_text" in result.reason_codes


def test_short_valid_heading_remains_eligible_for_native_extraction() -> None:
    signals = PDFPageSignals(native_text="Annual Report")

    result = _classify(signals)

    assert result.kind is PDFPageKind.DIGITAL
    assert result.method is PDFExtractionMethod.NATIVE
    assert signals.character_count == len("Annual Report")
    assert signals.word_count == 2


def test_scanned_page_without_native_layer_uses_intelligent_ocr() -> None:
    result = _classify(
        PDFPageSignals(
            image_count=1,
            image_coverage=0.92,
            image_text_uncovered=True,
            visual_analysis=_analysis(
                is_blank=False,
                luminance_stddev=38.0,
                foreground_density=0.08,
                line_count=24,
            ),
        )
    )

    assert result.kind is PDFPageKind.SCANNED
    assert result.method is PDFExtractionMethod.INTELLIGENT_OCR
    assert "image_text_without_credible_native_layer" in result.reason_codes


def test_mixed_page_uses_ocr_for_the_full_page_not_native_text() -> None:
    result = _classify(
        PDFPageSignals(
            native_text="Important Notice",
            native_text_block_count=1,
            native_text_coverage=0.03,
            image_count=1,
            image_coverage=0.88,
            image_text_uncovered=True,
            visual_analysis=_analysis(
                is_blank=False,
                luminance_stddev=42.0,
                foreground_density=0.06,
                line_count=16,
            ),
        )
    )

    assert result.kind is PDFPageKind.MIXED
    assert result.method is PDFExtractionMethod.INTELLIGENT_OCR
    assert "native_and_image_text_detected" in result.reason_codes
    assert "ocr_uses_full_page" in result.reason_codes


def test_digital_page_with_photographs_or_diagrams_keeps_credible_native_text() -> None:
    result = _classify(
        PDFPageSignals(
            native_text="Product overview with captions and diagram notes.",
            native_text_block_count=5,
            native_text_coverage=0.31,
            image_count=3,
            image_coverage=0.72,
            image_text_uncovered=False,
        )
    )

    assert result.kind is PDFPageKind.DIGITAL
    assert result.method is PDFExtractionMethod.NATIVE
    assert "image_presence_did_not_override_native_text" in result.reason_codes


def test_ambiguous_page_routes_to_ocr() -> None:
    result = _classify(PDFPageSignals())

    assert result.kind is PDFPageKind.AMBIGUOUS
    assert result.method is PDFExtractionMethod.INTELLIGENT_OCR
    assert "ambiguous_page_routes_to_ocr" in result.reason_codes
    assert result.certainty is PDFPageCertainty.LOW


def test_native_text_with_unclassified_large_image_routes_as_ambiguous() -> None:
    result = _classify(
        PDFPageSignals(
            native_text="Page title",
            image_count=1,
            image_coverage=0.9,
            image_text_uncovered=None,
        )
    )

    assert result.kind is PDFPageKind.AMBIGUOUS
    assert result.method is PDFExtractionMethod.INTELLIGENT_OCR
    assert "image_text_status_unknown" in result.reason_codes


def test_native_text_with_unknown_image_count_after_analysis_routes_to_ocr() -> None:
    result = _classify(
        PDFPageSignals(
            native_text="Page title",
            native_text_block_count=1,
            image_count=None,
            image_text_uncovered=None,
            visual_analysis=_analysis(
                is_blank=False,
                luminance_stddev=24.0,
                foreground_density=0.04,
                line_count=4,
            ),
        )
    )

    assert result.kind is PDFPageKind.AMBIGUOUS
    assert result.method is PDFExtractionMethod.INTELLIGENT_OCR
    assert result.certainty is PDFPageCertainty.LOW
    assert "image_count_unknown" in result.reason_codes
    assert "image_text_status_unknown" in result.reason_codes


def test_uniform_confident_blank_page_is_skipped() -> None:
    result = _classify(
        PDFPageSignals(
            image_count=0,
            visual_analysis=_analysis(
                is_blank=True,
                luminance_stddev=0.0,
                foreground_density=0.0,
            ),
        )
    )

    assert result.kind is PDFPageKind.BLANK
    assert result.method is PDFExtractionMethod.SKIP
    assert "uniform_blank_render" in result.reason_codes
    assert result.certainty is PDFPageCertainty.HIGH


def test_real_page_analyzer_marks_synthetic_uniform_page_blank() -> None:
    image = Image.new("L", (600, 800), 255)
    try:
        analysis = PageAnalyzer(OCRConfig.from_profile("standard")).analyze(image)
    finally:
        image.close()

    result = _classify(
        PDFPageSignals(
            image_count=0,
            visual_analysis=analysis,
        )
    )

    assert analysis.is_blank
    assert analysis.luminance_stddev == 0
    assert analysis.foreground_density == 0
    assert result.kind is PDFPageKind.BLANK
    assert result.method is PDFExtractionMethod.SKIP


def test_faint_low_contrast_scan_is_not_skipped_as_blank() -> None:
    result = _classify(
        PDFPageSignals(
            image_count=1,
            image_coverage=0.94,
            image_text_uncovered=True,
            visual_analysis=_analysis(
                is_blank=True,
                luminance_stddev=4.0,
                foreground_density=0.0002,
                line_count=0,
            ),
        )
    )

    assert result.kind is PDFPageKind.SCANNED
    assert result.method is PDFExtractionMethod.INTELLIGENT_OCR
    assert result.method is not PDFExtractionMethod.SKIP


def test_real_page_analyzer_faint_sparse_content_is_not_skipped() -> None:
    image = Image.new("L", (600, 800), 255)
    draw = ImageDraw.Draw(image)
    for y in (100, 145, 190):
        draw.line((70, y, 250, y), fill=250, width=1)
        draw.line((70, y + 5, 245, y + 5), fill=251, width=1)
    try:
        analysis = PageAnalyzer(OCRConfig.from_profile("standard")).analyze(image)
    finally:
        image.close()

    result = _classify(
        PDFPageSignals(
            image_count=1,
            image_coverage=0.9,
            image_text_uncovered=True,
            visual_analysis=analysis,
        )
    )

    assert analysis.luminance_stddev > 0
    assert result.kind is PDFPageKind.SCANNED
    assert result.method is PDFExtractionMethod.INTELLIGENT_OCR


def test_native_extraction_error_with_rendered_page_routes_to_ocr() -> None:
    result = _classify(
        PDFPageSignals(
            native_extraction_failed=True,
            image_count=1,
            image_coverage=0.91,
            image_text_uncovered=True,
            visual_analysis=_analysis(
                is_blank=False,
                luminance_stddev=32.0,
                foreground_density=0.07,
                line_count=12,
            ),
        )
    )

    assert result.kind is PDFPageKind.SCANNED
    assert result.method is PDFExtractionMethod.INTELLIGENT_OCR
    assert "native_extraction_failed" in result.reason_codes
    assert "rendered_page_available_for_ocr" in result.reason_codes


def test_page_that_cannot_be_parsed_or_rendered_fails() -> None:
    result = _classify(
        PDFPageSignals(
            native_extraction_failed=True,
            render_failed=True,
        )
    )

    assert result.kind is PDFPageKind.UNREADABLE
    assert result.method is PDFExtractionMethod.FAILURE
    assert "native_extraction_failed" in result.reason_codes
    assert "page_render_failed" in result.reason_codes


def test_rotated_scanned_page_selects_ocr_and_retains_rotation_signal() -> None:
    signals = PDFPageSignals(
        image_count=1,
        image_coverage=0.92,
        image_text_uncovered=True,
        page_rotation=450,
        visual_analysis=_analysis(
            is_blank=False,
            luminance_stddev=35.0,
            foreground_density=0.06,
            line_count=10,
        ),
    )

    result = _classify(signals)

    assert signals.page_rotation == 90
    assert result.kind is PDFPageKind.SCANNED
    assert result.method is PDFExtractionMethod.INTELLIGENT_OCR
    assert "page_rotation_90" in result.reason_codes


@pytest.mark.parametrize(
    ("native_text", "character_count", "word_count"),
    [("7", 1, 1), ("A", 1, 1)],
)
def test_character_and_word_counts_are_diagnostic_only(
    native_text: str,
    character_count: int,
    word_count: int,
) -> None:
    signals = PDFPageSignals(native_text=native_text)

    result = _classify(signals)

    assert result.kind is PDFPageKind.DIGITAL
    assert result.method is PDFExtractionMethod.NATIVE
    assert signals.character_count == character_count
    assert signals.word_count == word_count
    assert "credible_native_text" in result.reason_codes


def test_suspicious_native_text_routes_to_ocr_and_reports_diagnostics() -> None:
    signals = PDFPageSignals(native_text="Text\ufffd with a replacement.")

    result = _classify(signals)

    assert result.kind is PDFPageKind.AMBIGUOUS
    assert result.method is PDFExtractionMethod.INTELLIGENT_OCR
    assert signals.replacement_character_count == 1
    assert "native_text_contains_suspicious_characters" in result.reason_codes


def test_page_analysis_blank_signal_alone_is_not_enough_to_skip() -> None:
    result = _classify(
        PDFPageSignals(
            image_count=1,
            image_coverage=0.9,
            visual_analysis=_analysis(
                is_blank=True,
                luminance_stddev=5.0,
                foreground_density=0.0003,
            ),
        )
    )

    assert result.kind is PDFPageKind.AMBIGUOUS
    assert result.method is PDFExtractionMethod.INTELLIGENT_OCR
    assert "blank_signal_not_strong_enough_to_skip" in result.reason_codes


def test_coverage_signals_must_be_valid() -> None:
    with pytest.raises(ValueError, match="image_coverage"):
        PDFPageSignals(image_coverage=1.1)


def test_classifier_does_not_run_ocr_or_render_pages() -> None:
    result = _classify(PDFPageSignals(native_text="Native heading"))

    assert result.method is PDFExtractionMethod.NATIVE
    assert result.signals.native_text == "Native heading"
