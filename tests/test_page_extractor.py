from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from PIL import Image, ImageDraw
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

import document_agent.processing.page_extractor as page_extractor
from document_agent.ocr.config import PageLayout, TesseractPSM
from document_agent.ocr.models import PageAnalysisResult
from document_agent.processing.page_extractor import (
    PageExtractionError,
    PageExtractionResult,
    extract_document_pages,
)
from document_agent.processing.pdf_classifier import PDFPageKind
from document_agent.ocr_engine import OCRConfig, OCRRecognitionError, PageAnalyzer


COMPLETE_TEXT = (
    "Annual report contains revenue details employee information and operational "
    "notes for every department across the organization for the current year"
)


def _page_analysis(
    *,
    is_blank: bool = False,
    luminance_stddev: float = 12.0,
    foreground_density: float = 0.02,
    line_count: int = 3,
) -> PageAnalysisResult:
    return PageAnalysisResult(
        image_width=600,
        image_height=600,
        image_dpi=(144.0, 144.0),
        mean_luminance=250.0,
        luminance_stddev=luminance_stddev,
        percentile_05_luminance=220.0,
        percentile_95_luminance=255.0,
        contrast=35.0,
        foreground_density=foreground_density,
        isolated_pixel_ratio=0.0,
        estimated_line_count=line_count,
        estimated_region_count=1 if line_count else 0,
        layout=PageLayout.BLANK if is_blank else PageLayout.SINGLE_COLUMN,
        layout_confidence=0.9,
        recommended_psm=TesseractPSM.AUTO,
        is_blank=is_blank,
    )


def _write_pdf(path: Path, page_text: list[str | None]) -> None:
    writer = PdfWriter()
    for text in page_text:
        page = writer.add_blank_page(width=300, height=300)
        if text is None:
            continue
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        stream = DecodedStreamObject()
        stream.set_data(
            f"BT /F1 12 Tf 10 100 Td ({text}) Tj ET".encode("ascii")
        )
        page[NameObject("/Contents")] = writer._add_object(stream)
    with path.open("wb") as pdf_file:
        writer.write(pdf_file)


class _FakeImage:
    def __init__(self, page_index: int) -> None:
        self.page_index = page_index
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _FakeBitmap:
    def __init__(self, page_index: int) -> None:
        self.page_index = page_index
        self.closed = False

    def to_pil(self) -> _FakeImage:
        return _FakeImage(self.page_index)

    def close(self) -> None:
        self.closed = True


class _FakeRenderedPage:
    def __init__(self, page_index: int, render_error: Exception | None) -> None:
        self.page_index = page_index
        self.render_error = render_error
        self.closed = False

    def render(self, *, scale: int) -> _FakeBitmap:
        assert scale == 2
        if self.render_error:
            raise self.render_error
        return _FakeBitmap(self.page_index)

    def get_objects(self, *, filter: list[int]) -> list[object]:
        assert filter == [page_extractor.pdfium.raw.FPDF_PAGEOBJ_IMAGE]
        return []

    def get_width(self) -> float:
        return 300.0

    def get_height(self) -> float:
        return 300.0

    def get_textpage(self):
        return _FakeTextPage()

    def close(self) -> None:
        self.closed = True


class _FakeTextPage:
    def count_rects(self) -> int:
        return 1

    def close(self) -> None:
        pass


class _FakePdfiumDocument:
    def __init__(
        self,
        *,
        render_errors: dict[int, Exception] | None = None,
    ) -> None:
        self.render_errors = render_errors or {}
        self.requested_pages: list[int] = []
        self.closed = False

    def __getitem__(self, page_index: int) -> _FakeRenderedPage:
        self.requested_pages.append(page_index)
        return _FakeRenderedPage(page_index, self.render_errors.get(page_index))

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def import_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "incoming"
    directory.mkdir()
    return directory


def _mock_renderer(
    monkeypatch: pytest.MonkeyPatch,
    *,
    render_errors: dict[int, Exception] | None = None,
    blank_pages: set[int] | None = None,
    line_counts: dict[int, int] | None = None,
) -> _FakePdfiumDocument:
    renderer = _FakePdfiumDocument(render_errors=render_errors)
    blank_pages = blank_pages or set()
    line_counts = line_counts or {}

    def create_renderer(path: str) -> _FakePdfiumDocument:
        assert path.endswith(".pdf")
        return renderer

    class FakePageAnalyzer:
        def __init__(self, config: OCRConfig) -> None:
            self.config = config

        def analyze(self, image: _FakeImage) -> PageAnalysisResult:
            if image.page_index in blank_pages:
                return _page_analysis(
                    is_blank=True,
                    luminance_stddev=0.0,
                    foreground_density=0.0,
                    line_count=0,
                )
            return _page_analysis(
                line_count=line_counts.get(image.page_index, 3),
            )

    monkeypatch.setattr(
        page_extractor.pdfium,
        "PdfDocument",
        create_renderer,
    )
    monkeypatch.setattr(page_extractor, "PageAnalyzer", FakePageAnalyzer)
    return renderer


def _mock_intelligent_engine(
    monkeypatch: pytest.MonkeyPatch,
    outcomes: list[str | Exception],
) -> tuple[list[OCRConfig], list[int]]:
    configs: list[OCRConfig] = []
    processed_pages: list[int] = []

    class FakeIntelligentOCREngine:
        def __init__(self, config: OCRConfig) -> None:
            configs.append(config)
            self.outcomes = list(outcomes)

        def process(self, image: _FakeImage):
            processed_pages.append(image.page_index)
            outcome = self.outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return SimpleNamespace(
                recognition=SimpleNamespace(text=outcome)
            )

    monkeypatch.setattr(
        page_extractor,
        "IntelligentOCREngine",
        FakeIntelligentOCREngine,
    )
    return configs, processed_pages


@pytest.mark.parametrize(
    ("image_bounds", "expected_count", "expected_coverage"),
    [
        ([], 0, 0.0),
        ([(10.0, 20.0, 60.0, 120.0)], 1, 0.25),
        (
            [
                (-10.0, 0.0, 40.0, 100.0),
                (50.0, 100.0, 150.0, 200.0),
            ],
            2,
            0.45,
        ),
    ],
)
def test_page_image_metadata_materializes_generator(
    image_bounds: list[tuple[float, float, float, float]],
    expected_count: int,
    expected_coverage: float,
) -> None:
    image_objects = [
        SimpleNamespace(get_bounds=lambda bounds=bounds: bounds)
        for bounds in image_bounds
    ]
    yielded_count = 0

    def get_objects(*, filter: list[int]):
        nonlocal yielded_count
        assert filter == [page_extractor.pdfium.raw.FPDF_PAGEOBJ_IMAGE]

        def image_generator():
            nonlocal yielded_count
            for image_object in image_objects:
                yielded_count += 1
                yield image_object

        return image_generator()

    page = cast(
        page_extractor.pdfium.PdfPage,
        SimpleNamespace(
            get_objects=get_objects,
            get_width=lambda: 100.0,
            get_height=lambda: 200.0,
        ),
    )

    metadata = page_extractor._page_image_metadata(page)

    assert metadata == (expected_count, expected_coverage)
    assert metadata[0] == expected_count
    assert metadata[1] == expected_coverage
    assert yielded_count == expected_count


def test_page_image_metadata_propagates_inspection_failure() -> None:
    def get_objects(*, filter: list[int]):
        assert filter == [page_extractor.pdfium.raw.FPDF_PAGEOBJ_IMAGE]
        raise ValueError("Image objects are unavailable.")

    page = cast(
        page_extractor.pdfium.PdfPage,
        SimpleNamespace(
            get_objects=get_objects,
            get_width=lambda: 100.0,
            get_height=lambda: 200.0,
        ),
    )

    with pytest.raises(ValueError, match="Image objects are unavailable"):
        page_extractor._page_image_metadata(page)


def test_selectable_pdf_text_keeps_pages_and_skips_ocr(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "text.pdf"
    second_page_text = COMPLETE_TEXT + " and future plans"
    _write_pdf(source, [COMPLETE_TEXT, second_page_text])

    def unexpected_ocr(*args, **kwargs):
        pytest.fail(f"OCR should not run for selectable text: {args!r}, {kwargs!r}")

    def unexpected_renderer(path: str):
        pytest.fail(f"Rendering should not run for selectable pages: {path}")

    monkeypatch.setattr(page_extractor.pytesseract, "image_to_string", unexpected_ocr)
    monkeypatch.setattr(
        page_extractor.pdfium,
        "PdfDocument",
        unexpected_renderer,
    )

    pages = extract_document_pages(source, import_dir=import_dir)

    assert [(page.page_number, page.status) for page in pages] == [
        (1, "extracted"),
        (2, "extracted"),
    ]
    assert [page.extracted_text.strip() for page in pages] == [
        COMPLETE_TEXT,
        second_page_text,
    ]


def test_sufficient_native_text_skips_intelligent_ocr_when_enabled(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "native-intelligent.pdf"
    _write_pdf(source, [COMPLETE_TEXT])

    def unexpected_engine(*args, **kwargs):
        pytest.fail("The OCR engine should not be constructed for complete native text.")

    def unexpected_ocr(*args, **kwargs):
        pytest.fail("OCR should not run for complete native text.")

    monkeypatch.setattr(page_extractor, "IntelligentOCREngine", unexpected_engine)
    monkeypatch.setattr(page_extractor.pytesseract, "image_to_string", unexpected_ocr)
    monkeypatch.setattr(
        page_extractor.pdfium,
        "PdfDocument",
        unexpected_engine,
    )

    pages = extract_document_pages(
        source,
        import_dir=import_dir,
        intelligent_ocr_enabled=True,
    )

    assert len(pages) == 1
    assert isinstance(pages[0], PageExtractionResult)
    assert pages[0].page_number == 1
    assert pages[0].status == "extracted"
    assert pages[0].extracted_text.strip() == COMPLETE_TEXT


def test_intelligent_ocr_processes_only_native_text_missing_pages(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "intelligent-scanned.pdf"
    _write_pdf(source, [None, None])
    renderer = _mock_renderer(monkeypatch)
    monkeypatch.setattr(page_extractor, "_page_image_count", lambda page: 1)
    monkeypatch.setattr(
        page_extractor,
        "_page_image_metadata",
        lambda page: (1, 0.94),
    )
    configs, processed_pages = _mock_intelligent_engine(
        monkeypatch,
        ["OCR page 1", "OCR page 2"],
    )

    def unexpected_legacy_ocr(*args, **kwargs):
        pytest.fail("The page must not be sent to both OCR implementations.")

    monkeypatch.setattr(
        page_extractor.pytesseract,
        "image_to_string",
        unexpected_legacy_ocr,
    )

    pages = extract_document_pages(
        source,
        import_dir=import_dir,
        intelligent_ocr_enabled=True,
    )

    assert [page.page_number for page in pages] == [1, 2]
    assert [page.status for page in pages] == ["ocr_extracted", "ocr_extracted"]
    assert [page.extracted_text for page in pages] == ["OCR page 1", "OCR page 2"]
    assert all(isinstance(page, PageExtractionResult) for page in pages)
    assert processed_pages == [0, 1]
    assert renderer.requested_pages == [0, 1]
    assert renderer.closed
    assert len(configs) == 1
    assert configs[0].language == "eng"
    assert configs[0].timeout_seconds == 30


def test_short_native_heading_is_not_sent_to_intelligent_ocr(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "intelligent-heading.pdf"
    _write_pdf(source, ["Important Notice"])

    def unexpected_ocr(*args, **kwargs):
        pytest.fail("A credible short native heading must not invoke OCR.")

    monkeypatch.setattr(page_extractor, "IntelligentOCREngine", unexpected_ocr)
    monkeypatch.setattr(page_extractor.pytesseract, "image_to_string", unexpected_ocr)
    monkeypatch.setattr(page_extractor.pdfium, "PdfDocument", unexpected_ocr)
    pages = extract_document_pages(
        source,
        import_dir=import_dir,
        intelligent_ocr_enabled=True,
    )

    assert pages[0].status == "extracted"
    assert pages[0].extracted_text == "Important Notice"


def test_intelligent_ocr_disabled_keeps_legacy_fallback(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "legacy-scanned.pdf"
    _write_pdf(source, [None])
    _mock_renderer(monkeypatch)
    legacy_calls: list[int] = []

    def unexpected_engine(*args, **kwargs):
        pytest.fail("The intelligent OCR engine must be disabled by default.")

    def legacy_ocr(image: _FakeImage, **kwargs) -> str:
        legacy_calls.append(image.page_index)
        assert kwargs == {"lang": "eng", "timeout": 30}
        return "Legacy OCR text"

    monkeypatch.setattr(page_extractor, "IntelligentOCREngine", unexpected_engine)
    monkeypatch.setattr(page_extractor.pytesseract, "image_to_string", legacy_ocr)

    pages = extract_document_pages(source, import_dir=import_dir)

    assert pages[0].status == "ocr_extracted"
    assert pages[0].extracted_text == "Legacy OCR text"
    assert legacy_calls == [0]


def test_intelligent_ocr_failure_is_page_level_and_preserves_order(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "intelligent-page-failure.pdf"
    middle_text = COMPLETE_TEXT + " for the native page"
    _write_pdf(source, [None, middle_text, None])
    renderer = _mock_renderer(monkeypatch)
    _, processed_pages = _mock_intelligent_engine(
        monkeypatch,
        [OCRRecognitionError("recognition failed"), "Recovered third page"],
    )

    pages = extract_document_pages(
        source,
        import_dir=import_dir,
        intelligent_ocr_enabled=True,
    )

    assert [page.page_number for page in pages] == [1, 2, 3]
    assert [page.status for page in pages] == [
        "unreadable",
        "extracted",
        "ocr_extracted",
    ]
    assert pages[0].error_description == (
        "Intelligent OCR failed (OCRRecognitionError)."
    )
    assert pages[1].extracted_text.strip() == middle_text
    assert pages[2].extracted_text == "Recovered third page"
    assert processed_pages == [0, 2]
    assert renderer.requested_pages == [0, 2]
    assert all(isinstance(page, PageExtractionResult) for page in pages)


def test_scanned_pdf_ocr_extracts_each_page_and_preserves_numbering(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "scanned.pdf"
    _write_pdf(source, [None, None])
    renderer = _mock_renderer(monkeypatch)
    monkeypatch.setattr(page_extractor, "_page_image_count", lambda page: 1)
    monkeypatch.setattr(
        page_extractor,
        "_page_image_metadata",
        lambda page: (1, 0.94),
    )
    ocr_pages: list[int] = []

    def mock_ocr(image: _FakeImage, **kwargs) -> str:
        assert kwargs == {"lang": "eng", "timeout": 30}
        ocr_pages.append(image.page_index)
        return f"OCR page {image.page_index + 1}"

    monkeypatch.setattr(page_extractor.pytesseract, "image_to_string", mock_ocr)

    pages = extract_document_pages(source, import_dir=import_dir)

    assert [page.page_number for page in pages] == [1, 2]
    assert [page.status for page in pages] == ["ocr_extracted", "ocr_extracted"]
    assert [page.extracted_text for page in pages] == ["OCR page 1", "OCR page 2"]
    assert ocr_pages == [0, 1]
    assert renderer.requested_pages == [0, 1]
    assert renderer.closed


def test_mixed_pdf_only_ocr_processes_scanned_pages(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "mixed.pdf"
    first_page_text = COMPLETE_TEXT + " for page one"
    third_page_text = COMPLETE_TEXT + " for page three"
    _write_pdf(source, [first_page_text, None, third_page_text])
    renderer = _mock_renderer(monkeypatch)
    ocr_pages: list[int] = []
    def mock_ocr(image: _FakeImage, **kwargs) -> str:
        assert kwargs == {"lang": "eng", "timeout": 30}
        ocr_pages.append(image.page_index)
        return "Scanned page text"

    monkeypatch.setattr(page_extractor.pytesseract, "image_to_string", mock_ocr)

    pages = extract_document_pages(source, import_dir=import_dir)

    assert [page.page_number for page in pages] == [1, 2, 3]
    assert [page.status for page in pages] == [
        "extracted",
        "ocr_extracted",
        "extracted",
    ]
    assert pages[0].extracted_text == first_page_text
    assert pages[2].extracted_text == third_page_text
    assert ocr_pages == [1]
    assert renderer.requested_pages == [1]


def test_mixed_page_uses_only_ocr_output(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "heading-and-scan.pdf"
    _write_pdf(source, ["Important Notice"])
    renderer = _mock_renderer(monkeypatch)
    ocr_pages: list[int] = []
    scanned_text = (
        "Dear resident please review the updated terms and submit your signed "
        "application before the end of the month"
    )

    def mock_ocr(image: _FakeImage, **kwargs) -> str:
        assert image.page_index == 0
        assert kwargs == {"lang": "eng", "timeout": 30}
        ocr_pages.append(image.page_index)
        return scanned_text

    monkeypatch.setattr(page_extractor.pytesseract, "image_to_string", mock_ocr)
    monkeypatch.setattr(
        page_extractor,
        "_page_image_count",
        lambda page: 1,
    )

    pages = extract_document_pages(source, import_dir=import_dir)

    assert pages[0].page_number == 1
    assert pages[0].status == "ocr_extracted"
    assert pages[0].extracted_text == scanned_text
    assert "Important Notice" not in pages[0].extracted_text
    assert ocr_pages == [0]
    assert renderer.requested_pages == [0]
    assert renderer.closed


def test_digital_page_with_photo_keeps_credible_native_text(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "photo-caption.pdf"
    _write_pdf(source, ["Photo caption"])
    renderer = _mock_renderer(monkeypatch, line_counts={0: 1})
    monkeypatch.setattr(page_extractor, "_page_image_count", lambda page: 1)

    def unexpected_ocr(*args, **kwargs):
        pytest.fail("A photograph alone must not trigger OCR.")

    monkeypatch.setattr(page_extractor, "IntelligentOCREngine", unexpected_ocr)
    monkeypatch.setattr(page_extractor.pytesseract, "image_to_string", unexpected_ocr)

    pages = extract_document_pages(
        source,
        import_dir=import_dir,
        intelligent_ocr_enabled=True,
    )

    assert pages[0].status == "extracted"
    assert pages[0].extracted_text == "Photo caption"
    assert renderer.requested_pages == [0]


def test_unknown_image_count_with_rendered_native_page_uses_ocr(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "unknown-image-count.pdf"
    _write_pdf(source, ["Page title"])
    renderer = _mock_renderer(monkeypatch)
    monkeypatch.setattr(page_extractor, "_page_image_count", lambda page: None)

    def unavailable_image_metadata(page: _FakeRenderedPage) -> tuple[int, float]:
        raise ValueError("Image metadata is unavailable.")

    monkeypatch.setattr(
        page_extractor,
        "_page_image_metadata",
        unavailable_image_metadata,
    )
    ocr_pages: list[int] = []

    def mock_ocr(image: _FakeImage, **kwargs) -> str:
        ocr_pages.append(image.page_index)
        return "OCR result for the full page"

    monkeypatch.setattr(page_extractor.pytesseract, "image_to_string", mock_ocr)

    pages = extract_document_pages(source, import_dir=import_dir)

    assert pages[0].status == "ocr_extracted"
    assert pages[0].extracted_text == "OCR result for the full page"
    assert "Page title" not in pages[0].extracted_text
    assert ocr_pages == [0]
    assert renderer.requested_pages == [0]


def test_synthetic_decorative_diagram_does_not_signal_uncovered_image_text() -> None:
    image = Image.new("L", (600, 800), 255)
    draw = ImageDraw.Draw(image)
    draw.rectangle((60, 120, 280, 300), outline=40, width=3)
    draw.ellipse((340, 140, 500, 300), outline=60, width=3)
    draw.line((280, 210, 340, 210), fill=30, width=4)
    draw.line((330, 200, 340, 210), fill=30, width=4)
    draw.line((330, 220, 340, 210), fill=30, width=4)
    draw.rectangle((100, 430, 480, 560), outline=80, width=2)
    try:
        analysis = PageAnalyzer(OCRConfig.from_profile("standard")).analyze(image)
    finally:
        image.close()

    image_text_uncovered = page_extractor._image_text_is_uncovered(
        image_count=1,
        native_text_block_count=1,
        analysis=analysis,
    )
    classification = page_extractor.PDFPageClassifier().classify(
        page_extractor.PDFPageSignals(
            native_text="Diagram caption",
            native_text_block_count=1,
            image_count=1,
            image_coverage=0.3,
            image_text_uncovered=image_text_uncovered,
            visual_analysis=analysis,
        )
    )

    assert analysis.estimated_line_count == 1
    assert image_text_uncovered is False
    assert classification.method is page_extractor.PDFExtractionMethod.NATIVE


def test_synthetic_photo_like_image_does_not_trigger_ocr_signal() -> None:
    image = Image.new("L", (600, 800), 220)
    draw = ImageDraw.Draw(image)
    for y in range(800):
        draw.line((0, y, 599, y), fill=190 + (y % 50))
    for x, y, radius, shade in (
        (100, 250, 80, 130),
        (280, 350, 110, 150),
        (470, 240, 95, 120),
        (200, 600, 130, 170),
    ):
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill=shade,
        )
    try:
        analysis = PageAnalyzer(OCRConfig.from_profile("standard")).analyze(image)
    finally:
        image.close()

    image_text_uncovered = page_extractor._image_text_is_uncovered(
        image_count=1,
        native_text_block_count=1,
        analysis=analysis,
    )
    classification = page_extractor.PDFPageClassifier().classify(
        page_extractor.PDFPageSignals(
            native_text="Photograph caption",
            native_text_block_count=1,
            image_count=1,
            image_coverage=0.8,
            image_text_uncovered=image_text_uncovered,
            visual_analysis=analysis,
        )
    )

    assert analysis.foreground_density > 0.2
    assert image_text_uncovered is False
    assert classification.method is page_extractor.PDFExtractionMethod.NATIVE


def test_faint_sparse_image_with_native_text_remains_ambiguous() -> None:
    image = Image.new("L", (600, 800), 255)
    draw = ImageDraw.Draw(image)
    for x in (80, 100, 120):
        draw.line((x, 120, x + 4, 120), fill=254, width=1)
    try:
        analysis = PageAnalyzer(OCRConfig.from_profile("standard")).analyze(image)
    finally:
        image.close()

    image_text_uncovered = page_extractor._image_text_is_uncovered(
        image_count=1,
        native_text_block_count=1,
        analysis=analysis,
    )
    classification = page_extractor.PDFPageClassifier().classify(
        page_extractor.PDFPageSignals(
            native_text="Document title",
            native_text_block_count=1,
            image_count=1,
            image_coverage=0.9,
            image_text_uncovered=image_text_uncovered,
            visual_analysis=analysis,
        )
    )

    assert analysis.is_blank
    assert analysis.luminance_stddev > 0
    assert image_text_uncovered is None
    assert classification.kind is PDFPageKind.AMBIGUOUS
    assert classification.method is page_extractor.PDFExtractionMethod.INTELLIGENT_OCR


def test_confidently_blank_page_is_skipped_without_ocr(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "blank-page.pdf"
    _write_pdf(source, [None])
    renderer = _mock_renderer(monkeypatch, blank_pages={0})

    def unexpected_ocr(*args, **kwargs):
        pytest.fail("A confidently blank page must not invoke OCR.")

    monkeypatch.setattr(page_extractor, "IntelligentOCREngine", unexpected_ocr)
    monkeypatch.setattr(page_extractor.pytesseract, "image_to_string", unexpected_ocr)

    pages = extract_document_pages(source, import_dir=import_dir)

    assert pages == [PageExtractionResult(1, None, "extracted")]
    assert renderer.requested_pages == [0]


def test_faint_page_analysis_signal_is_not_skipped_as_blank(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "faint-scan.pdf"
    _write_pdf(source, [None])
    renderer = _mock_renderer(monkeypatch)
    monkeypatch.setattr(page_extractor, "_page_image_count", lambda page: 1)

    class FaintPageAnalyzer:
        def __init__(self, config: OCRConfig) -> None:
            self.config = config

        def analyze(self, image: _FakeImage) -> PageAnalysisResult:
            return _page_analysis(
                is_blank=True,
                luminance_stddev=3.0,
                foreground_density=0.0002,
                line_count=0,
            )

    monkeypatch.setattr(page_extractor, "PageAnalyzer", FaintPageAnalyzer)
    monkeypatch.setattr(
        page_extractor,
        "_page_image_metadata",
        lambda page: (1, 0.94),
    )
    ocr_pages: list[int] = []
    monkeypatch.setattr(
        page_extractor.pytesseract,
        "image_to_string",
        lambda image, **kwargs: ocr_pages.append(image.page_index) or "Faint text",
    )

    pages = extract_document_pages(source, import_dir=import_dir)

    assert pages[0].status == "ocr_extracted"
    assert pages[0].extracted_text == "Faint text"
    assert ocr_pages == [0]
    assert renderer.requested_pages == [0]


def test_native_extraction_error_with_successful_render_uses_ocr(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "native-error.pdf"
    _write_pdf(source, [None])
    renderer = _mock_renderer(monkeypatch)

    class FailingNativePage:
        images: list[object] = []

        def extract_text(self) -> None:
            raise ValueError("native extraction failed")

        def get(self, name: str, default: int = 0) -> int:
            return default

    class FakeReader:
        pages = [FailingNativePage()]

    monkeypatch.setattr(page_extractor, "PdfReader", lambda path: FakeReader())
    ocr_pages: list[int] = []
    monkeypatch.setattr(
        page_extractor.pytesseract,
        "image_to_string",
        lambda image, **kwargs: ocr_pages.append(image.page_index) or "Recovered text",
    )

    pages = extract_document_pages(source, import_dir=import_dir)

    assert pages[0].status == "ocr_extracted"
    assert pages[0].extracted_text == "Recovered text"
    assert ocr_pages == [0]
    assert renderer.requested_pages == [0]


def test_selected_ocr_failure_does_not_fall_back_to_native_text(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "mixed-ocr-failure.pdf"
    _write_pdf(source, ["Important Notice"])
    _mock_renderer(monkeypatch)
    monkeypatch.setattr(page_extractor, "_page_image_count", lambda page: 1)

    def failed_ocr(image: _FakeImage, **kwargs) -> str:
        raise page_extractor.pytesseract.TesseractError(1, "OCR failed")

    monkeypatch.setattr(page_extractor.pytesseract, "image_to_string", failed_ocr)

    pages = extract_document_pages(source, import_dir=import_dir)

    assert pages[0].status == "unreadable"
    assert pages[0].extracted_text is None
    assert pages[0].error_description == "Tesseract OCR failed (TesseractError)."


def test_partial_selectable_text_is_not_overridden_when_ocr_would_be_empty(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "partial-empty-ocr.pdf"
    selectable_text = "Case 4872 Processing Letter"
    _write_pdf(source, [selectable_text])
    _mock_renderer(monkeypatch)

    def unexpected_ocr(*args, **kwargs):
        pytest.fail("Native extraction was selected; OCR must not run.")

    monkeypatch.setattr(page_extractor.pytesseract, "image_to_string", unexpected_ocr)

    pages = extract_document_pages(source, import_dir=import_dir)

    assert pages[0].status == "extracted"
    assert pages[0].extracted_text.strip() == selectable_text


def test_partial_selectable_text_is_not_overridden_when_ocr_would_fail(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "partial-ocr-error.pdf"
    selectable_text = "Case 4872 Processing Letter"
    _write_pdf(source, [selectable_text])
    _mock_renderer(monkeypatch)

    def unexpected_ocr(*args, **kwargs):
        pytest.fail("Native extraction was selected; OCR must not run.")

    monkeypatch.setattr(page_extractor.pytesseract, "image_to_string", unexpected_ocr)

    pages = extract_document_pages(source, import_dir=import_dir)

    assert pages[0].status == "extracted"
    assert pages[0].extracted_text.strip() == selectable_text


def test_short_native_text_is_not_compared_with_ocr_output(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "partial-short-ocr.pdf"
    selectable_text = "Case 4872 Processing Letter"
    _write_pdf(source, [selectable_text])
    _mock_renderer(monkeypatch)

    def unexpected_ocr(*args, **kwargs):
        pytest.fail("Native extraction was selected; OCR must not run.")

    monkeypatch.setattr(page_extractor.pytesseract, "image_to_string", unexpected_ocr)

    pages = extract_document_pages(source, import_dir=import_dir)

    assert pages[0].status == "extracted"
    assert pages[0].extracted_text.strip() == selectable_text


def test_empty_ocr_output_marks_page_unreadable(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "empty-ocr.pdf"
    _write_pdf(source, [None])
    _mock_renderer(monkeypatch)
    def empty_ocr(image: _FakeImage, **kwargs) -> str:
        assert image.page_index == 0
        assert kwargs["lang"] == "eng"
        return " \n "

    monkeypatch.setattr(page_extractor.pytesseract, "image_to_string", empty_ocr)

    pages = extract_document_pages(source, import_dir=import_dir)

    assert pages[0].status == "unreadable"
    assert pages[0].extracted_text is None
    assert pages[0].error_description == "OCR completed but returned no usable text."


def test_missing_tesseract_returns_actionable_page_error(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "missing-tesseract.pdf"
    _write_pdf(source, [None])
    _mock_renderer(monkeypatch)

    def missing_tesseract(image: _FakeImage, **kwargs):
        assert image.page_index == 0
        assert kwargs["timeout"] == 30
        raise page_extractor.pytesseract.TesseractNotFoundError()

    monkeypatch.setattr(
        page_extractor.pytesseract,
        "image_to_string",
        missing_tesseract,
    )

    pages = extract_document_pages(source, import_dir=import_dir)

    assert pages[0].status == "unreadable"
    assert "brew install tesseract" in pages[0].error_description
    assert "PATH" in pages[0].error_description


def test_rendering_failure_is_page_level(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "render-failure.pdf"
    _write_pdf(source, [None])
    _mock_renderer(monkeypatch, render_errors={0: OSError("render failed")})

    def unexpected_ocr(*args, **kwargs):
        pytest.fail("A rendering failure must not be reported as successful OCR.")

    monkeypatch.setattr(page_extractor, "IntelligentOCREngine", unexpected_ocr)
    monkeypatch.setattr(page_extractor.pytesseract, "image_to_string", unexpected_ocr)

    pages = extract_document_pages(source, import_dir=import_dir)

    assert pages[0].status == "unreadable"
    assert pages[0].extracted_text is None
    assert "PDF page rendering failed (OSError)." == pages[0].error_description


def test_unreadable_page_does_not_prevent_other_pages_from_extraction(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "one-failure.pdf"
    first_page_text = COMPLETE_TEXT + " for page one"
    third_page_text = COMPLETE_TEXT + " for page three"
    _write_pdf(source, [first_page_text, None, third_page_text])
    _mock_renderer(monkeypatch)

    def mock_ocr(image: _FakeImage, **kwargs) -> str:
        assert image.page_index == 1
        assert kwargs["lang"] == "eng"
        raise page_extractor.pytesseract.TesseractError(1, "OCR failed")

    monkeypatch.setattr(page_extractor.pytesseract, "image_to_string", mock_ocr)

    pages = extract_document_pages(source, import_dir=import_dir)

    assert [page.status for page in pages] == [
        "extracted",
        "unreadable",
        "extracted",
    ]
    assert pages[0].extracted_text.strip() == first_page_text
    assert pages[1].error_description == "Tesseract OCR failed (TesseractError)."
    assert pages[2].extracted_text.strip() == third_page_text


@pytest.mark.parametrize(
    ("filename", "content", "expected_text"),
    [
        ("notes.txt", "Plain text\n", "Plain text\n"),
        ("notes.md", "# Markdown\n", "# Markdown\n"),
        ("rows.csv", "name,total\nPen,2\n", "name, total\nPen, 2"),
    ],
)
def test_text_formats_use_existing_reader_behavior_as_one_page(
    import_dir: Path,
    filename: str,
    content: str,
    expected_text: str,
) -> None:
    source = import_dir / filename
    source.write_text(content, encoding="utf-8")

    pages = extract_document_pages(source, import_dir=import_dir)

    assert len(pages) == 1
    assert pages[0].page_number == 1
    assert pages[0].status == "extracted"
    assert pages[0].extracted_text == expected_text


def test_invalid_and_empty_pdfs_are_reported(
    import_dir: Path,
) -> None:
    invalid_pdf = import_dir / "invalid.pdf"
    invalid_pdf.write_bytes(b"not a PDF")
    empty_pdf = import_dir / "empty.pdf"
    _write_pdf(empty_pdf, [])

    with pytest.raises(PageExtractionError, match="PDF reading failed"):
        extract_document_pages(invalid_pdf, import_dir=import_dir)
    with pytest.raises(PageExtractionError, match="PDF contains no pages"):
        extract_document_pages(empty_pdf, import_dir=import_dir)


def test_empty_text_document_is_returned_as_unreadable(
    import_dir: Path,
) -> None:
    source = import_dir / "empty.txt"
    source.write_text("", encoding="utf-8")

    pages = extract_document_pages(source, import_dir=import_dir)

    assert len(pages) == 1
    assert pages[0].status == "unreadable"
    assert pages[0].extracted_text is None
    assert pages[0].error_description == "Document contains no usable text."
