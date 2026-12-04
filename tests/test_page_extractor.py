from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

import document_agent.page_extractor as page_extractor
from document_agent.page_extractor import (
    PageExtractionError,
    extract_document_pages,
)

COMPLETE_TEXT = (
    "Annual report contains revenue details employee information and operational "
    "notes for every department across the organization for the current year"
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

    def close(self) -> None:
        self.closed = True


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
) -> _FakePdfiumDocument:
    renderer = _FakePdfiumDocument(render_errors=render_errors)

    def create_renderer(path: str) -> _FakePdfiumDocument:
        assert path.endswith(".pdf")
        return renderer

    monkeypatch.setattr(
        page_extractor.pdfium,
        "PdfDocument",
        create_renderer,
    )
    return renderer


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


def test_scanned_pdf_ocr_extracts_each_page_and_preserves_numbering(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "scanned.pdf"
    _write_pdf(source, [None, None])
    renderer = _mock_renderer(monkeypatch)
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


def test_heading_selectable_text_uses_more_complete_ocr_result(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "heading-and-scan.pdf"
    _write_pdf(source, ["Important Notice"])
    renderer = _mock_renderer(monkeypatch)
    scanned_text = (
        "Dear resident please review the updated terms and submit your signed "
        "application before the end of the month"
    )

    def mock_ocr(image: _FakeImage, **kwargs) -> str:
        assert image.page_index == 0
        assert kwargs == {"lang": "eng", "timeout": 30}
        return scanned_text

    monkeypatch.setattr(page_extractor.pytesseract, "image_to_string", mock_ocr)

    pages = extract_document_pages(source, import_dir=import_dir)

    assert pages[0].page_number == 1
    assert pages[0].status == "ocr_extracted"
    assert pages[0].extracted_text == scanned_text
    assert "Important Notice" not in pages[0].extracted_text
    assert renderer.closed


def test_partial_selectable_text_is_preserved_when_ocr_returns_empty(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "partial-empty-ocr.pdf"
    selectable_text = "Case 4872 Processing Letter"
    _write_pdf(source, [selectable_text])
    _mock_renderer(monkeypatch)

    monkeypatch.setattr(
        page_extractor.pytesseract,
        "image_to_string",
        lambda image, **kwargs: " \n ",
    )

    pages = extract_document_pages(source, import_dir=import_dir)

    assert pages[0].status == "extracted"
    assert pages[0].extracted_text.strip() == selectable_text


def test_partial_selectable_text_is_preserved_when_ocr_fails(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "partial-ocr-error.pdf"
    selectable_text = "Case 4872 Processing Letter"
    _write_pdf(source, [selectable_text])
    _mock_renderer(monkeypatch)

    def failed_ocr(image: _FakeImage, **kwargs) -> str:
        raise page_extractor.pytesseract.TesseractError(1, "OCR failed")

    monkeypatch.setattr(page_extractor.pytesseract, "image_to_string", failed_ocr)

    pages = extract_document_pages(source, import_dir=import_dir)

    assert pages[0].status == "extracted"
    assert pages[0].extracted_text.strip() == selectable_text


def test_partial_selectable_text_wins_over_less_complete_ocr(
    import_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = import_dir / "partial-short-ocr.pdf"
    selectable_text = "Case 4872 Processing Letter"
    _write_pdf(source, [selectable_text])
    _mock_renderer(monkeypatch)

    monkeypatch.setattr(
        page_extractor.pytesseract,
        "image_to_string",
        lambda image, **kwargs: "OCR",
    )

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
