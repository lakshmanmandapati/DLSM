"""Regression checks for layout-aware ingestion and lossless recursive splitting."""
import csv
from types import SimpleNamespace

import pymupdf
import pytest
from docx import Document
from pptx import Presentation

from app.services.chunker import ChunkerService, StreamingChunker
from app.services.extractor import DocumentExtractor
from app.services.layout import LayoutBlock, ocr_line_blocks
from app.services.layout_chunker import recursive_parts
from app.services.topics import with_section_context


def _chunks(segments, size=500, overlap=50):
    splitter = StreamingChunker("layout_recursive", size, overlap)
    return [chunk for segment in segments for chunk in splitter.feed(
        segment.text, segment.page_number, segment.meta, segment.blocks
    )]


def test_recursive_parts_preserve_unicode_and_budget():
    text = "A complete sentence.\n\n" + "😀漢字𐍈" * 400 + "\nEnd."
    pieces = list(recursive_parts(text, 50, ChunkerService.count_tokens))
    assert "".join(pieces) == text
    assert all(ChunkerService.count_tokens(piece) <= 50 for piece in pieces)
    assert "\ufffd" not in "".join(pieces)


def test_recursive_chunks_use_sentences_and_keep_all_text():
    sentences = [f"Sentence {i} describes a unique subject." for i in range(100)]
    text = " ".join(sentences)
    chunks = ChunkerService.chunk_document(text, strategy="layout_recursive", chunk_size=50, chunk_overlap=0)
    assert "".join(chunk["content"] for chunk in chunks) == text
    assert all(chunk["meta_data"]["token_count"] <= 50 for chunk in chunks)
    assert all(any(sentence in chunk["content"] for chunk in chunks) for sentence in sentences)


@pytest.mark.parametrize("background_count", [7, 20, 21])
def test_ocr_line_blocks_keep_a_line_item_together_at_chunk_boundary(background_count):
    row = "1| CN.555S.070 84829900 | 1,000 Nos. 141.65 Nos. 1,41,650.00"
    detail = "1 Jaal X 1000 = 1000 PCS |"
    lines = [*(f"Background evidence {i}." for i in range(background_count)), row, detail]
    blocks = ocr_line_blocks("\n".join(lines))
    chunks = _chunks([SimpleNamespace(text="", page_number=1, meta={}, blocks=blocks)], size=80, overlap=0)
    assert any(row in chunk["content"] and detail in chunk["content"] for chunk in chunks)
    assert "\n".join(block.text for block in blocks) == "\n".join(lines)
    assert all(chunk["meta_data"]["token_count"] <= 80 for chunk in chunks)


@pytest.mark.parametrize("layout_failure", [True, False])
def test_mixed_pdf_preserves_native_and_ocr_evidence(tmp_path, monkeypatch, layout_failure):
    from app.core.config import settings
    from app.services.ocr import OCRService
    from app.services import extractor

    monkeypatch.setattr(settings, "VISION_PROVIDER", "off")
    monkeypatch.setattr(settings, "OCR_CHAR_THRESHOLD_PER_PAGE", 100)
    path = tmp_path / "mixed.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((40, 40), "Invoice reference ABC-2026")
        page.draw_rect(pymupdf.Rect(40, 60, 300, 200))
        document.save(path)
    if layout_failure:
        monkeypatch.setattr(extractor, "pdf_blocks", lambda page: [])
    monkeypatch.setattr(OCRService, "ocr_page", lambda page: "1| Item code | 123.45\n1 Product name |")
    segments = list(DocumentExtractor.iter_segments(str(path), "pdf", {}, layout_aware=True))
    chunks = _chunks(segments, size=80, overlap=0)
    indexed = "\n".join(chunk["content"] for chunk in chunks)
    assert "Invoice reference ABC-2026" in indexed
    assert "1| Item code | 123.45\n1 Product name |" in indexed
    assert all(chunk["page_number"] == 1 for chunk in chunks)


def test_overlap_is_bounded_and_never_crosses_sections_or_pages():
    splitter = StreamingChunker("layout_recursive", 50, 10)
    text = "# First section\n" + " ".join(f"Sentence {i} is evidence." for i in range(40))
    chunks = splitter.feed(text, 1)
    for left, right in zip(chunks, chunks[1:], strict=False):
        previous = left["content"]
        following = right["content"]
        shared = next((previous[-length:] for length in range(len(previous), 0, -1)
                       if following.startswith(previous[-length:])), "")
        assert shared.strip()
        assert ChunkerService.count_tokens(shared) <= 10
    following = splitter.feed("Evidence on the next page.", 2)
    other = splitter.feed("# Second section\nDifferent evidence.", 3)
    assert following[0]["meta_data"]["section_heading"] == "First section"
    assert following[0]["content"] == "Evidence on the next page."
    assert other[0]["meta_data"]["section_heading"] == "Second section"
    all_chunks = chunks + following + other
    assert [chunk["chunk_index"] for chunk in all_chunks] == list(range(len(all_chunks)))


def test_docx_preserves_styles_table_and_document_order(tmp_path):
    path = tmp_path / "report.docx"
    doc = Document()
    doc.add_heading("Financial Report", 1)
    doc.add_paragraph("Introductory evidence.")
    doc.add_heading("Expenses", 2)
    table = doc.add_table(rows=2, cols=2)
    for cell, text in zip(table.rows[0].cells + table.rows[1].cells, ["Item", "Cost", "Ink", "400"], strict=True):
        cell.text = text
    doc.add_paragraph("Evidence after the table.")
    doc.save(path)
    segment, = DocumentExtractor.iter_segments(str(path), "docx", {}, layout_aware=True)
    assert [block.kind for block in segment.blocks] == ["heading", "paragraph", "heading", "table", "paragraph"]
    chunks = _chunks([segment])
    table_chunk, = [chunk for chunk in chunks if chunk["meta_data"]["block_types"] == ["table"]]
    assert table_chunk["content"].strip() == "Item | Cost\nInk | 400"
    assert table_chunk["meta_data"]["section_path"] == ["Financial Report", "Expenses"]
    assert "Financial Report > Expenses" in with_section_context(table_chunk["content"], table_chunk["meta_data"])
    assert chunks[-1]["content"] == "Evidence after the table."
    assert chunks[-1]["chunk_index"] > table_chunk["chunk_index"]


def test_pdf_columns_table_and_page_metadata(tmp_path, monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "VISION_PROVIDER", "off")
    monkeypatch.setattr(settings, "OCR_CHAR_THRESHOLD_PER_PAGE", 0)
    path = tmp_path / "report.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((40, 40), "Quarterly Financial Report", fontsize=20)
    for x, y, line in [(40, 80, "Left first line."), (330, 80, "Right first line."),
                       (40, 100, "Left second line."), (330, 100, "Right second line.")]:
        page.insert_text((x, y), line)
    page.insert_text((40, 145), "Financial Table", fontsize=16)
    for y in (160, 185, 210, 235):
        page.draw_line((40, y), (340, y))
    for x in (40, 190, 340):
        page.draw_line((x, 160), (x, 235))
    for x, y, text in [(50, 175, "Item"), (200, 175, "Amount"), (50, 200, "Paper"),
                       (200, 200, "300"), (50, 225, "Ink"), (200, 225, "400")]:
        page.insert_text((x, y), text)
    doc.new_page().insert_text((40, 70), "Additional evidence on page two.")
    doc.save(path)
    doc.close()
    segments = list(DocumentExtractor.iter_segments(str(path), "pdf", {}, layout_aware=True))
    assert segments[0].blocks is not None
    content = "\n".join(block.text for block in segments[0].blocks)
    assert content.index("Left second") < content.index("Right first") < content.index("Financial Table")
    chunks = _chunks(segments)
    table, = [chunk for chunk in chunks if chunk["meta_data"]["block_types"] == ["table"]]
    assert "Item | Amount\nPaper | 300\nInk | 400" in table["content"]
    assert table["meta_data"]["bounding_boxes"] and table["page_number"] == 1
    assert chunks[-1]["page_number"] == 2
    assert "Additional evidence" in chunks[-1]["content"]


def test_csv_repeats_header_and_retains_every_row(tmp_path, monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "INGESTION_ROWS_PER_SEGMENT", 6)
    path = tmp_path / "expenses.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Item", "Cost"])
        writer.writerows([[f"Item{i:02}", f"Value{i:02}"] for i in range(25)])
    segments = DocumentExtractor.iter_segments(str(path), "csv", {}, layout_aware=True)
    chunks = _chunks(segments, size=25, overlap=5)
    assert all(chunk["content"].startswith("Item , Cost\n") for chunk in chunks)
    assert all(chunk["meta_data"]["token_count"] <= 25 for chunk in chunks)
    assert all(any(f"Item{i:02} , Value{i:02}" in chunk["content"] for chunk in chunks) for i in range(25))
    assert all("table_rows" in chunk["meta_data"] for chunk in chunks)


def test_large_table_header_and_row_are_not_lost():
    header = "Header " * 80
    row = "😀漢字" * 120
    table = LayoutBlock.table([row], header=header, first_row=2)
    splitter = StreamingChunker("layout_recursive", 50, 10)
    chunks = splitter.feed(table.text, 1, blocks=[table])
    assert all(chunk["meta_data"]["token_count"] <= 50 for chunk in chunks)
    assert "".join(chunk["content"] for chunk in chunks).strip() == (header + row).strip()


def test_html_and_slides_preserve_semantics(tmp_path):
    html = tmp_path / "report.html"
    html.write_text("<h1>Report</h1><p>Some <strong>important</strong> text.</p>"
                    "<ul><li>First item</li><li>Second item</li></ul>"
                    "<table><tr><th>Item</th><th>Cost</th></tr><tr><td>Ink</td><td>400</td></tr></table>")
    segment, = DocumentExtractor.iter_segments(str(html), "html", {}, layout_aware=True)
    assert [block.kind for block in segment.blocks] == ["heading", "paragraph", "list", "list", "table"]
    assert "Some important text." in segment.text
    pptx = tmp_path / "slides.pptx"
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    slide.shapes.title.text = "Expenses"
    slide.placeholders[1].text = "Paper costs 300."
    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    slide.shapes.title.text = "Revenue"
    slide.placeholders[1].text = "Revenue is 500."
    presentation.save(pptx)
    chunks = _chunks(DocumentExtractor.iter_segments(str(pptx), "pptx", {}, layout_aware=True))
    assert any(chunk["page_number"] == 1 and "Paper costs 300." in chunk["content"] for chunk in chunks)
    assert any(chunk["page_number"] == 2 and chunk["meta_data"]["section_heading"] == "Revenue" for chunk in chunks)


def test_markdown_tables_code_and_explicit_ocr_page_numbers():
    text = ("--- PAGE 3 (OCR) ---\n# Report\n| Item | Cost |\n| --- | --- |\n| Ink | 400 |\n\n"
            "```python\n# This is code\nprint(400)\n```\n--- PAGE 7 (OCR) ---\nFollow-up evidence.")
    chunks = ChunkerService.chunk_document(text, strategy="layout_recursive")
    assert {chunk["page_number"] for chunk in chunks} == {3, 7}
    assert any("| Ink | 400 |" in chunk["content"] and "table" in chunk["meta_data"]["block_types"] for chunk in chunks)
    assert any("# This is code" in chunk["content"] and "code" in chunk["meta_data"]["block_types"] for chunk in chunks)
    assert chunks[-1]["meta_data"]["section_heading"] == "Report"
