"""Document structure retained before text is split into retrieval passages."""
import re
from collections import Counter
from dataclasses import dataclass
from statistics import median

import pymupdf
from bs4 import Comment, NavigableString, Tag
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.services.topics import section_heading


@dataclass(frozen=True)
class LayoutBlock:
    text: str
    kind: str = "paragraph"
    level: int = 1
    bbox: tuple[float, float, float, float] | None = None
    header: str | None = None
    rows: tuple[str, ...] = ()
    first_row: int = 1
    title: str = ""

    @classmethod
    def table(cls, rows, *, header=None, bbox=None, first_row=1, title=""):
        rows = tuple(rows)
        text = "\n".join(part for part in (title, header, *rows) if part is not None and part != "")
        return cls(text, "table", bbox=bbox, header=header, rows=rows, first_row=first_row, title=title)


def text_blocks(text: str) -> list[LayoutBlock]:
    """Recover sections, paragraphs and list items when only text is available."""
    blocks = []
    paragraph = []

    def flush():
        if paragraph:
            blocks.append(LayoutBlock("\n".join(paragraph)))
            paragraph.clear()

    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        if not line.strip():
            flush()
            continue
        fence = re.match(r"^\s*(`{3,}|~{3,})", line)
        if fence:
            flush()
            code = [line]
            closing = re.compile(rf"^\s*{re.escape(fence[1][0])}{{{len(fence[1])},}}\s*$")
            while index < len(lines):
                code.append(lines[index])
                index += 1
                if closing.match(code[-1]):
                    break
            blocks.append(LayoutBlock("\n".join(code), "code"))
            continue
        if ("|" in line and index < len(lines) and
                re.fullmatch(r"\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*", lines[index])):
            flush()
            header = line + "\n" + lines[index]
            index += 1
            rows = []
            while index < len(lines) and "|" in lines[index] and lines[index].strip():
                rows.append(lines[index])
                index += 1
            blocks.append(LayoutBlock.table(rows, header=header, first_row=3))
            continue
        markdown = re.match(r"^\s*(#{1,6})\s+", line)
        list_item = re.match(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)", line)
        if markdown or line.startswith("--- File: ") or (not list_item and section_heading(line)):
            flush()
            blocks.append(LayoutBlock(line, "heading", len(markdown[1]) if markdown else 1))
        elif list_item:
            flush()
            blocks.append(LayoutBlock(line, "list"))
        else:
            paragraph.append(line)
    flush()
    return blocks


def ocr_line_blocks(text: str) -> list[LayoutBlock]:
    """Keep recognized numbered table rows with their wrapped description lines."""
    blocks = []
    row_lines = []
    row_number = None

    def flush_row():
        if row_lines:
            blocks.append(LayoutBlock("\n".join(row_lines), "ocr_row"))
            row_lines.clear()

    for line in (text or "").splitlines():
        # OCR normally separates table columns with pipes, tabs or wide gaps.
        start = re.match(r"^\s*\|?\s*(\d+)\s*\||^\s*(\d+)(?:\t+| {2,})\S", line)
        if start:
            flush_row()
            row_number = start.group(1) or start.group(2)
            row_lines.append(line)
        elif row_lines and line.strip() and (
            line[:1].isspace()
            or re.match(rf"^\s*{row_number}\s+\S", line)
            or re.match(r"^\s*\|\s*\|", line)
            or (line.rstrip().endswith("|") and not re.match(r"^\s*\d+\s+", line))
        ):
            row_lines.append(line)
        else:
            flush_row()
            row_number = None
            if line.strip():
                blocks.append(LayoutBlock(line, "ocr"))
    flush_row()
    return blocks


def _reading_order(blocks: list[LayoutBlock], width: float) -> list[LayoutBlock]:
    """Read separated left and right columns in order, within full-width bands."""
    ordered = sorted(blocks, key=lambda block: (block.bbox[1], block.bbox[0]))
    middle = width / 2
    left = [block for block in ordered if block.bbox[2] <= middle]
    right = [block for block in ordered if block.bbox[0] >= middle]
    if not left or not right:
        return ordered
    # A genuine gutter separates the two columns. Wide blocks delimit bands.
    if min(block.bbox[0] for block in right) - max(block.bbox[2] for block in left) < 8:
        return ordered
    result = []
    band = []

    def flush():
        result.extend(block for block in band if block.bbox[2] <= middle)
        result.extend(block for block in band if block.bbox[0] >= middle)
        band.clear()

    for block in ordered:
        if block.bbox[0] < middle < block.bbox[2]:
            flush()
            result.append(block)
        else:
            # A section heading below both columns starts a new reading band.
            if (block.kind == "heading" and band and
                    any(item.bbox[2] <= middle for item in band) and
                    any(item.bbox[0] >= middle for item in band) and
                    max(item.bbox[3] for item in band) <= block.bbox[1]):
                flush()
            band.append(block)
    flush()
    return result


def _words(text: str) -> Counter:
    return Counter(re.findall(r"\S+", text))


def pdf_blocks(page) -> list[LayoutBlock]:
    """Retain native text boxes, heading typography and detected table rows."""
    raw = page.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
    text_blocks_raw = [block for block in raw["blocks"] if block["type"] == 0]
    sizes = [span["size"] for block in text_blocks_raw for line in block["lines"]
             for span in line["spans"] if span["text"].strip()]
    body_size = median(sizes) if sizes else 0
    blocks = []
    for block in text_blocks_raw:
        lines = []
        boxes = []
        for line in block["lines"]:
            spans = line["spans"]
            text = "".join(span["text"] for span in spans)
            if not text.strip():
                continue
            box = tuple(line["bbox"])
            if boxes:
                prior = boxes[-1]
                # PyMuPDF may put two lines from different columns in one
                # text block when they share a baseline. Keep their boxes apart.
                if ((prior[2] <= raw["width"] / 2 <= box[0]) or
                        (box[2] <= raw["width"] / 2 <= prior[0])):
                    blocks.append(LayoutBlock("\n".join(lines), bbox=_union(boxes)))
                    lines, boxes = [], []
            size = max(span["size"] for span in spans)
            bold = all(span["flags"] & pymupdf.TEXT_FONT_BOLD for span in spans if span["text"].strip())
            heading = len(text) <= 150 and (size >= body_size * 1.2 or (bold and section_heading(text)))
            if heading:
                if lines:
                    blocks.append(LayoutBlock("\n".join(lines), bbox=_union(boxes)))
                    lines, boxes = [], []
                level = 1 if size >= body_size * 1.5 else 2
                blocks.append(LayoutBlock(text, "heading", level, box))
            else:
                lines.append(text)
                boxes.append(box)
        if lines:
            blocks.append(LayoutBlock("\n".join(lines), bbox=_union(boxes)))

    # Use structured rows only when the detector accounts for the source words.
    # Otherwise retain the native boxes so a mistaken table detection loses no text.
    try:
        for table in page.find_tables().tables:
            rect = pymupdf.Rect(table.bbox)
            contained = [block for block in blocks if rect.contains(pymupdf.Rect(block.bbox))]
            cells = table.extract()
            rows = [" | ".join(cell or "" for cell in row) for row in cells]
            if not contained or not rows:
                continue
            source = _words("\n".join(block.text for block in contained))
            extracted = _words("\n".join(rows).replace(" | ", " "))
            if source - extracted:
                continue
            blocks = [block for block in blocks if block not in contained]
            blocks.append(LayoutBlock.table(rows[1:], header=rows[0], bbox=tuple(table.bbox), first_row=2))
    except Exception:
        # The plain layout blocks remain useful even if table recognition fails.
        pass
    return _reading_order(blocks, raw["width"])


def _union(boxes):
    return (min(box[0] for box in boxes), min(box[1] for box in boxes),
            max(box[2] for box in boxes), max(box[3] for box in boxes))


def docx_blocks(document):
    """Yield Word paragraphs and tables in their actual document order."""
    for item in document.iter_inner_content():
        if isinstance(item, Paragraph):
            if not item.text.strip():
                continue
            style = (item.style.name if item.style else "").lower()
            heading = re.match(r"heading\s*(\d+)", style)
            if heading or style == "title":
                yield LayoutBlock(item.text, "heading", int(heading[1]) if heading else 1)
            else:
                yield LayoutBlock(item.text, "list" if "list" in style else "paragraph")
        elif isinstance(item, Table):
            rows = [" | ".join(_cell_text(cell) for cell in row.cells) for row in item.rows]
            if rows:
                yield LayoutBlock.table(rows[1:], header=rows[0], first_row=2)


def _cell_text(cell) -> str:
    parts = []
    for item in cell.iter_inner_content():
        if isinstance(item, Paragraph):
            parts.append(item.text)
        elif isinstance(item, Table):
            parts.extend(" | ".join(_cell_text(child) for child in row.cells) for row in item.rows)
    return "\n".join(parts).strip()


def html_blocks(soup):
    """Retain HTML headings, paragraphs, lists and tables without duplicating nodes."""
    blocks = []
    pending = []

    def flush(kind="paragraph"):
        text = "".join(pending).strip()
        if text:
            blocks.append(LayoutBlock(text, kind))
        pending.clear()

    def walk(node):
        if isinstance(node, Comment):
            return
        if isinstance(node, NavigableString):
            pending.append(str(node))
            return
        if not isinstance(node, Tag) or node.name in {"script", "style", "template"}:
            return
        name = node.name
        if re.fullmatch(r"h[1-6]", name):
            flush()
            text = node.get_text(" ", strip=True)
            if text:
                blocks.append(LayoutBlock(text, "heading", int(name[1])))
        elif name == "table":
            flush()
            caption = node.find("caption", recursive=False)
            if caption and caption.get_text(strip=True):
                blocks.append(LayoutBlock(caption.get_text(" ", strip=True), "caption"))
            rows = [" | ".join(cell.get_text(" ", strip=True) for cell in row.find_all(["th", "td"], recursive=False))
                    for row in node.find_all("tr") if row.find_parent("table") is node]
            if rows:
                blocks.append(LayoutBlock.table(rows[1:], header=rows[0], first_row=2))
        elif name == "br":
            pending.append("\n")
        else:
            boundary = name in {"p", "li", "div", "section", "article", "blockquote", "pre", "title", "ul", "ol"}
            if boundary:
                flush()
            for child in node.children:
                walk(child)
            if boundary:
                flush("list" if name == "li" else "paragraph")

    walk(soup)
    flush()
    return blocks
