"""Token-bounded recursive splitting of structured document blocks."""
import re
from collections.abc import Callable, Iterator

from app.services.layout import LayoutBlock
from app.services.topics import section_heading

TokenCounter = Callable[[str], int]
_BOUNDARIES = (
    re.compile(r"\n\s*\n"),
    re.compile(r"(?<=[.!?。！？])\s+"),
    re.compile(r"\n"),
    re.compile(r"\s+"),
)


def recursive_parts(text: str, budget: int, count: TokenCounter, depth: int = 0) -> Iterator[str]:
    """Prefer paragraphs, sentences, lines and words, retaining separators."""
    if count(text) <= budget:
        if text:
            yield text
        return
    if depth < len(_BOUNDARIES):
        start = 0
        for match in _BOUNDARIES[depth].finditer(text):
            end = match.end()
            yield from recursive_parts(text[start:end], budget, count, depth + 1)
            start = end
        if start < len(text):
            yield from recursive_parts(text[start:], budget, count, depth + 1)
        return

    # Keep the original Unicode characters intact when a word is too large.
    start = 0
    while start < len(text):
        low, high = start + 1, min(len(text), start + budget * 16)
        while low <= high:
            middle = (low + high) // 2
            if count(text[start:middle]) <= budget:
                low = middle + 1
            else:
                high = middle - 1
        if high == start:
            raise ValueError("Chunk size is too small to encode a source character.")
        yield text[start:high]
        start = high


def _overlap(text: str, budget: int, count: TokenCounter) -> str:
    """Find a suffix at a sentence or word boundary within the overlap budget."""
    if budget <= 0:
        return ""
    for boundary in (_BOUNDARIES[1], _BOUNDARIES[3]):
        suffix = ""
        for match in reversed(list(boundary.finditer(text))):
            candidate = text[match.end():]
            if count(candidate) > budget:
                break
            if candidate:
                suffix = candidate
        if suffix:
            return suffix
    return ""


class LayoutRecursiveChunker:
    def __init__(self, size: int, overlap: int, count: TokenCounter):
        if size <= 0:
            raise ValueError("Chunk size must be positive.")
        self.size = size
        self.overlap = max(0, min(overlap, size - 1))
        self.count = count
        self.headings: list[tuple[int, str]] = []

    def feed(self, blocks: list[LayoutBlock], page: int, start_index: int) -> list[dict]:
        chunks = []
        section = []

        def emit(text: str, source_blocks: list[LayoutBlock], extra=None):
            if not text.strip():
                return
            metadata = {
                "token_count": self.count(text),
                "character_count": len(text),
                "block_types": list(dict.fromkeys(block.kind for block in source_blocks)),
            }
            if self.headings:
                metadata["section_heading"] = self.headings[-1][1]
                metadata["section_path"] = [label for _, label in self.headings]
            boxes = list(dict.fromkeys(block.bbox for block in source_blocks if block.bbox is not None))
            if boxes:
                metadata["bounding_boxes"] = [list(box) for box in boxes]
            if extra:
                metadata.update(extra)
            chunks.append({"content": text, "chunk_index": start_index + len(chunks),
                           "page_number": page, "meta_data": metadata})

        def flush():
            if section:
                for text, sources in self._pack(section):
                    emit(text, sources)
                section.clear()

        for block in blocks:
            if not block.text.strip():
                continue
            if block.kind == "heading":
                flush()
                while self.headings and self.headings[-1][0] >= block.level:
                    self.headings.pop()
                label = section_heading(block.text) or block.text.strip()
                if self.count(label) > 64:
                    label = next(recursive_parts(label, 64, self.count)).strip()
                self.headings.append((block.level, label))
            if block.kind == "table":
                flush()
                for text, first, last in self._table_chunks(block):
                    extra = {"table_rows": f"{first}-{last}"} if first is not None else {}
                    if block.header:
                        extra["table_header"] = block.header
                    emit(text, [block], extra)
            else:
                section.append(block)
        flush()
        return chunks

    def _pack(self, blocks: list[LayoutBlock]):
        """Pack complete blocks and their recursive fragments to the token budget."""
        current = ""
        spans = []
        for index, block in enumerate(blocks):
            text = ("\n\n" if index else "") + block.text
            if index and self.count(block.text) <= self.size < self.count(text):
                # A complete block that fits on its own must not be split just
                # because of the separator from the previous block.
                if current.strip():
                    yield current, list(dict.fromkeys(source for _, source in spans))
                current, spans = "", []
                text = block.text
            for part in recursive_parts(text, self.size, self.count):
                if self.count(current + part) > self.size:
                    if current.strip():
                        yield current, list(dict.fromkeys(source for _, source in spans))
                    carry = _overlap(current, self.overlap, self.count)
                    if carry and self.count(carry + part) <= self.size:
                        start = len(current) - len(carry)
                        spans = [(end - start, source) for end, source in spans if end > start]
                        current = carry
                    else:
                        current, spans = "", []
                current += part
                if spans and spans[-1][1] is block:
                    spans[-1] = (len(current), block)
                else:
                    spans.append((len(current), block))
        if current.strip():
            yield current, list(dict.fromkeys(source for _, source in spans))

    def _table_chunks(self, block: LayoutBlock):
        """Pack whole rows with their header, recursively splitting oversized rows."""
        title = block.title
        header = block.header or ""
        prefix = "\n".join(part for part in (title, header) if part)
        if not any(row.strip() for row in block.rows):
            for part in recursive_parts(block.text, self.size, self.count):
                yield part, None, None
            return
        repeated = prefix + "\n" if prefix else ""
        # Large headers are still indexed in full. Reserve room for data rows.
        if self.count(repeated) >= self.size // 2:
            for part in recursive_parts(prefix, self.size, self.count):
                yield part, None, None
            repeated = ""
        row_budget = max(1, self.size - self.count(repeated) - 1) if repeated else self.size
        current = repeated
        first = last = None
        prefix_emitted = not repeated
        for number, row in enumerate(block.rows, block.first_row):
            if not row.strip():
                continue
            row_text = row + "\n"
            parts = (row_text,) if self.count(repeated + row_text) <= self.size else recursive_parts(
                row_text, row_budget, self.count
            )
            for part in parts:
                if self.count(current + part) > self.size and first is not None:
                    yield current, first, last
                    prefix_emitted = True
                    current, first = repeated, None
                if self.count(current + part) > self.size:
                    # Token counts can vary when strings are joined; preserve the row.
                    if not prefix_emitted:
                        yield prefix, None, None
                        prefix_emitted = True
                    for fragment in recursive_parts(part, self.size, self.count):
                        yield fragment, number, number
                    continue
                if first is None:
                    first = number
                last = number
                current += part
        if first is not None:
            yield current, first, last
