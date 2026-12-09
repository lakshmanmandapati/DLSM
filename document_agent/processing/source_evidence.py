"""Literal boundary validation shared by profiling and research."""

import re
import unicodedata


def standalone_literal(text: str, start: int, end: int) -> bool:
    """Reject common word, identifier, number and date fragments at literal edges."""
    left = text[max(0, start - 2):start][::-1]
    right = text[end:end + 2]
    for edge, neighbors in ((text[start], left), (text[end - 1], right)):
        neighbor, next_neighbor = neighbors[:1], neighbors[1:2]
        if not neighbor:
            continue
        if neighbor.isalnum() or neighbor == "_" or unicodedata.category(neighbor).startswith("M"):
            return False
        if neighbor in "-‐‑–−/.:," and next_neighbor.isalnum():
            return False
        if edge.isdigit() and (
            unicodedata.category(neighbor) == "Sc" or neighbor in "+-−%‰‱"
        ):
            return False
        if edge.isdigit() and neighbor in "\u00a0\u2009\u202f" and next_neighbor.isdigit():
            return False
    return True


def contains_source_literal(quote: str, value: str, *, before: str = "", after: str = "") -> bool:
    """Accept a verbatim literal only when its boundaries fit canonical text."""
    return bool(value) and any(
        standalone_literal(before + quote + after, len(before) + hit.start(), len(before) + hit.end())
        for hit in re.finditer(re.escape(value), quote)
    )
