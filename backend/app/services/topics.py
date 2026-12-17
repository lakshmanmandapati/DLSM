"""Recognize structural headings for chunking and provide their search context."""

import re

INFORMATION_PROFILE_KEY = "information_profile"
INFORMATION_PROFILE_VERSION = 2
INFORMATION_JOB_KEY = "information_job"

_MARKDOWN = re.compile(r"^#{1,6}\s+(.+?)\s*#*$")
_NUMBERED = re.compile(r"^(?:section\s+\d+(?:\.\d+)*[.)]?|\d+(?:\.\d+)*[.)]|\d+(?:\.\d+)+)\s+(.+)$", re.IGNORECASE)
_HEADING_WORD = re.compile(r"[\w&'/-]+")
_HEADING_CONNECTORS = {"a", "and", "for", "in", "of", "or", "the", "to", "with"}


def section_heading(line: str) -> str | None:
    """Recognize explicit headings and short title-style lines from scans."""
    label = line.strip()
    if not label or len(label) > 100:
        return None
    markdown = _MARKDOWN.fullmatch(label)
    if markdown:
        return markdown[1].strip()
    numbered = _NUMBERED.fullmatch(label)
    title = (numbered[1] if numbered else label).rstrip(":")
    words = title.split()
    if not 1 <= len(words) <= 8 or not all(_HEADING_WORD.fullmatch(word) for word in words):
        return None
    if not title[0].isalpha():
        return None
    title_style = all(word[0].isupper() or word in _HEADING_CONNECTORS or word == "&" for word in words)
    if label.endswith(":") or (title_style and (len(words) > 1 or title.isupper())):
        return title
    return None


def label_key(label: str) -> str:
    return " ".join(label.casefold().split())


def with_section_context(content: str, metadata: dict | None) -> str:
    """Include section context for search while keeping the stored passage verbatim."""
    path = (metadata or {}).get("section_path")
    if path and len(path) > 1:
        return f"Section: {' > '.join(path)}\n\n{content}"
    heading = (metadata or {}).get("section_heading")
    if heading and section_heading(content.split("\n", 1)[0]) != heading:
        return f"Section: {heading}\n\n{content}"
    return content
