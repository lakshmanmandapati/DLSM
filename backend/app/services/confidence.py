"""Gives every answer a CONFIDENCE verdict -- high, medium or low -- and the reasons for it, so the reader..."""
import re
from typing import Any, Dict, Iterable, List, Optional

from app.services.llm import NOT_FOUND_ANSWER

STRONG_MATCH = 0.55
MODERATE_MATCH = 0.35

HIGH_SCORE = 0.65
HIGH_MIN_RETRIEVAL = 0.45
HIGH_MIN_COVERAGE = 0.8
MEDIUM_SCORE = 0.40

INVENTED_CITATION_PENALTY = 0.15
SINGLE_SOURCE_PENALTY = 0.05

_MARKER = re.compile(
    r"\[(\d+(?:\s*,\s*\d+)*)\]|【(\d+(?:\s*,\s*\d+)*)】"
)
_FENCE = re.compile(r"```.*?(```|$)", re.DOTALL)
_TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)*\|?\s*$")
_SENTENCE_BOUNDARY = re.compile(
    r"(?<=[.!?])\s+(?!(?:\[|【))"
    r"|(?<=[\]】])\s+(?=[A-Z])"
)
_ABBREVIATION = re.compile(r"\b(?:nos?|mr|mrs|ms|dr|st|p|pp|vs|etc|e\.g|i\.e)\.$", re.IGNORECASE)
_INITIAL = re.compile(r"\b[A-Z]\.$")
_QUOTED_TEXT = re.compile(r'"[^"\n]*"|“[^”\n]*”')
_COVERAGE_FOOTER = re.compile(
    r"\n\n\*\*Search coverage:\*\* \d+ cited document\(s\), "
    r"\d+ distinct passages retrieved from \d+ document\(s\)\."
    r"(?: The inventory (?:listed|displayed the first) \d+ files in scope\.)?\s*$"
)
_SECTION_LABELS = {
    "scope", "summary", "overview", "method", "methodology", "results",
    "analysis", "comparison", "financial comparison", "calculations",
    "calculation formulas", "formulas", "conclusion", "conclusions",
    "sources", "limitations", "findings", "conflicts", "conflicting figures",
    "year-over-year growth", "earnings growth", "major changes",
    "files of this type found in the uploaded collection",
    "documents of this type found in the uploaded collection",
}


def is_section_label(text: str) -> bool:
    """Recognize common non-factual report labels, including bold labels."""
    return text.strip().strip("*_").strip().rstrip(".:").casefold() in _SECTION_LABELS


def claims_in(answer: str) -> List[str]:
    """Split an answer into the units that should each carry a citation."""
    text = _FENCE.sub("", answer or "")
    claims: List[str] = []
    units: List[tuple[str, bool]] = []
    paragraph: List[str] = []
    bullet: List[str] = []
    lines = text.splitlines()

    def flush_paragraph() -> None:
        if paragraph:
            units.append((" ".join(part.rstrip("\\").strip() for part in paragraph if part.strip()), False))
            paragraph.clear()

    def flush_bullet() -> None:
        if bullet:
            units.append((" ".join(part.rstrip("\\").strip() for part in bullet if part.strip()), False))
            bullet.clear()

    in_table = False
    for index, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line:
            flush_bullet()
            flush_paragraph()
            in_table = False
            continue
        if ("|" in line and index + 1 < len(lines)
                and _TABLE_SEPARATOR.fullmatch(lines[index + 1].strip())):
            flush_bullet()
            flush_paragraph()
            in_table = True
            continue
        if in_table and _TABLE_SEPARATOR.fullmatch(line):
            continue
        if in_table and "|" in line:
            if any(cell.strip() for cell in line.strip("|").split("|")):
                units.append((line, True))
            continue
        in_table = False
        if line.startswith("#") or set(line) <= set("-*_=: ") or is_section_label(line):
            flush_bullet()
            flush_paragraph()
            continue
        # A bold label ending in a colon is a heading. A bold factual
        # statement (with or without a citation) must still be assessed.
        if line.startswith("**") and line.endswith(":**"):
            flush_bullet()
            flush_paragraph()
            continue

        if re.match(r"^(?:[-*+]\s+|\d+[.)]\s+)", line):
            flush_paragraph()
            flush_bullet()
            bullet.append(re.sub(r"^(?:[-*+]\s+|\d+[.)]\s+)", "", line))
            continue
        if bullet and (raw_line[:1].isspace() or bullet[-1].rstrip().endswith("\\")):
            bullet.append(line)
            continue
        flush_bullet()
        paragraph.append(line)

    flush_bullet()
    flush_paragraph()

    for unit, table_row in units:
        if table_row:
            claims.append(unit)
            continue
        # Removing emphasis allows punctuation inside bold/italic text to end
        # a claim. Keep the source markers and common abbreviations intact.
        unit = re.sub(r"[*`]+|(?<!\w)_+|_+(?!\w)", "", unit)
        quote_spans = [match.span() for match in _QUOTED_TEXT.finditer(unit)]
        start = 0
        for boundary in _SENTENCE_BOUNDARY.finditer(unit):
            if any(left < boundary.start() < right for left, right in quote_spans):
                continue
            preceding = unit[start:boundary.start()].strip()
            if _ABBREVIATION.search(preceding):
                continue
            # Bibliographic initials are often followed by another name or
            # conjunction, e.g. "Watson, John B. and Watson, Rosalie R.".
            if _INITIAL.search(preceding) and re.match(r"(?:[A-Z][A-Za-z]+|[A-Z]\.|and\b)", unit[boundary.end():]):
                continue
            if preceding.endswith(("]", "】")) and not re.search(r"[.!?]\s*(?:\[|【)", preceding):
                continue
            if preceding and not is_section_label(preceding):
                claims.append(preceding)
            start = boundary.end()
        remaining = unit[start:].strip()
        if remaining and not is_section_label(remaining):
            claims.append(remaining)
    return claims


def cited_numbers(text: str) -> List[int]:
    numbers: List[int] = []
    for match in _MARKER.finditer(_FENCE.sub("", text or "")):
        group = match.group(1) or match.group(2)
        numbers.extend(int(n) for n in re.split(r"\s*,\s*", group))
    return numbers


def assess(
    answer: str,
    citations: Iterable[Dict[str, Any]],
    *,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """The confidence verdict for one answer."""
    entries = [
        c.model_dump() if hasattr(c, "model_dump") else dict(c) for c in citations or []
    ]
    numbers = {int(c.get("number", 0)) for c in entries}
    reasons: List[Dict[str, Any]] = []

    if model == "error":
        return _verdict("low", 0.0, 0.0, 0.0, [{"code": "model_error"}])
    stripped = _COVERAGE_FOOTER.sub("", (answer or "").strip())
    partial = stripped.startswith("**Partial answer.** Some requested findings could not be verified.\n\n")
    if partial:
        stripped = stripped.split("\n\n", 1)[1]
    if not entries or stripped == NOT_FOUND_ANSWER:
        return _verdict("low", 0.0, 0.0, 0.0, [{"code": "no_sources" if not entries else "not_found"}])

    scores = sorted((float(c.get("score") or 0.0) for c in entries), reverse=True)
    searched = [s for s in scores if s > 0]
    if searched:
        top3 = searched[:3]
        retrieval = 0.6 * searched[0] + 0.4 * (sum(top3) / len(top3))
        if searched[0] >= STRONG_MATCH:
            reasons.append({"code": "strong_match", "value": round(searched[0], 2)})
        elif searched[0] >= MODERATE_MATCH:
            reasons.append({"code": "moderate_match", "value": round(searched[0], 2)})
        else:
            reasons.append({"code": "weak_match", "value": round(searched[0], 2)})
    else:
        retrieval = 0.5
        reasons.append({"code": "read_sections"})
    retrieval = max(0.0, min(1.0, retrieval))

    claims = claims_in(stripped)
    cited_anywhere = cited_numbers(stripped)
    invented = sorted({n for n in cited_anywhere if n not in numbers})
    if claims:
        covered = sum(1 for claim in claims if any(n in numbers for n in cited_numbers(claim)))
        coverage = covered / len(claims)
    else:
        coverage = 1.0 if any(n in numbers for n in cited_anywhere) else 0.0

    if model == "mock":
        reasons.append({"code": "demo_mode"})
    elif coverage >= 0.8:
        reasons.append({"code": "well_cited", "value": round(coverage, 2)})
    elif coverage >= 0.4:
        reasons.append({"code": "partly_cited", "value": round(coverage, 2)})
    else:
        reasons.append({"code": "few_citations", "value": round(coverage, 2)})
    if partial:
        reasons.append({"code": "partial_answer"})

    distinct_sources = {
        str(c.get("document_id") or c.get("filename") or "")
        for c in entries
        if int(c.get("number", 0)) in cited_anywhere
    }

    score = 0.5 * retrieval + 0.5 * coverage
    if invented:
        score -= INVENTED_CITATION_PENALTY
        reasons.append({"code": "invented_citations", "value": len(invented)})
    if len(distinct_sources) == 1:
        score -= SINGLE_SOURCE_PENALTY
        reasons.append({"code": "single_source"})
    elif len(distinct_sources) > 1:
        reasons.append({"code": "multiple_sources", "value": len(distinct_sources)})
    score = max(0.0, min(1.0, score))

    if (model != "mock" and score >= HIGH_SCORE
            and retrieval >= HIGH_MIN_RETRIEVAL and coverage >= HIGH_MIN_COVERAGE):
        level = "high"
    elif score >= MEDIUM_SCORE:
        level = "medium"
    else:
        level = "low"
    return _verdict(level, score, retrieval, coverage, reasons)


def _verdict(
    level: str, score: float, retrieval: float, coverage: float, reasons: List[Dict[str, Any]]
) -> Dict[str, Any]:
    return {
        "level": level,
        "score": round(score, 3),
        "retrieval": round(retrieval, 3),
        "coverage": round(coverage, 3),
        "reasons": reasons,
    }
