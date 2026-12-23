"""Request-local source registry, evidence checks, and decimal arithmetic."""

import json
import re
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP, localcontext
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.services.confidence import _TABLE_SEPARATOR, cited_numbers, claims_in
from app.services.llm import NOT_FOUND_ANSWER


Operation = Literal["sum", "difference", "product", "divide", "average", "percentage", "percent_of", "percent_change"]
MAX_OPERANDS = 20
MAX_QUOTE_LENGTH = 1500

_DECIMAL = r"[+\-−]?(?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d+)?"
_NUMBER = re.compile(rf"(?<![\w.]){_DECIMAL}(?!\w|\.\d)")
_CITATION = re.compile(r"\[\d+(?:\s*,\s*\d+)*\](?:\([^\n)]*\))?|【\d+(?:\s*,\s*\d+)*】")
_CHART = re.compile(r"```chart\s*\n(.*?)\n\s*```", re.DOTALL)

# These sentences describe the retrieval process, rather than document content.
# Replace model-written counts with the actual run's coverage metadata.
_INVENTORY_INTRO = re.compile(
    r"(?:\d+|[a-z]+)\s+(?:documents|files|reports)\s+of this type\s+"
    r"(?:are present|were found|were identified)\s+in\s+(?:the\s+)?"
    r"(?:uploaded files|uploaded collection|repository)"
    r"(?:\s*\(the repository lists \d+ files in total\))?\s*[:.]?",
    re.IGNORECASE,
)
_COUNT = r"(?:\d[\d,]*|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)"
_INVENTORY_SCOPE = r"(?:repository|uploaded collection|document collection|uploaded files|collection)"
_SCOPED_FILES = (
    r"(?:(?:uploaded|listed|retrieved|matching|relevant|identified)\s+(?:files|documents|reports)"
    rf"(?:\s+(?:in|from)\s+(?:the\s+)?{_INVENTORY_SCOPE})?"
    rf"|[\w -]{{1,60}}\s+(?:in|from)\s+(?:the\s+)?{_INVENTORY_SCOPE})"
)
_REPOSITORY_COUNT = re.compile(
    rf"(?:(?:the|this)\s+{_INVENTORY_SCOPE}\s+(?:contains|holds|includes|lists|has)\s+{_COUNT}\b"
    rf"|(?:there\s+(?:are|were)|(?:i|we)\s+(?:found|identified|retrieved|reviewed|located))\s+{_COUNT}\s+{_SCOPED_FILES}\b"
    rf"|(?:the\s+)?{_COUNT}\s+{_SCOPED_FILES}\s+"
    r"(?:are|were|have been|contain|include|correspond to|carry|bear|match|were found)\b).*",
    re.IGNORECASE,
)
_COVERAGE_LIMITATION = re.compile(
    r"(?:the|this)\s+(?:list|answer|analysis|comparison)\s+"
    r"(?:reflects|covers|is based on|is limited to|includes)\s+(?:only\s+)?(?:the\s+)?"
    r"(?:(?:retrieved|reviewed)\s+(?:passages|excerpts|documents)|(?:passages|excerpts|documents)\s+(?:retrieved|reviewed))"
    r"(?:\s+(?:in|during)\s+(?:this|the)\s+(?:search|run|analysis))?"
    r"(?:\s+and\s+(?:is\s+not|may\s+not\s+be)\s+(?:(?:an?\s+)?(?:exhaustive|complete)"
    r"(?:\s+(?:inventory|list|review)(?:\s+of\s+(?:all|every)\s+[\w -]+)?)?))?\s*\.?",
    re.IGNORECASE,
)
# Semantic retrieval can find related wording without proving that an exact
# phrase is absent from every file in a repository. Drop these corpus-wide
# negative claims before validation; the answer can still report the actual
# matching passage with its normal source citation.
_EXACT_PHRASE_ABSENCE = re.compile(
    r'\bno\s+(?:document|file|report|passage)\s+(?:in|from)\s+'
    r'(?:the\s+)?(?:uploaded\s+files|uploaded\s+collection|repository|document\s+collection)\s+'
    r'(?:uses|contains|includes|mentions|has)\s+the\s+exact\s+'
    r'(?:phrase|term|wording)\s+["“].*?["”]\s*\.?',
    re.IGNORECASE,
)
_VERIFIED_EXACT_ABSENCE = re.compile(
    r'no case-insensitive exact occurrence of\s+["“](.*?)["”]\s+was found in '
    r'the extracted text of all\s+(\d+)\s+completed documents in scope\.?',
    re.IGNORECASE,
)
_MISSING_VALUE_NOTE = re.compile(
    r"(?:the\s+)?(?:page counts?|dates?|values?|figures?|numbers?|amounts?|details?|information|entries)"
    r"(?:\s+for\s+(?:these|those|the)\s+(?:files|documents|reports|items))?\s+"
    r"(?:are|is|were|was)\s+(?:unavailable|not available|not found|not provided|not stated)\s+"
    r"(?:from|in)\s+(?:the\s+)?(?:retrieved|available|provided)\s+(?:text|passages|excerpts|evidence|sources)\s*\.?",
    re.IGNORECASE,
)


class EvidenceError(ValueError):
    """A proposed finding, calculation, or answer failed a source check."""


class CalculationOperand(BaseModel):
    citation: int = Field(ge=1, description="Number of a retrieved excerpt.")
    quote: str = Field(min_length=1, max_length=MAX_QUOTE_LENGTH, description="Verbatim passage containing the value.")
    value: str = Field(min_length=1, max_length=48, description="Numeric value as a decimal, with optional grouping commas.")


class CalculationReference(BaseModel):
    calculation_id: int = Field(ge=1, description="ID of a previous verified calculation in this run.")


CalculationInput = CalculationOperand | CalculationReference


@dataclass(frozen=True)
class Calculation:
    id: int
    operation: Operation
    value: Decimal
    citations: frozenset[int]

    @property
    def text(self) -> str:
        return format(self.value, "f")


def _normalized_quote(text: str) -> str:
    return " ".join(text.split())


def _decimal(text: str) -> Decimal:
    return Decimal(text.replace(",", "").replace("−", "-"))


def _numbers(text: str) -> set[Decimal]:
    return {_decimal(match.group()) for match in _NUMBER.finditer(text)}


@dataclass
class EvidenceLedger:
    """Stable citation numbers and checked findings belonging to one answer."""

    chunks: dict[int, dict[str, Any]] = field(default_factory=dict)
    numbers_by_chunk: dict[Any, int] = field(default_factory=dict)
    findings: set[tuple[int, str]] = field(default_factory=set)
    calculations: list[Calculation] = field(default_factory=list)
    listed_metadata: str = ""
    listed_file_count: int | None = None
    listing_truncated: bool = False
    listed_documents: dict[Any, dict[str, Any]] = field(default_factory=dict)
    exact_phrase_checks: dict[str, dict[str, Any]] = field(default_factory=dict)
    checked_claims: list[tuple[str, frozenset[int]]] = field(default_factory=list)
    numeric_sources: dict[int, set[Decimal]] = field(default_factory=dict)

    def register(self, chunks: list[dict[str, Any]]) -> list[int]:
        numbers = []
        for chunk in chunks:
            key = chunk["chunk_id"]
            if key not in self.numbers_by_chunk:
                number = len(self.chunks) + 1
                self.numbers_by_chunk[key] = number
                self.chunks[number] = {**chunk, "number": number}
            numbers.append(self.numbers_by_chunk[key])
        return numbers

    def citation_chunks(self) -> list[dict[str, Any]]:
        return list(self.chunks.values())

    def normalize_coverage(self, answer: str) -> tuple[str, bool]:
        """Remove standalone run-scope claims that can be replaced by actual metadata."""
        lines = []
        replaced = False
        fenced = False
        for line in answer.splitlines():
            stripped = line.strip()
            if stripped.startswith("```"):
                fenced = not fenced
            text = re.sub(r"^(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+)", "", stripped).strip("*_ ")
            if not fenced and _EXACT_PHRASE_ABSENCE.search(text):
                text = _EXACT_PHRASE_ABSENCE.sub("", text).strip()
                replaced = True
                if not text:
                    continue
                # Keep the rest of a paragraph when a supported matching term
                # follows the unsupported repository-wide absence statement.
                line = text
            inventory = self.listed_file_count is not None and (
                _INVENTORY_INTRO.fullmatch(text)
                or (_REPOSITORY_COUNT.fullmatch(text) and len(claims_in(text)) == 1)
            )
            if not fenced and (
                inventory
                or _COVERAGE_LIMITATION.fullmatch(text)
            ):
                replaced = True
                continue
            lines.append(line)
        normalized = "\n".join(lines).strip()
        # Inventory can itself be the requested answer. Keep it for the normal
        # evidence check if removing scope statements would remove all citations.
        if replaced and not cited_numbers(normalized):
            return answer, False
        return normalized, replaced

    def coverage_note(self, answer: str) -> str:
        """Describe actual cited and retrieved scope, independent of model claims."""
        cited_documents = {
            self.chunks[number]["document_id"]
            for number in cited_numbers(answer) if number in self.chunks
        }
        retrieved_documents = {chunk["document_id"] for chunk in self.chunks.values()}
        note = (
            f"**Search coverage:** {len(cited_documents)} cited document(s), "
            f"{len(self.chunks)} distinct passages retrieved from {len(retrieved_documents)} document(s)."
        )
        if self.listed_file_count is not None:
            if self.listing_truncated:
                note += f" The inventory displayed the first {self.listed_file_count} files in scope."
            else:
                note += f" The inventory listed {self.listed_file_count} files in scope."
        return note

    def _checked_quote(self, citation: int, quote: str) -> str:
        source = self.chunks.get(citation)
        if source is None:
            raise EvidenceError(f"Excerpt [{citation}] has not been retrieved in this run.")
        normalized = _normalized_quote(quote)
        if not normalized or normalized not in _normalized_quote(source.get("content") or ""):
            raise EvidenceError(f"The quote does not appear in excerpt [{citation}]. Copy the source text exactly.")
        return normalized

    def verify_quote(self, citation: int, quote: str) -> None:
        self.findings.add((citation, self._checked_quote(citation, quote)))

    def _quote_contains_value(self, citation: int, quote: str, value: Decimal) -> bool:
        """Match a complete number inside an occurrence of the quoted source text."""
        source = _normalized_quote(self.chunks[citation]["content"])
        positions = [match.span() for match in _NUMBER.finditer(source) if _decimal(match.group()) == value]
        return any(
            occurrence.start() <= start and end <= occurrence.end()
            for occurrence in re.finditer(re.escape(quote), source)
            for start, end in positions
        )

    def calculate(self, operation: Operation, operands: list[CalculationInput], decimal_places: int) -> Calculation:
        """Compute from quoted source values, committing findings only after success."""
        if not 2 <= len(operands) <= MAX_OPERANDS:
            raise EvidenceError(f"Supply between 2 and {MAX_OPERANDS} source operands.")
        if operation in ("difference", "divide", "percentage", "percent_of", "percent_change") and len(operands) != 2:
            raise EvidenceError(f"{operation} requires exactly two operands.")
        if not 0 <= decimal_places <= 8:
            raise EvidenceError("decimal_places must be between 0 and 8.")

        values, findings = [], []
        citations = set()
        for operand in operands:
            if isinstance(operand, CalculationReference):
                if operand.calculation_id > len(self.calculations):
                    raise EvidenceError("The referenced calculation has not been verified in this run.")
                previous = self.calculations[operand.calculation_id - 1]
                values.append(previous.value)
                citations.update(previous.citations)
                continue
            quote = self._checked_quote(operand.citation, operand.quote)
            if re.fullmatch(_DECIMAL, operand.value.strip()) is None:
                raise EvidenceError("Each operand must be a plain decimal number.")
            value = _decimal(operand.value.strip())
            if not self._quote_contains_value(operand.citation, quote, value):
                raise EvidenceError(f"The operand value is absent from the quoted text in [{operand.citation}].")
            values.append(value)
            findings.append((operand.citation, quote))
            citations.add(operand.citation)

        # Source values are length-bounded. Use enough precision for products
        # and apply explicit, deterministic rounding only to the final value.
        with localcontext() as context:
            context.prec = MAX_OPERANDS * 48 + 16
            if operation == "sum":
                result = sum(values, Decimal(0))
            elif operation == "average":
                result = sum(values, Decimal(0)) / len(values)
            elif operation == "product":
                result = Decimal(1)
                for value in values:
                    result *= value
            elif operation == "difference":
                result = values[0] - values[1]
            elif operation == "percent_of":
                result = values[0] * values[1] / 100
            else:
                denominator = values[0] if operation == "percent_change" else values[1]
                if not denominator:
                    raise EvidenceError("Cannot divide by zero.")
                if operation == "percent_change":
                    result = (values[1] - values[0]) / denominator * 100
                elif operation == "percentage":
                    result = values[0] / denominator * 100
                else:
                    result = values[0] / denominator
            if result and result.adjusted() >= 80:
                raise EvidenceError("Calculation result is too large to return as a document value.")
            result = result.quantize(Decimal(1).scaleb(-decimal_places), rounding=ROUND_HALF_UP)

        calculation = Calculation(len(self.calculations) + 1, operation, result, frozenset(citations))
        self.findings.update(findings)
        self.calculations.append(calculation)
        return calculation

    def calculate_year_over_year(
        self, operands: list[CalculationOperand], decimal_places: int
    ) -> list[Calculation]:
        """Calculate each adjacent year's growth in one checked operation."""
        if not 2 <= len(operands) <= MAX_OPERANDS:
            raise EvidenceError(f"Supply between 2 and {MAX_OPERANDS} year values.")
        if not 0 <= decimal_places <= 8:
            raise EvidenceError("decimal_places must be between 0 and 8.")

        values, findings = [], []
        operand_citations = []
        for operand in operands:
            quote = self._checked_quote(operand.citation, operand.quote)
            if re.fullmatch(_DECIMAL, operand.value.strip()) is None:
                raise EvidenceError("Each year value must be a plain decimal number.")
            value = _decimal(operand.value.strip())
            if not self._quote_contains_value(operand.citation, quote, value):
                raise EvidenceError(f"The value is absent from its quoted source in [{operand.citation}].")
            values.append(value)
            operand_citations.append(operand.citation)
            findings.append((operand.citation, quote))

        calculations = []
        with localcontext() as context:
            context.prec = MAX_OPERANDS * 48 + 16
            for previous, current in zip(values, values[1:], strict=False):
                index = len(calculations)
                if not previous:
                    raise EvidenceError("Cannot calculate growth from a zero prior-year value.")
                result = ((current - previous) / previous * 100).quantize(
                    Decimal(1).scaleb(-decimal_places), rounding=ROUND_HALF_UP
                )
                calculations.append(
                    Calculation(len(self.calculations) + len(calculations) + 1,
                                "percent_change", result,
                                frozenset((operand_citations[index], operand_citations[index + 1])))
                )

        self.findings.update(findings)
        self.calculations.extend(calculations)
        return calculations

    def _supported_numbers(self, citations: set[int]) -> set[Decimal]:
        values = set()
        for number in citations:
            if number not in self.numeric_sources:
                self.numeric_sources[number] = _numbers(self.chunks[number].get("content") or "")
            values.update(self.numeric_sources[number])
        values.update(calc.value for calc in self.calculations if calc.citations <= citations)
        return values

    def _unsupported_numbers(
        self, claim: str, citations: set[int], table_headers: list[str] | None = None
    ) -> set[Decimal]:
        text = _CITATION.sub("", claim)
        matching_documents = {}
        for number in citations:
            source = self.chunks[number]
            if source.get("filename"):
                if source["filename"] in claim and source["document_id"] in self.listed_documents:
                    matching_documents[source["document_id"]] = self.listed_documents[source["document_id"]]
                text = text.replace(source["filename"], "")
            if source.get("page_number") is not None:
                text = re.sub(rf"\b(?:page|pp?\.)\s+{source['page_number']}\b", "", text, flags=re.I)
        # A file's own listed metadata can support an inventory row. Restrict
        # permission to the documented field and the cited file, not arbitrary
        # matching numbers elsewhere in the answer.
        if len(matching_documents) == 1:
            metadata = next(iter(matching_documents.values()))
            page_count = metadata.get("page_count")
            if page_count is not None:
                text = re.sub(rf"\b{page_count}\s+(?:PDF\s+)?pages?\b", "", text, flags=re.I)
            if table_headers:
                cells = self._table_cells(text)
                if len(cells) == len(table_headers):
                    filename_words = re.sub(r"[_-]+", " ", metadata["filename"])
                    years = re.findall(r"\b(?:18|19|20)\d{2}\b", filename_words)
                    for index, heading in enumerate(table_headers):
                        if page_count is not None and re.fullmatch(r"(?:pdf\s+)?pages?|page count|number of pages", heading, re.I):
                            if cells[index].strip() == str(page_count):
                                cells[index] = ""
                        if re.search(r"\b(?:year|date|issue|title)\b", heading, re.I):
                            for year in years:
                                cells[index] = re.sub(rf"\b{year}\b", "", cells[index])
                    text = "|".join(cells)
        return _numbers(text) - self._supported_numbers(citations)

    @staticmethod
    def _table_cells(row: str) -> list[str]:
        return [cell.strip().strip("*_").strip() for cell in re.split(r"(?<!\\)\|", row.strip().strip("|"))]

    def _table_headers(self, answer: str) -> dict[str, list[str]]:
        headers_by_row = {}
        headers = None
        lines = answer.splitlines()
        for index, raw_line in enumerate(lines):
            line = raw_line.strip()
            if "|" in line and index + 1 < len(lines) and _TABLE_SEPARATOR.fullmatch(lines[index + 1].strip()):
                headers = self._table_cells(line)
            elif headers and _TABLE_SEPARATOR.fullmatch(line):
                continue
            elif headers and "|" in line:
                headers_by_row[line] = headers
            else:
                headers = None
        return headers_by_row

    def check_answer(self, answer: str) -> None:
        """Check citation availability and explicit numeric claims before release."""
        self.checked_claims.clear()
        if answer == NOT_FOUND_ANSWER:
            return

        references = set(cited_numbers(answer))
        unknown = references - self.chunks.keys()
        if unknown:
            raise EvidenceError(f"Unknown citation numbers: {sorted(unknown)}. Use only current-run excerpts.")

        # File discovery can answer inventory questions from the actual listing,
        # including documents that are still processing and have no passages.
        if not references and self.listed_metadata and not self.chunks:
            inventory_numbers = _numbers(self.listed_metadata)
            if any(_numbers(claim) - inventory_numbers for claim in claims_in(answer)):
                raise EvidenceError("Numeric file metadata must come from the actual document listing.")
            return
        claims = claims_in(answer)
        if not claims:
            raise EvidenceError("Introduce the answer with a statement citing the relevant passages.")
        exact_only = all(self._is_verified_exact_absence(claim) for claim in claims)
        if not references and not exact_only:
            raise EvidenceError("A document answer needs a citation from a search or passage read.")

        checked = []
        issues = []
        table_headers = self._table_headers(answer)
        for claim in claims:
            citations = set(cited_numbers(claim))
            if not citations:
                if self._is_verified_exact_absence(claim):
                    checked.append((claim, frozenset()))
                    continue
                if _MISSING_VALUE_NOTE.fullmatch(claim):
                    continue
                excerpt = " ".join(claim.split())[:180]
                issues.append(f"Cite each factual sentence, bullet, or table row. Uncited claim: {excerpt}")
                continue
            if any(not (self.chunks[number].get("content") or "").strip() for number in citations):
                issues.append("Citations must refer to nonempty retrieved passages.")
                continue
            unsupported = self._unsupported_numbers(claim, citations, table_headers.get(claim))
            if unsupported:
                excerpt = " ".join(claim.split())[:180]
                issues.append(
                    f"Numeric value(s) {', '.join(format(value, 'f') for value in sorted(unsupported))} "
                    f"are not in the cited evidence for claim: {excerpt}. "
                    "Use the source value or verified calculation, then cite its supporting passages."
                )
                continue
            checked.append((claim, frozenset(citations)))

        if issues:
            raise EvidenceError("\n".join(issues[:12]))

        for block in _CHART.findall(answer):
            try:
                chart = json.loads(block, parse_float=Decimal, parse_int=Decimal)
                values = [value for series in chart["series"] for value in series["values"]]
            except (ValueError, TypeError, KeyError) as exc:
                raise EvidenceError("The chart must contain valid JSON series and values.") from exc
            supported = self._supported_numbers(references)
            if any(not isinstance(value, Decimal) or value not in supported for value in values):
                raise EvidenceError("Every chart value must be a number backed by cited evidence or a checked calculation.")
        self.checked_claims = checked

    def _is_verified_exact_absence(self, claim: str) -> bool:
        """Allow an uncited negative only when the exact-text tool proved it."""
        cleaned = _CITATION.sub("", claim).strip()
        match = _VERIFIED_EXACT_ABSENCE.fullmatch(cleaned)
        if not match:
            return False
        phrase = " ".join(match.group(1).split()).casefold()
        check = self.exact_phrase_checks.get(phrase)
        return bool(
            check
            and check.get("complete")
            and check.get("document_count") == int(match.group(2))
            and not check.get("hits")
        )

    def recover_answer(self, draft: str) -> str | None:
        """Retain independently checked statements and table rows from a failed draft."""
        def passes(text: str) -> bool:
            if not cited_numbers(text):
                return False
            try:
                self.check_answer(text)
            except EvidenceError:
                return False
            return bool(self.checked_claims)

        recovered = []
        # A chart or other fenced block needs its surrounding citations. Omit
        # these blocks during recovery rather than lifting them out of context.
        prose = re.sub(r"```.*?(?:```|$)", "", draft, flags=re.DOTALL)
        for block in re.split(r"\n\s*\n", prose):
            if passes(block):
                recovered.append(block.strip())
                continue
            lines = block.splitlines()
            index = 0
            text_lines = []
            while index < len(lines):
                if (index + 1 < len(lines) and "|" in lines[index]
                        and _TABLE_SEPARATOR.fullmatch(lines[index + 1].strip())):
                    recovered.extend(claim for claim in claims_in("\n".join(text_lines)) if passes(claim))
                    text_lines = []
                    header = "\n".join(lines[index:index + 2])
                    rows = []
                    index += 2
                    while index < len(lines) and "|" in lines[index]:
                        row = lines[index]
                        if passes(f"{header}\n{row}"):
                            rows.append(row)
                        else:
                            citations = set(cited_numbers(row))
                            if citations and citations <= self.chunks.keys():
                                cells = re.split(r"(?<!\\)\|", row.strip().strip("|"))
                                unsupported = self._unsupported_numbers(
                                    row, citations, self._table_cells(header.splitlines()[0])
                                )
                                if not (_numbers(_CITATION.sub("", cells[0])) & unsupported):
                                    repaired = [cells[0], *[
                                        " Unavailable " if _numbers(_CITATION.sub("", cell)) & unsupported else cell
                                        for cell in cells[1:]
                                    ]]
                                    amended = "|" + "|".join(repaired) + "|"
                                    if passes(f"{header}\n{amended}"):
                                        rows.append(amended)
                        index += 1
                    if rows:
                        recovered.append("\n".join([header, *rows]))
                else:
                    text_lines.append(lines[index])
                    index += 1
            recovered.extend(claim for claim in claims_in("\n".join(text_lines)) if passes(claim))

        if not recovered:
            return None
        answer = "\n\n".join(recovered)
        return answer if passes(answer) else None
