"""Validated contracts for model observations and versioned document profiles."""

from collections.abc import Sequence
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator


PROFILE_SCHEMA_REVISION = 1
PROFILE_PRODUCER_REVISION = "document-understanding/1"

PositiveInt = Annotated[int, Field(gt=0)]
Label = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120, pattern=r"^[^\x00]*$")
]
FactValue = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160, pattern=r"^[^\x00]*$")
]
Quote = Annotated[str, StringConstraints(min_length=1, max_length=360, pattern=r"^[^\x00]*$")]
ClassificationStatus = Literal["identified", "mixed", "uncertain", "unknown"]
PageStatus = Literal["examined", "partially_examined", "blank", "unreadable", "missing", "unprocessed"]
FailureReason = Literal[
    "configuration", "timeout", "rate_limit", "admission_deferred", "provider_cooldown",
    "provider", "provider_rejected",
    "input_limit", "output_limit",
    "invalid_response", "invalid_evidence", "invalid_section",
]
CoverageStatus = Literal["complete", "partial", "no_usable_content", "failed"]


class ProfileModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, hide_input_in_errors=True)


class DocumentProfileRequest(ProfileModel):
    """Internal request. The caller must supply the authenticated owner's ID."""

    owner_id: PositiveInt
    document_id: PositiveInt
    version_id: PositiveInt


class Classification(ProfileModel):
    status: ClassificationStatus
    category: Label | None
    document_type: Label | None

    @model_validator(mode="after")
    def check_status(self) -> Self:
        if self.status == "identified" and (self.category is None or self.document_type is None):
            raise ValueError("An identified document needs a category and type.")
        if self.status == "unknown" and (self.category is not None or self.document_type is not None):
            raise ValueError("An unknown classification must use null for category and type.")
        return self


class Entity(ProfileModel):
    name: Label
    kind: Label | None


class PageRange(ProfileModel):
    start_page: PositiveInt
    end_page: PositiveInt

    @model_validator(mode="after")
    def check_order(self) -> Self:
        if self.end_page < self.start_page:
            raise ValueError("A page range must be in ascending order.")
        return self


class LogicalSection(PageRange):
    title: Label


class ProposedQuote(ProfileModel):
    page_number: PositiveInt
    quote: Quote

    @field_validator("quote")
    @classmethod
    def check_nonblank(cls, quote: str) -> str:
        if not quote.strip():
            raise ValueError("A quote must contain source text.")
        return quote


class ProposedFact(ProfileModel):
    label: Label
    value: FactValue
    evidence: ProposedQuote


class BatchUnderstanding(Classification):
    """Provider-only response. Classification fields are flat on the wire."""

    title: Label | None
    purpose: Annotated[
        str, StringConstraints(
            strip_whitespace=True, min_length=1, max_length=140, pattern=r"^[^\x00]*$"
        )
    ] | None
    context: Annotated[
        str, StringConstraints(
            strip_whitespace=True, min_length=1, max_length=280, pattern=r"^[^\x00]*$"
        )
    ] | None
    summary: Annotated[
        str, StringConstraints(
            strip_whitespace=True, min_length=1, max_length=480, pattern=r"^[^\x00]*$"
        )
    ] | None
    languages: Annotated[tuple[Label, ...], Field(max_length=3)]
    topics: Annotated[tuple[Label, ...], Field(max_length=8)]
    entities: Annotated[tuple[Entity, ...], Field(max_length=8)]
    available_information: Annotated[tuple[Label, ...], Field(max_length=8)]
    sections: Annotated[tuple[LogicalSection, ...], Field(max_length=4)]
    key_facts: Annotated[tuple[ProposedFact, ...], Field(max_length=3)]
    supporting_quotes: Annotated[tuple[ProposedQuote, ...], Field(max_length=3)]


class SourceEvidence(ProposedQuote):
    # Offsets are zero-based Python character positions within the canonical page.
    document_id: PositiveInt
    version_id: PositiveInt
    start_offset: Annotated[int, Field(ge=0)]
    end_offset: PositiveInt

    @model_validator(mode="after")
    def check_span(self) -> Self:
        if self.end_offset != self.start_offset + len(self.quote):
            raise ValueError("Evidence offsets must span the quote.")
        return self


class KeyFact(ProfileModel):
    label: Label
    value: FactValue
    evidence: SourceEvidence

    @model_validator(mode="after")
    def check_literal(self) -> Self:
        if self.value not in self.evidence.quote:
            raise ValueError("The fact value must appear verbatim in its source quote.")
        return self


class PageCoverage(PageRange):
    status: PageStatus


class BatchFailure(ProfileModel):
    batch_number: PositiveInt
    pages: Annotated[tuple[PositiveInt, ...], Field(min_length=1, max_length=12)]
    reason: FailureReason


def coverage_status(
    page_ranges: Sequence[PageCoverage],
    failures: Sequence[BatchFailure],
    budget_limited: Sequence[PageRange],
) -> CoverageStatus:
    statuses = {span.status for span in page_ranges}
    if statuses.isdisjoint({"examined", "partially_examined"}):
        return "failed" if failures else "no_usable_content"
    if statuses <= {"examined", "blank"} and not failures and not budget_limited:
        return "complete"
    return "partial"


class ProcessingCoverage(ProfileModel):
    """Extent of source processing for this bounded profile."""

    status: CoverageStatus
    total_pages: Annotated[int, Field(ge=0)]
    page_ranges: tuple[PageCoverage, ...]
    budget_limited: tuple[PageRange, ...]
    failures: Annotated[tuple[BatchFailure, ...], Field(max_length=4)]

    @model_validator(mode="after")
    def check_coverage(self) -> Self:
        next_page = 1
        for span in self.page_ranges:
            if span.start_page != next_page:
                raise ValueError("Page coverage must partition the relevant page range.")
            next_page = span.end_page + 1
        if next_page != self.total_pages + 1:
            raise ValueError("Page coverage must account for every relevant page.")

        if self.status != coverage_status(self.page_ranges, self.failures, self.budget_limited):
            raise ValueError("Coverage status must match the examined pages and failures.")

        span_index = 0
        previous_end = 0
        for budget_range in self.budget_limited:
            if budget_range.start_page <= previous_end or budget_range.end_page > self.total_pages:
                raise ValueError("Budget-limited ranges must be ordered within the document.")
            page = budget_range.start_page
            while page <= budget_range.end_page:
                while self.page_ranges[span_index].end_page < page:
                    span_index += 1
                span = self.page_ranges[span_index]
                if span.status not in {"partially_examined", "unprocessed"}:
                    raise ValueError("Budget-limited ranges must refer to incomplete pages.")
                page = span.end_page + 1
            previous_end = budget_range.end_page
        if any(page > self.total_pages for failure in self.failures for page in failure.pages):
            raise ValueError("Failures must refer to pages within the document.")
        return self


class DocumentIntelligenceProfile(ProfileModel):
    document_id: PositiveInt
    version_id: PositiveInt
    schema_revision: Literal[1] = PROFILE_SCHEMA_REVISION
    producer_revision: Literal["document-understanding/1"] = PROFILE_PRODUCER_REVISION
    source_fingerprint: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
    coverage: ProcessingCoverage

    classification: Classification
    classification_candidates: Annotated[tuple[Classification, ...], Field(max_length=4)]
    title: Label | None
    purpose: Annotated[
        str, StringConstraints(min_length=1, max_length=564, pattern=r"^[^\x00]*$"),
    ] | None
    context: Annotated[
        str, StringConstraints(min_length=1, max_length=1124, pattern=r"^[^\x00]*$"),
    ] | None
    summary: Annotated[
        str, StringConstraints(min_length=1, max_length=1924, pattern=r"^[^\x00]*$"),
    ] | None
    languages: Annotated[tuple[Label, ...], Field(max_length=12)]
    topics: Annotated[tuple[Label, ...], Field(max_length=32)]
    entities: Annotated[tuple[Entity, ...], Field(max_length=32)]
    available_information: Annotated[tuple[Label, ...], Field(max_length=32)]
    sections: Annotated[tuple[LogicalSection, ...], Field(max_length=16)]
    key_facts: Annotated[tuple[KeyFact, ...], Field(max_length=12)]
    supporting_evidence: Annotated[tuple[SourceEvidence, ...], Field(max_length=12)]

    @model_validator(mode="after")
    def check_source_references(self) -> Self:
        examined = [
            span for span in self.coverage.page_ranges
            if span.status in {"examined", "partially_examined"}
        ]

        def examined_page(page: int) -> bool:
            return any(span.start_page <= page <= span.end_page for span in examined)

        for section in self.sections:
            pages_examined = sum(
                max(
                    0, min(span.end_page, section.end_page) - max(span.start_page, section.start_page) + 1,
                )
                for span in examined
            )
            if pages_examined != section.end_page - section.start_page + 1:
                raise ValueError("Sections must refer to examined text.")
        for evidence in (*self.supporting_evidence, *(fact.evidence for fact in self.key_facts)):
            if (
                evidence.document_id != self.document_id
                or evidence.version_id != self.version_id
                or not examined_page(evidence.page_number)
            ):
                raise ValueError("Evidence must refer to examined text in the profile's version.")
        return self
