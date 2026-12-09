"""Public JSON projections for the document research API."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import Field, field_validator

from document_agent.processing.answer_intelligence import ResearchAnswer
from document_agent.processing.answer_result import (
    AnswerCalculation, AnswerCitation, AnswerClaim, AnswerError, AnswerStatus,
    InsufficiencyReason, Limitation,
)
from document_agent.processing.document_profile import Classification, ProfileModel
from document_agent.processing.query_understanding import OutputFormat
from document_agent.processing.research_plan import ResearchQueryRequest
from document_agent.processing.research_result import (
    BudgetReason, CellStatus, NormalizedValue, ResearchCoverage, ResearchStatistics,
)
from document_agent.processing.retrieval import CatalogueRestrictions

RunState = Literal[
    "queued", "running", "awaiting_continuation", "completed", "failed",
    "cancelling", "cancelled", "interrupted", "expired",
]
Purpose = Literal["research", "presentation"]
PageKind = Literal["preview", "final_page"]


class ResearchRestrictions(CatalogueRestrictions):
    @field_validator("file_types", mode="before")
    @classmethod
    def parse_file_types(cls, value: object) -> object:
        return tuple(value) if isinstance(value, list) else value


class ResearchSubmission(ResearchQueryRequest):
    restrictions: ResearchRestrictions = Field(default_factory=ResearchRestrictions)

    @field_validator("document_ids", "pinned_versions", mode="before")
    @classmethod
    def parse_selections(cls, value: object) -> object:
        return tuple(value) if isinstance(value, list) else value


class ResearchCommand(ProfileModel):
    revision: int = Field(ge=1, le=10_000)


class ResearchProblem(ProfileModel):
    code: str
    message: str


class ResearchProblemResponse(ProfileModel):
    detail: ResearchProblem


class RunStatusResponse(ProfileModel):
    run_id: UUID
    question: str
    state: RunState
    revision: int
    created_at: datetime
    expires_at: datetime
    answer_status: AnswerStatus | None
    continuation: Purpose | None
    preview_available: bool
    pages_available: int
    error: AnswerError | None


class ActivityEvent(ProfileModel):
    sequence: int
    kind: str
    at: datetime
    operation: str | None = None
    count: int | None = None


class ActivityResponse(ProfileModel):
    events: tuple[ActivityEvent, ...]
    next_after: int
    history_truncated: bool
    has_more: bool


class PublicCoverage(ProfileModel):
    research: ResearchCoverage
    research_budget_exhaustion: tuple[BudgetReason, ...]
    require_full_scope: bool
    supported_fields: tuple[str, ...]
    unresolved_fields: tuple[str, ...]
    records_validated: int
    records_considered: int
    evidence_validated: int
    evidence_rejected: int
    synthesis_evidence_sent: int
    synthesis_limited: bool


class FieldValue(ProfileModel):
    raw: str
    normalized: NormalizedValue | None
    evidence_ids: tuple[str, ...]


class PublicCell(ProfileModel):
    field: str
    status: CellStatus
    candidates: tuple[FieldValue, ...]


class PublicRecord(ProfileModel):
    record_id: str
    document_id: int
    version_id: int
    cells: tuple[PublicCell, ...]
    evidence_ids: tuple[str, ...]
    identity: Literal["anchored", "ambiguous"]
    inclusion: Literal["included", "excluded", "unknown"]


class PublicDocument(ProfileModel):
    document_id: int
    version_id: int | None
    name: str
    inclusion: Literal["included", "excluded", "unknown", "not_evaluated"]
    classifications: tuple[Classification, ...]
    evidence_ids: tuple[str, ...]


class ResearchPage(ProfileModel):
    page: int
    presentation: PageKind
    result_offset: int
    status: AnswerStatus
    output_format: OutputFormat | None
    answer_text: str | None
    columns: tuple[str, ...]
    records: tuple[PublicRecord, ...]
    documents: tuple[PublicDocument, ...] = ()
    calculations: tuple[AnswerCalculation, ...]
    claims: tuple[AnswerClaim, ...]
    citations: tuple[AnswerCitation, ...]
    coverage: PublicCoverage | None
    limitations: tuple[Limitation, ...]
    insufficiency: tuple[InsufficiencyReason, ...]
    clarifications: tuple[str, ...]
    research_statistics: ResearchStatistics | None = None
    answer_provider_calls: int = 0


class ResearchPageWindow(ProfileModel):
    document_id: int
    document_name: str
    version_id: int
    version_number: int
    page_number: int
    status: str
    offset: int
    total_characters: int
    text: str
    citation: AnswerCitation | None = None


def project_answer(batch: ResearchAnswer, page: int) -> ResearchPage:
    answer = batch.answer
    field_ids: dict[tuple, list[str]] = {}
    record_ids: dict[str, list[str]] = {}
    for citation in answer.citations:
        for association in citation.associations:
            if association.kind == "field":
                key = (
                    association.subject_id, association.field, citation.page_number,
                    citation.start_offset, citation.end_offset,
                )
                field_ids.setdefault(key, []).append(citation.evidence_id)
            if association.kind == "record":
                record_ids.setdefault(association.subject_id, []).append(citation.evidence_id)

    records = []
    for record in answer.records:
        cells = []
        for cell in record.cells:
            values = []
            for candidate in cell.candidates:
                span = candidate.evidence
                ids = field_ids.get((
                    record.record_id, cell.field, span.page_number, span.start_offset, span.end_offset,
                ), ())
                values.append(FieldValue(raw=candidate.raw, normalized=candidate.normalized, evidence_ids=tuple(ids)))
            cells.append(PublicCell(field=cell.field, status=cell.status, candidates=tuple(values)))
        records.append(PublicRecord(
            record_id=record.record_id, document_id=record.document_id, version_id=record.version_id,
            cells=tuple(cells), evidence_ids=tuple(record_ids.get(record.record_id, ())),
            identity=record.identity, inclusion=record.inclusion,
        ))

    documents = tuple(PublicDocument(
        document_id=item.document_id, version_id=item.version_id, name=item.name, inclusion=item.inclusion,
        classifications=item.classifications,
        evidence_ids=tuple(record_ids.get(f"document-{item.document_id}-{item.version_id or 0}", ())),
    ) for item in answer.documents)
    columns = tuple(field.name for field in batch.plan.understanding.requested_fields) if batch.plan else ()
    columns = tuple(dict.fromkeys((*columns, *(cell.field for record in records for cell in record.cells))))
    return ResearchPage(
        page=page, presentation=answer.presentation or "final_page", result_offset=answer.result_offset,
        status=answer.status, output_format=answer.output_format, answer_text=answer.answer_text, columns=columns,
        records=tuple(records), documents=documents, calculations=answer.calculations,
        claims=answer.claims, citations=answer.citations,
        coverage=PublicCoverage(**answer.coverage.model_dump(exclude={"scope"})) if answer.coverage else None,
        limitations=answer.limitations, insufficiency=answer.insufficiency, clarifications=answer.clarifications,
        research_statistics=batch.research_result.statistics if batch.research_result else None,
        answer_provider_calls=answer.provider_calls,
    )
