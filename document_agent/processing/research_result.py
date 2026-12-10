"""Serializable output of bounded research. Continuations contain no client-side state."""

from datetime import datetime
from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, model_validator

from document_agent.processing.document_profile import Classification, ProfileModel, SourceEvidence
from document_agent.processing.research_plan import SelectedVersion, Strategy


RunStatus = Literal[
    "completed", "partial", "continuation_required", "clarification_required",
    "insufficient_evidence", "failed",
]
Completeness = Literal["complete", "partial", "unverified", "not_applicable"]
IssueCode = Literal[
    "invalid_plan", "unauthorized", "invalid_continuation", "scope_changed", "source_changed",
    "storage", "provider_timeout", "provider_rate_limit", "provider_deferred", "provider_cooldown",
    "provider_unavailable", "provider_configuration",
    "provider_budget",
    "invalid_extraction", "unavailable_content", "invalid_evidence", "unsupported_value",
    "ambiguous_record", "unresolved_reference", "unresolved_membership",
    "classification_unknown",
    "extraction_incomplete",
]
BudgetReason = Literal["steps", "documents", "pages", "provider_calls", "input_size",
                       "deadline", "results", "run_limit"]
CellStatus = Literal["found", "absent_in_examined_content", "uncertain", "conflicting",
                     "not_examined", "extraction_failed"]


class ResearchTarget(SelectedVersion):
    name: Annotated[str, Field(min_length=1, max_length=255)]
    inclusion: Literal["included", "excluded", "unknown", "not_evaluated"] = "not_evaluated"
    classifications: tuple[Classification, ...] = ()


class NormalizedValue(ProfileModel):
    """Canonical decimal/ISO strings keep precision across JSON serialization."""

    kind: Literal["text", "identifier", "integer", "decimal", "boolean", "date", "datetime", "time", "duration"]
    value: str | bool
    unit: str | None = None


class SourcedValue(ProfileModel):
    raw: str
    normalized: NormalizedValue | None
    evidence: SourceEvidence


class ResearchCell(ProfileModel):
    field: str
    status: CellStatus
    candidates: tuple[SourcedValue, ...] = ()

    @model_validator(mode="after")
    def check_found_value(self) -> Self:
        if self.status == "found" and (
            len(self.candidates) != 1 or self.candidates[0].normalized is None
        ):
            raise ValueError("A found field requires one normalized sourced value.")
        return self


class ResearchRecord(ProfileModel):
    record_id: str
    document_id: int
    version_id: int
    anchor: SourceEvidence
    cells: tuple[ResearchCell, ...]
    identity: Literal["anchored", "ambiguous"] = "anchored"
    inclusion: Literal["included", "excluded", "unknown"] = "included"

    @model_validator(mode="after")
    def check_version(self) -> Self:
        for evidence in (self.anchor, *(value.evidence for cell in self.cells for value in cell.candidates)):
            if (evidence.document_id, evidence.version_id) != (self.document_id, self.version_id):
                raise ValueError("Record evidence must remain in its source version.")
        return self


class ResearchOperationResult(ProfileModel):
    operation: Literal["count_records", "aggregate_values", "compare_records"]
    label: str
    group: tuple[NormalizedValue, ...] = ()
    field: str | None = None
    value: NormalizedValue | None = None
    supporting_record_ids: tuple[str, ...] = ()
    supporting_versions: tuple[SelectedVersion, ...] = ()
    support_count: int = 0
    examined: int = 0
    included: int = 0
    excluded: int = 0
    missing: int = 0
    incompatible: int = 0
    documents_remaining: int | None = None
    completeness: Completeness
    reason: Literal["missing", "incompatible", "ambiguous", "undefined"] | None = None


class ResearchCoverage(ProfileModel):
    total_documents: int | None
    selected_versions: int | None
    documents_evaluated: int
    documents_remaining: int | None
    documents_unavailable: int
    versions_evaluated: int
    fully_examined_pages: int
    partially_examined_pages: int
    failed_pages: int = 0
    unprocessed_pages: int = 0
    blank_pages: int
    unreadable_pages: int
    missing_pages: int
    budget_limited: bool
    failed_operations: int
    enumeration: Completeness
    content: Completeness
    fields: Completeness
    records: Completeness


class ResearchIssue(ProfileModel):
    code: IssueCode
    document_id: int | None = None
    version_id: int | None = None
    page_number: int | None = None
    retryable: bool = False


class ResearchEvent(ProfileModel):
    kind: Literal["initialized", "scope_resolved", "operation", "source_examined",
                  "batch_extracted", "budget_reached", "continued", "finished"]
    at: datetime
    operation: str | None = None
    version_id: int | None = None
    count: int | None = None


class ResearchStatistics(ProfileModel):
    batch: int
    steps: int
    documents: int
    pages: int
    provider_calls: int
    provider_deferred: int = 0
    retry_after_seconds: int | None = Field(default=None, ge=0, le=31_536_000)
    proposed_records: int = 0
    accepted_records: int = 0
    evidence_rejections: int = 0
    merged_records: int = 0
    empty_extractions: int = 0
    reused_source_reads: int = 0
    elapsed_seconds: float


class ResearchContinuation(ProfileModel):
    """Single-use opaque token backed by expiring, process-local state."""

    token: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{43}$")]


class ResearchResult(ProfileModel):
    research_id: str
    plan_fingerprint: str
    strategy: Strategy | None
    status: RunStatus
    presentation: Literal["preview", "final_page"] = "preview"
    result_offset: int = 0
    manifest: tuple[ResearchTarget, ...] = ()
    records: tuple[ResearchRecord, ...] = ()
    operations: tuple[ResearchOperationResult, ...] = ()
    evidence: tuple[SourceEvidence, ...] = ()
    coverage: ResearchCoverage
    issues: tuple[ResearchIssue, ...] = ()
    unresolved_fields: tuple[str, ...] = ()
    clarifications: tuple[str, ...] = ()
    events: tuple[ResearchEvent, ...] = ()
    statistics: ResearchStatistics
    budget_exhaustion: tuple[BudgetReason, ...] = ()
    continuation: ResearchContinuation | None = None

    @model_validator(mode="after")
    def check_status(self) -> Self:
        if (self.status == "continuation_required") != (self.continuation is not None):
            raise ValueError("Continuation status requires an opaque continuation token.")
        if (self.status == "clarification_required") != bool(self.clarifications):
            raise ValueError("Clarification status requires a clarification prompt.")
        return self
