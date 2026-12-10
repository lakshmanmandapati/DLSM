"""Typed answer output with server-derived completeness and citation bindings."""

from datetime import datetime
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from document_agent.processing.document_profile import ProfileModel, SourceEvidence
from document_agent.processing.query_understanding import OutputFormat
from document_agent.processing.research_plan import AuthorizedScope
from document_agent.processing.research_result import (
    BudgetReason, ResearchContinuation, ResearchCoverage, ResearchOperationResult, ResearchRecord,
    ResearchEvent, ResearchTarget, RunStatus,
)


AnswerStatus = Literal["complete", "partial", "insufficient_evidence", "clarification_required", "unavailable"]
ContinuationState = Literal["not_needed", "available", "expired", "unavailable", "invalidated"]
AnswerErrorCode = Literal[
    "invalid_result", "unauthorized", "scope_changed", "source_changed", "storage",
    "research_failed", "invalid_continuation", "provider_timeout", "provider_rate_limit", "provider_deferred",
    "provider_cooldown",
    "provider_unavailable", "provider_budget", "provider_configuration",
    "invalid_provider_response", "answer_budget", "planning_failed",
]
Limitation = Literal[
    "incomplete_scope", "unreadable_content", "missing_content", "unresolved_fields", "conflicting_values",
    "uncertain_associations", "rejected_evidence", "unverified_records", "research_budget",
    "answer_budget", "narrative_omitted", "unsupported_claims", "incomplete_calculation",
    "research_evidence_sampled", "continuation_required", "presentation_limited", "technical_failure",
    "unresolved_classifications",
]
InsufficiencyReason = Literal[
    "no_relevant_evidence", "unsupported_fields", "unreadable_content", "rejected_evidence",
    "conflicting_values", "unresolved_associations", "unsupported_claims",
]


class CitationBinding(ProfileModel):
    kind: Literal["record", "field", "operation", "claim"]
    subject_id: str
    field: str | None = None


class AnswerCitation(SourceEvidence):
    evidence_id: str
    document_name: str
    associations: tuple[CitationBinding, ...]


class AnswerClaim(ProfileModel):
    claim_id: str
    kind: Literal["source_statement", "interpretation", "calculation"]
    text: str
    evidence_ids: tuple[str, ...]
    calculation_id: str | None = None
    qualified: bool = False


class AnswerCalculation(ProfileModel):
    calculation_id: str
    result: ResearchOperationResult
    qualifier: Literal["final", "known_subtotal", "incomplete"]
    evidence_ids: tuple[str, ...] = ()
    supporting_evidence_truncated: bool = False


class AnswerCoverage(ProfileModel):
    scope: AuthorizedScope
    research: ResearchCoverage
    research_budget_exhaustion: tuple[BudgetReason, ...]
    require_full_scope: bool
    supported_fields: tuple[str, ...] = ()
    unresolved_fields: tuple[str, ...] = ()
    records_validated: int = 0
    records_considered: int = 0
    evidence_validated: int = 0
    evidence_rejected: int = 0
    synthesis_evidence_sent: int = 0
    synthesis_limited: bool = False


class AnswerContinuation(ProfileModel):
    state: ContinuationState
    purpose: Literal["research", "presentation"] | None = None
    token: ResearchContinuation | None = None

    @model_validator(mode="after")
    def check_token(self) -> Self:
        if (self.state == "available") != (self.token is not None):
            raise ValueError("An available continuation requires the existing research token.")
        if self.state == "available" and self.purpose is None:
            raise ValueError("Continuation must indicate research or presentation.")
        return self


class AnswerEvent(ResearchEvent):
    kind: Literal[
        "research_received", "evidence_validation_started", "evidence_validation_completed",
        "unsupported_information", "coverage_evaluated", "structured_answer_composed",
        "semantic_synthesis_started", "semantic_synthesis_completed", "citations_validated",
        "partial_answer_prepared", "insufficient_evidence_determined", "answer_completed",
    ]
    at: datetime
    count: int | None = None


class AnswerError(ProfileModel):
    code: AnswerErrorCode
    retryable: bool = False
    retry_after_seconds: int | None = Field(default=None, ge=0, le=31_536_000)


class AnswerResult(ProfileModel):
    research_id: str | None
    plan_fingerprint: str | None
    status: AnswerStatus
    execution: Literal["completed", "failed", "continuation_required"]
    research_status: RunStatus | None = None
    output_format: OutputFormat | None = None
    answer_text: str | None = None
    records: tuple[ResearchRecord, ...] = ()
    documents: tuple[ResearchTarget, ...] = ()
    calculations: tuple[AnswerCalculation, ...] = ()
    claims: tuple[AnswerClaim, ...] = ()
    citations: tuple[AnswerCitation, ...] = ()
    coverage: AnswerCoverage | None = None
    limitations: tuple[Limitation, ...] = ()
    insufficiency: tuple[InsufficiencyReason, ...] = ()
    clarifications: tuple[str, ...] = ()
    continuation: AnswerContinuation = AnswerContinuation(state="not_needed")
    presentation: Literal["preview", "final_page"] | None = None
    result_offset: int = 0
    provider_calls: Annotated[int, Field(ge=0, le=3)] = 0
    events: tuple[AnswerEvent, ...] = ()
    research_events: tuple[ResearchEvent, ...] = ()
    error: AnswerError | None = None

    @model_validator(mode="after")
    def check_answer(self) -> Self:
        if (self.status == "clarification_required") != bool(self.clarifications):
            raise ValueError("Clarification status requires a clarification prompt.")
        if (self.execution == "failed") != (self.error is not None):
            raise ValueError("A failed answer requires a technical error.")
        if self.status == "unavailable" and self.execution != "failed":
            raise ValueError("An unavailable answer requires a technical failure.")
        if self.status == "complete" and (
            self.execution == "failed" or self.coverage is None or self.limitations
            or self.continuation.purpose == "research"
            or not (self.answer_text or self.records or self.documents or self.calculations or self.claims)
        ):
            raise ValueError("A complete answer requires supported content and resolved coverage.")
        if (self.insufficiency and self.status != "insufficient_evidence") or (
            self.status == "insufficient_evidence" and not self.insufficiency
        ):
            raise ValueError("Evidence insufficiency requires an explicit reason.")
        ids = {citation.evidence_id for citation in self.citations}
        if len(ids) != len(self.citations):
            raise ValueError("Answer citations must be unique.")
        if any(not ids.issuperset(item.evidence_ids) for item in (*self.claims, *self.calculations)):
            raise ValueError("Answer associations require accepted citations.")
        claim_refs = {claim.claim_id: set(claim.evidence_ids) for claim in self.claims}
        operation_refs = {item.calculation_id: set(item.evidence_ids) for item in self.calculations}
        fields = {row.record_id: {cell.field for cell in row.cells} for row in self.records}
        row_ids = {*fields, *(f"document-{doc.document_id}-{doc.version_id or 0}" for doc in self.documents)}
        for citation in self.citations:
            if not citation.associations:
                raise ValueError("A citation must support displayed answer content.")
            for binding in citation.associations:
                if (
                    binding.kind == "claim" and citation.evidence_id not in claim_refs.get(binding.subject_id, ())
                    or binding.kind == "operation"
                    and citation.evidence_id not in operation_refs.get(binding.subject_id, ())
                    or binding.kind == "record" and binding.subject_id not in row_ids
                    or binding.kind == "field" and binding.field not in fields.get(binding.subject_id, ())
                ):
                    raise ValueError("Citation binding must refer to displayed answer content.")
        return self
