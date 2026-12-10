"""Compose internal answers from reauthorized research and accepted evidence."""

import hashlib
import logging
from math import ceil
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

from document_agent.auth import AuthenticatedPrincipal
from document_agent.db.database import DatabaseConfigurationError
from document_agent.db.postgres_catalogue import PostgresCatalogueError
from document_agent.documents.catalogue import CatalogueError
from document_agent.processing import llm_client
from document_agent.processing.answer_evidence import ValidatedEvidence, validate_evidence
from document_agent.processing.answer_generation import (
    ANSWER_DEADLINE_SECONDS, CLAIM_REVIEW_PROMPT, SYNTHESIS_PROMPT, AnswerProviderBudget,
    ClaimDraft, ClaimReview,
)
from document_agent.processing.answer_result import (
    AnswerCalculation, AnswerCitation, AnswerClaim, AnswerContinuation, AnswerCoverage, AnswerError,
    AnswerEvent, AnswerResult, CitationBinding,
)
from document_agent.processing.contextual_index import normalize_index_value
from document_agent.processing.document_profile import SourceEvidence
from document_agent.processing.research_activity import ResearchCancelled, check_research_cancelled, report_research_activity
from document_agent.processing.research import (
    ResearchExecutionError, ResearchSnapshot, discard_research_continuation, execute_research, recheck_research_snapshot,
    research_continuation_state, research_snapshot,
)
from document_agent.processing.research_plan import (
    ResearchPlan, ResearchPlanningError, ResearchQueryRequest, classification_lookup, plan_research,
)
from document_agent.processing.research_result import (
    ResearchContinuation, ResearchOperationResult, ResearchRecord, ResearchResult, ResearchTarget,
)
from document_agent.processing.research_tools import ResearchDeadline, ResearchTools, target_key
from document_agent.processing.source_evidence import contains_source_literal
from document_agent.processing.structured_operations import execute_structured_operations


_MAX_SYNTHESIS_SPANS = 24
_MAX_CALCULATION_SPANS = 16
_RECHECK_RESERVE_SECONDS = 3
_STORAGE_ERRORS = (SQLAlchemyError, DatabaseConfigurationError, PostgresCatalogueError, CatalogueError)
logger = logging.getLogger(__name__)
_TERMINAL_ISSUES = {
    "storage", "provider_timeout", "provider_rate_limit", "provider_deferred", "provider_cooldown",
    "provider_unavailable", "provider_configuration",
    "provider_budget",
    "invalid_extraction", "invalid_continuation",
}
_EXACT_TOKEN = re.compile(r"(?:[$€£¥₹][ \t]*)?[+−-]?\w+(?:[.,:/-]\w+)*[%‰]?")
_SCOPE_OVERCLAIM = re.compile(
    r"\b(?:all documents|every document|entire library|entire corpus|no (?:other|additional)|"
    r"only (?:document|record)s?|none of the|nothing else|exhaustive|comprehensive|no evidence|"
    r"does not (?:list|mention|contain)|not found)\b", re.I,
)


@dataclass
class _Processing:
    deadline: float = field(default_factory=lambda: time.monotonic() + ANSWER_DEADLINE_SECONDS)
    events: list[AnswerEvent] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    semantic_error: AnswerError | None = None
    synthesis_sent: int = 0
    synthesis_limited: bool = False
    budget: AnswerProviderBudget = field(init=False)

    def __post_init__(self) -> None:
        self.budget = AnswerProviderBudget(self.deadline - _RECHECK_RESERVE_SECONDS)

    def event(self, kind: str, count: int | None = None) -> None:
        check_research_cancelled()
        at = datetime.now(timezone.utc)
        self.events.append(AnswerEvent(kind=kind, at=at, count=count))
        report_research_activity(kind, at=at, count=count)

    def limit(self, code: str) -> None:
        if code not in self.limitations:
            self.limitations.append(code)

    def provider_failure(self, error: llm_client.LLMError) -> None:
        retryable = False
        if isinstance(error, llm_client.LLMConfigurationError):
            code = "provider_configuration"
        elif isinstance(error, llm_client.LLMQuotaExceededError):
            code = "provider_budget"
            self.limit("answer_budget")
        elif isinstance(error, (llm_client.LLMDeadlineError, llm_client.LLMInputLimitError, llm_client.LLMOutputLimitError)):
            code = "answer_budget"
            self.limit("answer_budget")
        elif isinstance(error, llm_client.LLMTimeoutError):
            code, retryable = "provider_timeout", True
        elif isinstance(error, llm_client.LLMProviderCooldown):
            code, retryable = "provider_cooldown", True
        elif isinstance(error, llm_client.LLMAdmissionDeferred):
            code, retryable = "provider_deferred", True
        elif isinstance(error, llm_client.LLMRateLimitError):
            code, retryable = "provider_rate_limit", True
        elif isinstance(error, llm_client.LLMResponseError):
            code, retryable = "invalid_provider_response", True
        else:
            code = "provider_unavailable"
            retryable = llm_client.is_transient_provider_error(error)
        retry_after = getattr(error, "retry_after", None)
        self.semantic_error = AnswerError(
            code=code, retryable=retryable,
            retry_after_seconds=min(31_536_000, ceil(retry_after)) if retry_after is not None else None,
        )


class _Citations:
    def __init__(self, validated: ValidatedEvidence) -> None:
        self.canonical = validated.canonical
        self.ids: dict[SourceEvidence, str] = {}
        self.bindings: dict[SourceEvidence, list[CitationBinding]] = {}

    def identify(self, span: SourceEvidence) -> str:
        return self.ids.setdefault(span, f"E{len(self.ids) + 1}")

    def bind(self, span: SourceEvidence, kind: str, subject_id: str, field: str | None = None) -> str:
        if span not in self.canonical:
            raise ValueError("Unverified answer citation.")
        binding = CitationBinding(kind=kind, subject_id=subject_id, field=field)
        associations = self.bindings.setdefault(span, [])
        if binding not in associations:
            associations.append(binding)
        return self.identify(span)

    def result(self) -> tuple[AnswerCitation, ...]:
        return tuple(AnswerCitation(
            **span.model_dump(), evidence_id=self.ids[span],
            document_name=self.canonical[span].target.name, associations=tuple(associations),
        ) for span, associations in self.bindings.items())


def _operation_key(result: ResearchOperationResult) -> tuple:
    return result.operation, result.label, result.field, result.group


def _calculation_spans(
    plan: ResearchPlan, derived: ResearchOperationResult, validated: ValidatedEvidence,
    by_id: dict[str, ResearchRecord],
) -> tuple[SourceEvidence, ...]:
    spans: dict[SourceEvidence, None] = {}
    relevant = {normalize_index_value(item) for item in plan.understanding.group_by}
    relevant.update(normalize_index_value(item.field) for item in plan.understanding.filters)
    relevant.update(normalize_index_value(item.field) for item in plan.understanding.temporal_constraints
                    if item.field is not None)
    if derived.field:
        relevant.add(normalize_index_value(derived.field))
    for record_id in derived.supporting_record_ids:
        record = by_id.get(record_id)
        if record:
            spans.setdefault(record.anchor)
            for cell in record.cells:
                if cell.status == "found" and (
                    normalize_index_value(cell.field) in relevant or derived.operation == "compare_records"
                ):
                    for item in cell.candidates:
                        spans.setdefault(item.evidence)
            for evidence in validated.membership_support.get((record.document_id, record.version_id), ()):
                spans.setdefault(evidence)
    for target in derived.supporting_versions:
        for evidence in validated.membership_support.get(target_key(target), ()):
            spans.setdefault(evidence)
    return tuple(spans)


def _calculate(
    plan: ResearchPlan, result: ResearchResult, snapshot: ResearchSnapshot,
    checked: ValidatedEvidence, processing: _Processing, citations: _Citations,
) -> tuple[tuple[AnswerCalculation, ...], bool, bool]:
    if not plan.understanding.aggregations and plan.understanding.comparison is None:
        return (), False, False
    displayed = {_operation_key(item) for item in result.operations}
    starting = {_operation_key(item): item for item in snapshot.operations}
    finished = {target_key(target) for target in snapshot.finished}
    original_records = {item.record_id: item for item in snapshot.records
                        if (item.document_id, item.version_id) in finished}
    records = tuple(item for item in checked.records if item.record_id in original_records)
    changed = (
        len(records) != len(original_records)
        or any(item != original_records[item.record_id] for item in records)
        or checked.catalogue != snapshot.finished
    )
    completeness = result.coverage.records
    if result.presentation == "preview" or changed or checked.limited:
        completeness = "partial"
    recomputed = execute_structured_operations(
        plan.understanding, records, checked.catalogue, completeness=completeness,
        support_limit=plan.budget.max_results, reference_order=snapshot.reference_order,
    )
    recalculated = {_operation_key(item): item for item in recomputed}
    missing = bool(starting.keys() - recalculated.keys())
    incomplete = missing
    visible: list[AnswerCalculation] = []
    methods = {normalize_index_value(item.result_name): item.function for item in plan.understanding.aggregations}
    by_id = {record.record_id: record for record in records if record.inclusion == "included"
             and record.identity == "anchored"}
    for index, computed in enumerate(recomputed, 1):
        key = _operation_key(computed)
        original = starting.get(key)
        if computed.operation == "compare_records" and computed.label == "side_by_side" and (
            computed.support_count < 2
        ):
            computed = computed.model_copy(update={"reason": "missing", "completeness": "partial"})
        same_value = original is not None and original.value == computed.value
        final = (
            same_value and original.completeness == computed.completeness == "complete"
            and (computed.value is not None or computed.operation == "compare_records"
                 and computed.label == "side_by_side" and computed.support_count >= 2)
        )
        incomplete |= not final
        if result.presentation == "final_page" and key not in displayed:
            continue
        # Zero over an unresolved scope cannot establish a negative answer.
        if not final and not computed.support_count and computed.value is not None:
            computed = computed.model_copy(update={"value": None, "reason": computed.reason or "missing"})
        if not final and computed.completeness == "complete":
            computed = computed.model_copy(update={"completeness": "partial"})
        computed = computed.model_copy(update={"documents_remaining": result.coverage.documents_remaining})
        identifier = f"K{index}"
        spans = _calculation_spans(plan, computed, checked, by_id)
        qualifier = "final" if final else (
            "known_subtotal" if methods.get(normalize_index_value(computed.label)) == "sum"
            and computed.value is not None else "incomplete"
        )
        shown = spans[:_MAX_CALCULATION_SPANS]
        if computed.value is None and computed.label != "side_by_side":
            shown = ()
        refs = tuple(citations.bind(span, "operation", identifier) for span in shown)
        visible.append(AnswerCalculation(
            calculation_id=identifier, result=computed, qualifier=qualifier, evidence_ids=refs,
            supporting_evidence_truncated=bool(shown) and (
                len(spans) > len(shown) or computed.support_count > (
                    len(computed.supporting_record_ids) + len(computed.supporting_versions)
                )
            ),
        ))
        if len(visible) == plan.budget.max_results:
            break
    if incomplete or changed and starting:
        processing.limit("incomplete_calculation")
    useful = any(item.value is not None for item in recomputed if item.support_count or (
        starting.get(_operation_key(item)) is not None and item.completeness == "complete"
        and item.reason is None
    ))
    return tuple(visible), useful, incomplete


def _narrative_intent(plan: ResearchPlan) -> bool:
    comparison = plan.understanding.comparison
    return bool(plan.understanding.intents & {"summarization", "explanation", "cross_document_reasoning"}) or (
        comparison is not None and comparison.method == "side_by_side" and not plan.understanding.requested_fields
    )


def _exact_literals_supported(claim: str, sources: list[SourceEvidence], checked: ValidatedEvidence) -> bool:
    for match in _EXACT_TOKEN.finditer(claim):
        token = match[0]
        if not (any(char.isdigit() for char in token)
                or len(token) >= 2 and token.isupper() and any(char.isalpha() for char in token)):
            continue
        if not any(contains_source_literal(
            span.quote, token, before=checked.canonical[span].before, after=checked.canonical[span].after,
        ) for span in sources):
            return False
    return True


def _synthesize(
    plan: ResearchPlan, result: ResearchResult, snapshot: ResearchSnapshot,
    checked: ValidatedEvidence, calculations: tuple[AnswerCalculation, ...],
    processing: _Processing, citations: _Citations,
) -> tuple[AnswerClaim, ...]:
    by_span: dict[SourceEvidence, list[dict]] = {}
    for record in checked.records:
        if record.inclusion != "included":
            continue
        for cell in record.cells:
            if cell.status == "found":
                value = cell.candidates[0]
                by_span.setdefault(value.evidence, []).append({"field": cell.field, "value": value.raw})
    if not (plan.understanding.filters or plan.understanding.temporal_constraints):
        in_scope = {target_key(target) for target in checked.catalogue if target.inclusion == "included"}
        for source in snapshot.evidence:
            if source in checked.canonical and (
                not plan.understanding.document_requirements
                or (source.document_id, source.version_id) in in_scope
            ):
                by_span.setdefault(source, [])
    if not by_span:
        return ()
    index: dict[str, SourceEvidence] = {}
    evidence: list[dict] = []
    source_ids: dict[tuple[int, int], str] = {}
    data = {
        "question": plan.question,
        "intents": [plan.understanding.primary_intent, *plan.understanding.secondary_intents],
        "limitations": processing.limitations,
        "calculation_context": [
            {"label": row.result.label, "value": row.result.value.model_dump(), "qualifier": row.qualifier}
            for row in calculations[:8] if row.result.value is not None
        ],
    }
    for span, facts in by_span.items():
        if len(evidence) >= _MAX_SYNTHESIS_SPANS:
            break
        ref = citations.identify(span)
        source_id = source_ids.setdefault((span.document_id, span.version_id), f"D{len(source_ids) + 1}")
        item = {"reference": ref, "source": source_id, "quote": span.quote}
        if facts:
            item["accepted_fields"] = facts[:12]
        if not processing.budget.fits(ClaimDraft, SYNTHESIS_PROMPT, {**data, "evidence": [*evidence, item]}):
            break
        index[ref] = span
        evidence.append(item)
    processing.synthesis_limited = len(evidence) < len(by_span) or checked.limited
    if processing.synthesis_limited:
        processing.limit("answer_budget")
    if snapshot.narrative_sampled:
        processing.synthesis_limited = True
        processing.limit("research_evidence_sampled")
    if not evidence:
        processing.limit("narrative_omitted")
        return ()
    processing.synthesis_sent = len(evidence)
    processing.event("semantic_synthesis_started", len(evidence))
    try:
        draft = processing.budget.request(
            ClaimDraft, SYNTHESIS_PROMPT, {**data, "evidence": evidence}, name="research_answer_claims",
        )
    except llm_client.LLMError as error:
        processing.provider_failure(error)
        return ()
    claims = []
    review_inputs: list[dict] = []
    review_quotes: dict[str, dict] = {}
    excerpts = {item["reference"]: {"source": item["source"], "quote": item["quote"]} for item in evidence}
    for item in draft.claims:
        if any(ref not in index for ref in item.evidence_ids) or _SCOPE_OVERCLAIM.search(item.text):
            processing.limit("unsupported_claims")
            continue
        references = tuple(dict.fromkeys(item.evidence_ids))
        sources = [index[ref] for ref in references]
        if not _exact_literals_supported(item.text, sources, checked):
            processing.limit("unsupported_claims")
            continue
        supplied = {
            "reference": f"C{len(claims) + 1}", "claim": item.text,
            "evidence_ids": references,
            "qualified": item.uncertain,
        }
        quotes = {**review_quotes, **{ref: excerpts[ref] for ref in references}}
        payload = {"question": plan.question, "items": [*review_inputs, supplied], "quotes": quotes}
        if not processing.budget.fits(ClaimReview, CLAIM_REVIEW_PROMPT, payload):
            processing.synthesis_limited = True
            processing.limit("answer_budget")
            continue
        claims.append((item, sources))
        review_inputs.append(supplied)
        review_quotes = quotes
    if not review_inputs:
        processing.event("semantic_synthesis_completed", 0)
        return ()
    try:
        review = processing.budget.request(
            ClaimReview, CLAIM_REVIEW_PROMPT, {"question": plan.question, "items": review_inputs, "quotes": review_quotes},
            name="research_answer_claim_review",
        )
    except llm_client.LLMError as error:
        processing.provider_failure(error)
        return ()
    decisions = {item.reference: item.verdict for item in review.items}
    if len(decisions) != len(review.items) or not {
        item["reference"] for item in review_inputs
    }.issuperset(decisions):
        processing.provider_failure(llm_client.LLMResponseError("Invalid claim verification references."))
        return ()
    accepted = []
    for proposed, entry in zip(claims, review_inputs, strict=True):
        item, sources = proposed
        identifier = entry["reference"]
        if decisions.get(identifier) != "supported":
            processing.limit("unsupported_claims")
            continue
        if item.uncertain:
            processing.limit("uncertain_associations")
        accepted.append(AnswerClaim(
            claim_id=identifier, kind=item.kind,
            text=f"{item.text} This interpretation is tentative." if item.uncertain else item.text,
            qualified=item.uncertain,
            evidence_ids=tuple(citations.bind(span, "claim", identifier) for span in sources),
        ))
    processing.event("semantic_synthesis_completed", len(accepted))
    return tuple(accepted)


def _operation_claim(calculation: AnswerCalculation, citations: _Citations) -> AnswerClaim | None:
    value = calculation.result.value
    if value is None:
        return None
    exact = str(value.value)
    if value.unit:
        exact = f"{exact} {value.unit}"
    label = calculation.result.label
    if calculation.result.group:
        group = ", ".join(str(item.value) + (f" {item.unit}" if item.unit else "") for item in calculation.result.group)
        label = f"{label} for {group}"
    qualifier = {
        "final": f"The validated {label} is",
        "known_subtotal": f"The known subtotal for {label} is",
        "incomplete": f"The supported result for {label} so far is",
    }[calculation.qualifier]
    name = f"C{calculation.calculation_id}"
    spans = {ref: evidence for evidence, ref in citations.ids.items()}
    return AnswerClaim(
        claim_id=name, kind="calculation", text=f"{qualifier} {exact}.",
        qualified=calculation.qualifier != "final", calculation_id=calculation.calculation_id,
        evidence_ids=tuple(citations.bind(spans[ref], "claim", name) for ref in calculation.evidence_ids),
    )


def _failure(code: str, processing: _Processing, *, result: ResearchResult | None = None,
             retryable: bool = False) -> AnswerResult:
    processing.event("answer_completed")
    return AnswerResult(
        research_id=result.research_id if result else None,
        plan_fingerprint=result.plan_fingerprint if result else None,
        research_status=result.status if result else None,
        status="unavailable", execution="failed", error=AnswerError(code=code, retryable=retryable),
        limitations=("technical_failure",), provider_calls=processing.budget.calls,
        continuation=AnswerContinuation(state=(
            "invalidated" if code in {"scope_changed", "source_changed", "invalid_continuation"}
            else "unavailable"
        )),
        events=tuple(processing.events),
    )


def _continuation(plan: ResearchPlan, result: ResearchResult, snapshot: ResearchSnapshot) -> AnswerContinuation:
    state = research_continuation_state(plan, result, snapshot)
    if result.continuation is None:
        if result.budget_exhaustion and (
            result.presentation == "preview" or "results" in result.budget_exhaustion
            or "run_limit" in result.budget_exhaustion
        ):
            return AnswerContinuation(state="unavailable", purpose=(
                "research" if result.presentation == "preview" or (
                    "run_limit" in result.budget_exhaustion and result.coverage.enumeration != "complete"
                ) else "presentation"
            ))
        return AnswerContinuation(state=state)
    return AnswerContinuation(
        state=state, purpose="research" if result.presentation == "preview" else "presentation",
        token=result.continuation if state == "available" else None,
    )


def _record_citations(records: tuple[ResearchRecord, ...], citations: _Citations) -> None:
    for record in records:
        citations.bind(record.anchor, "record", record.record_id)
        for cell in record.cells:
            for candidate in cell.candidates:
                citations.bind(candidate.evidence, "field", record.record_id, cell.field)


def _insufficiency(
    result: ResearchResult, checked: ValidatedEvidence, conflicts: bool, processing: _Processing,
) -> tuple[str, ...]:
    reasons = []
    if checked.rejected or any(issue.code == "invalid_evidence" for issue in result.issues):
        reasons.append("rejected_evidence")
    if conflicts:
        reasons.append("conflicting_values")
    if checked.uncertain:
        reasons.append("unresolved_associations")
    if result.coverage.unreadable_pages or result.coverage.documents_unavailable:
        reasons.append("unreadable_content")
    if result.unresolved_fields:
        reasons.append("unsupported_fields")
    if "unsupported_claims" in processing.limitations:
        reasons.append("unsupported_claims")
    return tuple(reasons) or ("no_relevant_evidence",)


def _answer_text(
    claims: tuple[AnswerClaim, ...], records: tuple[ResearchRecord, ...], documents: tuple[ResearchTarget, ...],
    *, status: str, catalogue_zero: bool, has_more_research: bool,
) -> str | None:
    if claims:
        return " ".join(claim.text for claim in claims)
    if status == "unavailable":
        return None
    if catalogue_zero:
        return "No matching documents were found in the authorized catalogue."
    matching_documents = sum(item.inclusion == "included" for item in documents)
    unknown_documents = len(documents) - matching_documents
    if documents:
        summary = f"This page shows {matching_documents} matching documents."
        if unknown_documents:
            summary += f" Classification or membership is unresolved for {unknown_documents} documents on this page."
        return summary
    matched = [item for item in records if item.inclusion == "included"]
    if len(matched) == 1 and len(matched[0].cells) == 1:
        field = matched[0].cells[0]
        if field.status == "found":
            value = field.candidates[0].raw
            return f"The reported {field.field} is {value}" + ("" if value.endswith((".", "!", "?")) else ".")
    if matched and status in {"complete", "partial"}:
        return "The supported records are shown below."
    if status == "partial" and has_more_research:
        return "Research paused with sources still to examine."
    if status == "partial":
        return "The available sources support a partial result."
    if status == "insufficient_evidence":
        return "The examined sources did not establish an answer."
    return None


def generate_research_answer(
    plan: ResearchPlan, research_result: ResearchResult, *, principal: AuthenticatedPrincipal,
) -> AnswerResult:
    """Validate an in-process research result and compose a grounded internal answer."""
    processing = _Processing()
    try:
        plan = ResearchPlan.model_validate_json(plan.model_dump_json())
    except (ValidationError, ValueError, AttributeError):
        return _failure("invalid_result", processing)
    if not isinstance(principal, AuthenticatedPrincipal) or principal.user.id != plan.scope.owner_id:
        return _failure("unauthorized", processing)
    if not isinstance(research_result, ResearchResult):
        return _failure("invalid_result", processing)
    try:
        snapshot = research_snapshot(research_result)
        fingerprint = hashlib.sha256(plan.model_dump_json().encode()).hexdigest()
        if (
            snapshot is None or research_result.plan_fingerprint != fingerprint
            or research_result.strategy != plan.strategy
        ):
            return _failure("invalid_result", processing)
    except (ValidationError, ValueError, TypeError):
        return _failure("invalid_result", processing)

    result = research_result
    processing.event("research_received")
    continuation = _continuation(plan, result, snapshot)
    if result.status == "clarification_required":
        processing.event("answer_completed")
        return AnswerResult(
            research_id=result.research_id, plan_fingerprint=result.plan_fingerprint,
            status="clarification_required", execution="completed", research_status=result.status,
            clarifications=result.clarifications, continuation=continuation, events=tuple(processing.events),
            research_events=result.events,
        )
    if result.status == "failed":
        code = next((issue.code for issue in reversed(result.issues) if issue.code in (
            _TERMINAL_ISSUES | {"scope_changed", "source_changed", "unauthorized"}
        )), "research_failed")
        if code == "invalid_extraction":
            code = "invalid_provider_response"
        if not snapshot.manifest or code in {"scope_changed", "source_changed", "unauthorized"}:
            return _failure(code, processing, result=result, retryable=any(
                issue.retryable for issue in result.issues
            ))
        processing.semantic_error = AnswerError(code=code)
    elif result.status == "continuation_required" and result.presentation == "preview" and (
        not result.budget_exhaustion or snapshot.seal is None
    ):
        issue = next((issue for issue in reversed(result.issues) if issue.code in _TERMINAL_ISSUES), None)
        if issue is not None:
            processing.semantic_error = AnswerError(
                code="invalid_provider_response" if issue.code == "invalid_extraction" else issue.code,
                retryable=issue.retryable,
            )
    if processing.semantic_error is None:
        permanent = next((issue.code for issue in result.issues
                          if issue.code in {"provider_unavailable", "provider_configuration", "provider_budget"}
                          and not issue.retryable), None)
        if permanent is not None:
            processing.semantic_error = AnswerError(code=permanent)
    tools = ResearchTools(plan.scope, processing.deadline)
    try:
        issue = recheck_research_snapshot(snapshot, tools)
        if issue is not None:
            return _failure(issue, processing, result=result)
        processing.event("evidence_validation_started")
        narrative = _narrative_intent(plan) and result.result_offset == 0 and continuation.purpose != "research"
        checked = validate_evidence(
            plan, result, snapshot, tools, processing.budget, narrative=narrative,
        )
        processing.event("evidence_validation_completed", len(checked.canonical))
        if checked.rejected or checked.uncertain:
            processing.event("unsupported_information", checked.rejected + checked.uncertain)
        if checked.rejected:
            processing.limit("rejected_evidence")
        if checked.uncertain:
            processing.limit("uncertain_associations")
        if checked.limited:
            processing.limit("answer_budget")
        for error in checked.semantic_errors:
            processing.provider_failure(error)
        citations = _Citations(checked)
        by_id = {record.record_id: record for record in checked.records}
        records = tuple(
            by_id[item.record_id] for item in result.records if item.record_id in by_id
            and by_id[item.record_id].inclusion != "excluded"
        )
        document_lookup = "document_discovery" in plan.understanding.intents
        catalogue = tuple(item for item in checked.catalogue if item.inclusion != "excluded")
        offset = result.result_offset
        documents = catalogue[:plan.understanding.output.requested_limit][offset:offset + plan.budget.max_results] if document_lookup else ()
        _record_citations(records, citations)
        for item in documents:
            if item.inclusion == "included":
                for span in checked.membership_support.get(target_key(item), ()):
                    citations.bind(span, "record", f"document-{item.document_id}-{item.version_id or 0}")
        calculations, calculations_useful, calculations_incomplete = _calculate(
            plan, result, snapshot, checked, processing, citations,
        )
        if records or documents or calculations:
            processing.event("structured_answer_composed", len(records) + len(documents) + len(calculations))
        narrative_claims = _synthesize(
            plan, result, snapshot, checked, calculations, processing, citations,
        ) if narrative and processing.semantic_error is None else ()
        if narrative and not narrative_claims:
            processing.limit("narrative_omitted")
        claims = narrative_claims + tuple(
            claim for item in calculations if (claim := _operation_claim(item, citations)) is not None
        )
        issue = recheck_research_snapshot(snapshot, tools)
        if issue is not None:
            return _failure(issue, processing, result=result)
        if hasattr(tools, "publish_knowledge"):
            stamps = dict(snapshot.stamps)
            targets = {target_key(target): target for target in snapshot.manifest}
            for key, stamp in stamps.items():
                records_for_version = tuple(record for record in checked.records
                                            if (record.document_id, record.version_id) == key
                                            and record.identity == "anchored"
                                            and any(cell.status == "found" for cell in record.cells))
                if records_for_version and key in targets:
                    try:
                        tools.publish_knowledge(
                            targets[key], stamp, plan.understanding.requested_fields, records_for_version,
                            grain=plan.understanding.record_grain,
                            coverage_complete=key in snapshot.source_complete,
                            unresolved_fields=result.unresolved_fields,
                        )
                    except _STORAGE_ERRORS:
                        logger.warning("Verified knowledge publication unavailable")
    except ResearchDeadline:
        return _failure("answer_budget", processing, result=result, retryable=True)
    except _STORAGE_ERRORS:
        return _failure("storage", processing, result=result, retryable=True)

    applicable = [record for record in checked.records if record.inclusion != "excluded"]
    matched_records = [record for record in applicable if record.inclusion == "included"]
    field_names = tuple(item.name for item in plan.understanding.requested_fields)
    supported = tuple(name for name in field_names if any(
        cell.field == name and cell.status == "found" for record in matched_records for cell in record.cells
    ))
    unresolved = tuple(name for name in field_names if name not in supported or any(
        not any(cell.field == name and cell.status == "found" for cell in record.cells) for record in applicable
    ))
    conflict = any(cell.status == "conflicting" for record in applicable for cell in record.cells)
    if unresolved:
        processing.limit("unresolved_fields")
    if conflict:
        processing.limit("conflicting_values")
    declared = plan.completeness.require_full_scope
    if declared and (
        result.coverage.enumeration != "complete" or result.coverage.documents_remaining != 0
        or result.coverage.content == "partial" and result.coverage.records != "complete"
    ):
        processing.limit("incomplete_scope")
    if declared and result.coverage.records in {"partial", "unverified"}:
        processing.limit("unverified_records")
    if result.coverage.failed_pages or result.status == "partial" and result.coverage.content == "partial":
        processing.limit("incomplete_scope")
    if classification_lookup(plan.understanding) and any(item.inclusion == "unknown" for item in checked.catalogue):
        processing.limit("unresolved_classifications")
    if result.coverage.unreadable_pages and (declared or unresolved or plan.scope.kind == "selected"):
        processing.limit("unreadable_content")
    if result.coverage.missing_pages or result.coverage.documents_unavailable:
        if declared or unresolved or plan.scope.kind == "selected":
            processing.limit("missing_content")
    if continuation.purpose == "research":
        processing.limit("continuation_required")
    if result.coverage.budget_limited and (
        declared or unresolved or continuation.purpose == "research" or narrative
    ):
        processing.limit("research_budget")
    if continuation.purpose == "presentation" and continuation.state != "available":
        processing.limit("presentation_limited")
    processing.event("coverage_evaluated", len(supported))

    catalogue_match = document_lookup and bool(catalogue)
    catalogue_zero = (
        plan.evidence == "authorized_version_identity" and declared
        and result.coverage.enumeration == result.coverage.records == "complete" and not catalogue
        and not calculations_incomplete
    )
    supported_conflict = any(cell.status == "conflicting" and len(cell.candidates) > 1
                             for record in matched_records for cell in record.cells)
    provisional = any(record.inclusion == "unknown" and any(cell.status == "found" for cell in record.cells)
                      for record in records)
    if provisional:
        processing.limit("incomplete_scope")
    useful = bool(supported or catalogue_match or catalogue_zero or calculations_useful or narrative_claims or provisional
                  or supported_conflict and plan.understanding.output.format in {"list", "table"})
    if processing.semantic_error:
        processing.limit("technical_failure")
    if useful and not (records or documents or calculations or claims or catalogue_zero):
        processing.limit("presentation_limited")
    insufficiency = ()
    if useful:
        status = "partial" if processing.limitations else "complete"
        if status == "partial":
            processing.event("partial_answer_prepared")
    elif processing.semantic_error:
        status = "unavailable"
    elif continuation.purpose == "research":
        status = "partial"
        processing.event("partial_answer_prepared")
    else:
        status = "insufficient_evidence"
        insufficiency = _insufficiency(result, checked, conflict, processing)
        processing.event("insufficient_evidence_determined")
    execution = "failed" if processing.semantic_error else (
        "continuation_required" if continuation.state == "available" else "completed"
    )
    canonical_citations = citations.result()
    processing.event("citations_validated", len(canonical_citations))
    processing.event("answer_completed")
    return AnswerResult(
        research_id=result.research_id, plan_fingerprint=result.plan_fingerprint,
        status=status, execution=execution, research_status=result.status,
        output_format=plan.understanding.output.format,
        answer_text=_answer_text(claims, records, documents, status=status, catalogue_zero=catalogue_zero,
                                 has_more_research=continuation.purpose == "research"),
        records=records, documents=documents, calculations=calculations, claims=claims,
        citations=canonical_citations,
        coverage=AnswerCoverage(
            scope=plan.scope, research=result.coverage, research_budget_exhaustion=result.budget_exhaustion,
            require_full_scope=declared, supported_fields=supported, unresolved_fields=unresolved,
            records_validated=sum(record.identity == "anchored" for record in checked.records),
            records_considered=len(snapshot.records),
            evidence_validated=len(checked.canonical), evidence_rejected=checked.rejected,
            synthesis_evidence_sent=processing.synthesis_sent, synthesis_limited=processing.synthesis_limited,
        ),
        limitations=tuple(processing.limitations), insufficiency=insufficiency, continuation=continuation,
        presentation=result.presentation, result_offset=result.result_offset,
        provider_calls=processing.budget.calls, events=tuple(processing.events), error=processing.semantic_error,
        research_events=result.events,
    )


@dataclass(frozen=True)
class ResearchAnswer:
    """Internal composition result. Research continuation is explicitly caller-driven."""

    plan: ResearchPlan | None
    research_result: ResearchResult | None
    answer: AnswerResult


def answer_question(request: ResearchQueryRequest, *, principal: AuthenticatedPrincipal) -> ResearchAnswer:
    """Plan, execute one research batch and prepare its grounded answer."""
    try:
        plan = plan_research(request, principal=principal)
    except ResearchPlanningError as error:
        mapping = {
            "invalid_scope": "unauthorized", "scope_unavailable": "storage",
            "configuration": "provider_configuration", "timeout": "provider_timeout",
            "rate_limit": "provider_rate_limit", "admission_deferred": "provider_deferred",
            "provider_cooldown": "provider_cooldown", "provider": "provider_unavailable",
            "invalid_response": "invalid_provider_response", "planning_budget": "answer_budget",
            "provider_budget": "provider_budget",
        }
        answer = _failure(
            mapping.get(error.reason, "planning_failed"), _Processing(),
            retryable=error.retryable or error.reason in {"timeout", "rate_limit", "scope_unavailable"},
        )
        if error.retry_after is not None and answer.error is not None:
            answer = answer.model_copy(update={
                "error": answer.error.model_copy(update={
                    "retry_after_seconds": min(31_536_000, ceil(error.retry_after)),
                }),
            })
        return ResearchAnswer(None, None, answer)
    return _answer_batch(plan, principal)


def continue_answer_question(
    plan: ResearchPlan, *, principal: AuthenticatedPrincipal, continuation: ResearchContinuation,
    presentation_only: bool = False,
) -> ResearchAnswer:
    return _answer_batch(plan, principal, continuation, presentation_only=presentation_only)


def _answer_batch(
    plan: ResearchPlan, principal: AuthenticatedPrincipal,
    continuation: ResearchContinuation | None = None,
    *, presentation_only: bool = False,
) -> ResearchAnswer:
    try:
        options = {"presentation_only": True} if presentation_only else {}
        result = execute_research(plan, principal=principal, continuation=continuation, **options)
    except ResearchExecutionError as error:
        return ResearchAnswer(plan, None, _failure(
            error.code if error.code != "invalid_plan" else "invalid_result", _Processing(),
        ))
    try:
        return ResearchAnswer(plan, result, generate_research_answer(plan, result, principal=principal))
    except ResearchCancelled:
        if result.continuation is not None:
            discard_research_continuation(plan, result.continuation)
        raise
