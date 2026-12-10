"""Authorize explicit selections and build bounded plans for a later executor."""

from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, ValidationError, field_validator, model_validator
from sqlalchemy.exc import SQLAlchemyError

from document_agent.auth import AuthenticatedPrincipal
from document_agent.db.database import DatabaseConfigurationError, session_scope
from document_agent.db.intelligence_repository import get_version_intelligence
from document_agent.db.postgres_catalogue import (
    PostgresCatalogueError,
    resolve_owned_research_versions,
)
from document_agent.processing import llm_client
from document_agent.processing.contextual_index import normalize_index_value
from document_agent.processing.field_semantics import normalize_field_label
from document_agent.processing.document_profile import DocumentProfileRequest, ProfileModel
from document_agent.processing.research_activity import check_research_cancelled, report_research_activity
from document_agent.processing.query_understanding import (
    Completeness,
    QueryUnderstanding,
    ShortText,
    question_contains_literal,
    understand_query,
)
from document_agent.processing.retrieval import (
    MAX_CONTEXTUAL_QUERY_LENGTH,
    CatalogueRestrictions,
    ContextualSearch,
)


MAX_SELECTION = 32
MAX_STRUCTURED_VERSIONS = 8
MAX_RESEARCH_STEPS = 14
Question = Annotated[str, Field(min_length=1, max_length=500)]
CatalogueID = Annotated[int, Field(ge=1, le=2_147_483_647)]
Strategy = Literal["targeted", "direct", "exhaustive", "structured", "combined"]
Operation = Literal[
    "discover_contextual", "search_original_content", "enumerate_authorized_versions",
    "resolve_document_references", "read_version_profiles", "read_pages", "extract_fields",
    "validate_evidence", "filter_records", "group_records", "count_records", "aggregate_values",
    "compare_records", "sort_records", "summarize_evidence",
]
PlanningFailure = Literal[
    "invalid_scope", "scope_unavailable", "configuration", "timeout", "rate_limit", "admission_deferred",
    "provider_cooldown",
    "provider", "invalid_response", "planning_budget", "provider_budget", "invalid_plan",
]
_FULL_SCOPE = {"exhaustive", "complete_aggregation"}


class ResearchPlanningError(RuntimeError):
    """Controlled failure with no raw provider, document, or database details."""

    def __init__(
        self, reason: PlanningFailure, *, retryable: bool = False, retry_after: float | None = None,
    ) -> None:
        self.reason = reason
        self.retryable = retryable
        self.retry_after = retry_after
        super().__init__(f"Could not plan research ({reason}).")


def _validate_question(value: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError("Question must not be empty.")
    if "\x00" in normalized or any(0xD800 <= ord(character) <= 0xDFFF for character in normalized):
        raise ValueError("Question contains unsupported characters.")
    return normalized


class VersionReference(ProfileModel):
    document_id: CatalogueID
    version_id: CatalogueID


class ResearchQueryRequest(ProfileModel):
    """Question and application-selected scope. Authentication is provided separately."""

    question: Question
    document_ids: Annotated[
        tuple[CatalogueID, ...], Field(min_length=1, max_length=MAX_SELECTION)
    ] | None = None
    pinned_versions: Annotated[
        tuple[VersionReference, ...], Field(min_length=1, max_length=MAX_SELECTION)
    ] | None = None
    restrictions: CatalogueRestrictions = Field(default_factory=CatalogueRestrictions)

    _normalize_question = field_validator("question")(_validate_question)

    @model_validator(mode="after")
    def check_selection(self) -> Self:
        documents = self.document_ids or ()
        pins = self.pinned_versions or ()
        if len(set(documents)) != len(documents) or len({pin.version_id for pin in pins}) != len(pins):
            raise ValueError("Selection IDs must be unique.")
        if documents and any(pin.document_id not in documents for pin in pins):
            raise ValueError("Pinned versions must belong to explicitly selected documents.")
        return self


class SelectedVersion(ProfileModel):
    document_id: CatalogueID
    version_id: CatalogueID | None


def _library_scope_kind(restrictions: CatalogueRestrictions) -> Literal["library", "subset"]:
    return "subset" if (
        restrictions.collection_id is not None or restrictions.file_types or restrictions.exclude_archived
    ) else "library"


class AuthorizedScope(ProfileModel):
    """Owner ceiling for execution. Explicit selections bind exact version IDs."""

    owner_id: CatalogueID
    kind: Literal["library", "subset", "selected"]
    restrictions: CatalogueRestrictions
    targets: Annotated[tuple[SelectedVersion, ...], Field(max_length=2 * MAX_SELECTION)]

    @model_validator(mode="after")
    def check_scope(self) -> Self:
        expected = "selected" if self.targets else _library_scope_kind(self.restrictions)
        if self.kind != expected:
            raise ValueError("Authorized scope must match its selected versions and restrictions.")
        documents = {target.document_id for target in self.targets}
        version_ids = [target.version_id for target in self.targets if target.version_id is not None]
        versionless = {target.document_id for target in self.targets if target.version_id is None}
        versioned = {target.document_id for target in self.targets if target.version_id is not None}
        if (
            len(set(version_ids)) != len(version_ids)
            or len(set(self.targets)) != len(self.targets)
            or len(documents) > MAX_SELECTION
            or versionless & versioned
        ):
            raise ValueError("Authorized version targets must be distinct and consistent.")
        return self


class ResearchBudget(ProfileModel):
    """Backend caps for one future execution run or batch."""

    max_steps: Annotated[int, Field(ge=1, le=MAX_RESEARCH_STEPS)] = MAX_RESEARCH_STEPS
    documents_per_batch: Annotated[int, Field(ge=1, le=20)] = 20
    max_pages: Annotated[int, Field(ge=1, le=160)] = 160
    max_provider_calls: Annotated[int, Field(ge=0, le=12)] = 12
    max_input_tokens_per_call: Annotated[int, Field(ge=1, le=8_192)] = 8_192
    max_completion_tokens_per_call: Annotated[int, Field(ge=1, le=2_048)] = 2_048
    deadline_seconds: Annotated[int, Field(ge=1, le=90)] = 90
    max_results: Annotated[int, Field(ge=1, le=250)] = 250

    @property
    def max_input_bytes_per_call(self) -> int:
        """The serialized request limit. Keep the legacy plan field on the wire."""
        return self.max_input_tokens_per_call


class ResearchStep(ProfileModel):
    operation: Operation
    when: Literal["always", "profile_insufficient"] = "always"
    advisory: bool = False


class StructuredSource(VersionReference):
    """Fingerprint of a current profile with a sourced scalar for every required field."""

    source_fingerprint: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class CompletenessPolicy(ProfileModel):
    requirement: Completeness
    basis: Literal["ranked_candidates", "selected_versions", "authorized_enumeration", "not_planned"]
    require_full_scope: bool
    coverage: Literal["not_evaluated"] = "not_evaluated"
    on_budget_exhaustion: Literal["partial_or_continue"] = "partial_or_continue"


def _clarifications(understanding: QueryUnderstanding) -> tuple[str, ...]:
    if understanding.ambiguities:
        return understanding.ambiguities
    if understanding.primary_intent == "unknown":
        return ("What would you like to find out about the documents?",)
    return ()


def _structured_eligible(scope: AuthorizedScope, understanding: QueryUnderstanding) -> bool:
    return (
        scope.kind == "selected"
        and len(scope.targets) <= MAX_STRUCTURED_VERSIONS
        and all(target.version_id is not None for target in scope.targets)
        and understanding.record_grain == "reported_per_version"
        and understanding.intents <= {"fact_retrieval", "comparison", "filtering"}
        and ("comparison" not in understanding.intents or len(scope.targets) > 1)
        and bool(understanding.requested_fields)
        and not understanding.temporal_constraints
        and not understanding.document_references
        and not understanding.document_requirements
        and not understanding.group_by
    )


def _strategy(
    scope: AuthorizedScope,
    understanding: QueryUnderstanding,
    structured_sources: tuple[StructuredSource, ...],
) -> Strategy | None:
    if _clarifications(understanding):
        return None
    if structured_sources:
        selected = {(target.document_id, target.version_id) for target in scope.targets}
        available = {(source.document_id, source.version_id) for source in structured_sources}
        if not _structured_eligible(scope, understanding) or selected != available or (
            len(structured_sources) != len(available)
        ):
            raise ValueError("Structured research requires current sourced facts for every selected version.")
        return "structured"
    if understanding.required_completeness in _FULL_SCOPE:
        return "exhaustive"
    if scope.kind == "selected":
        return "direct"
    if (
        understanding.document_references or understanding.document_requirements
        or understanding.intents & {"summarization", "information_extraction", "cross_document_reasoning"}
        or ("document_discovery" in understanding.intents and len(understanding.intents) > 1)
    ):
        return "combined"
    return "targeted"


def _catalogue_only(understanding: QueryUnderstanding, strategy: Strategy) -> bool:
    if classification_lookup(understanding):
        return True
    if understanding.intents == {"document_discovery"} and strategy == "targeted":
        return not (understanding.requested_fields or understanding.document_requirements
                    or understanding.filters
                    or understanding.temporal_constraints)
    return (
        "document_discovery" in understanding.intents
        and understanding.intents <= {"document_discovery", "listing", "counting"}
        and not (understanding.requested_fields or understanding.category_hints
                 or understanding.document_type_hints or understanding.entities
                 or understanding.document_references or understanding.document_requirements
                 or understanding.filters
                 or understanding.temporal_constraints)
    )


def classification_lookup(understanding: QueryUnderstanding) -> bool:
    """Recognize a lookup of supported catalogue classifications."""
    return (
        "document_discovery" in understanding.intents
        and understanding.intents <= {"document_discovery", "listing", "counting"}
        and (understanding.document_type_hints or understanding.category_hints
             or understanding.intents == {"document_discovery"} and understanding.output.format in {"answer", "table"})
        and not (understanding.requested_fields or understanding.entities
                 or understanding.document_requirements or understanding.filters or understanding.temporal_constraints)
    )


def targeted_scalar_lookup(understanding: QueryUnderstanding) -> bool:
    return (
        understanding.intents == {"fact_retrieval"}
        and understanding.record_grain == "reported_per_version"
        and len(understanding.requested_fields) == 1
        and not (understanding.filters or understanding.temporal_constraints
                 or understanding.document_references or understanding.document_requirements)
    )


def _steps(strategy: Strategy | None, understanding: QueryUnderstanding) -> tuple[ResearchStep, ...]:
    if strategy is None:
        return ()
    operations: list[ResearchStep] = []

    def add(*items: Operation, fallback: bool = False) -> None:
        operations.extend(ResearchStep(
            operation=item, when="profile_insufficient" if fallback else "always",
            advisory=item in {"discover_contextual", "read_version_profiles"},
        ) for item in items)

    if strategy in {"targeted", "combined"} and not understanding.document_references:
        add("discover_contextual", "search_original_content")
    if strategy == "exhaustive":
        add("enumerate_authorized_versions")
    if understanding.document_references:
        add("resolve_document_references")
    if strategy == "structured" or classification_lookup(understanding) or (
        strategy == "targeted" and targeted_scalar_lookup(understanding)
    ) or (
        strategy == "exhaustive"
        and understanding.record_grain == "reported_per_version"
        and bool(understanding.requested_fields)
    ):
        add("read_version_profiles")
    if strategy != "targeted" and not _catalogue_only(understanding, strategy):
        add("read_pages", fallback=strategy == "structured")
    if understanding.requested_fields or (
        understanding.record_subject is not None and not _catalogue_only(understanding, strategy)
    ):
        add("extract_fields", fallback=strategy == "structured" or (
            strategy == "targeted" and targeted_scalar_lookup(understanding)
        ))
    add("validate_evidence")
    if understanding.filters or understanding.temporal_constraints or understanding.document_requirements:
        add("filter_records")
    if understanding.group_by:
        add("group_records")
    if "counting" in understanding.intents:
        add("count_records")
    if "aggregation" in understanding.intents:
        add("aggregate_values")
    if understanding.comparison is not None:
        add("compare_records")
    if understanding.sort_by:
        add("sort_records")
    if "summarization" in understanding.intents:
        add("summarize_evidence")
    return tuple(operations)


def _coverage_policy(strategy: Strategy | None, understanding: QueryUnderstanding) -> CompletenessPolicy:
    requirement = understanding.required_completeness
    basis = {
        None: "not_planned",
        "targeted": "ranked_candidates",
        "combined": "selected_versions" if understanding.document_references else "ranked_candidates",
        "direct": "selected_versions",
        "structured": "selected_versions",
        "exhaustive": "authorized_enumeration",
    }[strategy]
    return CompletenessPolicy(
        requirement=requirement, basis=basis, require_full_scope=requirement in _FULL_SCOPE,
    )


def _discovery(
    strategy: Strategy | None, scope: AuthorizedScope, understanding: QueryUnderstanding,
    question: str, budget: ResearchBudget,
) -> ContextualSearch | None:
    if strategy not in {"targeted", "combined"} or understanding.document_references:
        return None
    terms = (term.replace('"', " ").strip() for term in understanding.search_terms)
    phrases = []
    remaining = MAX_CONTEXTUAL_QUERY_LENGTH
    separator = " OR "
    for term in dict.fromkeys(term for term in terms if term):
        phrase = f'"{term}"'
        length = len(phrase) + (len(separator) if phrases else 0)
        if length <= remaining:
            phrases.append(phrase)
            remaining -= length
    return ContextualSearch(
        query=separator.join(phrases) or question,
        **scope.restrictions.model_dump(),
        limit=min(budget.documents_per_batch, budget.max_results),
    )


def _validate_literals(question: str, understanding: QueryUnderstanding) -> None:
    if _clarifications(understanding):
        return
    literals = (
        *understanding.document_references, *understanding.document_requirements,
        *(item.expression for item in understanding.temporal_constraints),
        *(value for item in understanding.filters for value in item.values),
    )
    if any(not question_contains_literal(question, literal) for literal in literals):
        raise ValueError("Proposed scope references and constraints must come from the question.")


class ResearchPlan(ProfileModel):
    """Serializable plan. Execution must reauthorize its owner and version targets."""

    schema_revision: Literal[1] = 1
    question: Question
    understanding: QueryUnderstanding
    scope: AuthorizedScope
    status: Literal["ready", "needs_clarification"]
    strategy: Strategy | None
    steps: Annotated[tuple[ResearchStep, ...], Field(max_length=MAX_RESEARCH_STEPS)]
    structured_sources: Annotated[tuple[StructuredSource, ...], Field(max_length=MAX_STRUCTURED_VERSIONS)]
    contextual_search: ContextualSearch | None
    completeness: CompletenessPolicy
    evidence: Literal["canonical_page_spans", "authorized_version_identity"]
    reference_policy: Literal["resolve_within_scope_or_clarify", "none"]
    budget: ResearchBudget
    clarifications: Annotated[tuple[ShortText, ...], Field(max_length=4)]

    _normalize_question = field_validator("question")(_validate_question)

    @model_validator(mode="after")
    def check_plan(self) -> Self:
        strategy = _strategy(self.scope, self.understanding, self.structured_sources)
        clarifications = _clarifications(self.understanding)
        if strategy is None and self.structured_sources:
            raise ValueError("Clarification cannot carry executable source bindings.")
        if (
            self.strategy != strategy or self.clarifications != clarifications
            or self.status != ("needs_clarification" if clarifications else "ready")
            or self.steps != _steps(strategy, self.understanding)
            or self.completeness != _coverage_policy(strategy, self.understanding)
            or self.evidence != _evidence_policy(strategy, self.understanding)
            or self.reference_policy != _reference_policy(strategy, self.understanding)
            or self.contextual_search != _discovery(
                strategy, self.scope, self.understanding, self.question, self.budget,
            )
            or len(self.steps) > self.budget.max_steps
        ):
            raise ValueError("Research plan is inconsistent with its scope, intent, or budget.")
        _validate_literals(self.question, self.understanding)
        return self


def _evidence_policy(strategy: Strategy | None, understanding: QueryUnderstanding) -> Literal[
    "canonical_page_spans", "authorized_version_identity"
]:
    if strategy is not None and _catalogue_only(understanding, strategy):
        return "authorized_version_identity"
    return "canonical_page_spans"


def _reference_policy(strategy: Strategy | None, understanding: QueryUnderstanding) -> Literal[
    "resolve_within_scope_or_clarify", "none"
]:
    return "resolve_within_scope_or_clarify" if strategy and understanding.document_references else "none"


def _authorize_scope(request: ResearchQueryRequest, owner_id: int) -> AuthorizedScope:
    pins = request.pinned_versions or ()
    documents = request.document_ids or tuple(sorted({pin.document_id for pin in pins}))
    if not documents:
        return AuthorizedScope(
            owner_id=owner_id, kind=_library_scope_kind(request.restrictions),
            restrictions=request.restrictions, targets=(),
        )

    pairs = tuple((pin.document_id, pin.version_id) for pin in pins)
    pinned_document_ids = {pin.document_id for pin in pins}
    try:
        versions = resolve_owned_research_versions(
            owner_id=owner_id, document_ids=documents, pinned_versions=pairs,
            **request.restrictions.model_dump(),
        )
    except (DatabaseConfigurationError, PostgresCatalogueError, SQLAlchemyError):
        raise ResearchPlanningError("scope_unavailable") from None
    if (
        {version.document_id for version in versions} != set(documents)
        or any(
            (version.document_id, version.version_id) not in pairs
            for version in versions
            if version.document_id in pinned_document_ids
        )
        or not set(pairs).issubset((version.document_id, version.version_id) for version in versions)
    ):
        raise ResearchPlanningError("invalid_scope")
    return AuthorizedScope(
        owner_id=owner_id, kind="selected", restrictions=request.restrictions,
        targets=tuple(SelectedVersion(
            document_id=version.document_id, version_id=version.version_id,
        ) for version in versions),
    )


def _structured_sources(
    scope: AuthorizedScope, understanding: QueryUnderstanding,
) -> tuple[StructuredSource, ...]:
    if _clarifications(understanding) or not _structured_eligible(scope, understanding):
        return ()
    fields = {normalize_field_label(field.name) for field in understanding.requested_fields}
    sources = []
    try:
        with session_scope() as session:
            for target in scope.targets:
                check_research_cancelled()
                lookup = DocumentProfileRequest(
                    owner_id=scope.owner_id, document_id=target.document_id, version_id=target.version_id,
                )
                state = get_version_intelligence(lookup, session=session)
                if state is None or state.status != "completed" or state.freshness != "current" or (
                    state.requires_extraction or state.profile is None
                ):
                    return ()
                profile = state.profile
                if profile.coverage.status != "complete" or (
                    profile.document_id, profile.version_id
                ) != (target.document_id, target.version_id):
                    return ()
                literals: dict[str, set[str]] = {field: set() for field in fields}
                for fact in profile.key_facts:
                    label = normalize_field_label(fact.label)
                    if label in literals:
                        literals[label].add(fact.value)
                if any(len(values) != 1 for values in literals.values()):
                    return ()
                sources.append(StructuredSource(
                    document_id=profile.document_id, version_id=profile.version_id,
                    source_fingerprint=profile.source_fingerprint,
                ))
    except (DatabaseConfigurationError, PostgresCatalogueError, SQLAlchemyError):
        # Contextual intelligence is optional. Exact authorization was resolved separately.
        return ()
    return tuple(sources)


_PROVIDER_FAILURES: tuple[tuple[type[llm_client.LLMError], PlanningFailure], ...] = (
    (llm_client.LLMConfigurationError, "configuration"),
    (llm_client.LLMAuthenticationError, "configuration"),
    (llm_client.LLMTimeoutError, "timeout"),
    (llm_client.LLMProviderCooldown, "provider_cooldown"),
    (llm_client.LLMAdmissionDeferred, "admission_deferred"),
    (llm_client.LLMRateLimitError, "rate_limit"),
    (llm_client.LLMResponseError, "invalid_response"),
    (llm_client.LLMQuotaExceededError, "provider_budget"),
    (llm_client.LLMInputLimitError, "planning_budget"),
    (llm_client.LLMOutputLimitError, "planning_budget"),
)


def plan_research(request: ResearchQueryRequest, *, principal: AuthenticatedPrincipal) -> ResearchPlan:
    """Authorize the declared scope and return a plan without executing research."""
    try:
        if not isinstance(principal, AuthenticatedPrincipal):
            raise ResearchPlanningError("invalid_scope")
        check_research_cancelled()
        owner_id = principal.user.id
        if type(owner_id) is not int or not 1 <= owner_id <= 2_147_483_647:
            raise ResearchPlanningError("invalid_scope")
        scope = _authorize_scope(request, owner_id)
        check_research_cancelled()
        understanding = understand_query(request.question, has_explicit_selection=scope.kind == "selected")
        check_research_cancelled()
        report_research_activity("question_understood")
        _validate_literals(request.question, understanding)
        sources = _structured_sources(scope, understanding)
        clarifications = _clarifications(understanding)
        strategy = _strategy(scope, understanding, sources)
        budget = ResearchBudget()
        return ResearchPlan(
            question=request.question, understanding=understanding, scope=scope,
            status="needs_clarification" if clarifications else "ready",
            strategy=strategy, steps=_steps(strategy, understanding),
            structured_sources=sources,
            contextual_search=_discovery(strategy, scope, understanding, request.question, budget),
            completeness=_coverage_policy(strategy, understanding),
            evidence=_evidence_policy(strategy, understanding),
            reference_policy=_reference_policy(strategy, understanding), budget=budget,
            clarifications=clarifications,
        )
    except llm_client.LLMError as error:
        reason = next((label for kind, label in _PROVIDER_FAILURES if isinstance(error, kind)), "provider")
        raise ResearchPlanningError(
            reason, retryable=llm_client.is_transient_provider_error(error),
            retry_after=getattr(error, "retry_after", None),
        ) from None
    except (ValidationError, ValueError):
        raise ResearchPlanningError("invalid_plan") from None
