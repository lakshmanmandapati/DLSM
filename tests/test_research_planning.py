"""Offline tests for typed research planning, authorization and Gemini transport."""

import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from tests.provider_errors import APIStatusError, APITimeoutError
from pydantic import ValidationError
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import SQLAlchemyError

from document_agent.auth import AuthenticatedPrincipal
from document_agent.db import postgres_catalogue
from document_agent.db.db_models import UserModel, UserSessionModel
from document_agent.db.postgres_catalogue import OwnedResearchVersion, PostgresCatalogueError
from document_agent.processing import llm_client, research_plan
from document_agent.processing.document_profile import (
    Classification,
    DocumentIntelligenceProfile,
    KeyFact,
    PageCoverage,
    ProcessingCoverage,
    SourceEvidence,
)
from document_agent.processing.query_understanding import (
    MAX_PLANNING_COMPLETION_TOKENS,
    QueryUnderstanding,
    question_contains_literal,
    understand_query,
)
from document_agent.processing.research_plan import (
    ResearchBudget,
    ResearchPlan,
    ResearchPlanningError,
    ResearchQueryRequest,
    VersionReference,
    plan_research,
)
from document_agent.processing.retrieval import (
    CatalogueRestrictions,
    search_contextual_documents,
    search_extracted_pages,
)


PRINCIPAL = AuthenticatedPrincipal(user=UserModel(id=17), session=UserSessionModel())


def _field(name="start date", *, value_type="date", unit=None):
    return {"name": name, "description": f"The requested {name}.", "value_type": value_type, "unit": unit}


def _proposed(**changes):
    return {
        "goals": ["fact_retrieval"],
        "requested_fields": [_field()],
        "entities": [],
        "document_type_hints": [],
        "category_hints": [],
        "document_references": [],
        "document_requirements": [],
        "search_terms": ["start date"],
        "filters": [],
        "temporal_constraints": [],
        "aggregations": [],
        "comparison": None,
        "group_by": [],
        "sort_by": [],
        "record_subject": None,
        "record_grain": "unspecified",
        "coverage": "targeted",
        "output_format": "answer",
        "requested_limit": None,
        "ambiguities": [],
    } | changes


def provider_query(understanding: QueryUnderstanding) -> dict:
    """Represent an execution-test intent as a mocked provider response."""
    payload = understanding.model_dump(mode="json")
    primary, secondary = payload.pop("primary_intent"), payload.pop("secondary_intents")
    payload["goals"] = [intent for intent in (primary, *secondary)
                        if intent not in {"counting", "aggregation", "comparison"}]
    completeness = payload.pop("completeness")
    payload["coverage"] = "exhaustive" if completeness == "complete_aggregation" else completeness
    output = payload.pop("output")
    payload["output_format"] = output["format"]
    payload["requested_limit"] = output["requested_limit"]
    return payload


@pytest.fixture
def provider(monkeypatch):
    provider = SimpleNamespace(responses=[], calls=[], configs=[])

    def create(**kwargs):
        provider.calls.append(kwargs)
        result = provider.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        content = result if isinstance(result, str) else json.dumps(result)
        return SimpleNamespace(choices=[
            SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=content)),
        ])

    @contextmanager
    def client(**kwargs):
        provider.configs.append(kwargs)
        yield SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setattr(llm_client, "Gemini", client)
    return provider


def _ops(plan):
    return [step.operation for step in plan.steps]


def test_targeted_plan_uses_one_structured_request_and_keeps_original_fallback(provider, monkeypatch):
    provider.responses = [_proposed()]
    authorize = Mock(side_effect=AssertionError("Library planning must not enumerate documents."))
    monkeypatch.setattr(research_plan, "resolve_owned_research_versions", authorize)
    plan = plan_research(ResearchQueryRequest(question="  When did the program start?  "), principal=PRINCIPAL)
    assert plan.strategy == "targeted"
    assert plan.scope.kind == "library" and plan.scope.owner_id == 17 and plan.scope.targets == ()
    assert _ops(plan) == [
        "discover_contextual", "search_original_content", "extract_fields", "validate_evidence",
    ]
    assert plan.steps[0].advisory and not plan.steps[1].advisory
    assert plan.contextual_search.query == '"start date"'
    assert plan.evidence == "canonical_page_spans"
    assert plan.completeness.requirement == "targeted"
    assert plan.completeness.coverage == "not_evaluated"
    assert len(provider.calls) == 1
    call = provider.calls[0]
    assert call["max_completion_tokens"] == MAX_PLANNING_COMPLETION_TOKENS
    assert len(provider.configs) == 1
    assert provider.configs[0]["api_key"] == "synthetic-key" and provider.configs[0]["max_retries"] == 0
    assert 0 < provider.configs[0]["timeout"] <= 20.0
    assert call["response_format"]["json_schema"]["strict"] is True
    assert json.loads(call["messages"][1]["content"]) == {
        "question": "When did the program start?", "has_explicit_selection": False,
    }
    assert ResearchPlan.model_validate_json(plan.model_dump_json()) == plan
    authorize.assert_not_called()


def test_provider_schema_uses_required_closed_objects_and_explicit_nulls(provider):
    provider.responses = [_proposed()]
    plan_research(ResearchQueryRequest(question="When did the program start?"), principal=PRINCIPAL)
    schema = provider.calls[0]["response_format"]["json_schema"]["schema"]

    def check(node):
        if node.get("type") == "object":
            assert node["additionalProperties"] is False
            assert set(node["required"]) == set(node["properties"])
            for prop in node["properties"].values():
                check(prop)
        for child in node.get("$defs", {}).values():
            check(child)
        if "$ref" in node:
            assert node["$ref"].startswith("#/$defs/")
            assert node["$ref"].rsplit("/", 1)[-1] in schema["$defs"]
        if "items" in node:
            check(node["items"])
        for option in node.get("anyOf", []):
            check(option)

    check(schema)
    props = schema["properties"]
    assert {"goals", "coverage", "output_format", "requested_limit"} <= props.keys()
    assert not {"primary_intent", "secondary_intents", "completeness", "output"} & props.keys()
    assert {"type": "null"} in props["comparison"]["anyOf"]
    assert {"type": "null"} in props["requested_limit"]["anyOf"]
    assert {"type": "null"} in schema["$defs"]["RequestedField"]["properties"]["unit"]["anyOf"]


def test_long_discovery_terms_fit_as_whole_phrases(provider):
    terms = [f"topic {index} " + "x" * 72 for index in range(6)]
    assert all(len(term) == 80 for term in terms)
    provider.responses = [_proposed(search_terms=terms)]
    plan = plan_research(ResearchQueryRequest(question="When did the program start?"), principal=PRINCIPAL)
    assert plan.strategy == "targeted"
    assert plan.contextual_search.query == " OR ".join(f'"{term}"' for term in terms[:5])
    assert plan.understanding.search_terms == tuple(terms)


def test_contextual_search_uses_trusted_restrictions_without_semantic_exclusion(provider, monkeypatch):
    provider.responses = [_proposed(
        goals=["document_discovery"], requested_fields=[], category_hints=["Finance"],
        document_type_hints=["Budget statement"], coverage="ranked", output_format="list",
        search_terms=["budget", "forecast"],
    )]
    restrictions = CatalogueRestrictions(collection_id=4, file_types=("TXT", "PDF"), exclude_archived=True)
    plan = plan_research(
        ResearchQueryRequest(question="Find budgets or forecasts.", restrictions=restrictions),
        principal=PRINCIPAL,
    )
    assert plan.scope.kind == "subset"
    assert plan.evidence == "authorized_version_identity"
    assert plan.contextual_search.query == '"budget" OR "forecast"'
    assert plan.contextual_search.category is None and plan.contextual_search.document_type is None
    session = Mock()
    session.execute.return_value.mappings.return_value.all.return_value = []
    search_contextual_documents(plan.contextual_search, owner_id=plan.scope.owner_id, session=session)
    query = session.execute.call_args.args[0].compile(dialect=postgresql.dialect())
    assert "documents.owner_id =" in str(query)
    assert "documents.collection_id =" in str(query)
    assert "documents.file_type IN" in str(query)
    assert "documents.status !=" in str(query)
    assert "document_intelligence.search_metadata @>" not in str(query)
    search_extracted_pages(
        plan.question, owner_id=plan.scope.owner_id, session=session, restrictions=plan.scope.restrictions,
    )
    original = session.execute.call_args.args[0].compile(dialect=postgresql.dialect())
    assert "documents.collection_id =" in str(original)
    assert "documents.file_type IN" in str(original)
    assert "documents.status !=" in str(original)


def test_application_selection_pins_versions_and_keeps_versionless_documents(monkeypatch, provider):
    provider.responses = [_proposed(goals=["summarization"], requested_fields=[])]
    resolve = Mock(return_value=(OwnedResearchVersion(2, 7), OwnedResearchVersion(3, None)))
    monkeypatch.setattr(research_plan, "resolve_owned_research_versions", resolve)
    pin = VersionReference(document_id=2, version_id=7)
    plan = plan_research(ResearchQueryRequest(
        question="Summarize the selected documents.", document_ids=(3, 2), pinned_versions=(pin,),
        restrictions=CatalogueRestrictions(collection_id=5),
    ), principal=PRINCIPAL)
    assert plan.strategy == "direct"
    assert plan.contextual_search is None
    assert _ops(plan) == ["read_pages", "validate_evidence", "summarize_evidence"]
    assert [(item.document_id, item.version_id) for item in plan.scope.targets] == [(2, 7), (3, None)]
    assert resolve.call_args.kwargs == {
        "owner_id": 17, "document_ids": (3, 2), "pinned_versions": ((2, 7),),
        "collection_id": 5, "file_types": (), "exclude_archived": False,
    }
    assert json.loads(provider.calls[0]["messages"][1]["content"]) == {
        "question": "Summarize the selected documents.", "has_explicit_selection": True,
    }


def test_postgres_resolver_binds_owner_exact_pairs_and_latest_versions():
    session = Mock()
    session.execute.return_value = [(2, 7), (2, 8), (3, None)]
    result = postgres_catalogue.resolve_owned_research_versions(
        owner_id=17, document_ids=(2, 3), pinned_versions=((2, 7), (2, 8)),
        collection_id=5, session=session,
    )
    assert result == (OwnedResearchVersion(2, 7), OwnedResearchVersion(2, 8), OwnedResearchVersion(3, None))
    query = session.execute.call_args.args[0].compile(dialect=postgresql.dialect())
    sql = str(query)
    assert "LEFT OUTER JOIN versions ON versions.document_id = documents.id" in sql
    assert "(documents.id, versions.id) IN" in sql
    assert "ORDER BY versions.version_number DESC" in sql
    assert query.params["owner_id_1"] == 17
    assert query.params["collection_id_1"] == 5
    with pytest.raises(ValueError):
        postgres_catalogue.resolve_owned_research_versions(owner_id=None, document_ids=(2,), session=session)


@pytest.mark.parametrize("rows", [
    (),
    (OwnedResearchVersion(2, None),),
    (OwnedResearchVersion(2, 8),),
    (OwnedResearchVersion(2, 7), OwnedResearchVersion(99, 12)),
])
def test_missing_mismatched_or_expanded_scope_fails_before_gemini(monkeypatch, provider, rows):
    monkeypatch.setattr(research_plan, "resolve_owned_research_versions", Mock(return_value=rows))
    with pytest.raises(ResearchPlanningError) as error:
        plan_research(ResearchQueryRequest(
            question="What date is reported?", pinned_versions=(VersionReference(document_id=2, version_id=7),),
        ), principal=PRINCIPAL)
    assert error.value.reason == "invalid_scope"
    assert provider.calls == []


def test_scope_read_failure_is_redacted(monkeypatch, provider):
    monkeypatch.setattr(research_plan, "resolve_owned_research_versions", Mock(
        side_effect=PostgresCatalogueError("private query information"),
    ))
    with pytest.raises(ResearchPlanningError) as error:
        plan_research(ResearchQueryRequest(question="Summarize it.", document_ids=(2,)), principal=PRINCIPAL)
    assert error.value.reason == "scope_unavailable"
    assert "private" not in str(error.value)
    assert provider.calls == []


def test_invoice_identifier_listing_defaults_to_one_value_per_version(provider):
    provider.responses = [_proposed(
        goals=["listing"], requested_fields=[_field("invoice_numbers", value_type="identifier")],
        search_terms=["invoice number"], record_grain="records", coverage="exhaustive",
        output_format="list",
    )]

    result = understand_query("List out the all the Invoice Numbers", has_explicit_selection=False)

    assert result.record_grain == "reported_per_version"
    assert result.requested_fields[0].name == "invoice_numbers"
    assert result.record_subject is None


def test_explicit_row_grain_is_preserved_for_invoice_listing(provider):
    provider.responses = [_proposed(
        goals=["listing"], requested_fields=[_field("invoice number", value_type="identifier")],
        search_terms=["invoice number"], record_grain="records", coverage="exhaustive",
        output_format="list", record_subject="invoice line item",
    )]

    result = understand_query("List invoice numbers by line item", has_explicit_selection=False)

    assert result.record_grain == "records"


@pytest.mark.parametrize(
    ("question", "field_name", "search_term"),
    [
        ("List all ACK Numbers", "ack_numbers", "ack number"),
        ("List all URN Numbers", "urn_numbers", "urn number"),
    ],
)
def test_abbreviated_document_identifiers_use_per_version_grain(provider, question, field_name, search_term):
    provider.responses = [_proposed(
        goals=["listing"], requested_fields=[_field(field_name, value_type="identifier")],
        search_terms=[search_term], record_grain="unspecified", coverage="exhaustive",
        output_format="list",
    )]

    result = understand_query(question, has_explicit_selection=False)

    assert result.record_grain == "reported_per_version"


@pytest.mark.parametrize(
    ("question", "changes", "required", "expected_ops"),
    [
        (
            "List the shift dates.", {"goals": ["listing"], "output_format": "list"},
            "exhaustive", ["enumerate_authorized_versions", "read_pages", "extract_fields", "validate_evidence"],
        ),
        (
            "List out the all the Invoice Numbers", {
                "goals": ["listing"], "requested_fields": [_field("invoice_number", value_type="identifier")],
                "record_grain": "reported_per_version", "output_format": "list",
            }, "exhaustive", ["enumerate_authorized_versions", "read_version_profiles", "read_pages",
                              "extract_fields", "validate_evidence"],
        ),
        (
            "How many participants attended?", {
                "goals": [], "requested_fields": [],
                "aggregations": [{"function": "count", "field": None, "result_name": "participant count"}],
                "record_subject": "participant",
                "output_format": "number",
            }, "complete_aggregation", ["enumerate_authorized_versions", "read_pages",
                                        "extract_fields", "validate_evidence", "count_records"],
        ),
        (
            "Compare reported capacities.", {
                "goals": [],
                "comparison": {"criteria": ["reported capacity"], "method": "side_by_side", "field": None},
                "record_grain": "reported_per_version",
            }, "exhaustive", ["enumerate_authorized_versions", "read_version_profiles", "read_pages", "extract_fields",
                              "validate_evidence", "compare_records"],
        ),
        (
            "Determine the number of documents in the library.", {
                "goals": ["document_discovery"],
                "requested_fields": [], "aggregations": [
                    {"function": "count", "field": None, "result_name": "document count"},
                ], "output_format": "number",
            }, "complete_aggregation", ["enumerate_authorized_versions", "validate_evidence", "count_records"],
        ),
    ],
)
def test_implicit_completeness_never_degrades_to_ranked(provider, question, changes, required, expected_ops):
    provider.responses = [_proposed(**changes, coverage="ranked")]
    plan = plan_research(ResearchQueryRequest(question=question), principal=PRINCIPAL)
    assert plan.strategy == "exhaustive"
    assert plan.understanding.completeness == required
    assert plan.completeness.requirement == required
    assert plan.completeness.require_full_scope
    assert plan.completeness.on_budget_exhaustion == "partial_or_continue"
    assert plan.contextual_search is None
    assert _ops(plan) == expected_ops


def test_multi_operation_plan_keeps_typed_fields_filters_time_grouping_and_sort(provider):
    proposal = _proposed(
        goals=["filtering"],
        requested_fields=[
            _field("facility", value_type="text"),
            _field("region", value_type="text"),
            _field("capacity", value_type="decimal", unit="kW"),
            _field("approval date"),
        ],
        filters=[{"field": "region", "operator": "eq", "values": ["North"]}],
        temporal_constraints=[{"field": "approval date", "expression": "last quarter"}],
        aggregations=[
            {"function": "sum", "field": "capacity", "result_name": "total capacity"},
            {"function": "count", "field": None, "result_name": "facility count"},
        ],
        group_by=["facility"], sort_by=[{"field": "total capacity", "direction": "descending"}],
        record_subject="approval record",
        coverage="targeted", output_format="table",
    )
    provider.responses = [proposal]
    question = "For North approvals last quarter, total the kW and count records per facility, highest total first."
    plan = plan_research(ResearchQueryRequest(question=question), principal=PRINCIPAL)
    assert plan.strategy == "exhaustive"
    assert _ops(plan) == [
        "enumerate_authorized_versions", "read_pages", "extract_fields", "validate_evidence",
        "filter_records", "group_records", "count_records", "aggregate_values", "sort_records",
    ]
    assert plan.understanding.requested_fields[2].unit == "kW"
    assert plan.understanding.primary_intent == "aggregation"
    assert plan.understanding.secondary_intents == ("counting", "filtering")
    assert plan.understanding.temporal_constraints[0].expression == "last quarter"
    assert plan.understanding.output.format == "table"
    assert ResearchPlan.model_validate_json(plan.model_dump_json()) == plan


def test_complete_document_subset_uses_membership_conditions_without_ranked_exclusion(provider):
    provider.responses = [_proposed(
        goals=["document_discovery", "filtering"], requested_fields=[],
        document_type_hints=["Inspection report"], document_requirements=["municipal inspection reports"],
        aggregations=[{"function": "count", "field": None, "result_name": "report count"}],
        record_subject="document", output_format="number",
    )]
    plan = plan_research(ResearchQueryRequest(
        question="How many municipal inspection reports are in the library?"
    ), principal=PRINCIPAL)
    assert plan.strategy == "exhaustive" and plan.contextual_search is None
    assert plan.understanding.document_requirements == ("municipal inspection reports",)
    assert plan.evidence == "canonical_page_spans"
    assert _ops(plan) == [
        "enumerate_authorized_versions", "read_pages", "extract_fields", "validate_evidence",
        "filter_records", "count_records",
    ]


def test_numeric_comparison_and_distinct_count_remain_typed_operations(provider):
    provider.responses = [
        _proposed(
            goals=[], requested_fields=[_field("capacity", value_type="decimal", unit="kW")],
            comparison={"criteria": ["capacity"], "method": "difference", "field": "capacity"},
            output_format="number",
        ),
        _proposed(
            goals=[], requested_fields=[_field("participant", value_type="identifier")],
            aggregations=[{"function": "count_distinct", "field": "participant", "result_name": "unique count"}],
            output_format="number",
        ),
    ]
    compare = plan_research(
        ResearchQueryRequest(question="What is the difference in reported capacity between facilities?"),
        principal=PRINCIPAL,
    )
    count = plan_research(
        ResearchQueryRequest(question="How many distinct participants attended?"), principal=PRINCIPAL,
    )
    assert compare.strategy == count.strategy == "exhaustive"
    assert compare.understanding.comparison.method == "difference"
    assert count.understanding.aggregations[0].function == "count_distinct"
    assert _ops(compare)[-1] == "compare_records"
    assert _ops(count)[-1] == "count_records"


def test_named_document_resolves_exact_scope_before_direct_reading(provider):
    provider.responses = [_proposed(
        goals=["summarization"], requested_fields=[], document_references=["Harbor Policy"],
    )]
    plan = plan_research(ResearchQueryRequest(question="Summarize Harbor Policy."), principal=PRINCIPAL)
    assert plan.strategy == "combined"
    assert plan.reference_policy == "resolve_within_scope_or_clarify"
    assert plan.contextual_search is None and plan.completeness.basis == "selected_versions"
    assert _ops(plan) == [
        "resolve_document_references", "read_pages", "validate_evidence", "summarize_evidence",
    ]


def test_cross_document_explanation_preserves_multiple_goals(provider):
    provider.responses = [_proposed(
        goals=["cross_document_reasoning", "explanation", "summarization"],
        requested_fields=[],
        document_references=["Harbor Policy", "Field Guide"],
        output_format="summary",
    )]
    plan = plan_research(ResearchQueryRequest(
        question="Explain the relationship between Harbor Policy and Field Guide, then summarize it.",
    ), principal=PRINCIPAL)
    assert plan.strategy == "combined"
    assert plan.understanding.secondary_intents == ("explanation", "summarization")
    assert plan.understanding.document_references == ("Harbor Policy", "Field Guide")
    assert _ops(plan)[-1] == "summarize_evidence"


def test_presentation_limit_does_not_reduce_full_scope(provider):
    provider.responses = [_proposed(
        goals=["listing"], output_format="list", requested_limit=3,
        requested_fields=[_field("capacity", value_type="decimal", unit="kW")],
        sort_by=[{"field": "capacity", "direction": "descending"}],
    )]
    plan = plan_research(ResearchQueryRequest(
        question="List the top 3 reported capacities by kW.",
    ), principal=PRINCIPAL)
    assert plan.understanding.output.requested_limit == 3
    assert plan.strategy == "exhaustive"
    assert plan.completeness.require_full_scope
    assert _ops(plan)[-1] == "sort_records"


def _profile(document_id, version_id, *, coverage="complete", values=("May 3",)):
    page_state = PageCoverage(start_page=1, end_page=1, status="examined")
    spans = (page_state,) if coverage == "complete" else (
        page_state, PageCoverage(start_page=2, end_page=2, status="unreadable"),
    )

    def fact(value):
        return KeyFact(label="Start date", value=value, evidence=SourceEvidence(
            document_id=document_id, version_id=version_id, page_number=1, quote=value,
            start_offset=0, end_offset=len(value),
        ))

    return DocumentIntelligenceProfile(
        document_id=document_id, version_id=version_id, source_fingerprint="a" * 64,
        coverage=ProcessingCoverage(
            status=coverage, total_pages=len(spans), page_ranges=spans, budget_limited=(), failures=(),
        ),
        classification=Classification(status="unknown", category=None, document_type=None),
        classification_candidates=(), title=None, purpose=None, context=None, summary=None,
        languages=(), topics=(), entities=(), available_information=(), sections=(),
        key_facts=tuple(fact(value) for value in values), supporting_evidence=(),
    )


@pytest.mark.parametrize("availability", ["current", "partial", "missing", "stale", "conflicting", "storage"])
def test_structured_comparison_requires_sourced_values_for_every_version(
    monkeypatch, provider, availability,
):
    provider.responses = [_proposed(
        goals=[],
        comparison={"criteria": ["start date"], "method": "side_by_side", "field": None},
        record_grain="reported_per_version", output_format="table",
    )]
    monkeypatch.setattr(research_plan, "resolve_owned_research_versions", Mock(return_value=(
        OwnedResearchVersion(2, 7), OwnedResearchVersion(2, 9),
    )))
    session = Mock()

    @contextmanager
    def session_scope():
        yield session

    monkeypatch.setattr(research_plan, "session_scope", session_scope)

    def lookup(request, *, session):
        assert request.owner_id == PRINCIPAL.user.id
        freshness, profile = "current", _profile(request.document_id, request.version_id)
        if request.version_id == 9:
            if availability == "partial":
                profile = _profile(2, 9, coverage="partial")
            elif availability == "missing":
                profile = None
            elif availability == "stale":
                freshness = "stale"
            elif availability == "conflicting":
                profile = _profile(2, 9, values=("May 3", "June 5"))
            elif availability == "storage":
                raise SQLAlchemyError("Private database failure")
        return SimpleNamespace(status="completed", freshness=freshness, profile=profile,
                               requires_extraction=False)

    get_profile = Mock(side_effect=lookup)
    monkeypatch.setattr(research_plan, "get_version_intelligence", get_profile)
    plan = plan_research(ResearchQueryRequest(
        question="Compare the reported start date in the two selected versions.",
        pinned_versions=(VersionReference(document_id=2, version_id=7),
                         VersionReference(document_id=2, version_id=9)),
    ), principal=PRINCIPAL)
    assert get_profile.call_count == 2
    if availability == "current":
        assert plan.strategy == "structured"
        assert [source.version_id for source in plan.structured_sources] == [7, 9]
        assert _ops(plan) == [
            "read_version_profiles", "read_pages", "extract_fields", "validate_evidence", "compare_records",
        ]
        assert [step.operation for step in plan.steps if step.when == "profile_insufficient"] == [
            "read_pages", "extract_fields",
        ]
    else:
        assert plan.strategy == "exhaustive"
        assert plan.structured_sources == ()
        assert _ops(plan)[:3] == ["enumerate_authorized_versions", "read_version_profiles", "read_pages"]
    assert plan.completeness.require_full_scope


@pytest.mark.parametrize("change", [
    {"goals": ["run_sql"]},
    {"owner_id": 999},
    {"document_ids": [3]},
    {"operations": ["query_db"]},
    {"budget": {"max_pages": 100_000}},
    {"requested_fields": [_field(name="a" * 81)]},
    {"filters": [{"field": "start date", "operator": "sql", "values": ["May"]}]},
    {"filters": [{"field": "start date", "operator": "between", "values": ["May"]}]},
    {"filters": [{"field": "absent", "operator": "eq", "values": ["May"]}]},
    {"goals": ["counting"]},
    {"goals": ["fact_retrieval", "fact_retrieval"]},
    {"goals": ["unknown", "fact_retrieval"]},
    {"goals": []},
    {"output_format": "HTML"},
    {"requested_limit": 0},
    {"requested_limit": "3"},
    {"comparison": {"method": "equality", "field": None, "criteria": ["start date"]}},
])
def test_unsupported_proposals_are_invalid_responses(provider, change):
    provider.responses = [_proposed(**change)]
    with pytest.raises(ResearchPlanningError) as error:
        plan_research(ResearchQueryRequest(question="What starts in May?"), principal=PRINCIPAL)
    assert error.value.reason == "invalid_response"


def test_invented_filter_value_or_document_reference_is_rejected(provider):
    provider.responses = [
        _proposed(filters=[{"field": "start date", "operator": "gt", "values": ["20"]}]),
        _proposed(document_references=["Invented document"]),
        _proposed(temporal_constraints=[{"field": "start date", "expression": "last quarter"}]),
    ]
    for question in ("What started after 20.50?", "What does the handbook say?", "What starts in May?"):
        with pytest.raises(ResearchPlanningError) as error:
            plan_research(ResearchQueryRequest(question=question), principal=PRINCIPAL)
        assert error.value.reason == "invalid_plan"
    assert question_contains_literal("Show the AX-7/04 batch.", "AX-7/04")
    assert not question_contains_literal("Below -20 or above 60%.", "20")
    assert not question_contains_literal("Below -20 or above 60%.", "60")


@pytest.mark.parametrize(
    ("change", "clarifications"),
    [
        ({"goals": ["unknown"], "requested_fields": []}, ("What would you like to find out about the documents?",)),
        ({"ambiguities": ["Which facility should I look at?"]}, ("Which facility should I look at?",)),
    ],
)
def test_ambiguity_produces_a_non_dispatchable_plan(provider, change, clarifications):
    provider.responses = [_proposed(**change)]
    plan = plan_research(ResearchQueryRequest(question="What about it?"), principal=PRINCIPAL)
    assert plan.status == "needs_clarification"
    assert plan.strategy is None and plan.steps == () and plan.contextual_search is None
    assert plan.clarifications == clarifications
    assert plan.completeness.basis == "not_planned"


def test_invalid_scope_budget_and_tampered_steps_rejected(provider):
    with pytest.raises(ValidationError):
        ResearchQueryRequest(question=" " * 4)
    with pytest.raises(ValidationError):
        ResearchQueryRequest(question="a" * 501)
    with pytest.raises(ValidationError):
        ResearchQueryRequest(question="Look here.", document_ids=())
    with pytest.raises(ValidationError):
        ResearchQueryRequest(question="Look here.", document_ids=(2,),
                             pinned_versions=(VersionReference(document_id=3, version_id=4),))
    with pytest.raises(ValidationError):
        ResearchBudget(max_pages=161)
    with pytest.raises(ResearchPlanningError, match="invalid_scope"):
        plan_research(ResearchQueryRequest(question="When does it start?"), principal=None)
    provider.responses = [_proposed()]
    plan = plan_research(ResearchQueryRequest(question="When does it start?"), principal=PRINCIPAL)
    data = plan.model_dump(mode="json")
    data["steps"][0]["operation"] = "run_sql"
    with pytest.raises(ValidationError):
        ResearchPlan.model_validate_json(json.dumps(data))
    data["steps"][0]["operation"] = "read_pages"
    with pytest.raises(ValidationError, match="inconsistent"):
        ResearchPlan.model_validate_json(json.dumps(data))
    data = plan.model_dump(mode="json")
    data["budget"]["max_steps"] = 1
    with pytest.raises(ValidationError, match="inconsistent"):
        ResearchPlan.model_validate_json(json.dumps(data))


@pytest.mark.parametrize("reason", ["timeout", "provider", "invalid_response"])
def test_provider_errors_are_controlled_and_redacted(provider, reason, caplog):
    request = httpx.Request("POST", "https://api.gemini.com/")
    provider.responses = [{
        "timeout": APITimeoutError(request),
        "provider": APIStatusError(
            "private provider error", response=httpx.Response(500, request=request), body=None,
        ),
        "invalid_response": '{"goals":["fact_retrieval"],"goals":["unknown"]}',
    }[reason]]
    with pytest.raises(ResearchPlanningError) as error:
        plan_research(ResearchQueryRequest(question="Sensitive synthetic question."), principal=PRINCIPAL)
    assert error.value.reason == reason
    assert "private" not in str(error.value) and "Sensitive" not in caplog.text


@pytest.mark.parametrize("question", [
    "How many documents are available in my library?",
    "How many documents are in the library?",
    "How many documents do I have?",
    "Count all my documents.",
    "What is the total number of documents in my library?",
])
def test_plain_catalogue_count_does_not_call_gemini(provider, question):
    restrictions = CatalogueRestrictions(collection_id=5, exclude_archived=True)
    plan = plan_research(
        ResearchQueryRequest(question=question, restrictions=restrictions),
        principal=PRINCIPAL,
    )
    assert provider.calls == []
    assert plan.scope.owner_id == PRINCIPAL.user.id
    assert plan.scope.restrictions == restrictions
    assert plan.strategy == "exhaustive"
    assert plan.evidence == "authorized_version_identity"
    assert plan.completeness.require_full_scope
    assert _ops(plan) == [
        "enumerate_authorized_versions", "validate_evidence", "count_records",
    ]
    assert plan.understanding.aggregations[0].field is None
    assert ResearchPlan.model_validate_json(plan.model_dump_json()) == plan


@pytest.mark.parametrize("question", [
    "How many invoices are in my library?",
    "How many documents are available in my library from last year?",
    "How many documents contain the phrase safety training?",
    "How many documents are available in my library? Also list their titles.",
    "How many documents are available in my library excluding archived documents?",
    "How many participants attended?",
])
def test_qualified_or_compound_counts_still_use_provider(provider, question):
    from document_agent.processing.query_understanding import understand_query

    provider.responses = [_proposed(goals=["unknown"], requested_fields=[])]
    result = understand_query(question, has_explicit_selection=False)
    assert result.primary_intent == "unknown"
    assert len(provider.calls) == 1


def test_explicit_selection_keeps_existing_query_interpretation(provider, monkeypatch):
    monkeypatch.setattr(research_plan, "resolve_owned_research_versions", Mock(
        return_value=(OwnedResearchVersion(2, 7),),
    ))
    provider.responses = [_proposed(
        goals=["document_discovery"],
        requested_fields=[], aggregations=[
            {"function": "count", "field": None, "result_name": "document count"},
        ], output_format="number",
    )]
    plan = plan_research(
        ResearchQueryRequest(
            question="How many documents are available in my library?",
            document_ids=(2,),
        ),
        principal=PRINCIPAL,
    )
    assert len(provider.calls) == 1
    assert plan.scope.kind == "selected"
    assert plan.scope.targets[0].version_id == 7
