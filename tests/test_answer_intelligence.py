"""Synthetic internal planning-to-answer tests with canonical mock reads."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from document_agent.processing import answer_intelligence, llm_client, research
from document_agent.processing.answer_intelligence import answer_question, generate_research_answer
from document_agent.processing.answer_result import AnswerResult
from document_agent.processing.research_plan import ResearchBudget, ResearchQueryRequest, SelectedVersion
from document_agent.processing.research_result import ResearchResult
from test_research_execution import (
    FakeTools, OTHER, OWNER, cell, field, library, plan, provider, quote, record, response,
    understanding,
)
from test_research_planning import provider_query


_SHARED_REQUEST_MODEL = llm_client.request_model


class AnswerTools(FakeTools):
    def quotes(self, targets, evidence):
        accepted = {}
        index = {(item.document_id, item.version_id): item for item in targets}
        for span in evidence:
            target = index.get((span.document_id, span.version_id))
            if target is not None:
                quote_window = self.quote(target, span)
                if quote_window is not None:
                    accepted[span] = quote_window
        return accepted


@pytest.fixture
def workspace(monkeypatch, library, provider):
    make_tools = lambda scope, deadline: AnswerTools(library, scope, deadline)
    monkeypatch.setattr(research, "ResearchTools", make_tools)
    monkeypatch.setattr(answer_intelligence, "ResearchTools", make_tools)
    return SimpleNamespace(library=library, provider=provider)


def _fact(*, name="amount", kind="decimal", unit="USD", grain="reported_per_version", format="table"):
    return understanding(
        primary_intent="fact_retrieval", requested_fields=[field(name, kind, unit)],
        aggregations=[], record_subject=None, completeness="targeted", record_grain=grain,
        output={"format": format, "requested_limit": None},
    )


def _labeled_extraction(model, **kwargs):
    rows = []
    for source in kwargs["data"]["sources"]:
        for line in source["text"].splitlines():
            if "| " not in line or ": " not in line:
                continue
            _, literal = line.rsplit(": ", 1)
            literal = literal.rstrip(".")
            anchor = quote(source["source_id"], line)
            rows.append(record(anchor, cell(1, literal, anchor)))
    return response(model, rows)


def test_deterministic_fields_and_deduplicated_citations(workspace):
    workspace.library.data[(1, 11)] = (["Pump P-4 | Amount: USD 0.10."], "Register.txt")
    workspace.provider.respond = _labeled_extraction
    p = plan(_fact(), targets=(SelectedVersion(document_id=1, version_id=11),),
             question="What is the reported amount?")
    result = research.execute_research(p, principal=OWNER)
    answer = generate_research_answer(p, result, principal=OWNER)
    assert answer.status == "complete" and answer.execution == "completed"
    assert answer.answer_text == "The reported amount is USD 0.10."
    assert answer.provider_calls == 0 and answer.coverage.supported_fields == ("amount",)
    assert answer.records[0].cells[0].candidates[0].normalized.value == "0.10"
    citation, = answer.citations
    assert citation.document_name == "Register.txt" and citation.version_id == 11
    assert citation.start_offset == 0 and citation.quote == "Pump P-4 | Amount: USD 0.10."
    assert {item.kind for item in citation.associations} == {"record", "field"}
    assert answer.research_events and any(event.kind == "citations_validated" for event in answer.events)
    assert AnswerResult.model_validate_json(answer.model_dump_json()) == answer
    assert ResearchResult.model_validate_json(result.model_dump_json()) == result


def test_exact_decimal_aggregate_recomputed_beyond_display_limit(workspace):
    workspace.library.data = {
        (1, 11): (["A | Amount: USD 0.10.\nB | Amount: USD 0.20."], "North.txt"),
        (2, 22): (["C | Amount: USD 0.30."], "South.txt"),
    }
    workspace.provider.respond = _labeled_extraction
    p = plan(understanding(output={"format": "number", "requested_limit": 1}))
    result = research.execute_research(p, principal=OWNER)
    assert len(result.records) == 1
    answer = generate_research_answer(p, result, principal=OWNER)
    assert answer.status == "partial"
    calculation, = answer.calculations
    assert calculation.result.value.value == "0.60"
    assert calculation.result.support_count == 3
    assert calculation.qualifier == "known_subtotal"
    assert "subtotal" in answer.answer_text and answer.provider_calls == 0
    assert answer.coverage.research.records == "unverified"
    assert len(calculation.evidence_ids) == 3


@pytest.mark.parametrize("tamper", ["serialized", "value", "principal", "scope", "source"])
def test_research_result_admission_and_freshness(workspace, tamper):
    workspace.library.data[(1, 11)] = (["Pump P-4 | Amount: USD 0.10."], "Register.txt")
    workspace.provider.respond = _labeled_extraction
    p = plan(_fact(), targets=(SelectedVersion(document_id=1, version_id=11),))
    result = research.execute_research(p, principal=OWNER)
    principal = OWNER
    expected = "invalid_result"
    if tamper == "serialized":
        result = ResearchResult.model_validate_json(result.model_dump_json())
    elif tamper == "value":
        result = result.model_copy(update={"unresolved_fields": ("fabricated",)})
    elif tamper == "principal":
        principal, expected = OTHER, "unauthorized"
    elif tamper == "scope":
        workspace.library.owners[1] = 8
        expected = "scope_changed"
    else:
        workspace.library.data[(1, 11)] = (["Pump P-4 | Amount: USD 9.99."], "Register.txt")
        expected = "source_changed"
    answer = generate_research_answer(p, result, principal=principal)
    assert answer.status == "unavailable" and answer.execution == "failed"
    assert answer.error.code == expected
    assert answer.records == answer.citations == answer.claims == ()


def test_unsupported_field_association_is_not_accepted_just_because_the_date_exists(workspace):
    workspace.library.data[(1, 11)] = (["Job J-5 | End date: 2026-12-08."], "Schedule.txt")

    def mock(model, **kwargs):
        if kwargs["schema_name"] == "research_extraction":
            return _labeled_extraction(model, **kwargs)
        assert kwargs["schema_name"] == "answer_associations"
        candidates = kwargs["data"]["items"]
        assert candidates[0]["association"] == "Start date"
        return model.model_validate({"items": ({"reference": "F1", "verdict": "unsupported", "shared_literal": None},)})

    workspace.provider.respond = mock
    p = plan(_fact(name="Start date", kind="date", unit=None),
             targets=(SelectedVersion(document_id=1, version_id=11),), question="When did it start?")
    result = research.execute_research(p, principal=OWNER)
    assert result.records[0].cells[0].status == "found"
    answer = generate_research_answer(p, result, principal=OWNER)
    assert answer.status == "insufficient_evidence" and answer.execution == "completed"
    assert answer.records[0].cells[0].status == "uncertain"
    assert answer.records[0].cells[0].candidates == ()
    assert answer.coverage.unresolved_fields == ("Start date",)
    assert answer.provider_calls == 1
    assert all(binding.kind != "field" for citation in answer.citations for binding in citation.associations)


@pytest.mark.parametrize("shared", [None, "Asset P-9", "Asset P-4"])
def test_cross_page_field_requires_verified_shared_record_identity(workspace, shared):
    anchor = "Asset P-4"
    source = "Asset P-4 | Amount: USD 0.10."
    workspace.library.data[(1, 11)] = ([anchor, source], "Register.txt")

    def mock(model, **kwargs):
        if kwargs["schema_name"] == "research_extraction":
            return response(model, [record(quote(1, anchor), cell(1, "USD 0.10", quote(2, source)))])
        return model.model_validate_json(json.dumps({
            "items": [{"reference": "F1", "verdict": "supported", "shared_literal": shared}],
        }))

    workspace.provider.respond = mock
    p = plan(_fact(), targets=(SelectedVersion(document_id=1, version_id=11),))
    answer = generate_research_answer(p, research.execute_research(p, principal=OWNER), principal=OWNER)
    if shared != "Asset P-4":
        assert answer.status == "insufficient_evidence"
        assert answer.records[0].cells[0].status == "uncertain"
    else:
        assert answer.status == "complete"
        assert answer.records[0].cells[0].candidates[0].evidence.page_number == 2
        assert {citation.page_number for citation in answer.citations} == {1, 2}


def test_conflicting_supported_values_preserve_separate_citations(workspace):
    lines = ["Asset P-4 | Amount: USD 0.10.", "Asset P-4 | Amount: USD 0.20."]
    workspace.library.data[(1, 11)] = (lines, "Register.txt")

    def mock(model, **kwargs):
        if kwargs["schema_name"] == "research_extraction":
            return response(model, [
                record(quote(1, lines[0]), cell(1, "USD 0.10", quote(1, lines[0]))),
                record(quote(2, lines[1]), cell(1, "USD 0.20", quote(2, lines[1]))),
            ])
        items = [{
            "reference": item["reference"], "verdict": "supported", "shared_literal": "Asset P-4",
        } for item in kwargs["data"]["items"]]
        return model.model_validate_json(json.dumps({"items": items}))

    workspace.provider.respond = mock
    p = plan(_fact(), targets=(SelectedVersion(document_id=1, version_id=11),))
    answer = generate_research_answer(p, research.execute_research(p, principal=OWNER), principal=OWNER)
    assert answer.status == "partial" and "conflicting_values" in answer.limitations
    cell_result = answer.records[0].cells[0]
    assert cell_result.status == "conflicting"
    assert [value.raw for value in cell_result.candidates] == ["USD 0.10", "USD 0.20"]
    assert {citation.page_number for citation in answer.citations} == {1, 2}


def test_semantic_synthesis_requires_independent_review_and_only_emits_accepted_claims(workspace):
    workspace.library.data[(1, 11)] = (["The protocol requires sign-off before release. It assigns 2 reviewers."], "Policy.txt")

    def mock(model, **kwargs):
        name = kwargs["schema_name"]
        if name == "research_answer_claims":
            ref = kwargs["data"]["evidence"][0]["reference"]
            return model.model_validate_json(json.dumps({"claims": [
                {"text": "Sign-off is required before release.", "evidence_ids": [ref],
                 "kind": "source_statement", "uncertain": False},
                {"text": "The protocol requires 99 reviewers.", "evidence_ids": [ref],
                 "kind": "source_statement", "uncertain": False},
                {"text": "There is no need for sign-off.", "evidence_ids": [ref],
                 "kind": "source_statement", "uncertain": False},
                {"text": "A document was cited.", "evidence_ids": ["E99"],
                 "kind": "source_statement", "uncertain": False},
            ]}))
        assert name == "research_answer_claim_review"
        assert len(kwargs["data"]["items"]) == 2
        assert len(kwargs["data"]["quotes"]) == 1
        assert kwargs["data"]["items"][0]["evidence_ids"] == kwargs["data"]["items"][1]["evidence_ids"]
        return model.model_validate_json(json.dumps({"items": [
            {"reference": "C1", "verdict": "supported"}, {"reference": "C2", "verdict": "unsupported"},
        ]}))

    workspace.provider.respond = mock
    intent = understanding(
        primary_intent="summarization", requested_fields=[], aggregations=[], record_subject=None,
        completeness="targeted", output={"format": "summary", "requested_limit": None},
    )
    p = plan(intent, targets=(SelectedVersion(document_id=1, version_id=11),), question="Summarize the release protocol.")
    answer = generate_research_answer(p, research.execute_research(p, principal=OWNER), principal=OWNER)
    assert answer.status == "partial" and answer.provider_calls == 2
    assert answer.answer_text == "Sign-off is required before release."
    assert len(answer.claims) == len(answer.citations) == 1
    assert answer.claims[0].evidence_ids == (answer.citations[0].evidence_id,)
    assert answer.citations[0].associations[0].subject_id == answer.claims[0].claim_id
    assert "unsupported_claims" in answer.limitations
    assert all(call["max_input_bytes"] == 12_000 and call["max_completion_tokens"] <= 1_536
               for call in workspace.provider.calls)


def test_pagination_reuses_reviewed_associations_and_checks_source_revision(workspace):
    workspace.library.data = {
        (1, 11): (["The first amount due is USD 0.10."], "First.txt"),
        (2, 22): (["The second amount due is USD 0.20."], "Second.txt"),
    }

    def mock(model, **kwargs):
        data = kwargs["data"]
        if kwargs["schema_name"] == "research_extraction":
            text = data["sources"][0]["text"]
            span = quote(1, text)
            return response(model, [record(span, cell(1, text.split(" is ")[1][:-1], span))])
        assert kwargs["schema_name"] == "answer_associations"
        assert len(data["quotes"]) == len(data["items"]) == 2
        assert all(item["quote"] == item["record_anchor"] for item in data["items"])
        return model.model_validate_json(json.dumps({"items": [
            {"reference": item["reference"], "verdict": "supported", "shared_literal": None}
            for item in data["items"]
        ]}))

    workspace.provider.respond = mock
    targets = (SelectedVersion(document_id=1, version_id=11), SelectedVersion(document_id=2, version_id=22))
    p = plan(_fact(), targets=targets, budget=ResearchBudget(max_results=1))
    result = research.execute_research(p, principal=OWNER)
    first = generate_research_answer(p, result, principal=OWNER)
    assert first.status == "complete" and first.provider_calls == 1
    second_result = research.execute_research(p, principal=OWNER, continuation=result.continuation)
    second = generate_research_answer(p, second_result, principal=OWNER)
    assert second.status == "complete" and second.provider_calls == 0
    assert second.answer_text == "The reported amount is USD 0.20."
    assert second_result.continuation is None
    workspace.library.data[(2, 22)] = (["Changed text."], "Second.txt")
    invalidated = generate_research_answer(p, second_result, principal=OWNER)
    assert invalidated.error.code == "source_changed"
    assert invalidated.records == invalidated.citations == ()


def test_empty_structured_extraction_does_not_claim_zero_or_call_synthesis(workspace):
    workspace.provider.respond = lambda model, **kwargs: response(model)
    result = research.execute_research(plan(), principal=OWNER)
    answer = generate_research_answer(plan(), result, principal=OWNER)
    assert answer.status == "insufficient_evidence" and answer.execution == "completed"
    assert answer.answer_text and answer.provider_calls == 0
    assert answer.coverage.research.records == "unverified"
    assert all(item.result.value is None for item in answer.calculations)


def test_later_permanent_extraction_failure_keeps_supported_answer(workspace):
    workspace.library.data = {
        (1, 11): (["Asset A | Amount: USD 0.10."], "First.txt"),
        (2, 22): (["Asset B | Amount: USD 0.20."], "Second.txt"),
    }

    def mock(model, **kwargs):
        if "Asset B" in kwargs["data"]["sources"][0]["text"]:
            raise llm_client.LLMConfigurationError("synthetic failure")
        return _labeled_extraction(model, **kwargs)

    workspace.provider.respond = mock
    p = plan(_fact(), targets=(SelectedVersion(document_id=1, version_id=11),
                              SelectedVersion(document_id=2, version_id=22)))
    result = research.execute_research(p, principal=OWNER)
    answer = generate_research_answer(p, result, principal=OWNER)
    assert answer.status == "partial" and answer.execution == "failed"
    assert answer.error.code == "provider_configuration"
    assert answer.answer_text and answer.provider_calls == 0
    assert {record.version_id for record in answer.records} == {11}
    assert {span.version_id for span in answer.citations} == {11}
    assert answer.coverage.research.unprocessed_pages == 1


def test_cross_document_answer_retains_distinct_source_provenance(workspace):
    workspace.library.data = {
        (1, 11): (["The policy requires an independent review."], "Policy.txt"),
        (2, 22): (["The manual describes the review procedure."], "Manual.txt"),
    }

    def mock(model, **kwargs):
        data = kwargs["data"]
        if kwargs["schema_name"] == "research_answer_claims":
            assert {item["source"] for item in data["evidence"]} == {"D1", "D2"}
            return model.model_validate_json(json.dumps({"claims": [{
                "text": "The policy requires independent review, and the manual describes its procedure.",
                "evidence_ids": [item["reference"] for item in data["evidence"]],
                "kind": "interpretation", "uncertain": False,
            }]}))
        assert kwargs["schema_name"] == "research_answer_claim_review"
        assert {item["source"] for item in data["quotes"].values()} == {"D1", "D2"}
        return model.model_validate_json('{"items":[{"reference":"C1","verdict":"supported"}]}')

    workspace.provider.respond = mock
    p = plan(understanding(
        primary_intent="cross_document_reasoning", requested_fields=[], aggregations=[], record_subject=None,
        document_references=["Policy", "Manual"], completeness="targeted",
        output={"format": "answer", "requested_limit": None},
    ), question="How do Policy and Manual relate?")
    result = research.execute_research(p, principal=OWNER)
    answer = generate_research_answer(p, result, principal=OWNER)
    assert answer.status == "complete" and answer.provider_calls == 2
    assert {citation.version_id for citation in answer.citations} == {11, 22}
    assert {citation.evidence_id for citation in answer.citations} == set(answer.claims[0].evidence_ids)


def test_result_pagination_does_not_make_a_complete_catalogue_count_partial(workspace):
    workspace.library.data = {(i, 100 + i): (["Text."], f"Record {i}") for i in range(1, 4)}
    intent = understanding(
        primary_intent="counting", secondary_intents=["document_discovery"], requested_fields=[],
        record_subject="document",
        aggregations=[{"function": "count", "field": None, "result_name": "document count"}],
    )
    p = plan(intent, question="How many documents are in the library?", budget=ResearchBudget(max_results=1))
    result = research.execute_research(p, principal=OWNER)
    assert result.status == "continuation_required" and result.presentation == "final_page"
    answer = generate_research_answer(p, result, principal=OWNER)
    assert answer.status == "complete" and answer.execution == "continuation_required"
    assert answer.continuation.purpose == "presentation" and answer.continuation.state == "available"
    assert answer.calculations[0].result.value.value == "3"
    assert not answer.citations and answer.provider_calls == 0
    research.execute_research(p, principal=OWNER, continuation=result.continuation)
    unavailable = generate_research_answer(p, result, principal=OWNER)
    assert unavailable.continuation.state == "unavailable"
    assert unavailable.status == "partial" and "presentation_limited" in unavailable.limitations


def test_preview_can_return_a_supported_subtotal_and_reports_expiry(workspace, monkeypatch):
    workspace.library.data = {
        (1, 11): (["A | Amount: USD 0.10."], "North.txt"),
        (2, 22): (["B | Amount: USD 0.20."], "South.txt"),
    }
    workspace.provider.respond = _labeled_extraction
    p = plan(budget=ResearchBudget(documents_per_batch=1))
    result = research.execute_research(p, principal=OWNER)
    assert result.status == "continuation_required" and result.presentation == "preview"
    answer = generate_research_answer(p, result, principal=OWNER)
    assert answer.status == "partial" and answer.continuation.state == "available"
    assert answer.continuation.purpose == "research" and answer.coverage.research.documents_remaining == 1
    assert answer.calculations[0].result.value.value == "0.10"
    monkeypatch.setattr(research, "_RUN_LIFETIME_SECONDS", 0)
    expired = generate_research_answer(p, result, principal=OWNER)
    assert expired.status == "partial" and expired.continuation.state == "expired"
    assert expired.continuation.token is None and expired.calculations[0].result.value.value == "0.10"


def test_provider_timeout_is_technical_and_keeps_research_token(workspace):
    workspace.provider.respond = Mock(side_effect=llm_client.LLMTimeoutError("private provider details"))
    p = plan()
    result = research.execute_research(p, principal=OWNER)
    answer = generate_research_answer(p, result, principal=OWNER)
    assert answer.status == "unavailable" and answer.execution == "failed"
    assert answer.error.code == "provider_timeout"
    assert answer.insufficiency == () and answer.continuation.state == "available"
    assert answer.provider_calls == 0


def test_opaque_scope_clarification_is_propagated(workspace):
    p = plan(understanding(
        primary_intent="unknown", requested_fields=[], aggregations=[], completeness="targeted",
        output={"format": "answer", "requested_limit": None}, ambiguities=["Which project do you mean?"],
    ))
    result = research.execute_research(p, principal=OWNER)
    answer = generate_research_answer(p, result, principal=OWNER)
    assert answer.status == "clarification_required"
    assert answer.clarifications == ("Which project do you mean?",)
    assert not workspace.provider.calls and answer.records == ()


def test_internal_plan_research_answer_integration(workspace):
    question = "What amount is recorded for Pump P-4?"
    workspace.library.data[(1, 11)] = (["Pump P-4 | Amount: USD 0.10."], "Register.txt")
    workspace.library.keyword[question] = ((1, 11, 1),)

    def mock(model, **kwargs):
        if kwargs["schema_name"] == "query_understanding":
            return model.model_validate_json(json.dumps(provider_query(_fact())))
        return _labeled_extraction(model, **kwargs)

    workspace.provider.respond = mock
    response = answer_question(ResearchQueryRequest(question=question), principal=OWNER)
    assert response.plan.strategy == "targeted"
    assert response.answer.status == "complete" and response.answer.provider_calls == 0
    assert response.answer.records[0].cells[0].candidates[0].raw == "USD 0.10"
    assert response.answer.coverage.research.enumeration == "partial"


@pytest.mark.parametrize("invalid", ["offset", "literal", "normalized", "version"])
def test_backend_independently_rejects_invalid_research_candidates(workspace, monkeypatch, invalid):
    from dataclasses import replace

    workspace.library.data[(1, 11)] = (["Pump P-4 | Amount: USD 0.10."], "Register.txt")
    workspace.provider.respond = _labeled_extraction
    genuine = research.extract_information

    def corrupt(*args, **kwargs):
        outcome = genuine(*args, **kwargs)
        row, = outcome.records
        old_cell, = row.cells
        candidate, = old_cell.candidates
        if invalid == "offset":
            evidence = candidate.evidence.model_copy(update={
                "start_offset": candidate.evidence.start_offset + 1,
                "end_offset": candidate.evidence.end_offset + 1,
            })
            candidate = candidate.model_copy(update={"evidence": evidence})
        elif invalid == "literal":
            candidate = candidate.model_copy(update={"raw": "USD 9.99"})
        elif invalid == "normalized":
            candidate = candidate.model_copy(update={
                "normalized": candidate.normalized.model_copy(update={"value": "9.99"}),
            })
        else:
            candidate = candidate.model_copy(update={
                "evidence": candidate.evidence.model_copy(update={"version_id": 22}),
            })
        return replace(outcome, records=(row.model_copy(update={
            "cells": (old_cell.model_copy(update={"candidates": (candidate,)}),),
        }),))

    monkeypatch.setattr(research, "extract_information", corrupt)
    p = plan(_fact(), targets=(SelectedVersion(document_id=1, version_id=11),))
    if invalid == "version":
        with pytest.raises(ValidationError, match="source version"):
            research.execute_research(p, principal=OWNER)
        return
    result = research.execute_research(p, principal=OWNER)
    answer = generate_research_answer(p, result, principal=OWNER)
    assert answer.status == "insufficient_evidence"
    assert answer.coverage.evidence_rejected > 0
    assert answer.records[0].cells[0].candidates == ()
    assert all(binding.kind != "field" for citation in answer.citations for binding in citation.associations)


def test_quotes_tool_compiles_bound_owner_and_exact_version_page_span(monkeypatch):
    from contextlib import contextmanager

    from sqlalchemy.dialects import postgresql

    from document_agent.processing.document_profile import SourceEvidence
    from document_agent.processing.research_result import ResearchTarget
    from document_agent.processing.research_tools import ResearchTools

    p = plan(_fact(), targets=(SelectedVersion(document_id=1, version_id=11),))
    tools = ResearchTools(p.scope, 1_000_000_000)
    session = Mock()
    session.execute.return_value.all.return_value = [(0, "extracted", 12, "value", "A ", " B")]

    @contextmanager
    def fake_session():
        yield session

    monkeypatch.setattr(tools, "session", fake_session)
    target = ResearchTarget(document_id=1, version_id=11, name="Register.txt")
    span = SourceEvidence(document_id=1, version_id=11, page_number=2, start_offset=2,
                          end_offset=7, quote="value")
    accepted = tools.quotes((target,), (span,))
    assert accepted[span].before == "A " and accepted[span].after == " B"
    statement = session.execute.call_args.args[0].compile(dialect=postgresql.dialect())
    sql = str(statement)
    assert "documents.owner_id =" in sql
    assert "versions.id = requested_spans.version_id" in sql
    assert "extracted_pages.page_number = requested_spans.page" in sql
    assert "substr(extracted_pages.extracted_text" in sql
    assert statement.params["owner_id_1"] == 7


def test_narrative_sampling_is_reported_separately_from_research_coverage(workspace):
    workspace.library.data[(1, 11)] = (
        ["The protocol requires sign-off. " + ("Other scheduling details. " * 15)], "Policy.txt",
    )

    def mock(model, **kwargs):
        if kwargs["schema_name"] == "research_answer_claims":
            ref = kwargs["data"]["evidence"][0]["reference"]
            return model.model_validate_json(json.dumps({"claims": [{
                "text": "The protocol requires sign-off.", "evidence_ids": [ref],
                "kind": "source_statement", "uncertain": False,
            }]}))
        return model.model_validate_json('{"items":[{"reference":"C1","verdict":"supported"}]}')

    workspace.provider.respond = mock
    intent = understanding(
        primary_intent="summarization", requested_fields=[], aggregations=[], record_subject=None,
        completeness="targeted", output={"format": "summary", "requested_limit": None},
    )
    p = plan(intent, targets=(SelectedVersion(document_id=1, version_id=11),), question="Summarize the protocol.")
    result = research.execute_research(p, principal=OWNER)
    answer = generate_research_answer(p, result, principal=OWNER)
    assert answer.status == "partial"
    assert answer.coverage.research.content == "complete"
    assert answer.coverage.synthesis_limited and "research_evidence_sampled" in answer.limitations


def test_planning_provider_failure_returns_typed_technical_error(workspace):
    workspace.provider.respond = Mock(side_effect=llm_client.LLMTimeoutError("private details"))
    result = answer_question(ResearchQueryRequest(question="Show the dates."), principal=OWNER)
    assert result.plan is None and result.research_result is None
    assert result.answer.status == "unavailable" and result.answer.error.code == "provider_timeout"
    assert result.answer.insufficiency == ()


def test_source_changes_during_claim_review_invalidate_answer(workspace):
    workspace.library.data[(1, 11)] = (["Release requires sign-off."], "Policy.txt")

    def mock(model, **kwargs):
        if kwargs["schema_name"] == "research_answer_claims":
            ref = kwargs["data"]["evidence"][0]["reference"]
            return model.model_validate_json(json.dumps({"claims": [{
                "text": "Release requires sign-off.", "evidence_ids": [ref],
                "kind": "source_statement", "uncertain": False,
            }]}))
        workspace.library.data[(1, 11)] = (["The procedure changed."], "Policy.txt")
        return model.model_validate_json('{"items":[{"reference":"C1","verdict":"supported"}]}')

    workspace.provider.respond = mock
    p = plan(understanding(
        primary_intent="summarization", requested_fields=[], aggregations=[], record_subject=None,
        completeness="targeted", output={"format": "summary", "requested_limit": None},
    ), targets=(SelectedVersion(document_id=1, version_id=11),), question="Summarize the release policy.")
    answer = generate_research_answer(p, research.execute_research(p, principal=OWNER), principal=OWNER)
    assert answer.status == "unavailable" and answer.error.code == "source_changed"
    assert answer.citations == answer.claims == ()


def test_malformed_claim_review_uses_shared_gemini_transport_and_withholds_claims(workspace, monkeypatch):
    from contextlib import contextmanager

    p = plan(understanding(
        primary_intent="summarization", requested_fields=[], aggregations=[], record_subject=None,
        completeness="targeted", output={"format": "summary", "requested_limit": None},
    ), targets=(SelectedVersion(document_id=1, version_id=11),), question="Summarize the release protocol.")
    workspace.library.data[(1, 11)] = (["Release requires sign-off."], "Protocol.txt")
    result = research.execute_research(p, principal=OWNER)
    # Restore the shared transport beneath the research mock and replace only the SDK boundary.
    monkeypatch.setattr(llm_client, "request_model", _SHARED_REQUEST_MODEL)
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-answer-key")
    requests = []

    @contextmanager
    def sdk(**kwargs):
        assert kwargs["max_retries"] == 0 and kwargs["timeout"] <= 20.0

        def create(**call):
            requests.append(call)
            task = call["response_format"]["json_schema"]["name"]
            assert call["response_format"]["json_schema"]["strict"] is True
            data = json.loads(call["messages"][1]["content"])
            if task == "research_answer_claims":
                content = json.dumps({"claims": [{
                    "text": "Release requires sign-off.", "evidence_ids": [data["evidence"][0]["reference"]],
                    "kind": "source_statement", "uncertain": False,
                }]})
            else:
                content = '{"items":"malformed"}'
            return SimpleNamespace(choices=[
                SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=content)),
            ])

        yield SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setattr(llm_client, "Gemini", sdk)
    answer = generate_research_answer(p, result, principal=OWNER)
    assert answer.status == "unavailable" and answer.error.code == "invalid_provider_response"
    assert not answer.answer_text and not answer.claims and not answer.citations
    assert len(requests) == answer.provider_calls == 2


def test_repeated_identifier_cannot_join_distinct_records(workspace):
    first = "Asset P-4 | Register A"
    second = "Asset P-4 | Register B"
    value = "Asset P-4 | Amount: USD 0.10."
    workspace.library.data[(1, 11)] = ([first, second, value], "Register.txt")

    def mock(model, **kwargs):
        if kwargs["schema_name"] == "research_extraction":
            return response(model, [
                record(quote(1, first), cell(1, "USD 0.10", quote(3, value))),
                record(quote(2, second)),
            ])
        return model.model_validate_json(
            '{"items":[{"reference":"F1","verdict":"supported","shared_literal":"Asset P-4"}]}'
        )

    workspace.provider.respond = mock
    p = plan(_fact(grain="records"), targets=(SelectedVersion(document_id=1, version_id=11),))
    answer = generate_research_answer(p, research.execute_research(p, principal=OWNER), principal=OWNER)
    assert answer.status == "insufficient_evidence"
    assert len(answer.records) == 2
    assert all(not item.cells[0].candidates for item in answer.records)


def test_semantic_timeout_preserves_verified_structured_fields(workspace):
    workspace.library.data[(1, 11)] = (["Pump P-4 | Amount: USD 0.10."], "Register.txt")

    def mock(model, **kwargs):
        if kwargs["schema_name"] == "research_extraction":
            return _labeled_extraction(model, **kwargs)
        raise llm_client.LLMTimeoutError("synthetic timeout")

    workspace.provider.respond = mock
    intent = understanding(
        primary_intent="explanation", secondary_intents=["fact_retrieval"], aggregations=[],
        record_grain="reported_per_version", completeness="targeted",
        output={"format": "table", "requested_limit": None},
    )
    p = plan(intent, targets=(SelectedVersion(document_id=1, version_id=11),),
             question="Explain the reported amount.")
    result = research.execute_research(p, principal=OWNER)
    answer = generate_research_answer(p, result, principal=OWNER)
    assert answer.status == "partial" and answer.execution == "failed"
    assert answer.error.code == "provider_timeout"
    assert answer.records[0].cells[0].candidates[0].normalized.value == "0.10"
    assert answer.citations and not answer.insufficiency
