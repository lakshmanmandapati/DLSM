"""Synthetic and mocked technical verification of Phase 5 execution."""

import json
import re
import time
from contextlib import contextmanager
from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import pytest

from document_agent.auth import AuthenticatedPrincipal
from document_agent.db.db_models import UserModel, UserSessionModel
from document_agent.processing import llm_client, research, research_plan
from document_agent.processing.dynamic_extraction import ExtractionResponse, extract_information
from document_agent.processing.query_understanding import QueryUnderstanding, RequestedField
from document_agent.processing.research import ResearchExecutionError, execute_research
from document_agent.processing.research_plan import (
    AuthorizedScope, ResearchBudget, ResearchPlan, SelectedVersion, StructuredSource,
)
from document_agent.processing.research_result import ResearchResult, ResearchTarget
from document_agent.processing.research_tools import ManifestSeal, PageSlice, SourceStamp, target_key
from document_agent.processing.retrieval import CatalogueRestrictions
from document_agent.processing.structured_operations import normalize_value


QUESTION = "What is the total reported amount?"
OWNER = AuthenticatedPrincipal(user=UserModel(id=7), session=UserSessionModel())
OTHER = AuthenticatedPrincipal(user=UserModel(id=8), session=UserSessionModel())


def field(name="amount", kind="decimal", unit="USD"):
    return {"name": name, "description": f"Source-reported {name}", "value_type": kind, "unit": unit}


def understanding(**changes):
    return QueryUnderstanding.model_validate_json(json.dumps({
        "primary_intent": "aggregation", "secondary_intents": [],
        "requested_fields": [field()], "entities": [], "document_type_hints": [],
        "category_hints": [], "document_references": [], "document_requirements": [],
        "search_terms": ["amount"], "filters": [], "temporal_constraints": [],
        "aggregations": [{"function": "sum", "field": "amount", "result_name": "total"}],
        "comparison": None, "group_by": [], "sort_by": [], "record_subject": "item",
        "record_grain": "records", "completeness": "complete_aggregation",
        "output": {"format": "number", "requested_limit": None}, "ambiguities": [],
    } | changes))


def plan(intent=None, *, targets=(), structured=(), budget=None, question=QUESTION):
    intent = intent or understanding()
    budget = budget or ResearchBudget()
    scope = AuthorizedScope(
        owner_id=7, kind="selected" if targets else "library", targets=targets,
        restrictions=CatalogueRestrictions(),
    )
    strategy = research_plan._strategy(scope, intent, structured)
    clarifications = research_plan._clarifications(intent)
    return ResearchPlan(
        question=question, understanding=intent, scope=scope, status="needs_clarification" if clarifications else "ready",
        strategy=strategy, steps=research_plan._steps(strategy, intent), structured_sources=structured,
        contextual_search=research_plan._discovery(strategy, scope, intent, question, budget),
        completeness=research_plan._coverage_policy(strategy, intent),
        evidence=research_plan._evidence_policy(strategy, intent),
        reference_policy=research_plan._reference_policy(strategy, intent),
        budget=budget, clarifications=clarifications,
    )


DATA = {
    (1, 11): (["Item A: USD 0.10.\nItem B: USD 0.20."], "North.txt"),
    (2, 22): (["Item C: USD 0.30."], "South.txt"),
}


class FakeTools:
    def __init__(self, library, scope, deadline):
        self.library = library
        self.scope = scope
        self.deadline = deadline

    def _rows(self, ceilings, selected):
        allowed = None if selected is None else {target_key(target) for target in selected}
        return [
            ResearchTarget(document_id=d, version_id=v or None, name=name)
            for (d, v), (_, name) in sorted(self.library.data.items())
            if self.library.owners.get(d, 7) == self.scope.owner_id
            and d <= ceilings[0] and v <= ceilings[1] and (allowed is None or (d, v) in allowed)
        ]

    def ceilings(self):
        return (max((d for d, _ in self.library.data), default=0),
                max((v for _, v in self.library.data), default=0))

    def seal(self, ceilings, selected):
        rows = self._rows(ceilings, selected)
        return ManifestSeal(
            *ceilings, len({row.document_id for row in rows}), len(rows),
            sum(row.version_id is not None for row in rows),
            hash(tuple((row.document_id, row.version_id, row.name) for row in rows)),
        )

    def manifest_page(self, seal, selected, *, after, limit):
        self.library.manifest_calls.append((after, limit))
        return tuple(row for row in self._rows((seal.document_ceiling, seal.version_ceiling), selected)
                     if target_key(row) > after)[:limit]

    def resolve_names(self, references, ceilings, selected):
        rows = self._rows(ceilings, selected)
        matches = []
        for reference in references:
            candidates = [row for row in rows if reference.lower() in {
                row.name.lower(), row.name.lower().split(".")[0],
            }]
            if len({row.document_id for row in candidates}) != 1:
                return None
            matches.extend(SelectedVersion(document_id=row.document_id, version_id=row.version_id)
                           for row in candidates)
        return tuple(dict.fromkeys(matches))

    def stamps(self, targets):
        return {
            target_key(target): SourceStamp(
                len(self.library.data[target_key(target)][0]),
                sum(page is not None for page in self.library.data[target_key(target)][0]),
                hash(tuple(self.library.data[target_key(target)][0])),
            ) for target in targets if target_key(target) in self.library.data
            and self.library.owners.get(target.document_id, 7) == self.scope.owner_id
        }

    def pages(self, target, *, page, offset, characters, limit, page_numbers, overlap):
        self.library.page_calls.append((target_key(target), page, offset, limit))
        values = self.library.data[target_key(target)][0]
        slices = []
        for number, candidate in enumerate(values, 1):
            if number < page or (page_numbers and number not in page_numbers) or candidate is None:
                continue
            status, text = candidate if isinstance(candidate, tuple) else ("extracted", candidate)
            cursor = offset if number == page else 0
            start, end = max(0, cursor - overlap), cursor + characters
            slices.append(PageSlice(
                target, number, status, len(text or ""), start, (text or "")[start:end],
                (text or "")[max(0, start - 2):start], (text or "")[end:end + 2],
            ))
        return tuple(slices[:limit])

    def discover(self, plan):
        self.library.discover_calls += 1
        return [SimpleNamespace(document_id=d, version_id=v) for d, v in self.library.contextual]

    def prioritize(self, terms):
        self.library.priority_calls.append(terms)
        return [SimpleNamespace(document_id=d, version_id=v) for d, v in self.library.contextual]

    def search(self, text):
        self.library.search_calls.append(text)
        hits = self.library.keyword.get(text, self.library.keyword.get("*", ()))
        return [SimpleNamespace(document_id=d, version_id=v, page_number=n) for d, v, n in hits]

    def profile(self, target):
        self.library.profile_calls.append(target_key(target))
        return self.library.profiles.get(target_key(target))

    def quote(self, target, evidence):
        rows = self.pages(target, page=evidence.page_number, offset=evidence.start_offset,
                          characters=len(evidence.quote), limit=1, page_numbers=(evidence.page_number,),
                          overlap=0)
        return rows[0] if rows and rows[0].text == evidence.quote else None


@pytest.fixture
def library(monkeypatch):
    value = SimpleNamespace(
        data=dict(DATA), owners={}, manifest_calls=[], page_calls=[], discover_calls=0,
        search_calls=[], contextual=(), keyword={}, profiles={}, profile_calls=[], priority_calls=[],
    )
    monkeypatch.setattr(research, "ResearchTools", lambda scope, deadline: FakeTools(value, scope, deadline))
    monkeypatch.setattr(research, "_RUNS", {})
    return value


def quote(source_id, text, occurrence=None):
    return {"source_id": source_id, "quote": text, "occurrence": occurrence}


def cell(field_id, raw, evidence):
    return {"field_id": field_id, "status": "found", "values": [{"raw": raw, **evidence}]}


def record(anchor, *cells, ambiguous=False):
    return {"anchor": anchor, "cells": list(cells), "boundary_uncertain": ambiguous}


def response(model, records=(), membership=(), *, more=False):
    return model.model_validate_json(json.dumps({
        "records": list(records), "membership": list(membership), "more_records": more,
    }))


@pytest.fixture
def provider(monkeypatch):
    mock = SimpleNamespace(calls=[], respond=None)

    def request(model, **kwargs):
        tally = llm_client._request_tally.get()
        if tally is not None:
            tally.count += 1
        mock.calls.append(kwargs)
        if mock.respond:
            return mock.respond(model, **kwargs)
        records = []
        for source in kwargs["data"]["sources"]:
            occurrences = {}
            for match in re.finditer(r"Item [A-Z]: ((?:USD|EUR) [\d.]+?)(?=\.($|\s))", source["text"]):
                literal = match[1]
                evidence = match[0] + "."
                occurrences[evidence] = occurrences.get(evidence, 0) + 1
                reference = quote(source["source_id"], evidence, occurrences[evidence])
                cells = [cell(1, literal, reference)] if kwargs["data"]["fields"] else []
                records.append(record(reference, *cells))
        return response(model, records)

    monkeypatch.setattr(llm_client, "request_model", request)
    return mock


def drain(p, result, *, limit=20):
    results = [result]
    while result.continuation is not None:
        assert len(results) < limit
        result = execute_research(p, principal=OWNER, continuation=result.continuation)
        results.append(result)
    return results


def test_exhaustive_continuation_counts_every_record_before_display_limits(library, provider):
    p = plan(budget=ResearchBudget(documents_per_batch=1, max_results=1))
    first = execute_research(p, principal=OWNER)
    assert first.status == "continuation_required"
    assert first.presentation == "preview"
    assert first.coverage.documents_evaluated == 1
    assert first.coverage.documents_remaining == 1
    assert "documents" in first.budget_exhaustion
    assert first.operations == ()
    results = drain(p, first)
    terminal = results[-1]
    output = [result for result in results if result.presentation == "final_page"]
    rows = [row for result in output for row in result.records]
    operations = [item for result in output for item in result.operations]
    assert len(rows) == len({row.record_id for row in rows}) == 3
    assert len(operations) == 1
    assert operations[0].value.value == "0.60"
    assert operations[0].support_count == 3 and operations[0].completeness == "unverified"
    assert terminal.status == "partial"
    assert terminal.coverage.documents_remaining == 0 and terminal.coverage.content == "complete"
    assert terminal.coverage.records == "unverified"
    assert library.discover_calls == 0 and library.search_calls == []
    assert len(provider.calls) == 2
    assert ResearchResult.model_validate_json(terminal.model_dump_json()) == terminal


def test_catalogue_count_enumerates_beyond_ranked_limits_and_skips_gemini(library, provider):
    library.data = {(i, i + 100): ([None], f"Document {i}") for i in range(1, 26)}
    intent = understanding(
        primary_intent="counting", secondary_intents=["document_discovery"], requested_fields=[],
        aggregations=[{"function": "count", "field": None, "result_name": "document count"}],
        record_subject="document",
    )
    p = plan(intent, question="How many documents are there?")
    results = drain(p, execute_research(p, principal=OWNER))
    assert results[0].coverage.documents_evaluated == 20
    assert results[-1].coverage.enumeration == "complete"
    assert results[-1].status == "completed"
    result = results[-1].operations[0]
    assert result.value.value == "25" and result.completeness == "complete"
    assert not provider.calls and not library.page_calls


def test_continuation_is_one_time_owner_and_plan_bound(library, provider):
    p = plan(budget=ResearchBudget(documents_per_batch=1))
    first = execute_research(p, principal=OWNER)
    token = first.continuation
    with pytest.raises(ResearchExecutionError, match="unauthorized"):
        execute_research(p, principal=OTHER, continuation=token)
    different = plan(budget=ResearchBudget(documents_per_batch=2))
    with pytest.raises(ResearchExecutionError, match="invalid_continuation"):
        execute_research(different, principal=OWNER, continuation=token)
    assert execute_research(p, principal=OWNER, continuation=token).coverage.documents_evaluated == 2
    with pytest.raises(ResearchExecutionError, match="invalid_continuation"):
        execute_research(p, principal=OWNER, continuation=token)


@pytest.mark.parametrize("change", ["source", "ownership"])
def test_continuation_detects_drift_and_withholds_prior_records(library, provider, change):
    p = plan(budget=ResearchBudget(documents_per_batch=1))
    first = execute_research(p, principal=OWNER)
    if change == "source":
        library.data[(1, 11)] = (["Item A: USD 50.00."], "North.txt")
    else:
        library.owners[1] = 8
    result = execute_research(p, principal=OWNER, continuation=first.continuation)
    assert result.status == "failed" and result.continuation is None
    assert not result.records and not result.evidence and not result.manifest
    reason = "source_changed" if change == "source" else "scope_changed"
    assert result.issues[-1].code == reason and result.issues[-1].version_id is None


def test_newer_versions_do_not_change_pinned_or_existing_manifest(library, provider):
    p = plan(budget=ResearchBudget(documents_per_batch=1))
    first = execute_research(p, principal=OWNER)
    library.data[(2, 44)] = (["Item Z: USD 456.00."], "South.txt")
    final = drain(p, first)[-1]
    assert final.operations[0].value.value == "0.60"
    assert all(target.version_id != 44 for target in final.manifest)


def test_combined_resolves_names_within_owner_and_reads_that_version(library, provider):
    library.data[(3, 33)] = (["private example"], "North.txt")
    library.owners[3] = 8
    library.contextual = ((2, 22),)
    intent = understanding(
        primary_intent="summarization", aggregations=[], requested_fields=[], record_subject=None,
        document_references=["North"], completeness="targeted",
        output={"format": "summary", "requested_limit": None},
    )
    p = plan(intent, question="Summarize North.")
    result = execute_research(p, principal=OWNER)
    assert p.strategy == "combined" and result.status == "completed"
    assert [entry.version_id for entry in result.manifest] == [11]
    assert all(item.version_id == 11 for item in result.evidence)
    assert library.discover_calls == 0 and not library.search_calls
    assert not provider.calls


def test_targeted_uses_canonical_keyword_pages_and_bounded_refinement(library, provider):
    library.keyword["amount"] = ((2, 22, 1),)
    intent = understanding(
        primary_intent="fact_retrieval", aggregations=[], completeness="targeted",
        output={"format": "answer", "requested_limit": None},
    )
    p = plan(intent, question="What amount was reported?")
    result = execute_research(p, principal=OWNER)
    assert p.strategy == "targeted" and result.status == "completed"
    assert result.coverage.enumeration == "partial" and result.coverage.total_documents is None
    assert [entry.version_id for entry in result.manifest] == [22]
    assert library.search_calls == [p.question, "amount"]
    assert result.records[0].cells[0].candidates[0].evidence.quote == "Item C: USD 0.30."


def test_direct_cross_page_records_and_blank_missing_unreadable_coverage(library, provider):
    library.data[(1, 11)] = (["Item Anchor", "A breakdown: USD 4.25.", "\t ", ("unreadable", None), None], "North.txt")

    def respond(model, **kwargs):
        sources = kwargs["data"]["sources"]
        if len(sources) == 2:
            return response(model, [record(quote(1, "Item Anchor"), cell(1, "USD 4.25", quote(2, "USD 4.25.")))])
        return response(model)

    provider.respond = respond
    intent = understanding(
        primary_intent="fact_retrieval", aggregations=[], completeness="targeted", record_subject=None,
    )
    p = plan(intent, targets=(SelectedVersion(document_id=1, version_id=11),))
    result = execute_research(p, principal=OWNER)
    assert p.strategy == "direct"
    assert result.coverage.content == "partial"
    assert result.coverage.fully_examined_pages == 2
    assert result.coverage.blank_pages == result.coverage.unreadable_pages == result.coverage.missing_pages == 1
    assert result.records[0].anchor.page_number == 1
    assert result.records[0].cells[0].candidates[0].evidence.page_number == 2


def test_large_page_budget_keeps_offsets_and_resumes_without_duplicates(library, provider):
    text = ("多" * 4_700) + "\nItem D: USD 4.20."
    library.data[(1, 11)] = ([text], "North.txt")
    p = plan(targets=(SelectedVersion(document_id=1, version_id=11),),
             budget=ResearchBudget(max_pages=1, max_provider_calls=1))
    first = execute_research(p, principal=OWNER)
    assert first.coverage.partially_examined_pages == 1
    assert first.continuation and "provider_calls" in first.budget_exhaustion
    results = drain(p, first)
    result = results[-1]
    assert result.coverage.fully_examined_pages == 1
    assert len(result.records) == 1 and result.operations[0].value.value == "4.20"
    evidence = result.records[0].cells[0].candidates[0].evidence
    assert text[evidence.start_offset:evidence.end_offset] == evidence.quote
    assert all(item.statistics.provider_calls <= 1 for item in results)
    assert all(call["max_input_bytes"] <= 8_192 for call in provider.calls)


def test_currency_comparability_filtering_sorting_and_missing_values(library, provider):
    library.data[(1, 11)] = (["Item A: USD 0.10.\nItem B: EUR 0.20.\nItem C: USD 0.30."], "North.txt")
    intent = understanding(
        requested_fields=[field(unit=None)],
        sort_by=[{"field": "amount", "direction": "descending"}],
    )
    p = plan(intent, targets=(SelectedVersion(document_id=1, version_id=11),))
    result = execute_research(p, principal=OWNER)
    operation = result.operations[0]
    assert operation.value is None and operation.reason == "incompatible"
    assert operation.incompatible == 3 and operation.completeness == "partial"
    assert result.records[0].cells[0].candidates[0].raw == "USD 0.30"
    amount = RequestedField(name="amount", description="amount", value_type="decimal", unit="USD")
    assert normalize_value("$3.00", amount) is None
    assert normalize_value("USD 1,234.05", amount).value == "1234.05"
    day = RequestedField(name="date", description="date", value_type="date", unit=None)
    assert normalize_value("03/04/26", day) is None
    assert normalize_value("9 December 2026", day).value == date(2026, 12, 9).isoformat()


def test_duplicate_occurrences_on_one_page_remain_distinct(library, provider):
    library.data[(1, 11)] = (["Item A: USD 0.10.\nItem A: USD 0.10."], "North.txt")
    p = plan(targets=(SelectedVersion(document_id=1, version_id=11),))
    result = execute_research(p, principal=OWNER)
    assert len(result.records) == 2
    assert result.records[0].anchor.start_offset != result.records[1].anchor.start_offset
    assert result.operations[0].value.value == "0.20"


def test_extraction_rejects_fabricated_quotes_and_truncated_exact_values(library, provider):
    target = ResearchTarget(document_id=1, version_id=11, name="North.txt")
    source = PageSlice(target, 1, "extracted", 15, 0, "Value USD 12.50")

    def respond(model, **kwargs):
        return response(model, [
            record(quote(2, "Invented"), cell(1, "USD 12.50", quote(1, "Value USD 12.50"))),
            record(quote(1, "Value"), cell(1, "USD 12", quote(1, "Value USD 12.50"))),
        ])

    provider.respond = respond
    result = extract_information(plan(), (source,), deadline=time.monotonic() + 1)
    assert result.invalid_evidence == 2
    assert len(result.records) == 1 and result.records[0].cells[0].status == "extraction_failed"
    assert not result.records[0].cells[0].candidates


@pytest.mark.parametrize(("filename", "label", "kind", "literal", "expected"), [
    ("Quotation.pdf", "Quoted price", "decimal", "EUR 25.40", "25.40"),
    ("Agreement.txt", "Effective date", "date", "10 January 2027", "2027-01-10"),
    ("Course outline.txt", "Course code", "identifier", "BIO-202", "BIO-202"),
    ("Manual.pdf", "Max load", "decimal", "50 kg", "50"),
    ("Report.txt", "Site", "text", "North office", "North office"),
])
def test_generic_multi_field_records_keep_literal_source_spans(library, provider, filename, label, kind, literal, expected):
    text = f"{label}: {literal}\nStatus: approved"
    library.data = {(1, 11): ([text], filename)}
    provider.respond = lambda model, **kwargs: response(model, [
        record(quote(1, text), cell(1, literal, quote(1, text.splitlines()[0])),
               cell(2, "approved", quote(1, "Status: approved"))),
    ])
    intent = understanding(
        primary_intent="information_extraction", aggregations=[], completeness="targeted",
        requested_fields=[field(label, kind, None), field("Status", "text", None)],
        output={"format": "table", "requested_limit": None},
    )
    result = execute_research(plan(intent, targets=(SelectedVersion(document_id=1, version_id=11),)),
                              principal=OWNER)
    first, second = result.records[0].cells
    assert first.candidates[0].normalized.value == expected
    assert second.candidates[0].normalized.value == "approved"
    evidence = second.candidates[0].evidence
    assert text[evidence.start_offset:evidence.end_offset] == evidence.quote
    assert result.statistics.provider_calls == result.statistics.proposed_records == result.statistics.accepted_records == 1
    assert result.statistics.evidence_rejections == 0


def test_compact_extraction_packs_two_full_windows_without_increasing_budget(library, provider, monkeypatch):
    from document_agent.processing import dynamic_extraction

    texts = ("A" * 2400, "B" * 2400)
    library.data = {(1, 11): (list(texts), "Report.txt")}
    p = plan(targets=(SelectedVersion(document_id=1, version_id=11),))
    target = ResearchTarget(document_id=1, version_id=11, name="Report.txt")
    slices = tuple(PageSlice(target, page, "extracted", len(text), 0, text)
                   for page, text in enumerate(texts, 1))
    assert dynamic_extraction._request_bytes(p, slices) <= p.budget.max_input_bytes_per_call
    result = execute_research(p, principal=OWNER)
    assert result.statistics.provider_calls == result.statistics.empty_extractions == 1
    assert len(provider.calls[0]["data"]["sources"]) == 2
    assert result.coverage.fully_examined_pages == 2 and result.coverage.records != "complete"

    def old_request_size(plan, slices):
        # The measured 3,660-byte prompt/schema and previous framing allowance.
        return 3660 + 256 + len(json.dumps(dynamic_extraction._data(plan, slices), ensure_ascii=False).encode())

    monkeypatch.setattr(dynamic_extraction, "_request_bytes", old_request_size)
    assert old_request_size(p, slices) > p.budget.max_input_bytes_per_call
    baseline = execute_research(p, principal=OWNER)
    assert baseline.statistics.provider_calls == 2 and baseline.coverage.fully_examined_pages == 2


def test_invalid_source_and_model_payloads_are_failed_coverage(library, provider):
    text = "Item A: USD 0.10."
    library.data = {(1, 11): ([text], "Register.txt")}
    provider.respond = lambda model, **kwargs: response(model, [
        record(quote(1, "Invented quote"), cell(1, "USD 0.10", quote(1, text))),
        record(quote(1, text), cell(2, "USD 0.10", quote(1, text))),
    ])
    result = execute_research(plan(), principal=OWNER)
    assert result.status == "failed"
    assert result.statistics.proposed_records == 2
    assert result.statistics.provider_calls == result.statistics.evidence_rejections == 1
    assert result.statistics.accepted_records == result.statistics.empty_extractions == 0
    assert result.coverage.failed_pages == 1 and result.coverage.fully_examined_pages == 0
    assert {item.code for item in result.issues} >= {"invalid_evidence", "invalid_extraction"}


def test_failed_prefix_does_not_skip_remainder_of_same_page(library, provider):
    library.data = {(1, 11): (["prefix " * 420 + "Item A: USD 0.10."], "Report.txt")}

    def respond(model, **kwargs):
        text = kwargs["data"]["sources"][0]["text"]
        if "Item A" not in text:
            raise llm_client.LLMProviderJSONError("synthetic")
        span = quote(1, "Item A: USD 0.10.")
        return response(model, [record(span, cell(1, "USD 0.10", span))])

    provider.respond = respond
    result = execute_research(plan(), principal=OWNER)
    assert result.statistics.provider_calls == 3
    assert result.coverage.failed_pages == 1 and result.coverage.fully_examined_pages == 0
    assert result.records[0].cells[0].candidates[0].normalized.value == "0.10"
    assert result.status == "partial"


def test_transient_timeout_preserves_cursor_and_provider_deadline(library, provider):
    provider.respond = lambda *args, **kwargs: (_ for _ in ()).throw(
        llm_client.LLMTimeoutError("private details"),
    )
    p = plan(targets=(SelectedVersion(document_id=1, version_id=11),))
    first = execute_research(p, principal=OWNER)
    assert first.status == "continuation_required"
    assert first.issues[-1].retryable and first.issues[-1].code == "provider_timeout"
    assert first.budget_exhaustion == ()
    provider.respond = None
    result = execute_research(p, principal=OWNER, continuation=first.continuation)
    assert result.operations[0].value.value == "0.30"
    assert len(result.records) == 2
    assert all(0 < call["timeout_seconds"] <= 20.0 for call in provider.calls)


@pytest.mark.parametrize("freshness", ["current", "stale", "fabricated", "partial", "missing"])
@pytest.mark.parametrize("strategy", ["structured", "direct", "targeted"])
def test_structured_profile_reuse_revalidates_type_and_quote(library, provider, freshness, strategy):
    from document_agent.processing.document_profile import (
        Classification, DocumentIntelligenceProfile, KeyFact, PageCoverage, ProcessingCoverage, SourceEvidence,
    )

    text = "Item A: USD 0.10."
    library.data[(1, 11)] = ([text], "North.txt")
    literal = text if freshness != "fabricated" else "Item Z: USD 0.10."
    evidence = SourceEvidence(
        document_id=1, version_id=11, page_number=1, quote=literal,
        start_offset=0, end_offset=len(literal),
    )
    profile = DocumentIntelligenceProfile(
        document_id=1, version_id=11, source_fingerprint="a" * 64,
        coverage=ProcessingCoverage(
            status="partial" if freshness == "partial" else "complete", total_pages=1,
            budget_limited=(), failures=(),
            page_ranges=(PageCoverage(
                start_page=1, end_page=1, status="partially_examined" if freshness == "partial" else "examined",
            ),),
        ), classification=Classification(status="unknown", category=None, document_type=None),
        classification_candidates=(), title=None, purpose=None, context=None, summary=None,
        languages=(), topics=(), entities=(), available_information=(), sections=(),
        key_facts=(KeyFact(label="amount", value="USD 0.10", evidence=evidence),),
        supporting_evidence=(evidence,),
    )
    if freshness != "missing":
        library.profiles[(1, 11)] = SimpleNamespace(
            freshness=freshness if freshness == "stale" else "current", status="completed", profile=profile,
        )
    library.contextual = ((1, 11), (1, 11))
    library.keyword["*"] = ((1, 11, 1),)
    intent = understanding(
        primary_intent="fact_retrieval", aggregations=[], record_subject=None,
        completeness="targeted", record_grain="reported_per_version",
    )
    targets = (SelectedVersion(document_id=1, version_id=11),) if strategy != "targeted" else ()
    structured = (
        StructuredSource(document_id=1, version_id=11, source_fingerprint="a" * 64),
    ) if strategy == "structured" else ()
    p = plan(intent, targets=targets, structured=structured)
    result = execute_research(p, principal=OWNER)
    assert p.strategy == strategy and result.status == "completed"
    assert result.records[0].cells[0].candidates[0].normalized.value == "0.10"
    assert (result.coverage.fields == "complete") == (strategy != "targeted")
    assert len(provider.calls) == int(freshness != "current")
    assert library.profile_calls == [(1, 11)]
    if freshness == "current":
        assert len(library.page_calls) == 1  # The canonical quote only.


def test_exhaustive_invoice_listing_reuses_current_per_version_profiles(library, provider):
    from document_agent.processing.document_profile import (
        Classification, DocumentIntelligenceProfile, KeyFact, PageCoverage, ProcessingCoverage, SourceEvidence,
    )

    rows = (
        (1, 11, "GST-1800/26-27", "Invoice Number"),
        (2, 22, "GST-1796/26-27", "Invoice No."),
        (3, 33, "SE/JW/26-27/460", "Invoice Number"),
    )
    library.data.clear()
    for document_id, version_id, number, label in rows:
        text = f"Invoice No. {number}"
        library.data[(document_id, version_id)] = ([text], f"Invoice {document_id}.pdf")
        evidence = SourceEvidence(
            document_id=document_id, version_id=version_id, page_number=1, quote=text,
            start_offset=0, end_offset=len(text),
        )
        profile = DocumentIntelligenceProfile(
            document_id=document_id, version_id=version_id, source_fingerprint="a" * 64,
            coverage=ProcessingCoverage(
                status="complete", total_pages=1, budget_limited=(), failures=(),
                page_ranges=(PageCoverage(start_page=1, end_page=1, status="examined"),),
            ), classification=Classification(status="unknown", category=None, document_type=None),
            classification_candidates=(), title=None, purpose=None, context=None, summary=None,
            languages=(), topics=(), entities=(), available_information=(), sections=(),
            key_facts=(KeyFact(label=label, value=number, evidence=evidence),), supporting_evidence=(evidence,),
        )
        library.profiles[(document_id, version_id)] = SimpleNamespace(
            freshness="current", status="completed", profile=profile,
        )
    intent = understanding(
        primary_intent="listing", secondary_intents=[], requested_fields=[field("invoice_numbers", "identifier")],
        aggregations=[], record_subject=None, completeness="exhaustive", record_grain="reported_per_version",
        output={"format": "list", "requested_limit": None},
    )
    p = plan(intent, question="List out the all the Invoice Numbers")

    result = execute_research(p, principal=OWNER)

    assert p.strategy == "exhaustive"
    assert result.status == "completed"
    assert {record.cells[0].candidates[0].normalized.value for record in result.records} == {
        "GST-1800/26-27", "GST-1796/26-27", "SE/JW/26-27/460",
    }
    assert result.coverage.records == "complete"
    assert result.coverage.fields == "complete"
    assert result.coverage.fully_examined_pages == 3
    assert result.coverage.partially_examined_pages == 0
    assert len(provider.calls) == 0
    assert len(library.profile_calls) == 3


def test_exhaustive_identifier_listing_accepts_fully_checked_documents_without_value(library, provider):
    from document_agent.processing.document_profile import (
        Classification, DocumentIntelligenceProfile, PageCoverage, ProcessingCoverage,
    )

    library.data = {
        (1, 11): (["Invoice No. INV-17"], "Invoice.pdf"),
        (2, 22): (["Annual report with no invoice identifier."], "Annual Report.pdf"),
    }
    library.profiles[(2, 22)] = SimpleNamespace(
        freshness="current", status="completed", profile=DocumentIntelligenceProfile(
            document_id=2, version_id=22, source_fingerprint="b" * 64,
            coverage=ProcessingCoverage(
                status="complete", total_pages=1, budget_limited=(), failures=(),
                page_ranges=(PageCoverage(start_page=1, end_page=1, status="examined"),),
            ), classification=Classification(status="unknown", category=None, document_type=None),
            classification_candidates=(), title=None, purpose=None, context=None, summary=None,
            languages=(), topics=(), entities=(), available_information=(), sections=(),
            key_facts=(), supporting_evidence=(),
        ),
    )
    intent = understanding(
        primary_intent="listing", secondary_intents=[], requested_fields=[field("invoice number", "identifier")],
        aggregations=[], record_subject=None, completeness="exhaustive", record_grain="reported_per_version",
        output={"format": "list", "requested_limit": None},
    )
    p = plan(intent, question="List all invoice numbers")

    result = execute_research(p, principal=OWNER)

    assert result.status == "completed"
    assert result.coverage.records == "complete"
    assert result.coverage.fields == "complete"
    assert [record.cells[0].candidates[0].raw for record in result.records] == ["INV-17"]


def test_classification_listing_evaluates_entire_scope_and_shows_unknowns(library, provider):
    from document_agent.processing.document_profile import Classification

    report = Classification(status="identified", category="Operations", document_type="Report")
    policy = Classification(status="identified", category="Governance", document_type="Policy")
    schedule = Classification(status="identified", category="Operations", document_type="Schedule")
    library.data.update({
        (3, 33): (["A stale report."], "Third.txt"),
        (4, 44): (["An uncatalogued document."], "Fourth.txt"),
        (5, 55): (["A schedule."], "Fifth.txt"),
        (6, 66): (["Another owner's report."], "Sixth.txt"),
    })
    library.owners[6] = 8
    for key, classification, freshness in (
        ((1, 11), report, "current"), ((2, 22), policy, "current"),
        ((3, 33), report, "stale"), ((5, 55), schedule, "current"), ((6, 66), report, "current"),
    ):
        library.profiles[key] = SimpleNamespace(
            freshness=freshness, status="completed", profile=SimpleNamespace(
                document_id=key[0], version_id=key[1], coverage=SimpleNamespace(status="complete"),
                classification=classification, classification_candidates=(),
            ),
        )
    intent = understanding(
        primary_intent="document_discovery", secondary_intents=["listing"], requested_fields=[],
        document_type_hints=["Report", "Policy"], aggregations=[], record_subject=None,
        completeness="exhaustive", output={"format": "list", "requested_limit": None},
    )
    result = execute_research(plan(intent, question="List all reports and policies."), principal=OWNER)
    assert result.status == "partial"
    assert [item.inclusion for item in result.manifest] == ["included", "included", "unknown", "unknown", "excluded"]
    assert [item.classifications[0].status for item in result.manifest] == [
        "identified", "identified", "unknown", "unknown", "identified",
    ]
    assert result.coverage.enumeration == "complete" and result.coverage.records == "partial"
    assert not provider.calls and not library.page_calls


def test_membership_count_includes_matching_documents_without_fabricating_records(library, provider):
    library.data = {
        (1, 11): (["This is an inspection report."], "North.txt"),
        (2, 22): (["This is a delivery schedule."], "South.txt"),
        (3, 33): (["Miscellaneous notes."], "West.txt"),
    }

    def respond(model, **kwargs):
        text = kwargs["data"]["sources"][0]["text"]
        suffix = "matches" if "inspection" in text else "contradicts" if "delivery" in text else "unknown"
        return response(model, membership=[{
            "condition_id": 1, "verdict": suffix,
            "evidence": None if suffix == "unknown" else quote(1, text),
        }])

    provider.respond = respond
    intent = understanding(
        primary_intent="counting", secondary_intents=["document_discovery"], requested_fields=[],
        record_subject=None, document_type_hints=["inspection report"],
        document_requirements=["inspection reports"],
        aggregations=[{"function": "count", "field": None, "result_name": "report count"}],
    )
    p = plan(intent, question="How many inspection reports are there?")
    result = execute_research(p, principal=OWNER)
    assert [item.inclusion for item in result.manifest] == ["included", "excluded", "unknown"]
    assert result.operations[0].value.value == "1"
    assert result.operations[0].missing == 1 and result.operations[0].excluded == 1
    assert result.operations[0].completeness == "partial"
    assert result.records == ()
    assert "extract_fields" not in [step.operation for step in p.steps]
    assert any(event.operation == "filter_records" for event in result.events)


def test_provider_failure_is_technical_and_deadline_does_not_wait_for_late_result(library, provider):
    from document_agent.processing.research_tools import ResearchDeadline

    def slow(model, **kwargs):
        time.sleep(0.4)
        return response(model)

    provider.respond = slow
    target = ResearchTarget(document_id=1, version_id=11, name="North.txt")
    window = PageSlice(target, 1, "extracted", 9, 0, "Some text")
    started = time.monotonic()
    with pytest.raises(ResearchDeadline):
        extract_information(plan(), (window,), deadline=started + 0.15)
    assert time.monotonic() - started < 0.35

    def malformed(*args, **kwargs):
        raise llm_client.LLMResponseError("private report")

    provider.respond = malformed
    result = execute_research(plan(targets=(SelectedVersion(document_id=1, version_id=11),)), principal=OWNER)
    assert result.status == "failed"
    assert any(issue.code == "invalid_extraction" for issue in result.issues)
    assert result.coverage.failed_pages == 1
    assert result.coverage.partially_examined_pages == result.coverage.fully_examined_pages == 0


def test_filters_grouping_and_typed_aggregations_over_sourced_records(library, provider):
    sizes = [("A", "USD 0.10", "North"), ("B", "USD 0.30", "North"), ("C", "USD 0.20", "South")]
    library.data[(1, 11)] = (["\n".join(f"Item {name}: {raw} {zone}" for name, raw, zone in sizes)], "North.txt")

    def respond(model, **kwargs):
        source = kwargs["data"]["sources"][0]["text"]
        entries = []
        for row in source.splitlines():
            _, _, amount, zone = row.rsplit(" ", 3)
            ref = quote(1, row)
            entries.append(record(ref, cell(1, f"USD {amount}", ref), cell(2, zone, ref)))
        return response(model, entries)

    provider.respond = respond
    intent = understanding(
        primary_intent="aggregation", secondary_intents=["counting", "filtering"],
        requested_fields=[field(), field("zone", kind="text", unit=None)],
        group_by=["zone"],
        filters=[{"field": "amount", "operator": "gte", "values": ["USD 0.10"]}],
        aggregations=[
            {"function": "sum", "field": "amount", "result_name": "total"},
            {"function": "average", "field": "amount", "result_name": "mean"},
            {"function": "min", "field": "amount", "result_name": "minimum"},
            {"function": "count_distinct", "field": "amount", "result_name": "distinct"},
        ], output={"format": "table", "requested_limit": None},
    )
    p = plan(intent, targets=(SelectedVersion(document_id=1, version_id=11),),
             question="For amounts at least USD 0.10, group by zone and calculate total, average, minimum and distinct counts.")
    result = execute_research(p, principal=OWNER)
    north = {row.label: row.value.value for row in result.operations if row.group[0].value == "North"}
    assert north == {"total": "0.40", "mean": "0.20", "minimum": "0.10", "distinct": "2"}
    assert len(result.operations) == 8


def test_sql_tools_compile_scope_keysets_and_bounded_exact_page_reads():
    from unittest.mock import Mock

    from sqlalchemy.dialects import postgresql
    from document_agent.processing.research_tools import ResearchTools

    scope = AuthorizedScope(
        owner_id=7, kind="selected", targets=(SelectedVersion(document_id=1, version_id=11),),
        restrictions=CatalogueRestrictions(collection_id=3, file_types=("PDF",), exclude_archived=True),
    )
    tools = ResearchTools(scope, time.monotonic() + 90)
    session = Mock()
    session.execute.return_value.all.return_value = []

    @contextmanager
    def mocked_session():
        yield session

    tools.session = mocked_session
    target = ResearchTarget(document_id=1, version_id=11, name="Test.pdf")
    assert not tools.pages(target, page=2, offset=5, characters=100, limit=1)
    statement = session.execute.call_args.args[0].compile(dialect=postgresql.dialect())
    sql = str(statement)
    assert "versions.id = extracted_pages.version_id" in sql
    assert "documents.id = versions.document_id" in sql
    assert "documents.owner_id =" in sql and "documents.collection_id =" in sql
    assert "documents.file_type IN" in sql and "documents.status !=" in sql
    assert "substr(extracted_pages.extracted_text" in sql
    assert "ORDER BY extracted_pages.page_number" in sql and "LIMIT" in sql
    assert statement.params["owner_id_1"] == 7 and statement.params["id_2"] == 11
    with pytest.raises(ValueError, match="authorized version scope"):
        tools.pages(target.model_copy(update={"version_id": 17}), page=1, offset=0, characters=100)
    with pytest.raises(ValueError):
        tools.pages(target, page=1, offset=0, characters=5000)

    seal = ManifestSeal(4, 24, 1, 1, 1, 123)
    assert tools.manifest_page(seal, scope.targets, after=(1, 9), limit=2) == ()
    statement = session.execute.call_args.args[0].compile(dialect=postgresql.dialect())
    assert "documents.owner_id =" in str(statement)
    assert "ORDER BY anon_1.document_id, anon_1.version_id" in str(statement)
    assert "(anon_1.document_id, anon_1.version_id) >" in str(statement)


def test_named_reference_outside_trusted_selection_needs_clarification(library, provider):
    intent = understanding(
        primary_intent="summarization", requested_fields=[], aggregations=[],
        document_references=["South"], completeness="targeted",
        output={"format": "summary", "requested_limit": None},
    )
    p = plan(intent, question="Summarize South.", targets=(SelectedVersion(document_id=1, version_id=11),))
    result = execute_research(p, principal=OWNER)
    assert result.status == "clarification_required" and result.clarifications
    assert not result.manifest and not provider.calls and not library.page_calls


def test_incompatible_plan_never_dispatches_research(library, provider):
    p = plan()
    tampered = p.model_copy(update={"steps": p.steps[:-1]})
    with pytest.raises(ResearchExecutionError, match="invalid_plan"):
        execute_research(tampered, principal=OWNER)
    assert not library.page_calls and not provider.calls and not library.manifest_calls


def test_extraction_uses_shared_strict_gemini_transport(monkeypatch, library):

    requests = []

    @contextmanager
    def client(**kwargs):
        assert 0 < kwargs["timeout"] <= 5
        assert kwargs["max_retries"] == 0

        def create(**request):
            requests.append(request)
            content = json.dumps({
                "records": [
                    record(quote(1, "Item A: USD 0.10."), cell(1, "USD 0.10", quote(1, "Item A: USD 0.10."))),
                ], "membership": [], "more_records": False,
            })
            return SimpleNamespace(choices=[
                SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop"),
            ])

        yield SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setattr(llm_client, "Gemini", client)
    target = ResearchTarget(document_id=1, version_id=11, name="North.txt")
    text = "Item A: USD 0.10."
    extracted = extract_information(
        plan(), (PageSlice(target, 1, "extracted", len(text), 0, text),),
        deadline=time.monotonic() + 5,
    )
    result = extracted.records[0].cells[0].candidates[0]
    assert result.normalized.value == "0.10"
    assert len(requests) == 1
    assert requests[0]["response_format"]["json_schema"]["strict"]
    payload = json.loads(requests[0]["messages"][1]["content"])
    assert payload["sources"] == [{"source_id": 1, "text": text}]
    assert "owner_id" not in payload and "version_id" not in payload


def test_permanent_provider_failure_is_not_reported_as_budget_exhaustion(library, provider):
    def unavailable(*args, **kwargs):
        raise llm_client.LLMConfigurationError("private provider configuration")

    provider.respond = unavailable
    result = execute_research(plan(), principal=OWNER)
    assert result.status == "failed" and result.continuation is None
    assert result.budget_exhaustion == ()
    assert result.issues[-1].code == "provider_configuration"


def test_contextual_priority_reorders_only_the_current_manifest_page(library, provider):
    library.data[(3, 33)] = (["Item D: USD 0.40."], "Third.txt")
    library.contextual = ((2, 22),)
    p = plan(understanding(category_hints=["Training"]))
    result = execute_research(p, principal=OWNER)
    assert library.priority_calls == [("Training",)]
    assert [item.version_id for item in result.manifest] == [22, 11, 33]
    assert result.coverage.documents_evaluated == 3
    assert result.operations[0].value.value == "1.00"


def test_direct_sections_prioritize_relevant_pages_without_skipping_the_rest(library, provider):
    library.data[(1, 11)] = (["Item A: USD 0.10.", None, "Item B: USD 0.20."], "North.txt")
    library.profiles[(1, 11)] = SimpleNamespace(
        freshness="current", profile=SimpleNamespace(sections=[
            SimpleNamespace(title="Reported amount", start_page=3),
        ]),
    )
    p = plan(understanding(
        primary_intent="fact_retrieval", aggregations=[], completeness="targeted", record_subject=None,
    ), targets=(SelectedVersion(document_id=1, version_id=11),))
    result = execute_research(p, principal=OWNER)
    assert library.page_calls[0][1] == 3
    assert any(call[1] == 1 for call in library.page_calls)
    assert result.coverage.fully_examined_pages == 2 and result.coverage.missing_pages == 1
    assert len(result.records) == 2 and result.status == "partial"


def test_compares_exact_values_and_retains_numeric_precision(library, provider):
    intent = understanding(
        primary_intent="comparison", aggregations=[], record_subject=None, record_grain="reported_per_version",
        comparison={"method": "difference", "field": "amount", "criteria": ["difference in amount"]},
        completeness="exhaustive",
    )
    library.data[(1, 11)] = (["Item A: USD 0.10."], "North.txt")
    p = plan(intent, targets=(
        SelectedVersion(document_id=1, version_id=11), SelectedVersion(document_id=2, version_id=22),
    ), question="What is the difference in the two reported amounts?")
    result = execute_research(p, principal=OWNER)
    comparison, = result.operations
    assert comparison.value.value == "-0.20" and comparison.value.unit == "USD"
    assert comparison.operation == "compare_records"
    assert result.coverage.records == "complete" and comparison.completeness == "complete"


def test_overlapping_large_page_matches_deduplicate_at_canonical_anchor(library, provider):
    text = ("x " * 1_150) + "\nItem A: USD 0.10.\n" + ("z " * 800)
    library.data[(1, 11)] = ([text], "North.txt")
    p = plan(targets=(SelectedVersion(document_id=1, version_id=11),))
    result = execute_research(p, principal=OWNER)
    assert len(provider.calls) >= 2
    record, = result.records
    assert record.anchor.start_offset == text.index("Item A:")
    assert result.operations[0].value.value == "0.10"


def test_requested_row_limit_does_not_change_calculation_scope(library, provider):
    p = plan(understanding(output={"format": "number", "requested_limit": 1}))
    result = execute_research(p, principal=OWNER)
    assert len(result.records) == 1
    assert result.operations[0].value.value == "0.60"
    assert result.operations[0].support_count == 3


def test_local_admission_deferral_does_not_charge_or_examine_research_cursor(
    library, monkeypatch,
):
    # Use the real request boundary so local deferral can exercise dispatch accounting.
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic")
    monkeypatch.setenv("GEMINI_LOCAL_RPM", "1")
    llm_client._QUOTA.cooldown(20)
    p = plan(targets=(SelectedVersion(document_id=1, version_id=11),))
    first = execute_research(p, principal=OWNER)
    assert first.status == "continuation_required"
    assert first.statistics.provider_calls == 0
    assert first.statistics.provider_deferred == 1
    assert first.coverage.fully_examined_pages == 0
    assert first.issues[-1].code == "provider_cooldown"

    llm_client._QUOTA._cooldown_until = time.monotonic() - 1

    @contextmanager
    def client(**kwargs):
        def create(**request):
            text = json.loads(request["messages"][1]["content"])["sources"][0]["text"]
            assert text.startswith("Item A")
            return SimpleNamespace(choices=[SimpleNamespace(
                finish_reason="stop", message=SimpleNamespace(content=json.dumps({
                    "records": [], "membership": [], "more_records": False,
                })),
            )])

        yield SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setattr(llm_client, "Gemini", client)
    second = execute_research(p, principal=OWNER, continuation=first.continuation)
    assert second.statistics.provider_calls == 1
    assert second.statistics.reused_source_reads == 1
    assert second.coverage.fully_examined_pages >= 1


def test_internal_research_cursor_round_trips_as_allow_listed_json():
    from collections import deque

    from document_agent.processing.research_state_codec import decode_state, encode_state

    state = research._Run(plan(), "source-plan-fingerprint")
    state.ceilings = (3, 33)
    state.seal = ManifestSeal(3, 33, 2, 2, 2, 12345)
    state.selection = (SelectedVersion(document_id=1, version_id=11),)
    target = ResearchTarget(document_id=1, version_id=11, name="Register.txt")
    state.pending = deque((target,))
    state.ranked[(1, 11)] = {1, 3}
    state.documents[(1, 11)] = research._Document(
        target, stamp=SourceStamp(2, 2, 99), pages={1: "ACK-123"},
    )

    restored = decode_state(encode_state(state))
    assert isinstance(restored, research._Run)
    assert restored.plan == state.plan and restored.ceilings == (3, 33)
    assert restored.seal == state.seal and restored.selection == state.selection
    assert list(restored.pending) == list(state.pending)
    assert restored.ranked == {(1, 11): {1, 3}}
    assert restored.documents[(1, 11)].pages == {1: "ACK-123"}
    assert restored.documents[(1, 11)].stamp == state.documents[(1, 11)].stamp


def test_transient_server_failure_keeps_validated_records_and_resumes_unfinished_document(
    library, provider, monkeypatch,
):
    request_model = llm_client.request_model
    temporary = True
    failed_text = []

    def request(model, **kwargs):
        sources = kwargs["data"]["sources"]
        if "Item C" in sources[0]["text"]:
            failed_text.append(sources[0]["text"])
            if temporary:
                tally = llm_client._request_tally.get()
                tally.count += 1
                raise llm_client.LLMProviderError("synthetic transient server error")
        return request_model(model, **kwargs)

    monkeypatch.setattr(llm_client, "request_model", request)
    p = plan(targets=(
        SelectedVersion(document_id=1, version_id=11), SelectedVersion(document_id=2, version_id=22),
    ))
    first = execute_research(p, principal=OWNER)
    assert first.status == "continuation_required"
    assert first.statistics.provider_calls == 2
    assert first.records and {item.version_id for item in first.records} == {11}
    assert first.coverage.records != "complete"

    temporary = False
    second = execute_research(p, principal=OWNER, continuation=first.continuation)
    assert second.statistics.provider_calls == 1
    assert second.coverage.content == "complete"
    assert second.coverage.documents_evaluated == 2
    assert second.coverage.records == "unverified"
    assert {item.version_id for item in second.records} == {11, 22}
    assert failed_text[0] == failed_text[1]
