"""Offline checks for source-bound knowledge reuse and safe terminology."""

from contextlib import contextmanager
from types import SimpleNamespace

from document_agent.db.db_models import VerifiedKnowledgeModel
from document_agent.processing import answer_intelligence, research, verified_knowledge
from document_agent.processing.query_understanding import RequestedField
from document_agent.processing.dynamic_extraction import record_identity
from document_agent.processing.research_plan import SelectedVersion
from document_agent.processing.research_result import ResearchCell, ResearchRecord, SourcedValue
from document_agent.processing.research_result import ResearchTarget
from document_agent.processing.research_tools import PageSlice, SourceStamp
from document_agent.processing.document_profile import SourceEvidence
from document_agent.processing.structured_operations import normalize_value
from test_answer_intelligence import AnswerTools, _fact, _labeled_extraction, workspace
from test_research_execution import (
    FakeTools, OWNER, cell, field, library, plan, provider, quote, record, response, understanding,
)


def test_equivalence_requires_matching_field_metadata():
    description = "Source amount also called reported value"
    original = RequestedField.model_validate({**field("amount"), "description": description})
    equivalent = RequestedField.model_validate({
        **field("reported value"), "description": original.description,
    })
    tax = RequestedField.model_validate(field("tax amount"))
    different_unit = RequestedField.model_validate({**field("reported value", unit="EUR"),
                                                     "description": original.description})
    generic = RequestedField.model_validate({**field("tax amount"), "description": "Source-reported amount"})
    assert verified_knowledge.equivalent_field(original, equivalent)
    assert not verified_knowledge.equivalent_field(original, tax)
    assert not verified_knowledge.equivalent_field(original, different_unit)
    assert not verified_knowledge.equivalent_field(RequestedField.model_validate(field("amount")), generic)


def test_independent_targeted_run_reuses_validated_fact_and_invalidates_stale_source(workspace, monkeypatch):
    workspace.library.data = {(1, 11): (["Pump P-4 | Amount: USD 0.10. Also called reported value."], "Register.txt")}
    workspace.library.keyword["*"] = ((1, 11, 1),)

    def extract(model, **kwargs):
        line = kwargs["data"]["sources"][0]["text"]
        anchor = quote(1, line)
        value = "USD 0.20" if "0.20" in line else "USD 0.10"
        return response(model, [record(anchor, cell(1, value, anchor))])

    workspace.provider.respond = extract
    stored = {}

    def publish(self, target, stamp, fields, records, *, grain, coverage_complete=False,
                unresolved_fields=()):
        for record in records:
            for cell in record.cells:
                if cell.status == "found":
                    stored[(self.scope.owner_id, target.document_id, target.version_id,
                            stamp.signature, cell.field)] = (fields[0], record, coverage_complete)
        return len(records)

    def knowledge(self, target, stamp, fields, *, grain):
        matches = []
        complete = False
        for (owner, document, version, signature, _), (saved_field, record, covered) in stored.items():
            if (owner, document, version, signature) != (
                self.scope.owner_id, target.document_id, target.version_id, stamp.signature,
            ):
                continue
            if len(fields) == 1 and verified_knowledge.equivalent_field(saved_field, fields[0]):
                if (verified_knowledge.source_declares_alias(record.anchor.quote, saved_field, fields[0])
                        and verified_knowledge._valid_record(record, saved_field, self, target)):
                    cell = record.cells[0].model_copy(update={"field": fields[0].name})
                    candidate = record.model_copy(update={"cells": (cell,)})
                    matches.append(candidate)
                    complete = covered
        return verified_knowledge.KnowledgeMatch(tuple(matches), complete)

    monkeypatch.setattr(AnswerTools, "publish_knowledge", publish, raising=False)
    monkeypatch.setattr(AnswerTools, "knowledge", knowledge, raising=False)
    aliased = _fact().model_copy(update={"requested_fields": (
        RequestedField.model_validate({**field("amount"),
                                       "description": "Source amount also called reported value"}),
    )})
    first_plan = plan(aliased, question="What is the reported amount?")
    first = research.execute_research(first_plan, principal=OWNER)
    answer = answer_intelligence.generate_research_answer(first_plan, first, principal=OWNER)
    assert answer.status == "complete" and len(workspace.provider.calls) == 1
    assert len(stored) == 1

    same = research.execute_research(first_plan, principal=OWNER)
    assert same.statistics.provider_calls == 0 and same.records[0].cells[0].status == "found"
    assert len(workspace.provider.calls) == 1

    alternate = _fact()
    equivalent_field = {**field("reported value"),
                        "description": "Source amount also called reported value"}
    alternate = alternate.model_copy(update={"requested_fields": (
        RequestedField.model_validate(equivalent_field),
    )})
    equivalent_plan = plan(alternate, question="What is the reported value?")
    equivalent = research.execute_research(equivalent_plan, principal=OWNER)
    assert equivalent.statistics.provider_calls == 0
    assert equivalent.records[0].cells[0].field == "reported value"

    workspace.library.data[(1, 11)] = (["Pump P-4 | Amount: USD 0.20. Also called reported value."], "Register.txt")
    changed = research.execute_research(first_plan, principal=OWNER)
    assert changed.statistics.provider_calls == 1
    assert changed.records[0].cells[0].candidates[0].raw == "USD 0.20"


def test_partial_saved_record_extracts_only_missing_field(library, provider, monkeypatch):
    line = "Item X | Amount: USD 0.10 | Date: 2026-12-08."
    library.data = {(1, 11): ([line], "Register.txt")}
    amount = RequestedField.model_validate(field("amount"))
    date = RequestedField.model_validate(field("date", "date", None))
    evidence = SourceEvidence(document_id=1, version_id=11, page_number=1, quote=line,
                              start_offset=0, end_offset=len(line))
    saved = ResearchRecord(
        record_id=record_identity(evidence, scalar=True),
        document_id=1, version_id=11, anchor=evidence,
        cells=(ResearchCell(field="amount", status="found", candidates=(SourcedValue(
            raw="USD 0.10", normalized=normalize_value("USD 0.10", amount), evidence=evidence,
        ),)), ResearchCell(field="date", status="not_examined")),
    )
    monkeypatch.setattr(FakeTools, "knowledge", lambda self, target, stamp, fields, grain:
                        verified_knowledge.KnowledgeMatch((saved,), False), raising=False)

    def extract(model, **kwargs):
        assert [item["name"] for item in kwargs["data"]["fields"]] == ["date"]
        anchor = quote(1, line)
        return response(model, [record(anchor, cell(1, "2026-12-08", anchor))])

    provider.respond = extract
    intent = understanding(
        primary_intent="fact_retrieval", requested_fields=[amount.model_dump(), date.model_dump()],
        aggregations=[], record_subject=None, completeness="targeted", record_grain="reported_per_version",
        output={"format": "table", "requested_limit": None},
    )
    p = plan(intent, targets=(SelectedVersion(document_id=1, version_id=11),),
             question="What are the reported amount and date?")
    result = research.execute_research(p, principal=OWNER)
    assert result.statistics.provider_calls == 1
    assert [item.status for item in result.records[0].cells] == ["found", "found"]
    assert [item.candidates[0].raw for item in result.records[0].cells] == ["USD 0.10", "2026-12-08"]


def test_unverified_observation_never_reaches_storage():
    field_metadata = RequestedField.model_validate(field("amount"))
    target = ResearchTarget(document_id=1, version_id=11, name="Synthetic.txt")
    stamp = SourceStamp(expected_pages=1, persisted_pages=1, signature=17)
    evidence = SourceEvidence(document_id=1, version_id=11, page_number=1,
                              quote="Amount: USD 0.10", start_offset=0, end_offset=16)
    proposal = ResearchRecord(record_id=record_identity(evidence, scalar=True), document_id=1,
                              version_id=11, anchor=evidence, cells=(ResearchCell(
                                  field="amount", status="found", candidates=(SourcedValue(
                                      raw="USD 0.10", normalized=normalize_value("USD 0.10", field_metadata),
                                      evidence=evidence,
                                  ),),
                              ),))

    class UnavailableSource:
        scope = type("Scope", (), {"owner_id": 7})()

        def stamps(self, targets):
            return {(1, 11): stamp}

        def quote(self, target, evidence):
            return None

        def session(self):
            raise AssertionError("Unverified data reached storage")

    assert verified_knowledge.publish_records(
        UnavailableSource(), target, stamp, (field_metadata,), (proposal,), grain="reported_per_version",
    ) == 0


def test_saved_records_with_equal_values_keep_distinct_anchors():
    field_metadata = RequestedField.model_validate(field("amount"))
    target = ResearchTarget(document_id=1, version_id=11, name="Synthetic.txt")
    stamp = SourceStamp(expected_pages=1, persisted_pages=1, signature=17)
    rows = []
    offset = 0
    for label in ("A", "B"):
        line = f"Item {label} | Amount: USD 0.10."
        evidence = SourceEvidence(document_id=1, version_id=11, page_number=1,
                                  quote=line, start_offset=offset, end_offset=offset + len(line))
        record = ResearchRecord(record_id=record_identity(evidence, scalar=False), document_id=1,
                                version_id=11, anchor=evidence, cells=(ResearchCell(
                                    field="amount", status="found", candidates=(SourcedValue(
                                        raw="USD 0.10", normalized=normalize_value("USD 0.10", field_metadata),
                                        evidence=evidence,
                                    ),),
                                ),))
        rows.append(VerifiedKnowledgeModel(
            key=label, owner_id=7, document_id=1, version_id=11,
            source_signature=stamp.signature, source_pages=stamp.expected_pages,
            source_rows=stamp.persisted_pages, record_id=record.record_id,
            field_key="amount", field_label="amount", field_metadata=field_metadata.model_dump(),
            observation={"grain": "records", "record": record.model_dump()},
            producer_revision=verified_knowledge.PRODUCER_REVISION,
            validation_revision=verified_knowledge.VALIDATION_REVISION,
            coverage_complete=False, unresolved_fields=[],
        ))
        offset += len(line) + 1

    class SyntheticTools:
        scope = SimpleNamespace(owner_id=7)

        def _filters(self):
            return ()

        @contextmanager
        def session(self):
            yield SimpleNamespace(scalars=lambda statement: SimpleNamespace(all=lambda: rows))

        def quote(self, target, evidence):
            return PageSlice(target, evidence.page_number, "extracted", offset,
                             evidence.start_offset, evidence.quote)

    saved = verified_knowledge.read_records(SyntheticTools(), target, stamp, (field_metadata,), grain="records")
    assert len(saved.records) == 2 and not saved.complete
    assert len({item.record_id for item in saved.records}) == 2
    assert {item.cells[0].candidates[0].raw for item in saved.records} == {"USD 0.10"}
