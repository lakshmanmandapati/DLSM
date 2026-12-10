"""Publish and reuse independently checked source observations.

These rows are positive facts. They never assert exhaustive record coverage.
"""

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from document_agent.db.db_models import DocumentModel, VerifiedKnowledgeModel, VersionModel
from document_agent.processing.contextual_index import normalize_index_value
from document_agent.processing.query_understanding import RequestedField
from document_agent.processing.research_result import ResearchCell, ResearchRecord
from document_agent.processing.research_tools import ResearchTools, ResearchTarget, SourceStamp
from document_agent.processing.source_evidence import standalone_literal
from document_agent.processing.structured_operations import normalize_value


PRODUCER_REVISION = "research-extraction/1"
VALIDATION_REVISION = 1


@dataclass(frozen=True)
class KnowledgeMatch:
    records: tuple[ResearchRecord, ...]
    complete: bool


def field_key(label: str) -> str:
    return normalize_index_value(label)


def equivalent_field(saved: RequestedField, requested: RequestedField) -> bool:
    """Only explicit metadata identity can broaden a label match."""
    if saved.value_type != requested.value_type or saved.unit != requested.unit:
        return False
    if field_key(saved.name) == field_key(requested.name):
        return True
    description = field_key(saved.description)
    return description == field_key(requested.description) and source_declares_alias(
        description, saved, requested,
    )


def source_declares_alias(quote: str, saved: RequestedField, requested: RequestedField) -> bool:
    """Require a canonical source statement for a nonidentical field label."""
    if field_key(saved.name) == field_key(requested.name):
        return True
    content = field_key(quote)
    labels = (field_key(saved.name), field_key(requested.name))
    marker = r"\b(?:aka|alias|also called)\b"
    return any(re.search(
        r"(?<!\w)" + re.escape(first) + r"(?!\w).{0,60}" + marker
        + r".{0,40}(?<!\w)" + re.escape(second) + r"(?!\w)", content,
    ) for first, second in (labels, labels[::-1]))


def _same_source(stamp: SourceStamp, row: VerifiedKnowledgeModel) -> bool:
    return (stamp.signature, stamp.expected_pages, stamp.persisted_pages) == (
        row.source_signature, row.source_pages, row.source_rows,
    )


def _valid_record(record: ResearchRecord, field: RequestedField, tools: ResearchTools,
                  target: ResearchTarget) -> bool:
    if record.identity != "anchored" or len(record.cells) != 1:
        return False
    cell = record.cells[0]
    if cell.status != "found" or len(cell.candidates) != 1 or field_key(cell.field) != field_key(field.name):
        return False
    value = cell.candidates[0]
    if normalize_value(value.raw, field) != value.normalized:
        return False
    if (record.document_id, record.version_id) != (target.document_id, target.version_id):
        return False
    if record.anchor.page_number != value.evidence.page_number:
        return False
    if abs(record.anchor.start_offset - value.evidence.start_offset) > 800:
        return False
    for evidence in (record.anchor, value.evidence):
        window = tools.quote(target, evidence)
        if window is None:
            return False
        if evidence is value.evidence and not any(standalone_literal(
            window.before + window.text + window.after,
            len(window.before) + match.start(), len(window.before) + match.end(),
        ) for match in re.finditer(re.escape(value.raw), window.text)):
            return False
    return True


def publish_records(tools: ResearchTools, target: ResearchTarget, stamp: SourceStamp,
                    fields: Sequence[RequestedField], records: Sequence[ResearchRecord],
                    *, grain: str, coverage_complete: bool = False,
                    unresolved_fields: Sequence[str] = ()) -> int:
    """Idempotently publish valid cells after a fresh source and scope check."""
    if target.version_id is None or tools.stamps((target,)).get((target.document_id, target.version_id)) != stamp:
        return 0
    accepted = []
    for record in records:
        for cell in record.cells:
            field = next((item for item in fields if item.name == cell.field), None)
            if field is None:
                continue
            observation = record.model_copy(update={"cells": (cell,)})
            if not _valid_record(observation, field, tools, target):
                continue
            candidate = cell.candidates[0]
            key = hashlib.sha256(json.dumps([
                tools.scope.owner_id, target.document_id, target.version_id,
                stamp.signature, stamp.expected_pages, stamp.persisted_pages,
                record.record_id, field_key(field.name),
                candidate.raw, candidate.evidence.model_dump(),
            ], sort_keys=True).encode()).hexdigest()
            accepted.append(dict(
                key=key, owner_id=tools.scope.owner_id, document_id=target.document_id,
                version_id=target.version_id, source_signature=stamp.signature,
                source_pages=stamp.expected_pages, source_rows=stamp.persisted_pages,
                record_id=record.record_id, field_key=field_key(field.name), field_label=field.name,
                field_metadata=field.model_dump(), observation={"grain": grain, "record": observation.model_dump()},
                producer_revision=PRODUCER_REVISION, validation_revision=VALIDATION_REVISION,
                coverage_complete=coverage_complete, unresolved_fields=list(unresolved_fields),
            ))
    if not accepted or tools.stamps((target,)).get((target.document_id, target.version_id)) != stamp:
        return 0
    with tools.session() as session:
        authorized = session.scalar(select(VersionModel.id).join(
            DocumentModel, DocumentModel.id == VersionModel.document_id,
        ).where(*tools._filters(), DocumentModel.id == target.document_id,
                VersionModel.id == target.version_id).with_for_update(of=VersionModel))
        if authorized is None:
            return 0
        for values in accepted:
            session.execute(insert(VerifiedKnowledgeModel).values(**values).on_conflict_do_update(
                index_elements=[VerifiedKnowledgeModel.key],
                set_={"coverage_complete": VerifiedKnowledgeModel.coverage_complete | coverage_complete,
                      "unresolved_fields": [] if coverage_complete else VerifiedKnowledgeModel.unresolved_fields},
            ))
        if tools.stamps((target,)).get((target.document_id, target.version_id)) != stamp:
            session.rollback()
            return 0
        session.commit()
    return len(accepted)


def read_records(tools: ResearchTools, target: ResearchTarget, stamp: SourceStamp,
                 fields: Sequence[RequestedField], *, grain: str) -> KnowledgeMatch:
    """Return only unambiguous, still-canonical observations for requested fields."""
    if target.version_id is None:
        return KnowledgeMatch((), False)
    with tools.session() as session:
        rows = session.scalars(select(VerifiedKnowledgeModel).join(
            VersionModel, VersionModel.id == VerifiedKnowledgeModel.version_id,
        ).join(DocumentModel, DocumentModel.id == VersionModel.document_id).where(
            *tools._filters(), VerifiedKnowledgeModel.owner_id == tools.scope.owner_id,
            VerifiedKnowledgeModel.document_id == target.document_id,
            VerifiedKnowledgeModel.version_id == target.version_id,
            VerifiedKnowledgeModel.validation_revision == VALIDATION_REVISION,
            VerifiedKnowledgeModel.producer_revision == PRODUCER_REVISION,
        ).limit(513)).all()
    if len(rows) > 512:
        return KnowledgeMatch((), False)
    by_record: dict[str, dict[str, ResearchCell]] = {}
    anchors = {}
    complete: dict[str, bool] = {}
    conflicts: set[tuple[str, str]] = set()
    association_conflicts: set[str] = set()
    for row in rows:
        if (not _same_source(stamp, row) or not isinstance(row.observation, dict)
                or row.observation.get("grain") != grain or not isinstance(row.field_metadata, dict)):
            continue
        try:
            saved = RequestedField.model_validate(row.field_metadata)
            # JSONB arrays arrive as Python lists; JSON-mode validation preserves
            # the serialized tuple fields while still enforcing strict model types.
            record = ResearchRecord.model_validate_json(json.dumps(row.observation["record"]))
        except (ValidationError, KeyError, TypeError):
            continue
        if row.field_key != field_key(saved.name) or row.field_label != saved.name or row.record_id != record.record_id:
            continue
        matches = [field for field in fields if equivalent_field(saved, field)]
        if len(matches) != 1 or not source_declares_alias(record.anchor.quote, saved, matches[0]):
            continue
        if not _valid_record(record, saved, tools, target):
            continue
        requested = matches[0]
        cell = record.cells[0]
        if normalize_value(cell.candidates[0].raw, requested) != cell.candidates[0].normalized:
            continue
        cell = cell.model_copy(update={"field": requested.name})
        cells = by_record.setdefault(record.record_id, {})
        if record.record_id in anchors and anchors[record.record_id] != record.anchor:
            association_conflicts.add(record.record_id)
        prior = cells.get(requested.name)
        if prior is not None and prior != cell:
            conflicts.add((record.record_id, requested.name))
        else:
            cells[requested.name] = cell
            anchors[record.record_id] = record.anchor
            complete[record.record_id] = complete.get(record.record_id, True) and row.coverage_complete
    result = []
    for identity, cells in by_record.items():
        if identity in association_conflicts or any((identity, field.name) in conflicts for field in fields):
            continue
        if cells:
            result.append(ResearchRecord(
                record_id=identity, document_id=target.document_id, version_id=target.version_id,
                anchor=anchors[identity], cells=tuple(cells.get(
                    field.name, ResearchCell(field=field.name, status="not_examined"),
                ) for field in fields),
            ))
    fully_sourced = len(result) == 1 and all(cell.status == "found" for cell in result[0].cells)
    return KnowledgeMatch(tuple(result), fully_sourced and complete.get(result[0].record_id, False)) if result else KnowledgeMatch((), False)
