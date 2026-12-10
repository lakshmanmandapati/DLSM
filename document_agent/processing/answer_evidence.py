"""Validate source spans, field associations and filter membership for answers."""

import re
from dataclasses import dataclass

from document_agent.processing import llm_client
from document_agent.processing.answer_generation import (
    ASSOCIATION_COMPLETION_TOKENS, ASSOCIATION_PROMPT, AnswerProviderBudget, AssociationDecision, AssociationReview,
)
from document_agent.processing.contextual_index import normalize_index_value
from document_agent.processing.document_profile import SourceEvidence
from document_agent.processing.dynamic_extraction import record_identity
from document_agent.processing.research import ResearchSnapshot
from document_agent.processing.research_plan import ResearchPlan
from document_agent.processing.research_result import ResearchCell, ResearchRecord, ResearchResult, ResearchTarget, SourcedValue
from document_agent.processing.research_tools import PageSlice, ResearchTools, target_key
from document_agent.processing.source_evidence import contains_source_literal
from document_agent.processing.structured_operations import filter_record, normalize_value


MAX_ANSWER_SPANS = 4_096
MAX_ASSOCIATION_CHECKS = 32


@dataclass(frozen=True)
class ValidatedEvidence:
    records: tuple[ResearchRecord, ...]
    catalogue: tuple[ResearchTarget, ...]
    canonical: dict[SourceEvidence, PageSlice]
    membership_support: dict[tuple[int, int], tuple[SourceEvidence, ...]]
    semantic_errors: tuple[llm_client.LLMError, ...]
    rejected: int
    uncertain: int
    limited: bool


@dataclass(frozen=True)
class _Check:
    key: tuple
    quote: SourceEvidence
    field: str
    value: str
    anchor: SourceEvidence | None = None
    description: str | None = None
    needs_link: bool = False


def _contains_anchor(evidence: SourceEvidence, anchor: SourceEvidence) -> bool:
    return (
        (evidence.document_id, evidence.version_id, evidence.page_number)
        == (anchor.document_id, anchor.version_id, anchor.page_number)
        and anchor.start_offset <= evidence.start_offset
        and evidence.end_offset <= anchor.end_offset
    )


def _labeled_literal(
    field: str, value: SourcedValue, anchor: SourceEvidence, canonical: PageSlice,
) -> bool:
    """Use only unqualified labels and literals inside a single trusted record anchor."""
    evidence = value.evidence
    if not _contains_anchor(evidence, anchor) or "\n" in anchor.quote:
        return False
    pattern = re.compile(
        r"(?:^|[;|\n\t])[ \t]*" + re.escape(field)
        + r"[ \t]*[:=][ \t]*(?P<literal>" + re.escape(value.raw) + r")"
        + r"(?=[ \t]*(?:[;|\n\t]|[.!?](?=\s|$)|$))",
        re.IGNORECASE,
    )
    for match in pattern.finditer(anchor.quote):
        if not (
            evidence.start_offset <= anchor.start_offset + match.start("literal")
            and anchor.start_offset + match.end("literal") <= evidence.end_offset
        ):
            continue
        at_start = match.start() == 0 and not match[0].startswith((";", "|", "\n", "\t"))
        if at_start and canonical.before and not re.search(r"[;|\n\t]\s*$", canonical.before):
            continue
        if (
            match.end() == len(anchor.quote) and canonical.after
            and canonical.after.strip() and canonical.after.strip()[0] not in ";|.!?\n\t"
        ):
            continue
        return True
    return False


def _distinctive_link(link: str, anchor: SourceEvidence, evidence: SourceEvidence) -> bool:
    link = link.strip()
    if not (
        re.search(r"[A-Za-z]", link)
        and (re.search(r"\d", link) or len(link.split()) >= 2)
        and len(link) >= 3
    ):
        return False
    return (
        anchor.quote.count(link) == 1 and evidence.quote.count(link) == 1
        and contains_source_literal(anchor.quote, link) and contains_source_literal(evidence.quote, link)
    )


def _association_review(
    checks: list[_Check], budget: AnswerProviderBudget, can_check: bool,
    anchors: dict[tuple[int, int], set[SourceEvidence]],
    reviews: dict[object, AssociationDecision],
) -> tuple[set[tuple], int, bool, tuple[llm_client.LLMError, ...]]:
    pending = [check for check in dict.fromkeys(checks) if check not in reviews]
    selected: list[_Check] = []
    items: list[dict] = []
    quote_ids: dict[str, str] = {}
    quotes: dict[str, str] = {}
    errors = ()
    if can_check:
        for number, check in enumerate(pending[:MAX_ASSOCIATION_CHECKS], 1):
            for span in (check.quote, check.anchor):
                if span is not None and span.quote not in quote_ids:
                    reference = f"E{len(quote_ids) + 1}"
                    quote_ids[span.quote] = reference
                    quotes[reference] = span.quote
            item = {
                "reference": f"F{number}",
                "association": check.field,
                "description": check.description,
                "literal_or_verdict": check.value,
                "quote": quote_ids[check.quote.quote],
                "record_anchor": quote_ids[check.anchor.quote] if check.anchor is not None else None,
                "requires_explicit_record_link": check.needs_link,
            }
            if not budget.fits(AssociationReview, ASSOCIATION_PROMPT, {"quotes": quotes, "items": [*items, item]}):
                quotes = {ref: quotes[ref] for row in items for ref in (row["quote"], row["record_anchor"]) if ref}
                break
            items.append(item)
            selected.append(check)
    if items:
        try:
            review = budget.request(
                AssociationReview, ASSOCIATION_PROMPT, {"quotes": quotes, "items": items},
                name="answer_associations", completion_tokens=ASSOCIATION_COMPLETION_TOKENS,
            )
            decisions = {decision.reference: decision for decision in review.items}
            references = {item["reference"] for item in items}
            if len(decisions) != len(review.items) or not references.issuperset(decisions):
                raise llm_client.LLMSemanticError("Invalid association references.")
            for item, check in zip(items, selected, strict=True):
                if (decision := decisions.get(item["reference"])) is not None:
                    reviews[check] = decision
        except llm_client.LLMError as error:
            errors = (error,)
    supported = set()
    rejected = 0
    for check in checks:
        decision = reviews.get(check)
        if decision is None:
            continue
        if decision.verdict == "unsupported":
            rejected += 1
            continue
        if decision.verdict == "supported" and (
            not check.needs_link or (
                decision.shared_literal is not None and check.anchor is not None
                and _distinctive_link(decision.shared_literal, check.anchor, check.quote)
                and not any(
                    other != check.anchor and contains_source_literal(other.quote, decision.shared_literal.strip())
                    for other in anchors.get((check.anchor.document_id, check.anchor.version_id), ())
                )
            )
        ):
            supported.add(check.key)
    return supported, rejected, len(items) < len(pending), errors


def _collect_spans(
    records: tuple[ResearchRecord, ...], snapshot: ResearchSnapshot, result: ResearchResult, narrative: bool,
) -> list[SourceEvidence]:
    ordered = dict.fromkeys(evidence for _, _, evidence in snapshot.membership)
    # Prioritize current presentation rows while still checking the full calculation workset.
    for record in (*result.records, *records):
        ordered.setdefault(record.anchor)
        for cell in record.cells:
            for candidate in cell.candidates:
                ordered.setdefault(candidate.evidence)
    if narrative:
        for span in snapshot.evidence:
            ordered.setdefault(span)
    return list(ordered)


def validate_evidence(
    plan: ResearchPlan, result: ResearchResult, snapshot: ResearchSnapshot,
    tools: ResearchTools, budget: AnswerProviderBudget, *, narrative: bool,
) -> ValidatedEvidence:
    """Rebuild answerable records from canonical text, parser and association checks."""
    records = tuple(dict.fromkeys((*snapshot.records, *result.records)))
    requested = _collect_spans(records, snapshot, result, narrative)
    spans = requested[:MAX_ANSWER_SPANS]
    canonical: dict[SourceEvidence, PageSlice] = {}
    for offset in range(0, len(spans), 64):
        canonical.update(tools.quotes(snapshot.manifest, spans[offset:offset + 64]))
    rejected = len(spans) - len(canonical)

    descriptors = {normalize_index_value(item.name): item for item in plan.understanding.requested_fields}
    eligible: list[ResearchRecord] = []
    anchors: dict[tuple[int, int], set[SourceEvidence]] = {}
    viable: dict[tuple, SourcedValue] = {}
    already_supported: set[tuple] = set()
    pending: list[_Check] = []
    scalar = plan.understanding.record_grain == "reported_per_version"
    for record in records:
        version_key = (record.document_id, record.version_id)
        if (
            record.anchor not in canonical
            or (record.anchor.document_id, record.anchor.version_id) != version_key
            or record.record_id != record_identity(record.anchor, scalar=scalar)
        ):
            rejected += 1
            continue
        keys = [normalize_index_value(cell.field) for cell in record.cells]
        if len(set(keys)) != len(keys) or not descriptors.keys() >= set(keys):
            rejected += 1
            continue
        eligible.append(record)
        anchors.setdefault(version_key, set()).add(record.anchor)
        if record.identity != "anchored":
            continue
        for cell, key in zip(record.cells, keys, strict=True):
            descriptor = descriptors[key]
            for i, value in enumerate(cell.candidates):
                if (value.evidence.document_id, value.evidence.version_id) != version_key:
                    rejected += 1
                    continue
                window = canonical.get(value.evidence)
                if window is None:
                    continue
                if not contains_source_literal(
                    window.text, value.raw, before=window.before, after=window.after,
                ):
                    rejected += 1
                    continue
                normalized = normalize_value(value.raw, descriptor)
                if normalized is None or normalized != value.normalized:
                    if value.normalized is not None:
                        rejected += 1
                    continue
                item_key = (record.record_id, key, i)
                viable[item_key] = value
                if _labeled_literal(descriptor.name, value, record.anchor, canonical[record.anchor]):
                    already_supported.add(item_key)
                else:
                    pending.append(_Check(
                        item_key, value.evidence, descriptor.name, value.raw, record.anchor,
                        descriptor.description, "\n" in record.anchor.quote
                        or not _contains_anchor(value.evidence, record.anchor),
                    ))
    membership_checks: list[_Check] = []
    for i, verdict, evidence in snapshot.membership:
        if i < 1 or i > len(plan.understanding.document_requirements) or evidence not in canonical:
            continue
        membership_checks.append(_Check(
            ("membership", evidence.document_id, evidence.version_id, i, verdict, evidence),
            evidence, plan.understanding.document_requirements[i - 1], verdict,
        ))
    checks = membership_checks + pending
    # Do not restart providers for a batch already interrupted by its provider.
    can_check = not (
        result.status == "continuation_required" and result.presentation == "preview"
        and any(issue.code in {"provider_timeout", "provider_rate_limit", "provider_deferred",
                               "provider_cooldown", "provider_unavailable"}
                for issue in result.issues)
    )
    reviewed, semantic_rejected, limited, errors = _association_review(
        checks, budget, can_check, anchors, snapshot.association_reviews,
    )
    supported = already_supported | reviewed
    rejected += semantic_rejected
    uncertain = len(checks) - semantic_rejected - len(reviewed)

    verified_membership: dict[tuple[int, int], dict[int, set[str]]] = {}
    membership_support: dict[tuple[int, int], list[SourceEvidence]] = {}
    for check in membership_checks:
        if check.key in supported:
            _, doc, ver, condition, verdict, evidence = check.key
            verified_membership.setdefault((doc, ver), {}).setdefault(condition, set()).add(verdict)
            if verdict == "matches":
                membership_support.setdefault((doc, ver), []).append(evidence)

    def membership(key: tuple[int, int]) -> bool | None:
        verdicts = verified_membership.get(key, {})
        required = range(1, len(plan.understanding.document_requirements) + 1)
        if any(verdicts.get(index) == {"contradicts"} for index in required):
            return False
        return True if all(verdicts.get(index) == {"matches"} for index in required) else None

    validated: list[ResearchRecord] = []
    filter_results: dict[tuple[int, int], set[bool | None]] = {}
    for record in eligible:
        cells = []
        cells_by_key = {normalize_index_value(cell.field): cell for cell in record.cells}
        for key, descriptor in descriptors.items():
            cell = cells_by_key.get(key)
            if cell is None:
                cells.append(ResearchCell(field=descriptor.name, status="not_examined"))
                continue
            candidates = tuple(viable[(record.record_id, key, i)] for i in range(len(cell.candidates))
                               if (record.record_id, key, i) in supported)
            normalized = {candidate.normalized for candidate in candidates}
            if len(normalized) > 1 or cell.status == "conflicting" and candidates:
                status = "conflicting"
            elif candidates and cell.status == "found":
                status = "found"
                candidates = candidates[:1]
            elif cell.candidates or cell.status in {"found", "conflicting"}:
                status = "uncertain"
            else:
                status = cell.status
            if status != "found" and cell.status == "found" and record.identity != "anchored":
                uncertain += 1
            cells.append(ResearchCell(field=descriptor.name, status=status, candidates=candidates))

        checked = record.model_copy(update={"cells": tuple(cells)})
        key = (record.document_id, record.version_id)
        in_scope = membership(key)
        condition = filter_record(checked, plan.understanding, today=snapshot.started.date())
        if record.identity != "anchored":
            condition = None
        filter_results.setdefault(key, set()).add(condition)
        if in_scope is False or condition is False:
            inclusion = "excluded"
        elif record.inclusion == "included" and in_scope is True and condition is True:
            inclusion = "included"
        else:
            inclusion = "unknown"
        validated.append(checked.model_copy(update={"inclusion": inclusion}))

    catalogue = []
    has_filters = bool(plan.understanding.filters or plan.understanding.temporal_constraints)
    for target in snapshot.finished:
        key = target_key(target)
        in_scope = membership(key)
        conditions = filter_results.get(key, set())
        if plan.evidence == "authorized_version_identity":
            inclusion = target.inclusion
        elif in_scope is False or has_filters and conditions == {False} and target.inclusion == "excluded":
            inclusion = "excluded"
        elif target.inclusion == "included" and in_scope is True and (not has_filters or True in conditions):
            inclusion = "included"
        else:
            inclusion = "unknown"
        catalogue.append(target.model_copy(update={"inclusion": inclusion}))
    return ValidatedEvidence(
        tuple(validated), tuple(catalogue), canonical,
        {key: tuple(dict.fromkeys(items)) for key, items in membership_support.items()},
        errors, rejected, uncertain, limited or len(requested) > MAX_ANSWER_SPANS,
    )
