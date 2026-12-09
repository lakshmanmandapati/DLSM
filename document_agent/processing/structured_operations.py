"""Deterministic normalization, filtering and calculations over sourced records."""

import calendar
import re
import unicodedata
from collections.abc import Sequence
from datetime import date, datetime, time, timedelta
from decimal import Decimal, InvalidOperation, localcontext

from document_agent.processing.contextual_index import normalize_index_value
from document_agent.processing.query_understanding import QueryUnderstanding, RequestedField
from document_agent.processing.research_plan import SelectedVersion
from document_agent.processing.research_result import (
    Completeness, NormalizedValue, ResearchOperationResult, ResearchRecord, ResearchTarget,
)


_NUMBER = re.compile(
    r"(?:(?P<prefix>[A-Z]{3}|[$€£¥₹])\s*)?(?P<num>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"(?:\s*(?P<suffix>[%\w°µμ/²³·-]{1,24}))?"
)
_CURRENCIES = {"USD", "CAD", "AUD", "NZD", "EUR", "GBP", "INR", "JPY", "CNY", "CHF", "SEK", "NOK"}
_AMBIGUOUS_CURRENCY = {"$", "£", "¥"}
_NUMERIC = {"integer", "decimal", "duration"}
_PRECISION = 96


def _unit(value: str | None) -> str | None:
    if not value:
        return None
    return {"€": "EUR", "₹": "INR"}.get(value, value.upper() if value.upper() in _CURRENCIES else value)


def normalize_value(
    raw: str, field: RequestedField, *, filter_literal: bool = False,
) -> NormalizedValue | None:
    """Normalize explicit formats only. Unrecognized or ambiguous values stay unresolved."""
    if not raw.strip():
        return None
    value = unicodedata.normalize("NFKC", raw).strip().replace("−", "-")
    kind = field.value_type
    if kind in {"text", "identifier", "unknown"}:
        return NormalizedValue(kind="identifier" if kind == "identifier" else "text", value=raw.strip())
    if kind == "boolean":
        boolean = {"true": True, "false": False, "yes": True, "no": False}.get(value.casefold())
        return None if boolean is None else NormalizedValue(kind=kind, value=boolean)
    try:
        if kind == "date":
            parsed = None
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                parsed = date.fromisoformat(value)
            else:
                for pattern in ("%d %B %Y", "%B %d, %Y", "%d %b %Y", "%b %d, %Y"):
                    try:
                        parsed = datetime.strptime(value, pattern).date()
                        break
                    except ValueError:
                        continue
            return None if parsed is None else NormalizedValue(kind=kind, value=parsed.isoformat())
        if kind == "datetime":
            if not re.match(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}", value):
                return None
            return NormalizedValue(kind=kind, value=datetime.fromisoformat(value).isoformat())
        if kind == "time":
            if re.fullmatch(r"\d{2}:\d{2}(?::\d{2})?", value):
                return NormalizedValue(kind=kind, value=time.fromisoformat(value).isoformat())
            if re.fullmatch(r"\d{1,2}:\d{2} ?[AP]M", value, re.IGNORECASE):
                parsed_time = datetime.strptime(value.upper().replace(" ", ""), "%I:%M%p").time()
                return NormalizedValue(kind=kind, value=parsed_time.isoformat())
            return None
        match = _NUMBER.fullmatch(value)
        if match is None:
            return None
        prefix, number, suffix = (match[key] for key in ("prefix", "num", "suffix"))
        if len(number) > 70 or (prefix and prefix.isalpha() and prefix not in _CURRENCIES):
            return None
        if prefix and suffix and _unit(prefix) != _unit(suffix):
            return None
        unit = _unit(prefix or suffix)
        expected = _unit(field.unit)
        if filter_literal and unit is None:
            unit = expected
        if (expected is not None and unit != expected) or unit in _AMBIGUOUS_CURRENCY:
            return None
        numeric = Decimal(number.replace(",", ""))
        if kind == "integer" and numeric != numeric.to_integral_value():
            return None
        return NormalizedValue(kind=kind, value=format(numeric, "f"), unit=unit)
    except (ValueError, InvalidOperation):
        return None


def _value(record: ResearchRecord, field: str) -> NormalizedValue | None:
    key = normalize_index_value(field)
    for cell in record.cells:
        if normalize_index_value(cell.field) == key and cell.status == "found" and len(cell.candidates) == 1:
            return cell.candidates[0].normalized
    return None


def _key(value: NormalizedValue):
    if value.kind in _NUMERIC:
        return Decimal(str(value.value))
    if value.kind == "date":
        return date.fromisoformat(str(value.value))
    if value.kind == "datetime":
        return datetime.fromisoformat(str(value.value))
    if value.kind == "time":
        return time.fromisoformat(str(value.value))
    if value.kind == "text":
        return normalize_index_value(str(value.value))
    return value.value


def _domain(value: NormalizedValue) -> tuple[str, str, bool]:
    kind = "number" if value.kind in {"integer", "decimal"} else value.kind
    return kind, value.unit or "", value.kind == "datetime" and _key(value).tzinfo is not None


def _temporal_interval(expression: str, today: date) -> tuple[date | None, date | None] | None:
    text = expression.casefold().strip()
    if text in {"last year", "this year"}:
        year = today.year - int(text == "last year")
        return date(year, 1, 1), date(year, 12, 31)
    if text in {"last month", "this month", "last quarter", "this quarter"}:
        size = 3 if "quarter" in text else 1
        base = (today.month - 1) // size * size
        index = today.year * 12 + base - (size if text.startswith("last") else 0)
        y, m = divmod(index, 12)
        end_y, end_m = divmod(index + size - 1, 12)
        return date(y, m + 1, 1), date(end_y, end_m + 1, calendar.monthrange(end_y, end_m + 1)[1])
    year = re.fullmatch(r"(?:in |during )?(\d{4})", text)
    if year and int(year[1]) > 0:
        return date(int(year[1]), 1, 1), date(int(year[1]), 12, 31)
    explicit = re.fullmatch(r"(?:(since|before|after|on) )?(\d{4}-\d{2}-\d{2})", text)
    if explicit:
        try:
            boundary = date.fromisoformat(explicit[2])
            if explicit[1] == "before":
                return None, boundary - timedelta(days=1)
            if explicit[1] in {"since", "after"}:
                return boundary + timedelta(days=explicit[1] == "after"), None
            return boundary, boundary
        except (ValueError, OverflowError):
            return None
    return None


def filter_record(
    record: ResearchRecord, understanding: QueryUnderstanding, *, today: date,
) -> bool | None:
    """Three-valued filters. An unknown condition never becomes false or zero."""
    fields = {normalize_index_value(field.name): field for field in understanding.requested_fields}
    decisions: list[bool | None] = []
    for spec in understanding.filters:
        left = _value(record, spec.field)
        right = tuple(normalize_value(raw, fields[normalize_index_value(spec.field)], filter_literal=True)
                      for raw in spec.values)
        if left is None or any(item is None or _domain(item) != _domain(left) for item in right):
            decisions.append(None)
            continue
        a = _key(left)
        b = tuple(_key(item) for item in right if item is not None)
        match spec.operator:
            case "eq":
                decisions.append(a == b[0])
            case "ne":
                decisions.append(a != b[0])
            case "lt":
                decisions.append(a < b[0])
            case "lte":
                decisions.append(a <= b[0])
            case "gt":
                decisions.append(a > b[0])
            case "gte":
                decisions.append(a >= b[0])
            case "in":
                decisions.append(a in b)
            case "contains":
                decisions.append(str(b[0]) in str(a))
            case "between":
                decisions.append(b[0] <= a <= b[1] if b[0] <= b[1] else None)
    for constraint in understanding.temporal_constraints:
        candidates = [field.name for field in fields.values() if field.value_type in {"date", "datetime"}]
        field = constraint.field or (candidates[0] if len(candidates) == 1 else None)
        observed = _value(record, field) if field else None
        interval = _temporal_interval(constraint.expression, today)
        if observed is None or observed.kind not in {"date", "datetime"} or interval is None:
            decisions.append(None)
        else:
            date_value = _key(observed)
            if isinstance(date_value, datetime):
                date_value = date_value.date()
            lo, hi = interval
            decisions.append((lo is None or lo <= date_value) and (hi is None or date_value <= hi))
    return False if False in decisions else (None if None in decisions else True)


def _number(value: int | Decimal, unit: str | None = None) -> NormalizedValue:
    return NormalizedValue(kind="integer" if isinstance(value, int) else "decimal",
                           value=str(value) if isinstance(value, int) else format(value, "f"), unit=unit)


def _groups(records: Sequence[ResearchRecord], by: tuple[str, ...]):
    if not by:
        return [((), list(records))], 0
    groups: dict[tuple, tuple[tuple[NormalizedValue, ...], list[ResearchRecord]]] = {}
    missing = 0
    for record in records:
        values = tuple(_value(record, field) for field in by)
        if any(value is None for value in values):
            missing += 1
            continue
        keys = tuple((_domain(value), _key(value)) for value in values)
        groups.setdefault(keys, (values, []))[1].append(record)
    return list(groups.values()), missing


def _aggregate(function: str, values: Sequence[NormalizedValue], count: int) -> NormalizedValue | None:
    if function == "count":
        return _number(count)
    if function == "count_distinct":
        return _number(len({(_domain(value), _key(value)) for value in values}))
    if not values:
        return None
    if function == "min":
        return min(values, key=_key)
    if function == "max":
        return max(values, key=_key)
    if any(value.kind not in _NUMERIC for value in values):
        return None
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        total = sum((_key(value) for value in values), Decimal(0))
        return _number(total if function == "sum" else total / len(values), values[0].unit)


def sort_records(records: Sequence[ResearchRecord], understanding: QueryUnderstanding) -> list[ResearchRecord]:
    items = sorted(records, key=lambda row: (
        row.document_id, row.version_id, row.anchor.page_number, row.anchor.start_offset, row.record_id,
    ))
    for spec in reversed(understanding.sort_by):
        present = [item for item in items if _value(item, spec.field) is not None]
        missing = [item for item in items if _value(item, spec.field) is None]
        present.sort(key=lambda item: (_domain(_value(item, spec.field)), _key(_value(item, spec.field))),
                     reverse=spec.direction == "descending")
        items = present + missing
    return items


def catalogue_subject(understanding: QueryUnderstanding) -> str | None:
    if "document_discovery" not in understanding.intents:
        return None
    subject = normalize_index_value(understanding.record_subject or "document")
    if subject in {"version", "versions", "document version", "document versions"}:
        return "versions"
    if subject in {"document", "documents"} or not understanding.requested_fields:
        return "documents"
    return None


def execute_structured_operations(
    understanding: QueryUnderstanding,
    records: Sequence[ResearchRecord],
    catalogue: Sequence[ResearchTarget],
    *, completeness: Completeness, support_limit: int,
    reference_order: tuple[int, ...] = (),
) -> tuple[ResearchOperationResult, ...]:
    """Calculate over all admitted rows before any presentation limit is applied."""
    included = [record for record in records if record.inclusion == "included" and record.identity != "ambiguous"]
    excluded = sum(record.inclusion == "excluded" for record in records)
    unresolved = len(records) - len(included) - excluded
    groups, ungrouped = _groups(included, understanding.group_by)
    results: list[ResearchOperationResult] = []
    subject = catalogue_subject(understanding)
    for spec in understanding.aggregations:
        if subject and spec.function == "count" and spec.field is None and not understanding.group_by:
            groups_by_identity: dict[int, list[ResearchTarget]] = {}
            for target in catalogue:
                identity = target.version_id if subject == "versions" else target.document_id
                if identity is not None:
                    groups_by_identity.setdefault(identity, []).append(target)
            rows = []
            missing = excluded_count = 0
            for group_rows in groups_by_identity.values():
                match = next((target for target in group_rows if target.inclusion == "included"), None)
                if match is not None:
                    rows.append(match)
                elif all(target.inclusion == "excluded" for target in group_rows):
                    excluded_count += 1
                else:
                    missing += 1
            results.append(ResearchOperationResult(
                operation="count_records", label=spec.result_name, value=_number(len(rows)),
                support_count=len(rows), examined=len(groups_by_identity), included=len(rows),
                missing=missing, excluded=excluded_count,
                supporting_versions=tuple(SelectedVersion(
                    document_id=row.document_id, version_id=row.version_id,
                ) for row in rows[:support_limit]), completeness="partial" if missing else completeness,
            ))
            continue
        for group, members in groups or [((), [])]:
            pairs = [(record, _value(record, spec.field)) for record in members] if spec.field else []
            supporting = [record for record, value in pairs if value is not None] if spec.field else members
            values = [value for _, value in pairs if value is not None]
            missing = unresolved + ungrouped + len(members) - len(supporting)
            incompatible = len(values) if (
                spec.function not in {"count", "count_distinct"}
                and (len({_domain(value) for value in values}) > 1
                     or spec.function in {"sum", "average"} and any(value.kind not in _NUMERIC for value in values))
            ) else 0
            result = None if incompatible else _aggregate(spec.function, values, len(supporting))
            results.append(ResearchOperationResult(
                operation="count_records" if spec.function.startswith("count") else "aggregate_values",
                label=spec.result_name, field=spec.field, group=group, value=result,
                supporting_record_ids=tuple(record.record_id for record in supporting[:support_limit]),
                support_count=len(supporting), examined=len(records), included=len(supporting),
                excluded=excluded, missing=missing, incompatible=incompatible,
                completeness="partial" if missing or incompatible else completeness,
                reason="incompatible" if incompatible else ("missing" if result is None else None),
            ))

    comparison = understanding.comparison
    if comparison is not None:
        ranked = {document: i for i, document in enumerate(reference_order)}
        ordered = sorted(included, key=lambda row: (
            ranked.get(row.document_id, len(ranked)), row.document_id, row.version_id,
            row.anchor.page_number, row.anchor.start_offset,
        ))
        comparison_values = [(_value(record, comparison.field) if comparison.field else None)
                             for record in ordered]
        group_results = []
        if comparison.field and not any(value is not None for value in comparison_values):
            group_results = [result for result in results
                             if normalize_index_value(result.label) == normalize_index_value(comparison.field)]
            if group_results:
                comparison_values = [result.value for result in group_results]
        values = [value for value in comparison_values if value is not None]
        missing = unresolved + (len(comparison_values) - len(values) if comparison.field else 0)
        if group_results:
            missing = max(missing, *(result.missing for result in group_results))
        incompatible = len(values) if len({_domain(value) for value in values}) > 1 else 0
        value, reason = None, None
        if comparison.method != "side_by_side":
            if incompatible or comparison.method != "equality" and any(v.kind not in _NUMERIC for v in values):
                incompatible, reason = len(values), "incompatible"
            elif missing or len(values) < 2:
                reason = "missing"
            elif comparison.method == "equality":
                value = NormalizedValue(kind="boolean", value=len({_key(item) for item in values}) == 1)
            elif len(values) != 2:
                reason = "ambiguous"
            else:
                first, second = map(_key, values)
                with localcontext() as ctx:
                    ctx.prec = _PRECISION
                    if comparison.method == "difference":
                        value = _number(first - second, values[0].unit)
                    elif comparison.method == "ratio" and second:
                        value = _number(first / second)
                    elif comparison.method == "percent_change" and first:
                        value = _number((second - first) * 100 / abs(first), "%")
                    else:
                        reason = "undefined"
        supports = (tuple(dict.fromkeys(ref for result in group_results for ref in result.supporting_record_ids))
                    if group_results else tuple(item.record_id for item in ordered))
        results.append(ResearchOperationResult(
            operation="compare_records", label=comparison.method, field=comparison.field, value=value,
            examined=len(records), included=len(values) if comparison.field else len(ordered),
            supporting_record_ids=supports[:support_limit],
            support_count=sum(result.support_count for result in group_results) if group_results else len(supports),
            excluded=excluded,
            missing=missing, incompatible=incompatible,
            completeness="partial" if reason or missing or incompatible else completeness, reason=reason,
        ))
    for spec in reversed(understanding.sort_by):
        if any(normalize_index_value(item.label) == normalize_index_value(spec.field) for item in results):
            comparable = [item for item in results if item.value is not None
                          and normalize_index_value(item.label) == normalize_index_value(spec.field)]
            comparable.sort(key=lambda item: (_domain(item.value), _key(item.value)),
                            reverse=spec.direction == "descending")
            results = comparable + [item for item in results if item not in comparable]
    return tuple(results)
