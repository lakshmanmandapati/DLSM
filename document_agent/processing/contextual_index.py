"""Deterministic projection of validated intelligence into PostgreSQL search fields."""

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

from sqlalchemy import func, literal_column
from sqlalchemy.sql.elements import ColumnElement

from document_agent.processing.document_profile import DocumentIntelligenceProfile


# A single multilingual configuration retains abbreviations and uses the same
# lexemes for mixed-language profiles and queries. Exact values live in JSONB.
TEXT_SEARCH_CONFIG = literal_column("'pg_catalog.simple'::regconfig")
_MAX_BUCKET_CHARACTERS = 6_000
_SENSITIVE_FACT_LABEL = re.compile(
    r"\b(?:password|passcode|secret|credential|api[ _-]?key|(?:access|bearer|session|refresh) token|"
    r"private key|social security|national id|taxpayer id|bank account|card number)\b", re.I,
)
_SECRET_VALUE = re.compile(
    r"\b(?:gsk_[\w-]{12,}|sk-[\w-]{12,}|gh[pousr]_[\w-]{12,}|AKIA[A-Z0-9]{16})\b"
    r"|\bbearer\s+[\w.~-]{8,}"
    r"|\b(?:password|passcode|secret|api[ _-]?key|access token)\s*[:=]\s*\S+",
    re.I,
)


def normalize_index_value(value: str) -> str:
    """Use the same normalization for indexed labels and exact lookup values."""
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _safe_text(value: str | None) -> str:
    return _SECRET_VALUE.sub(" ", value or "").strip()


def _labels(values: Iterable[str | None]) -> list[str]:
    return list(dict.fromkeys(
        normalized for value in values
        if (normalized := normalize_index_value(_safe_text(value)))
    ))


@dataclass(frozen=True)
class ContextualIndex:
    weighted_text: tuple[str, str, str, str]
    metadata: dict[str, list[str]]

    def vector(self) -> ColumnElement:
        """Build a parameterized, weighted PostgreSQL tsvector expression."""
        vectors = [
            func.setweight(func.to_tsvector(TEXT_SEARCH_CONFIG, text), literal_column(f"'{weight}'"))
            for weight, text in zip("ABCD", self.weighted_text, strict=True)
        ]
        return vectors[0].op("||")(vectors[1]).op("||")(vectors[2]).op("||")(vectors[3])


def build_contextual_index(profile: DocumentIntelligenceProfile) -> ContextualIndex:
    """Project useful profile fields, without raw evidence or operational metadata."""
    classifications = (profile.classification, *profile.classification_candidates)
    categories = [item.category for item in classifications]
    types = [item.document_type for item in classifications]
    entity_names = [entity.name for entity in profile.entities]
    facts = [
        fact for fact in profile.key_facts
        if not _SENSITIVE_FACT_LABEL.search(fact.label)
        and _safe_text(fact.value) == fact.value
    ]
    metadata = {
        "categories": _labels(categories),
        "types": _labels(types),
        "entities": _labels(entity_names),
        "topics": _labels(profile.topics),
        "available_information": _labels(profile.available_information),
        "exact_values": _labels(fact.value for fact in facts),
    }

    seen: set[str] = set()

    def bucket(values: Iterable[str | None]) -> str:
        items: list[str] = []
        remaining = _MAX_BUCKET_CHARACTERS
        for value in values:
            content = _safe_text(value)
            key = normalize_index_value(content)
            size = len(content) + bool(items)
            if key and key not in seen and size <= remaining:
                seen.add(key)
                items.append(content)
                remaining -= size
        return "\n".join(items)

    narrative = (
        line for field in (profile.purpose, profile.context, profile.summary)
        if field is not None for line in field.splitlines()
    )
    return ContextualIndex(
        weighted_text=(
            bucket((profile.title, *categories, *types, *profile.available_information)),
            bucket((*entity_names, *profile.topics, *(section.title for section in profile.sections))),
            bucket((*narrative, *profile.languages)),
            bucket(f"{fact.label} {fact.value}" for fact in facts),
        ),
        metadata=metadata,
    )
