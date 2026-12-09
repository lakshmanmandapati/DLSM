"""Owner-scoped retrieval over canonical page text and contextual profiles."""

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Literal

from pydantic import Field, StringConstraints
from sqlalchemy import and_, case, func, literal, or_, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, aliased

from document_agent.documents.catalogue import CatalogueError
from document_agent.db.database import session_context
from document_agent.db.db_models import (
    DocumentModel,
    DocumentIntelligenceModel,
    ExtractedPageModel,
    VersionModel,
)
from document_agent.db.intelligence_repository import current_publication
from document_agent.db.postgres_catalogue import owned_document_filters
from document_agent.processing.contextual_index import TEXT_SEARCH_CONFIG, normalize_index_value
from document_agent.processing.document_profile import PositiveInt, ProfileModel


MAX_SEARCH_RESULTS = 10
MAX_PASSAGE_LENGTH = 500
MAX_SEARCH_TERMS = 12
MAX_CONTEXTUAL_QUERY_LENGTH = 500
FileType = Literal["PDF", "TXT", "MD", "CSV"]
_TOKEN_PATTERN = re.compile(r"[^\W_]{2,}", flags=re.UNICODE)
_STOP_WORDS = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "may",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "please",
        "should",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "this",
        "those",
        "to",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)


class CatalogueRestrictions(ProfileModel):
    collection_id: Annotated[int, Field(ge=1, le=2_147_483_647)] | None = None
    file_types: Annotated[tuple[FileType, ...], Field(max_length=4)] = ()
    exclude_archived: bool = False


@dataclass(frozen=True)
class RetrievedPassage:
    document_id: int
    document_name: str
    version_id: int
    page_number: int
    passage: str
    match_score: int


def _search_terms(question: str) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for term in _TOKEN_PATTERN.findall(question.casefold()):
        if term in _STOP_WORDS or term in seen:
            continue
        seen.add(term)
        terms.append(term)
        if len(terms) == MAX_SEARCH_TERMS:
            break
    return terms


def _like_pattern(term: str) -> str:
    escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _matching_passage(text: str, terms: list[str]) -> str:
    stripped_text = text.strip()
    if len(stripped_text) <= MAX_PASSAGE_LENGTH:
        return stripped_text

    folded_text = stripped_text.casefold()
    positions = [
        position
        for term in terms
        if (position := folded_text.find(term)) >= 0
    ]
    match_position = min(positions, default=0)
    start = max(
        0,
        min(
            match_position - MAX_PASSAGE_LENGTH // 3,
            len(stripped_text) - MAX_PASSAGE_LENGTH,
        ),
    )
    prefix = "..." if start else ""
    end = min(len(stripped_text), start + MAX_PASSAGE_LENGTH - len(prefix))
    suffix = "..." if end < len(stripped_text) else ""
    if suffix:
        end = start + MAX_PASSAGE_LENGTH - len(prefix) - len(suffix)
    return f"{prefix}{stripped_text[start:end].strip()}{suffix}"


def search_extracted_pages(
    question: str,
    *,
    owner_id: int,
    session: Session,
    restrictions: CatalogueRestrictions | None = None,
    include_passage: bool = True,
) -> list[RetrievedPassage]:
    """Return bounded, ranked keyword matches from each owned document's latest version."""
    terms = _search_terms(question)
    if not terms:
        return []
    scope_filters = (
        owned_document_filters(owner_id, **restrictions.model_dump())
        if restrictions is not None else [DocumentModel.owner_id == owner_id]
    )

    keyword_matches = [
        ExtractedPageModel.extracted_text.ilike(
            _like_pattern(term),
            escape="\\",
        )
        for term in terms
    ]
    match_score = sum(
        (case((match, 1), else_=0) for match in keyword_matches),
        start=literal(0),
    )
    latest_versions = (
        select(
            VersionModel.document_id.label("document_id"),
            func.max(VersionModel.version_number).label("version_number"),
        )
        .group_by(VersionModel.document_id)
        .subquery()
    )
    columns = (
        DocumentModel.id.label("document_id"),
        DocumentModel.name.label("document_name"),
        VersionModel.id.label("version_id"),
        ExtractedPageModel.page_number,
        match_score.label("match_score"),
    )
    if include_passage:
        columns += (ExtractedPageModel.extracted_text,)
    statement = (
        select(*columns)
        .select_from(ExtractedPageModel)
        .join(VersionModel, VersionModel.id == ExtractedPageModel.version_id)
        .join(DocumentModel, DocumentModel.id == VersionModel.document_id)
        .join(
            latest_versions,
            and_(
                latest_versions.c.document_id == VersionModel.document_id,
                latest_versions.c.version_number == VersionModel.version_number,
            ),
        )
        .where(
            *scope_filters,
            ExtractedPageModel.status.in_(("extracted", "ocr_extracted")),
            ExtractedPageModel.extracted_text.is_not(None),
            or_(*keyword_matches),
        )
        .order_by(
            match_score.desc(),
            DocumentModel.id,
            ExtractedPageModel.page_number,
        )
        .limit(MAX_SEARCH_RESULTS)
    )

    try:
        with session_context(session) as active_session:
            rows = active_session.execute(statement).mappings().all()
    except SQLAlchemyError as error:
        raise CatalogueError("Could not search extracted document text.") from error

    return [
        RetrievedPassage(
            document_id=row["document_id"],
            document_name=row["document_name"],
            version_id=row["version_id"],
            page_number=row["page_number"],
            passage=_matching_passage(row["extracted_text"], terms) if include_passage else "",
            match_score=row["match_score"],
        )
        for row in rows
    ]


ContextLabel = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160, pattern=r"^[^\x00]*$")
]
SearchQuery = Annotated[
    str, StringConstraints(
        strip_whitespace=True, min_length=1, max_length=MAX_CONTEXTUAL_QUERY_LENGTH,
        pattern=r"^[^\x00]*$",
    )
]
SearchScope = Annotated[tuple[PositiveInt, ...], Field(max_length=200)]


class ContextualSearch(CatalogueRestrictions):
    """Contextual discovery criteria. Exact values preserve identifier punctuation."""

    query: SearchQuery | None = None
    category: ContextLabel | None = None
    document_type: ContextLabel | None = None
    entity: ContextLabel | None = None
    topic: ContextLabel | None = None
    available_information: ContextLabel | None = None
    exact_value: ContextLabel | None = None
    document_ids: SearchScope = ()
    version_ids: SearchScope = ()
    limit: Annotated[int, Field(ge=1, le=100)] = 20
    offset: Annotated[int, Field(ge=0, le=1_000)] = 0


@dataclass(frozen=True)
class ContextualMatch:
    """A discovery result for a published, current profile of a specific version."""

    document_id: int
    document_name: str
    version_id: int
    title: str | None
    category: str | None
    document_type: str | None
    classification_status: str
    status: Literal["completed"]
    coverage_status: str
    freshness: Literal["current"]
    published_at: datetime
    source_fingerprint: str
    score: float


def search_contextual_documents(
    criteria: ContextualSearch, *, owner_id: int, session: Session | None = None,
) -> list[ContextualMatch]:
    """Rank contextual matches. Use explicit version IDs to include older versions."""
    intelligence = DocumentIntelligenceModel
    profile = intelligence.profile
    score = literal(0.0)
    filters = owned_document_filters(
        owner_id, collection_id=criteria.collection_id, file_types=criteria.file_types,
        exclude_archived=criteria.exclude_archived,
    )
    filters.extend((intelligence.status == "completed", current_publication()))
    if criteria.query:
        terms = func.websearch_to_tsquery(TEXT_SEARCH_CONFIG, criteria.query)
        filters.append(intelligence.search_vector.bool_op("@@")(terms))
        # Normalize the score to [0, 1) after applying the indexed A–D weights.
        score = func.ts_rank(intelligence.search_vector, terms, 32)
    metadata = {
        key: [normalize_index_value(value)]
        for key, value in (
            ("categories", criteria.category),
            ("types", criteria.document_type),
            ("entities", criteria.entity),
            ("topics", criteria.topic),
            ("available_information", criteria.available_information),
            ("exact_values", criteria.exact_value),
        )
        if value is not None
    }
    if metadata:
        filters.append(intelligence.search_metadata.contains(metadata))
    if criteria.document_ids:
        filters.append(DocumentModel.id.in_(criteria.document_ids))
    if criteria.version_ids:
        filters.append(VersionModel.id.in_(criteria.version_ids))
    else:
        newer = aliased(VersionModel)
        filters.append(~select(newer.id).where(
            newer.document_id == VersionModel.document_id,
            newer.version_number > VersionModel.version_number,
        ).correlate(VersionModel).exists())
    statement = (
        select(
            DocumentModel.id.label("document_id"), DocumentModel.name.label("document_name"),
            VersionModel.id.label("version_id"), profile["title"].astext.label("title"),
            profile["classification"]["category"].astext.label("category"),
            profile["classification"]["document_type"].astext.label("document_type"),
            profile["classification"]["status"].astext.label("classification_status"),
            intelligence.coverage_status, intelligence.completed_at.label("published_at"),
            intelligence.source_fingerprint, score.label("score"),
        )
        .select_from(intelligence)
        .join(VersionModel, VersionModel.id == intelligence.version_id)
        .join(DocumentModel, DocumentModel.id == VersionModel.document_id)
        .where(*filters)
        .order_by(score.desc(), DocumentModel.id, VersionModel.id)
        .limit(criteria.limit)
        .offset(criteria.offset)
    )
    try:
        with session_context(session) as active_session:
            rows = active_session.execute(statement).mappings().all()
    except SQLAlchemyError:
        raise CatalogueError("Could not search document intelligence.") from None
    return [ContextualMatch(**row, status="completed", freshness="current") for row in rows]
