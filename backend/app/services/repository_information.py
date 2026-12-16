"""Aggregate source-backed topic profiles within an authenticated repository scope."""

import uuid
from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Document, DocumentsRepository
from app.schemas import RepositoryInformation, RepositoryTopic, RepositoryTopicSource
from app.services.topics import INFORMATION_JOB_KEY, INFORMATION_PROFILE_KEY, INFORMATION_PROFILE_VERSION, label_key


async def get_repository_information(
    db: AsyncSession,
    org_id: uuid.UUID,
    repository_id: uuid.UUID,
    document_ids: Sequence[uuid.UUID] | None = None,
    *,
    offset: int = 0,
    limit: int = 20,
) -> RepositoryInformation:
    statement = (
        select(
            Document.id, Document.filename, Document.status, Document.file_type,
            Document.meta_data["page_count"].as_integer(),
            Document.meta_data[INFORMATION_PROFILE_KEY],
            Document.meta_data[INFORMATION_JOB_KEY]["state"].as_string(),
        )
        .join(DocumentsRepository, Document.documents_repository_id == DocumentsRepository.id)
        .where(Document.documents_repository_id == repository_id, DocumentsRepository.org_id == org_id)
        .order_by(Document.created_at.desc(), Document.id)
    )
    if document_ids:
        statement = statement.where(Document.id.in_(document_ids))

    information = RepositoryInformation()
    topics: dict[str, RepositoryTopic] = {}
    summaries: dict[str, dict[str, None]] = {}
    for document_id, filename, status, file_type, page_count, profile, state in await db.execute(statement):
        information.document_count += 1
        if status != "completed":
            continue
        information.ready_count += 1
        if state in {"queued", "running"}:
            information.active_count += 1
        if file_type == "pdf":
            information.total_pdf_pages += page_count or 0
        if not isinstance(profile, dict) or profile.get("version") != INFORMATION_PROFILE_VERSION:
            information.unprofiled_count += 1
            continue
        if profile.get("status") not in {"complete", "partial"}:
            information.unavailable_count += 1
            continue
        information.profiled_count += 1
        if profile["status"] == "partial":
            information.partial_count += 1
        information.pages_reviewed += profile.get("pages_reviewed") or 0
        information.blank_pdf_pages += profile.get("blank_pdf_pages") or 0
        information.unreadable_pdf_pages += profile.get("unreadable_pdf_pages") or 0
        seen: set[str] = set()
        for entry in profile["topics"]:
            key = label_key(entry["label"])
            sources = [
                RepositoryTopicSource(document_id=document_id, filename=filename, **source)
                for source in entry["sources"]
            ]
            if not sources:
                continue
            summaries.setdefault(key, {})[entry["summary"]] = None
            if key in topics:
                topic = topics[key]
                if key not in seen:
                    topic.document_count += 1
                existing = {source.chunk_id for source in topic.sources}
                topic.sources.extend(source for source in sources if source.chunk_id not in existing)
            else:
                topics[key] = RepositoryTopic(
                    **sources[0].model_dump(), label=entry["label"], summary=entry["summary"],
                    document_count=1, sources=sources,
                )
            seen.add(key)

    ordered = sorted(topics, key=lambda key: (-topics[key].document_count, key))
    information.total_topics = len(ordered)
    for key in ordered[offset:offset + limit]:
        topics[key].summary = " ".join(summaries[key])
        information.topics.append(topics[key])
    return information
