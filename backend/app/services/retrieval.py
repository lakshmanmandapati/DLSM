"""This is the "R" in RAG -- RETRIEVAL."""
import asyncio
import logging
import re
import uuid
from typing import Any, Dict, List, Optional, Sequence

from sqlalchemy import and_, case, func, literal, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.models import Chunk, ChunkEmbedding
from app.models import Document
from app.models import DocumentsRepository
from app.services import reranker
from app.services.embedding import EmbeddingService

logger = logging.getLogger(__name__)


class RetrievalService:
    """Semantic search over the stored document chunks."""

    @staticmethod
    async def find_exact_phrase(
        db: AsyncSession,
        phrase: str,
        org_id: uuid.UUID,
        documents_repository_id: uuid.UUID,
        document_ids: Optional[Sequence[uuid.UUID]] = None,
    ) -> Dict[str, Any]:
        """Scan all extracted chunk text in scope for a case-insensitive phrase.

        Unlike semantic search, this reports absence only after scanning every
        completed document in scope. Processing and failed documents are
        reported separately so callers cannot claim repository-wide absence.
        Whitespace is normalized, and matches crossing chunk boundaries count.
        """
        normalized_phrase = " ".join(phrase.split()).casefold()
        statement = (
            select(Document, Chunk)
            .outerjoin(Chunk, Chunk.document_id == Document.id)
            .where(Document.documents_repository_id == documents_repository_id)
            .where(Document.id.in_(list(document_ids)) if document_ids else True)
            .join(DocumentsRepository, Document.documents_repository_id == DocumentsRepository.id)
            .where(DocumentsRepository.org_id == org_id)
            .order_by(Document.id, Chunk.chunk_index)
        )
        rows = (await db.execute(statement)).all()

        documents: Dict[Any, Dict[str, Any]] = {}
        for document, chunk in rows:
            entry = documents.setdefault(document.id, {"document": document, "chunks": []})
            if chunk is not None and document.status == "completed":
                entry["chunks"].append(chunk)

        hits: List[Dict[str, Any]] = []
        indexes_complete = True
        for entry in documents.values():
            document = entry["document"]
            if document.status != "completed":
                continue
            chunks = entry["chunks"]
            indices = [chunk.chunk_index for chunk in chunks]
            if indices and indices != list(range(indices[0], indices[-1] + 1)):
                indexes_complete = False
            if indices and indices[0] != 0:
                indexes_complete = False

            segments: List[List[Any]] = []
            for chunk in chunks:
                if not segments or chunk.chunk_index != segments[-1][-1].chunk_index + 1:
                    segments.append([])
                segments[-1].append(chunk)
            for segment in segments:
                parts = [" ".join((chunk.content or "").split()).casefold() for chunk in segment]
                text = " ".join(parts)
                starts = []
                cursor = 0
                for part in parts:
                    starts.append(cursor)
                    cursor += len(part) + 1
                offset = text.find(normalized_phrase)
                matched_indices = set()
                while offset >= 0:
                    end = offset + len(normalized_phrase)
                    for index, start in enumerate(starts):
                        part_end = start + len(parts[index])
                        if start < end and part_end > offset:
                            matched_indices.add(index)
                    offset = text.find(normalized_phrase, offset + 1)
                for index in sorted(matched_indices):
                    hits.append(_as_match(segment[index], document, 1.0))

        complete = indexes_complete and all(
            entry["document"].status == "completed" for entry in documents.values()
        )
        return {
            "complete": complete,
            "indexes_complete": indexes_complete,
            "document_count": len(documents),
            "scanned_document_count": sum(
                entry["document"].status == "completed" for entry in documents.values()
            ),
            "hits": hits,
        }

    @staticmethod
    async def search(
        db: AsyncSession,
        query: str,
        org_id: uuid.UUID,
        documents_repository_id: Optional[uuid.UUID] = None,
        document_id: Optional[uuid.UUID] = None,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
        document_ids: Optional[Sequence[uuid.UUID]] = None,
        hybrid: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """Find the chunks most relevant to `query`."""
        top_k = top_k if top_k is not None else settings.RETRIEVAL_TOP_K
        min_score = min_score if min_score is not None else settings.RETRIEVAL_MIN_SCORE
        hybrid = settings.RETRIEVAL_HYBRID if hybrid is None else hybrid

        widen = hybrid or settings.RERANKER != "off"
        candidates = max(top_k, settings.RETRIEVAL_CANDIDATES) if widen else top_k

        try:
            query_vector = await asyncio.to_thread(EmbeddingService.get_embedding, query)
        except Exception as exc:
            if not hybrid:
                raise
            logger.warning("Query embedding unavailable; using keyword search", extra={"error_type": type(exc).__name__})
            query_vector = []
        if not query_vector and not hybrid:
            return []
        embedding_match = and_(
            ChunkEmbedding.chunk_id == Chunk.id,
            ChunkEmbedding.model_name == EmbeddingService.current_model_name(),
        )
        distance = ChunkEmbedding.embedding.cosine_distance(query_vector) if query_vector else literal(None)

        def scoped(statement):
            """The joins and filters EVERY query here shares -- written once, so"""
            statement = (
                statement.join(Document, Chunk.document_id == Document.id)
                .join(DocumentsRepository, Document.documents_repository_id == DocumentsRepository.id)
                .where(DocumentsRepository.org_id == org_id)
                .where(Document.status == "completed")
            )
            if documents_repository_id is not None:
                statement = statement.where(Document.documents_repository_id == documents_repository_id)
            if document_id is not None:
                statement = statement.where(Document.id == document_id)
            if document_ids:
                statement = statement.where(Document.id.in_(list(document_ids)))
            return statement

        rows: Dict[Any, Dict[str, Any]] = {}
        vector_ranking: List[Any] = []
        if query_vector:
            vector_statement = (
                scoped(select(Chunk, Document, distance.label("distance")).select_from(Chunk))
                .join(ChunkEmbedding, embedding_match)
                .order_by(distance)
                .limit(candidates)
            )
            for chunk, document, raw_distance in (await db.execute(vector_statement)).all():
                similarity = 1.0 - float(raw_distance)
                if similarity < min_score:
                    continue
                rows[chunk.id] = _as_match(chunk, document, similarity)
                vector_ranking.append(chunk.id)

        keyword_ranking: List[Any] = []
        if hybrid:
            tsquery = func.websearch_to_tsquery(FTS_CONFIG, _keyword_query(query))
            rank = func.ts_rank_cd(fts_document(), tsquery)
            statement = scoped(select(Chunk, Document, distance.label("distance")).select_from(Chunk))
            if query_vector:
                statement = statement.outerjoin(ChunkEmbedding, embedding_match)
            keyword_statement = (
                statement
                .where(fts_document().op("@@")(tsquery))
                .order_by(rank.desc())
                .limit(candidates)
            )
            keyword_rows = (await db.execute(keyword_statement)).all()
            for chunk, document, raw_distance in keyword_rows:
                keyword_ranking.append(chunk.id)
                rows.setdefault(chunk.id, _as_match(
                    chunk, document, 1.0 - float(raw_distance) if raw_distance is not None else 0.0
                ))

        fused = reciprocal_rank_fusion(
            [vector_ranking, keyword_ranking], k=settings.RETRIEVAL_RRF_K
        )
        in_vector, in_keyword = set(vector_ranking), set(keyword_ranking)
        ordered = sorted(
            fused,
            key=lambda chunk_id: (fused[chunk_id], rows[chunk_id]["score"]),
            reverse=True,
        )
        matches: List[Dict[str, Any]] = []
        for chunk_id in ordered:
            match = rows[chunk_id]
            match["match_type"] = match_type(chunk_id in in_vector, chunk_id in in_keyword)
            matches.append(match)

        if settings.RERANKER != "off" and len(matches) > 1:
            matches = await asyncio.to_thread(reranker.rerank, query, matches)

        return matches[:top_k]

    @staticmethod
    async def list_documents(
        db: AsyncSession,
        org_id: uuid.UUID,
        documents_repository_id: uuid.UUID,
        document_ids: Optional[Sequence[uuid.UUID]],
        limit: int,
    ) -> list[Document]:
        """List the repository files visible to the current question."""
        statement = (
            select(Document)
            .join(DocumentsRepository, Document.documents_repository_id == DocumentsRepository.id)
            .where(DocumentsRepository.org_id == org_id)
            .where(Document.documents_repository_id == documents_repository_id)
            .order_by(Document.created_at.desc())
            .limit(limit)
        )
        if document_ids:
            statement = statement.where(Document.id.in_(document_ids))
        return list((await db.execute(statement)).scalars().all())

    @staticmethod
    async def read_document_section(
        db: AsyncSession,
        org_id: uuid.UUID,
        documents_repository_id: uuid.UUID,
        document_id: uuid.UUID,
        document_ids: Optional[Sequence[uuid.UUID]],
        start_chunk: int,
        count: int,
    ) -> tuple[Optional[Document], list[Dict[str, Any]]]:
        """Read neighboring active passages with the same scope as search."""
        statement = (
            select(Document)
            .join(DocumentsRepository, Document.documents_repository_id == DocumentsRepository.id)
            .where(Document.id == document_id)
            .where(DocumentsRepository.org_id == org_id)
            .where(Document.documents_repository_id == documents_repository_id)
        )
        if document_ids:
            statement = statement.where(Document.id.in_(document_ids))
        document = (await db.execute(statement)).scalar_one_or_none()
        if document is None or document.status != "completed":
            return document, []

        chunks = await db.execute(
            select(Chunk)
            .where(Chunk.document_id == document_id)
            .where(Chunk.chunk_index >= start_chunk)
            .order_by(Chunk.chunk_index)
            .limit(count)
        )
        return document, [_as_match(chunk, document, 0.0) for chunk in chunks.scalars().all()]

    @staticmethod
    async def build_history(
        db: AsyncSession, session_id: uuid.UUID, limit: int = 6
    ) -> List[Dict[str, str]]:
        """Load the recent back-and-forth of a chat session, for follow-up questions."""
        from app.models import ChatMessage

        statement = (
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id)
            .order_by(
                ChatMessage.created_at.desc(),
                case((ChatMessage.role == "assistant", 0), else_=1),
            )
            .limit(limit)
        )
        result = await db.execute(statement)
        rows = result.scalars().all()

        rows = list(reversed(rows))

        return [{"role": row.role, "content": row.content} for row in rows]


FTS_CONFIG = "english"
_ACK_NUMBER_LOOKUP = re.compile(
    r"(?:please\s+)?(?:(?:let me know|show me|tell me|give me|list|find)\s+)?"
    r"(?:(?:all|the|every)\s+)*ack(?:nowledg(?:e)?ment)?\.?\s*(?:nos?\.?|numbers?)\s*[?!]?",
    re.IGNORECASE,
)


def _keyword_query(query: str) -> str:
    """Match both abbreviated and spelled-out invoice acknowledgment labels."""
    if _ACK_NUMBER_LOOKUP.fullmatch(query.strip()):
        return (
            '"Ack No" OR "AckNo" OR "Acknowledgement No" '
            'OR "Acknowledgement Number" OR "Acknowledgment Number"'
        )
    return query


def fts_document():
    """The tsvector expression for a chunk's text."""
    return func.to_tsvector(FTS_CONFIG, Chunk.content)


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Any]], k: int = 60
) -> Dict[Any, float]:
    """Merge several ranked lists into one score per item."""
    scores: Dict[Any, float] = {}
    for ranking in rankings:
        for position, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + position)
    return scores


def match_type(in_vector: bool, in_keyword: bool) -> str:
    """Which search found a result: "both", "vector" or "keyword"."""
    if in_vector and in_keyword:
        return "both"
    return "vector" if in_vector else "keyword"


def _as_match(chunk: Chunk, document: Document, similarity: float) -> Dict[str, Any]:
    """One result row, as the plain dictionary every caller expects."""
    return {
        "chunk_id": chunk.id,
        "document_id": document.id,
        "filename": document.filename,
        "page_number": chunk.page_number,
        "chunk_index": chunk.chunk_index,
        "content": chunk.content,
        "score": round(similarity, 4),
        "meta_data": chunk.meta_data,
    }
