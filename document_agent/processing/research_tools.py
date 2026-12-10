"""Short, owner-scoped SQL reads for manifest and canonical source access."""

import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

from sqlalchemy import Integer, and_, case, column, func, literal_column, select, tuple_, values
from sqlalchemy.orm import Session

from document_agent.db.database import session_scope
from document_agent.db.db_models import DocumentModel, ExtractedPageModel, VersionModel
from document_agent.db.intelligence_repository import IntelligenceState, get_version_intelligence
from document_agent.db.postgres_catalogue import owned_document_filters
from document_agent.processing.document_profile import DocumentProfileRequest, SourceEvidence
from document_agent.processing.research_activity import check_research_cancelled
from document_agent.processing.research_plan import AuthorizedScope, ResearchPlan, SelectedVersion
from document_agent.processing.research_result import ResearchTarget
from document_agent.processing.retrieval import (
    ContextualMatch, ContextualSearch, RetrievedPassage, search_contextual_documents, search_extracted_pages,
)


MAX_MANIFEST_PAGE = 20
MAX_PAGE_CHARS = 2_400
_MAX_WINDOWS = 3


class ResearchDeadline(TimeoutError):
    """The execution batch can no longer begin database work."""


@dataclass(frozen=True)
class ManifestSeal:
    document_ceiling: int
    version_ceiling: int
    documents: int
    entries: int
    versions: int
    signature: int


@dataclass(frozen=True)
class SourceStamp:
    expected_pages: int
    persisted_pages: int
    signature: int


@dataclass(frozen=True)
class PageSlice:
    target: ResearchTarget
    page: int
    status: str
    length: int
    start: int
    text: str
    before: str = ""
    after: str = ""


def target_key(target: SelectedVersion) -> tuple[int, int]:
    return target.document_id, target.version_id or 0


class ResearchTools:
    """Bind every read to the reauthorized owner and immutable plan restrictions."""

    def __init__(self, scope: AuthorizedScope, deadline: float) -> None:
        self.scope = scope
        self.deadline = deadline

    @contextmanager
    def session(self) -> Iterator[Session]:
        check_research_cancelled()
        remaining = int((self.deadline - time.monotonic()) * 1000)
        if remaining <= 0:
            raise ResearchDeadline
        with session_scope() as session:
            session.execute(select(func.set_config("statement_timeout", str(remaining), True)))
            yield session

    def _filters(self):
        return owned_document_filters(self.scope.owner_id, **self.scope.restrictions.model_dump())

    def _check_explicit(self, selected: Sequence[SelectedVersion]) -> None:
        if self.scope.kind == "selected" and not {target_key(item) for item in selected}.issubset(
            target_key(item) for item in self.scope.targets
        ):
            raise ValueError("Research selection exceeds its authorized version scope.")

    def _manifest(
        self, ceilings: tuple[int, int], selected: Sequence[SelectedVersion] | None,
    ):
        documents, versions = ceilings
        if self.scope.kind == "selected" and selected is None:
            selected = self.scope.targets
        if selected is not None:
            self._check_explicit(selected)
        candidates = select(
            DocumentModel.id.label("document_id"),
            func.coalesce(VersionModel.id, 0).label("version_id"),
            DocumentModel.name.label("name"),
        ).select_from(DocumentModel)
        if selected is not None:
            keys = tuple(target_key(item) for item in selected)
            candidates = candidates.outerjoin(VersionModel, and_(
                VersionModel.document_id == DocumentModel.id,
                tuple_(VersionModel.document_id, VersionModel.id).in_(keys),
            )).where(tuple_(DocumentModel.id, func.coalesce(VersionModel.id, 0)).in_(keys))
        else:
            latest = (
                select(VersionModel.id)
                .where(VersionModel.document_id == DocumentModel.id, VersionModel.id <= versions)
                .order_by(VersionModel.version_number.desc(), VersionModel.id.desc())
                .limit(1).correlate(DocumentModel).scalar_subquery()
            )
            candidates = candidates.outerjoin(VersionModel, VersionModel.id == latest)
        return candidates.where(*self._filters(), DocumentModel.id <= documents).subquery()

    def ceilings(self) -> tuple[int, int]:
        """Fence new document and version IDs for an unpinned library scan."""
        with self.session() as session:
            row = session.execute(
                select(func.coalesce(func.max(DocumentModel.id), 0),
                       func.coalesce(func.max(VersionModel.id), 0))
                .select_from(DocumentModel)
                .outerjoin(VersionModel, VersionModel.document_id == DocumentModel.id)
                .where(*self._filters())
            ).one()
        return int(row[0]), int(row[1])

    def seal(
        self, ceilings: tuple[int, int], selected: Sequence[SelectedVersion] | None,
    ) -> ManifestSeal:
        """Check membership drift without materializing the whole catalogue in Python."""
        rows = self._manifest(ceilings, selected).c
        signature = func.hashtextextended(
            func.concat_ws("|", rows.document_id, rows.version_id, rows.name), 0,
        )
        with self.session() as session:
            count, entries, versions, checksum = session.execute(
                select(func.count(func.distinct(rows.document_id)),
                       func.count(), func.count(func.nullif(rows.version_id, 0)),
                       func.coalesce(func.sum(signature), 0))
            ).one()
        return ManifestSeal(*ceilings, count, entries, versions, int(checksum))

    def manifest_page(
        self, seal: ManifestSeal, selected: Sequence[SelectedVersion] | None,
        *, after: tuple[int, int] = (0, 0), limit: int = MAX_MANIFEST_PAGE,
    ) -> tuple[ResearchTarget, ...]:
        if not 1 <= limit <= MAX_MANIFEST_PAGE:
            raise ValueError("Manifest page size is out of bounds.")
        rows = self._manifest((seal.document_ceiling, seal.version_ceiling), selected).c
        with self.session() as session:
            result = session.execute(
                select(rows.document_id, rows.version_id, rows.name)
                .where(tuple_(rows.document_id, rows.version_id) > tuple_(*after))
                .order_by(rows.document_id, rows.version_id).limit(limit)
            ).all()
        return tuple(ResearchTarget(document_id=d, version_id=v or None, name=n) for d, v, n in result)

    def resolve_names(
        self, references: Sequence[str], ceilings: tuple[int, int],
        selected: Sequence[SelectedVersion] | None,
    ) -> tuple[SelectedVersion, ...] | None:
        """Resolve case-insensitive exact names or stems. Do not guess among duplicates."""
        rows = self._manifest(ceilings, selected).c
        matches: list[SelectedVersion] = []
        with self.session() as session:
            for reference in references:
                if time.monotonic() >= self.deadline:
                    raise ResearchDeadline
                name = reference.lower()
                full_name = func.lower(func.btrim(rows.name))
                stem = func.regexp_replace(full_name, r"\.[^.]+$", "")
                result = session.execute(
                    select(rows.document_id, rows.version_id)
                    .where((full_name == name) | (stem == name))
                    .order_by(rows.document_id, rows.version_id)
                    .limit(65)
                ).all()
                if not result or len(result) == 65 or len({row[0] for row in result}) != 1:
                    return None
                matches.extend(SelectedVersion(document_id=d, version_id=v or None) for d, v in result)
        return tuple(dict.fromkeys(matches))

    def stamps(self, targets: Sequence[SelectedVersion]) -> dict[tuple[int, int], SourceStamp]:
        """Recheck authorized canonical page-row revisions without reading their text."""
        if not targets:
            return {}
        self._check_explicit(targets)
        keys = tuple(target_key(target) for target in targets if target.version_id is not None)
        if not keys:
            return {}
        # PostgreSQL xmin changes when a canonical page row is replaced. Include identity
        # and page number so deletion, insertion, and reordering alter the stamp.
        checksum = func.hashtextextended(func.concat_ws(
            ":", ExtractedPageModel.id, ExtractedPageModel.page_number,
            literal_column("extracted_pages.xmin::text"),
        ), 0)
        with self.session() as session:
            rows = session.execute(select(
                DocumentModel.id, VersionModel.id,
                func.greatest(func.coalesce(VersionModel.page_count, 0),
                              func.coalesce(func.max(ExtractedPageModel.page_number), 0)),
                func.count(ExtractedPageModel.id),
                func.coalesce(func.sum(case((ExtractedPageModel.id.is_not(None), checksum))), 0),
            ).select_from(VersionModel)
              .join(DocumentModel, DocumentModel.id == VersionModel.document_id)
              .outerjoin(ExtractedPageModel, ExtractedPageModel.version_id == VersionModel.id)
              .where(*self._filters(), tuple_(DocumentModel.id, VersionModel.id).in_(keys))
              .group_by(DocumentModel.id, VersionModel.id, VersionModel.page_count)).all()
        return {(doc, version): SourceStamp(total, rows, int(digest))
                for doc, version, total, rows, digest in rows}

    def pages(
        self, target: ResearchTarget, *, page: int, offset: int, characters: int,
        limit: int = _MAX_WINDOWS, page_numbers: tuple[int, ...] = (), overlap: int = 0,
    ) -> tuple[PageSlice, ...]:
        """Read at most three bounded canonical slices with their true page offsets."""
        self._check_explicit((target,))
        if (
            target.version_id is None or page < 1 or offset < 0
            or not 1 <= characters <= MAX_PAGE_CHARS or not 1 <= limit <= _MAX_WINDOWS
            or not 0 <= overlap <= 180
        ):
            raise ValueError("Invalid canonical page window.")
        text = ExtractedPageModel.extracted_text
        cursor = case((ExtractedPageModel.page_number == page, offset), else_=0)
        start = func.greatest(cursor - overlap, 0)
        end = cursor + characters
        query = (
            select(
                ExtractedPageModel.page_number, ExtractedPageModel.status,
                func.coalesce(func.length(text), 0), start,
                func.substr(text, start + 1, end - start),
                func.substr(text, func.greatest(start - 2, 0) + 1, func.least(start, 2)),
                func.substr(text, end + 1, 2),
            )
            .select_from(ExtractedPageModel)
            .join(VersionModel, VersionModel.id == ExtractedPageModel.version_id)
            .join(DocumentModel, DocumentModel.id == VersionModel.document_id)
            .where(*self._filters(), DocumentModel.id == target.document_id,
                   VersionModel.id == target.version_id, ExtractedPageModel.page_number >= page)
            .order_by(ExtractedPageModel.page_number).limit(limit)
        )
        if page_numbers:
            query = query.where(ExtractedPageModel.page_number.in_(page_numbers))
        with self.session() as session:
            rows = session.execute(query).all()
        return tuple(PageSlice(target, number, status, length, first, value or "", before or "", after or "")
                     for number, status, length, first, value, before, after in rows)

    def quote(self, target: ResearchTarget, evidence: SourceEvidence) -> PageSlice | None:
        if (evidence.document_id, evidence.version_id) != target_key(target):
            return None
        rows = self.pages(target, page=evidence.page_number, offset=evidence.start_offset,
                          characters=len(evidence.quote), page_numbers=(evidence.page_number,), limit=1)
        if rows and rows[0].status != "unreadable" and rows[0].text == evidence.quote:
            return rows[0]
        return None

    def quotes(
        self, targets: Sequence[ResearchTarget], evidence: Sequence[SourceEvidence],
    ) -> dict[SourceEvidence, PageSlice]:
        """Reconstruct a bounded batch of canonical spans with literal boundaries."""
        if len(evidence) > 64:
            raise ValueError("Too many evidence spans in one read.")
        self._check_explicit(targets)
        by_key = {target_key(target): target for target in targets}
        if not evidence:
            return {}
        requested = values(
            column("index", Integer), column("document_id", Integer),
            column("version_id", Integer), column("page", Integer),
            column("start", Integer), column("length", Integer),
            name="requested_spans",
        ).data([
            (i, span.document_id, span.version_id, span.page_number, span.start_offset, len(span.quote))
            for i, span in enumerate(evidence)
            if (span.document_id, span.version_id) in by_key
        ])
        if not any((span.document_id, span.version_id) in by_key for span in evidence):
            return {}
        text = ExtractedPageModel.extracted_text
        start, length = requested.c.start, requested.c.length
        query = select(
            requested.c.index, ExtractedPageModel.status, func.length(text),
            func.substr(text, start + 1, length),
            func.substr(text, func.greatest(start - 2, 0) + 1, func.least(start, 2)),
            func.substr(text, start + length + 1, 2),
        ).select_from(requested).join(
            DocumentModel, DocumentModel.id == requested.c.document_id,
        ).join(
            VersionModel, and_(VersionModel.document_id == DocumentModel.id,
                               VersionModel.id == requested.c.version_id),
        ).join(
            ExtractedPageModel, and_(ExtractedPageModel.version_id == VersionModel.id,
                                    ExtractedPageModel.page_number == requested.c.page),
        ).where(*self._filters(), ExtractedPageModel.status.in_(("extracted", "ocr_extracted")))
        with self.session() as session:
            rows = session.execute(query).all()
        accepted = {}
        for i, status, size, quote, before, after in rows:
            span = evidence[i]
            if quote == span.quote:
                accepted[span] = PageSlice(
                    by_key[(span.document_id, span.version_id)], span.page_number, status,
                    size, span.start_offset, quote, before or "", after or "",
                )
        return accepted

    def profile(self, target: ResearchTarget) -> IntelligenceState | None:
        self._check_explicit((target,))
        if target.version_id is None:
            return None
        with self.session() as session:
            # The catalogue restriction is evaluated in the same statement as the
            # profile read, including for a profile that became stale or was removed.
            return get_version_intelligence(DocumentProfileRequest(
                owner_id=self.scope.owner_id, document_id=target.document_id, version_id=target.version_id,
            ), session=session, **self.scope.restrictions.model_dump())

    def knowledge(self, target: ResearchTarget, stamp: SourceStamp, fields, *, grain: str):
        from document_agent.processing.verified_knowledge import read_records

        self._check_explicit((target,))
        return read_records(self, target, stamp, fields, grain=grain)

    def publish_knowledge(self, target: ResearchTarget, stamp: SourceStamp, fields, records, *,
                          grain: str, coverage_complete: bool = False,
                          unresolved_fields: tuple[str, ...] = ()) -> int:
        from document_agent.processing.verified_knowledge import publish_records

        self._check_explicit((target,))
        return publish_records(self, target, stamp, fields, records, grain=grain,
                               coverage_complete=coverage_complete, unresolved_fields=unresolved_fields)

    def discover(self, plan: ResearchPlan) -> list[ContextualMatch]:
        if self.scope.kind == "selected" or plan.scope != self.scope:
            raise ValueError("Ranked discovery requires its authorized catalogue scope.")
        if plan.contextual_search is None:
            return []
        with self.session() as session:
            return search_contextual_documents(plan.contextual_search, owner_id=self.scope.owner_id, session=session)

    def prioritize(self, terms: tuple[str, ...]) -> list[ContextualMatch]:
        """Advisory ranking for a bounded library manifest page."""
        if self.scope.kind == "selected":
            raise ValueError("Contextual prioritization requires a library scope.")
        phrases = tuple(term.replace('"', " ")[:100].strip() for term in terms[:4])
        query = " OR ".join(f'"{term}"' for term in phrases if term)
        if not query:
            return []
        criteria = ContextualSearch(
            query=query, limit=MAX_MANIFEST_PAGE, **self.scope.restrictions.model_dump(),
        )
        with self.session() as session:
            return search_contextual_documents(criteria, owner_id=self.scope.owner_id, session=session)

    def search(self, terms: str) -> list[RetrievedPassage]:
        if self.scope.kind == "selected":
            raise ValueError("Ranked search cannot replace an exact selection.")
        with self.session() as session:
            return search_extracted_pages(
                terms, owner_id=self.scope.owner_id, session=session, restrictions=self.scope.restrictions,
                include_passage=False,
            )
