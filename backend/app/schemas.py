"""Request and response shapes for the API (Pydantic)."""
import datetime
import uuid
from pydantic import BaseModel, ConfigDict, Field, field_validator
from typing import Any, Dict, List, Literal, Optional

from app.core.config import settings
from app.services.topics import INFORMATION_JOB_KEY, INFORMATION_PROFILE_KEY


# ---- token ----
class Token(BaseModel):
    """What /auth/login and /auth/refresh return."""

    access_token: str
    refresh_token: str

    token_type: str = "bearer"


class TokenPayload(BaseModel):
    """The claims we expect to find INSIDE a decoded token."""

    sub: Optional[str] = None

    org_id: Optional[str] = None

    type: Optional[str] = None

    jti: Optional[str] = None

    iat: Optional[float] = None
    exp: Optional[float] = None


class TokenRefreshRequest(BaseModel):
    """Body for POST /auth/refresh -- exchange a refresh token for a new pair."""

    refresh_token: str


class LogoutRequest(BaseModel):
    """Body for POST /auth/logout."""

    refresh_token: Optional[str] = None


# ---- user ----
class UserCreate(BaseModel):
    """Body for POST /auth/signup."""

    username: str = Field(min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=10)
    confirm_password: str



class UserOut(BaseModel):
    """What the API returns about a user."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    username: str
    org_id: uuid.UUID
    is_active: bool
    created_at: datetime.datetime
    updated_at: datetime.datetime


class AuditLogOut(BaseModel):
    """One audit entry."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    action: str
    details: Dict[str, Any]
    ip_address: Optional[str] = None
    user_id: Optional[uuid.UUID] = None
    created_at: datetime.datetime


class AuditLogPage(BaseModel):
    """One page of audit entries, newest first."""

    items: List[AuditLogOut]
    total: int
    limit: int
    offset: int


# ---- organization ----
class OrganizationBase(BaseModel):
    """The company name."""

    name: str


class OrganizationCreate(OrganizationBase):
    """Body for creating an organization directly."""

    pass


class OrganizationUpdate(OrganizationBase):
    """Body for renaming an organization."""

    pass


class OrganizationOut(OrganizationBase):
    """An organization as returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    created_at: datetime.datetime
    updated_at: datetime.datetime


# ---- documents_repository ----
class DocumentsRepositoryBase(BaseModel):
    """The one field a human actually chooses."""

    name: str = Field(..., min_length=1, max_length=255)


class DocumentsRepositoryCreate(DocumentsRepositoryBase):
    """Body for POST /documents_repositories/."""

    pass


class DocumentsRepositoryUpdate(DocumentsRepositoryBase):
    """Body for PATCH /documents_repositories/{id} -- renaming a documents_repository."""

    pass


class DocumentsRepositoryOut(DocumentsRepositoryBase):
    """A documents_repository as returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID

    org_id: uuid.UUID

    created_at: datetime.datetime
    updated_at: datetime.datetime


class RepositoryTopicSource(BaseModel):
    document_id: uuid.UUID
    chunk_id: uuid.UUID
    filename: str
    page_number: int | None = None


class RepositoryTopic(RepositoryTopicSource):
    label: str
    summary: str
    document_count: int
    sources: List[RepositoryTopicSource] = Field(default_factory=list)


class RepositoryInformation(BaseModel):
    document_count: int = 0
    ready_count: int = 0
    profiled_count: int = 0
    partial_count: int = 0
    unavailable_count: int = 0
    unprofiled_count: int = 0
    pages_reviewed: int = 0
    total_pdf_pages: int = 0
    blank_pdf_pages: int = 0
    unreadable_pdf_pages: int = 0
    active_count: int = 0
    total_topics: int = 0
    topics: List[RepositoryTopic] = Field(default_factory=list)


class DocumentsRepositoryDetail(DocumentsRepositoryOut):
    """GET /documents_repositories/{id} -- one documents_repository, with a summary of what is in it."""

    document_count: int = 0
    ready_count: int = 0


class EmbeddingPoint(BaseModel):
    """One chunk in the 3D embedding map: where it sits and what it is."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    snippet: str
    x: float
    y: float
    z: float


class EmbeddingMap(BaseModel):
    """GET /documents_repositories/{id}/embedding-map -- a 3D PCA projection of the chunks."""

    points: list[EmbeddingPoint]
    total: int
    truncated: bool
    explained_variance: list[float]


# ---- document ----
class DocumentBase(BaseModel):
    """The descriptive fields shared by document responses."""

    filename: str

    file_type: str

    file_size: int

    status: str

    version: int

    meta_data: dict


class DocumentOut(DocumentBase):
    """A document as returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    @field_validator("meta_data", mode="before")
    @classmethod
    def public_metadata(cls, value):
        metadata = dict(value or {})
        profile = metadata.pop(INFORMATION_PROFILE_KEY, None) or {}
        job = metadata.get(INFORMATION_JOB_KEY) or {}
        metadata[INFORMATION_JOB_KEY] = {
            "state": job.get("state") or profile.get("status") or "unprofiled",
            "reviewed": job.get("reviewed", profile.get("chunks_reviewed", 0)),
            "available": settings.INFORMATION_PROFILING_ENABLED and settings.LLM_PROVIDER == "groq" and bool(settings.GROQ_API_KEY),
        }
        return metadata

    id: uuid.UUID
    documents_repository_id: uuid.UUID

    error_message: Optional[str] = None

    attempts: int = 0

    created_at: datetime.datetime
    updated_at: datetime.datetime


class DocumentUpdate(BaseModel):
    """Body for PATCH /documents/{id} -- rename a document."""

    filename: str = Field(..., min_length=1, max_length=255)


class ChunkContextOut(BaseModel):
    """One chunk of a document's text, for the citation viewer."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    chunk_index: int
    page_number: Optional[int] = None
    content: str


ChunkStrategy = Literal["layout_recursive", "topic", "fixed_size", "sentence", "markdown"]


class DocumentReindex(BaseModel):
    """Optional body for POST /documents/{id}/reindex -- new chunking options."""

    chunk_strategy: Optional[ChunkStrategy] = None
    chunk_size: Optional[int] = Field(None, ge=50, le=4000)
    chunk_overlap: Optional[int] = Field(None, ge=0, le=1000)


# ---- rag ----
class SearchRequest(BaseModel):
    """What the client sends to POST /api/v1/search."""

    query: str = Field(..., min_length=1, max_length=2000,
                       description="The question or phrase to search for.")

    documents_repository_id: Optional[uuid.UUID] = Field(
        None, description="Restrict the search to a single documents_repository."
    )
    document_id: Optional[uuid.UUID] = Field(
        None, description="Restrict the search to a single document."
    )

    document_ids: Optional[List[uuid.UUID]] = Field(
        None, max_length=50,
        description="Restrict the search to these documents.",
    )

    top_k: Optional[int] = Field(
        None, ge=1, le=50, description="How many results to return (1-50)."
    )
    min_score: Optional[float] = Field(
        None, ge=0.0, le=1.0,
        description="Discard results less similar than this (0-1)."
    )


class SearchResult(BaseModel):
    """One matching chunk, as returned to the client."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID

    filename: str
    page_number: Optional[int] = None
    chunk_index: int

    content: str

    score: float

    meta_data: Dict[str, Any] = {}

    match_type: Optional[str] = None

    rerank_score: Optional[float] = None


class SearchResponse(BaseModel):
    """The full reply from the search endpoint."""

    query: str
    results: List[SearchResult]

    count: int

    took_seconds: float


class ChatSessionCreate(BaseModel):
    """Body for POST /api/v1/chat/sessions -- start a new conversation."""

    documents_repository_id: uuid.UUID = Field(
        ..., description="Which documents_repository's documents this conversation covers."
    )
    title: Optional[str] = Field(
        None, max_length=255,
        description="Optional name. Defaults to the first question asked."
    )


class ChatSessionOut(BaseModel):
    """A conversation, as shown in the sidebar list."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str
    documents_repository_id: uuid.UUID
    user_id: uuid.UUID
    created_at: datetime.datetime
    updated_at: datetime.datetime


class ChatSessionUpdate(BaseModel):
    """Body for PATCH /api/v1/chat/sessions/{id} -- rename a conversation."""

    title: str = Field(..., min_length=1, max_length=255,
                       description="The new name shown in the history sidebar.")


class Citation(BaseModel):
    """A pointer back to the exact passage that supports one part of the answer."""

    number: int
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    page_number: Optional[int] = None
    score: float

    snippet: str


class ChatRequest(BaseModel):
    """Body for POST /api/v1/chat/sessions/{id}/messages -- ask a question."""

    message: str = Field(..., min_length=1, max_length=4000,
                         description="The user's question.")
    top_k: Optional[int] = Field(
        None, ge=1, le=20,
        description="How many document excerpts to give the AI as context."
    )

    mode: Literal["rag", "agent"] = Field(
        "rag", description='"rag" (fixed pipeline) or "agent" (tool-using agent).'
    )

    document_ids: Optional[List[uuid.UUID]] = Field(
        None, max_length=50,
        description="Answer only from these documents.",
    )


class AgentStep(BaseModel):
    """One tool call the agent made while answering, shown in the UI as a trace."""

    tool: str
    args: Dict[str, Any] = {}
    summary: str


class ChatMessageOut(BaseModel):
    """One message in a conversation, from either the user or the assistant."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    session_id: uuid.UUID

    role: str
    content: str

    tokens_used: Optional[int] = None
    latency: Optional[float] = None
    citations: List[Dict[str, Any]] = []

    mode: Optional[str] = None
    model: Optional[str] = None
    steps: List[Dict[str, Any]] = []

    confidence: Optional[Dict[str, Any]] = None

    created_at: datetime.datetime


class ChatResponse(BaseModel):
    """The complete result of asking a question."""

    session_id: uuid.UUID
    user_message: ChatMessageOut
    assistant_message: ChatMessageOut
    citations: List[Citation]

    model: str

    mode: str = "rag"

    steps: List[AgentStep] = []

    search_query: Optional[str] = None

    confidence: Optional[Dict[str, Any]] = None


class FeedbackCreate(BaseModel):
    """Body for the thumbs up / thumbs down button on an answer."""

    rating: int = Field(..., ge=-1, le=1,
                        description="1 for thumbs up, -1 for thumbs down.")
    comment: Optional[str] = Field(
        None, max_length=1000, description="Optional written feedback."
    )


class FeedbackBreakdown(BaseModel):
    """Up and down votes for one slice: a mode, or a model."""

    key: str
    up: int
    down: int


class FeedbackItem(BaseModel):
    """One rated answer, with the question that led to it."""

    message_id: uuid.UUID
    session_id: uuid.UUID
    rating: int
    comment: Optional[str] = None
    question: Optional[str] = None
    answer: str
    mode: Optional[str] = None
    model: Optional[str] = None
    created_at: datetime.datetime


class FeedbackSummary(BaseModel):
    """GET /api/v1/org/feedback -- how the organization rates its answers."""

    total: int
    up: int
    down: int
    satisfaction: Optional[float] = None
    by_mode: List[FeedbackBreakdown] = []
    by_model: List[FeedbackBreakdown] = []
    recent_negative: List[FeedbackItem] = []


# ---- collab ----
ShareKind = Literal["message", "session", "documents_repository"]


class ShareLinkCreate(BaseModel):
    """Make a public read-only link to an answer, a conversation or a documents_repository."""

    kind: ShareKind = Field(..., description="What to share: an answer, a conversation or a documents_repository.")
    target_id: uuid.UUID = Field(
        ..., description="The assistant message, chat session or documents_repository id."
    )
    expires_in_days: Optional[int] = Field(
        None, ge=1, le=365, description="Days until the link stops working; omit for never."
    )


class ShareLinkOut(BaseModel):
    """A link in the management list. The token itself is never shown again."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    kind: str
    target_id: Optional[uuid.UUID] = None
    token_prefix: str
    created_by: Optional[uuid.UUID] = None
    created_at: datetime.datetime
    expires_at: Optional[datetime.datetime] = None
    revoked_at: Optional[datetime.datetime] = None
    view_count: int = 0
    last_viewed_at: Optional[datetime.datetime] = None
    status: str = "active"


class ShareLinkCreated(ShareLinkOut):
    """The create response: the only time the token is ever returned."""

    token: str
    path: str


class PublicCitation(BaseModel):
    number: Optional[int] = None
    filename: Optional[str] = None
    page_number: Optional[int] = None
    score: Optional[float] = None
    snippet: Optional[str] = None


class PublicMessage(BaseModel):
    role: str
    content: str
    citations: List[PublicCitation] = []
    mode: Optional[str] = None
    confidence: Optional[Dict[str, Any]] = None
    created_at: Optional[datetime.datetime] = None


class PublicDocument(BaseModel):
    filename: str
    file_type: str
    page_count: Optional[int] = None
    word_count: Optional[int] = None
    created_at: Optional[datetime.datetime] = None


class PublicShare(BaseModel):
    """What GET /public/shares/{token} returns -- an allow-list of fields, built"""

    kind: str
    title: str
    created_at: Optional[datetime.datetime] = None
    expires_at: Optional[datetime.datetime] = None
    messages: List[PublicMessage] = []
    documents: List[PublicDocument] = []
