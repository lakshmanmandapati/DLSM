"""FastAPI endpoints backed by the shared document importer and catalogue."""

import asyncio
from contextlib import asynccontextmanager, suppress
from datetime import datetime
import logging
from pathlib import Path
from typing import Annotated, Generator, Literal

from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from document_agent.api.research_routes import research_router
from document_agent.api.research_runs import ResearchCoordinator
from document_agent.auth import (
    AuthenticatedPrincipal,
    AuthenticationStoreError,
    LoginSession,
    UsernameUnavailableError,
    authenticate_token,
    login_user,
    normalize_username,
    register_user,
    revoke_session,
)
from document_agent.processing.answer_generation import (
    AnswerGenerationBudgetError,
    AnswerGenerationConfigurationError,
    AnswerGenerationProviderError,
    AnswerGenerationRateLimitError,
    AnswerGenerationTimeoutError,
    generate_grounded_answer,
)
from document_agent.documents.catalogue import (
    CatalogueError,
    DocumentRecord,
    get_extracted_pages as read_extracted_pages,
    get_document_by_id,
    get_processing_status as read_processing_status,
    list_documents as read_documents,
    list_versions,
)
from document_agent.documents.content_preview import read_document_preview
from document_agent.db.database import session_scope
from document_agent.documents.file_storage import IMPORT_DIR, STORAGE_DIR
from document_agent.documents.importer import DocumentImportError, import_uploaded_file
from document_agent.documents.readers import UnsupportedFileTypeError, reader_for_path
from document_agent.processing.retrieval import search_extracted_pages


DocumentFileType = Literal["TXT", "PDF", "CSV", "MD"]
DocumentStatus = Literal["available", "archived", "processing"]
logger = logging.getLogger(__name__)
bearer_scheme = HTTPBearer(auto_error=False)


class UsernameRequest(BaseModel):
    username: str = Field(min_length=3, max_length=64)

    @field_validator("username")
    @classmethod
    def normalize(cls, value: str) -> str:
        return normalize_username(value)


class RegisterRequest(UsernameRequest):
    password: str = Field(min_length=12, max_length=128)


class LoginRequest(UsernameRequest):
    password: str = Field(min_length=1, max_length=128)


class UserResponse(BaseModel):
    id: int
    username: str
    created_at: datetime


class LoginResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"]
    expires_at: datetime


class DocumentSummary(BaseModel):
    id: int
    owner_document_number: int
    name: str
    file_type: DocumentFileType
    file_size: int
    sha256: str | None
    imported_at: datetime
    status: DocumentStatus
    page_count: int | None
    collection_id: int | None
    collection_name: str | None
    description: str | None


class DocumentVersion(BaseModel):
    id: int
    document_id: int
    version_number: int
    file_size: int
    sha256: str | None
    imported_at: datetime
    page_count: int | None


class DocumentDetail(DocumentSummary):
    versions: list[DocumentVersion]
    preview: str | None
    preview_message: str | None
    preview_truncated: bool


ProcessingStatus = Literal[
    "not_queued",
    "pending",
    "running",
    "completed",
    "failed",
]


class ProcessingStatusResponse(BaseModel):
    document_id: int
    version_number: int | None
    status: ProcessingStatus
    attempt_count: int
    created_at: datetime | None
    started_at: datetime | None
    completed_at: datetime | None
    error_summary: str | None


class ExtractedPageResponse(BaseModel):
    page_number: int
    extracted_text: str | None
    status: Literal["extracted", "ocr_extracted", "unreadable"]
    error_summary: str | None


class ExtractedPagesResponse(BaseModel):
    document_id: int
    version_number: int | None
    total: int
    offset: int
    limit: int
    pages: list[ExtractedPageResponse]


class DocumentSearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Question must not be empty.")
        return normalized


class DocumentSearchResult(BaseModel):
    document_id: int
    document_name: str
    version_id: int
    page_number: int
    passage: str
    match_score: int


class DocumentSearchResponse(BaseModel):
    results: list[DocumentSearchResult]
    insufficient_evidence: bool


class DocumentAnswerSource(BaseModel):
    document_id: int
    document_name: str
    page_number: int
    passage: str


class DocumentAnswerResponse(BaseModel):
    answer: str | None
    insufficient_evidence: bool
    sources: list[DocumentAnswerSource]


class UploadResult(BaseModel):
    status: Literal["imported"]
    message: str
    document: DocumentSummary


class ErrorResponse(BaseModel):
    detail: str


def get_db_session() -> Generator[Session, None, None]:
    """Provide one rollback-safe SQLAlchemy session for each API request."""
    with session_scope() as session:
        yield session


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=401,
        detail="Authentication is required or the session is no longer valid.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_principal(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(bearer_scheme),
    ],
    session: Session = Depends(get_db_session),
) -> AuthenticatedPrincipal:
    if credentials is None:
        raise _unauthorized()
    principal = authenticate_token(session, credentials.credentials)
    if principal is None:
        raise _unauthorized()
    return principal


@asynccontextmanager
async def _lifespan(application: FastAPI):
    coordinator = application.state.research_coordinator

    async def prune_runs() -> None:
        while True:
            await asyncio.sleep(30)
            await asyncio.to_thread(coordinator.prune)

    maintenance = asyncio.create_task(prune_runs())
    try:
        yield
    finally:
        maintenance.cancel()
        with suppress(asyncio.CancelledError):
            await maintenance
        await asyncio.to_thread(coordinator.close)
        application.state.research_coordinator = ResearchCoordinator(durable=True)


app = FastAPI(
    title="Document Library API",
    description="A small API over the shared document catalogue and importer.",
    version="1.0.0",
    lifespan=_lifespan,
)
app.state.research_coordinator = ResearchCoordinator(durable=True)
app.include_router(research_router(get_current_principal))


@app.exception_handler(CatalogueError)
async def handle_catalogue_error(
    request: Request,
    error: CatalogueError,
) -> JSONResponse:
    logger.error(
        "Catalogue request failed for %s (%s)",
        request.url.path,
        type(error).__name__,
    )
    return JSONResponse(
        status_code=503,
        content=ErrorResponse(
            detail="The document catalogue is temporarily unavailable."
        ).model_dump(),
    )


@app.exception_handler(AuthenticationStoreError)
async def handle_authentication_store_error(
    request: Request,
    error: AuthenticationStoreError,
) -> JSONResponse:
    logger.error(
        "Authentication request failed for %s (%s)",
        request.url.path,
        type(error).__name__,
    )
    return JSONResponse(
        status_code=503,
        content=ErrorResponse(
            detail="The authentication service is temporarily unavailable."
        ).model_dump(),
    )


def _document_response_data(record: DocumentRecord) -> dict[str, object]:
    public_fields = (
        "id",
        "owner_document_number",
        "name",
        "file_type",
        "file_size",
        "sha256",
        "imported_at",
        "status",
        "page_count",
        "collection_id",
        "collection_name",
        "description",
    )
    return {field: record.get(field) for field in public_fields}


def _version_response_data(record: dict[str, object]) -> dict[str, object]:
    public_fields = (
        "id",
        "document_id",
        "version_number",
        "file_size",
        "sha256",
        "imported_at",
        "page_count",
    )
    return {field: record.get(field) for field in public_fields}


@app.post(
    "/auth/register",
    response_model=UserResponse,
    status_code=201,
    responses={409: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    tags=["authentication"],
)
def register_account(
    request: RegisterRequest,
    session: Session = Depends(get_db_session),
) -> UserResponse:
    try:
        user = register_user(session, request.username, request.password)
    except UsernameUnavailableError as error:
        raise HTTPException(
            status_code=409,
            detail="Username is unavailable.",
        ) from error
    return UserResponse(
        id=user.id,
        username=user.username,
        created_at=user.created_at,
    )


@app.post(
    "/auth/login",
    response_model=LoginResponse,
    responses={401: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    tags=["authentication"],
)
def login(
    request: LoginRequest,
    session: Session = Depends(get_db_session),
) -> LoginResponse:
    login_session: LoginSession | None = login_user(
        session,
        request.username,
        request.password,
    )
    if login_session is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid username or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return LoginResponse(
        access_token=login_session.access_token,
        token_type="bearer",
        expires_at=login_session.expires_at,
    )


@app.post(
    "/auth/logout",
    status_code=204,
    responses={401: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    tags=["authentication"],
)
def logout(
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    session: Session = Depends(get_db_session),
) -> Response:
    revoke_session(session, principal)
    return Response(status_code=204)


@app.get(
    "/auth/me",
    response_model=UserResponse,
    responses={401: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    tags=["authentication"],
)
def current_account(
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
) -> UserResponse:
    return UserResponse(
        id=principal.user.id,
        username=principal.user.username,
        created_at=principal.user.created_at,
    )


@app.get(
    "/documents",
    response_model=list[DocumentSummary],
    responses={503: {"model": ErrorResponse}},
    tags=["documents"],
)
def list_documents(
    file_type: Annotated[DocumentFileType | None, Query()] = None,
    limit: Annotated[int | None, Query(gt=0, le=100)] = None,
    session: Session = Depends(get_db_session),
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
) -> list[DocumentSummary]:
    records = read_documents(
        file_type=file_type,
        limit=limit,
        session=session,
        owner_id=principal.user.id,
    )
    return [
        DocumentSummary.model_validate(_document_response_data(record))
        for record in records
    ]


@app.post(
    "/documents/search",
    response_model=DocumentSearchResponse,
    responses={503: {"model": ErrorResponse}},
    tags=["documents"],
)
def search_documents(
    request: DocumentSearchRequest,
    session: Session = Depends(get_db_session),
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
) -> DocumentSearchResponse:
    results = search_extracted_pages(
        request.question,
        owner_id=principal.user.id,
        session=session,
    )
    passages = [
        DocumentSearchResult(
            document_id=result.document_id,
            document_name=result.document_name,
            version_id=result.version_id,
            page_number=result.page_number,
            passage=result.passage,
            match_score=result.match_score,
        )
        for result in results
    ]
    return DocumentSearchResponse(
        results=passages,
        insufficient_evidence=not passages,
    )


@app.post(
    "/documents/ask",
    response_model=DocumentAnswerResponse,
    responses={
        422: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        504: {"model": ErrorResponse},
    },
    tags=["documents"],
)
def ask_documents(
    request: DocumentSearchRequest,
    session: Session = Depends(get_db_session),
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
) -> DocumentAnswerResponse:
    passages = search_extracted_pages(
        request.question,
        owner_id=principal.user.id,
        session=session,
    )
    sources = [
        DocumentAnswerSource(
            document_id=passage.document_id,
            document_name=passage.document_name,
            page_number=passage.page_number,
            passage=passage.passage,
        )
        for passage in passages
    ]
    if not passages:
        return DocumentAnswerResponse(
            answer=None,
            insufficient_evidence=True,
            sources=[],
        )

    try:
        generated = generate_grounded_answer(request.question, passages)
    except AnswerGenerationConfigurationError:
        raise HTTPException(
            status_code=503,
            detail="Grounded answer generation is not configured.",
        ) from None
    except AnswerGenerationTimeoutError:
        logger.warning("Gemini answer-generation request timed out.")
        raise HTTPException(
            status_code=504,
            detail="Grounded answer generation timed out.",
        ) from None
    except AnswerGenerationBudgetError:
        raise HTTPException(
            status_code=422,
            detail="Grounded answer request exceeds the configured model budget.",
        ) from None
    except AnswerGenerationRateLimitError:
        logger.warning("Gemini answer-generation rate limit reached.")
        raise HTTPException(
            status_code=503,
            detail="Grounded answer generation is temporarily rate-limited.",
        ) from None
    except AnswerGenerationProviderError:
        logger.error("Gemini answer-generation provider request failed.")
        raise HTTPException(
            status_code=502,
            detail="Grounded answer provider request failed.",
        ) from None

    return DocumentAnswerResponse(
        answer=generated.answer,
        insufficient_evidence=generated.insufficient_evidence,
        sources=sources,
    )


@app.get(
    "/documents/{document_id}",
    response_model=DocumentDetail,
    responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    tags=["documents"],
)
def inspect_document(
    document_id: int,
    session: Session = Depends(get_db_session),
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
) -> DocumentDetail:
    record = get_document_by_id(
        document_id,
        session=session,
        owner_id=principal.user.id,
    )
    if record is None:
        raise HTTPException(status_code=404, detail="Document ID was not found.")
    versions = list_versions(document_id, session=session)
    preview = read_document_preview(record, storage_dir=STORAGE_DIR)
    return DocumentDetail(
        **_document_response_data(record),
        versions=[
            DocumentVersion.model_validate(_version_response_data(version))
            for version in versions
        ],
        preview=preview.content,
        preview_message=preview.message,
        preview_truncated=preview.truncated,
    )


@app.get(
    "/documents/{document_id}/processing-status",
    response_model=ProcessingStatusResponse,
    responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    tags=["documents"],
)
def inspect_processing_status(
    document_id: int,
    session: Session = Depends(get_db_session),
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
) -> ProcessingStatusResponse:
    result = read_processing_status(
        document_id,
        owner_id=principal.user.id,
        session=session,
    )
    if result is None:
        raise HTTPException(status_code=404, detail="Document ID was not found.")

    job_status = result["job_status"]
    status_map = {
        "pending": "pending",
        "processing": "running",
        "completed": "completed",
        "failed": "failed",
    }
    if job_status is None:
        status: ProcessingStatus = "not_queued"
    else:
        status = status_map[job_status]

    return ProcessingStatusResponse(
        document_id=result["document_id"],
        version_number=result["version_number"],
        status=status,
        attempt_count=result["attempt_count"] or 0,
        created_at=result["created_at"],
        started_at=result["started_at"],
        completed_at=result["completed_at"],
        error_summary=(
            "Processing failed after the configured retry limit."
            if status == "failed"
            else None
        ),
    )


@app.get(
    "/documents/{document_id}/pages",
    response_model=ExtractedPagesResponse,
    responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    tags=["documents"],
)
def inspect_extracted_pages(
    document_id: int,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    session: Session = Depends(get_db_session),
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
) -> ExtractedPagesResponse:
    result = read_extracted_pages(
        document_id,
        owner_id=principal.user.id,
        limit=limit,
        offset=offset,
        session=session,
    )
    if result is None:
        raise HTTPException(status_code=404, detail="Document ID was not found.")

    return ExtractedPagesResponse(
        document_id=result["document_id"],
        version_number=result["version_number"],
        total=result["total"],
        offset=offset,
        limit=limit,
        pages=[
            ExtractedPageResponse(
                page_number=page["page_number"],
                extracted_text=page["extracted_text"],
                status=page["status"],
                error_summary=(
                    "This page could not be extracted; it may be blank, scanned, "
                    "or unreadable."
                    if page["status"] == "unreadable"
                    else None
                ),
            )
            for page in result["pages"]
        ],
    )


@app.post(
    "/documents/upload",
    response_model=UploadResult,
    status_code=201,
    responses={
        400: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        415: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    tags=["documents"],
)
def upload_document(
    file: Annotated[UploadFile, File()],
    session: Session = Depends(get_db_session),
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
) -> UploadResult:
    owner_id = principal.user.id
    session.rollback()
    filename = file.filename
    if not filename:
        raise HTTPException(status_code=400, detail="An upload filename is required.")
    try:
        reader_for_path(Path(filename))
    except UnsupportedFileTypeError as error:
        raise HTTPException(status_code=415, detail=str(error)) from error

    try:
        outcome = import_uploaded_file(
            filename,
            file.file,
            import_dir=IMPORT_DIR,
            storage_dir=STORAGE_DIR,
            session=session,
            owner_id=owner_id,
        )
    except DocumentImportError as error:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file could not be read or imported.",
        ) from error

    if outcome.status == "skipped":
        status_code = 409 if outcome.reason == "duplicate" else 422
        raise HTTPException(status_code=status_code, detail=outcome.message)
    if outcome.document is None:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file could not be imported.",
        )
    return UploadResult(
        status="imported",
        message=outcome.message,
        document=DocumentSummary.model_validate(
            _document_response_data(outcome.document)
        ),
    )
