"""Authenticated run, result, activity, and exact-version source routes."""

from collections.abc import Callable
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Path, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError

from document_agent.api.research_contracts import (
    ActivityResponse, ResearchCommand, ResearchPage, ResearchPageWindow, ResearchProblemResponse,
    ResearchSubmission, RunStatusResponse,
)
from document_agent.api.research_runs import Command, ResearchCoordinator, RunError, verify_page
from document_agent.auth import AuthenticatedPrincipal
from document_agent.db.database import DatabaseConfigurationError, session_scope
from document_agent.db.db_models import DocumentModel, ExtractedPageModel, VersionModel

MAX_WINDOW = 12_000
CataloguePath = Annotated[int, Path(ge=1, le=2_147_483_647)]
Offset = Annotated[int, Query(ge=0, le=2_147_483_646)]
ResultNumber = Annotated[int, Query(ge=0, le=32)]


class _ResearchRoute(APIRoute):
    def get_route_handler(self) -> Callable:
        handler = super().get_route_handler()

        async def controlled_errors(request: Request) -> Response:
            try:
                response = await handler(request)
            except RunError as error:
                raise HTTPException(
                    status_code=error.status, detail={"code": error.code, "message": str(error)},
                    headers={
                        "Cache-Control": "no-store",
                        **({"Retry-After": str(error.retry_after)} if error.retry_after else {}),
                    },
                ) from None
            except RequestValidationError:
                raise HTTPException(
                    status_code=422, detail={
                        "code": "invalid_research_request",
                        "message": "The research question, selection, or request parameters are invalid.",
                    }, headers={"Cache-Control": "no-store"},
                ) from None
            response.headers["Cache-Control"] = "no-store"
            return response

        return controlled_errors


def get_research_coordinator(request: Request) -> ResearchCoordinator:
    return request.app.state.research_coordinator


def exact_page(owner: int, document: int, version: int, page: int, offset: int) -> ResearchPageWindow:
    source = ExtractedPageModel.extracted_text
    query = (
        select(DocumentModel.name, VersionModel.version_number, ExtractedPageModel.status,
               func.coalesce(func.length(source), 0), func.substr(source, offset + 1, MAX_WINDOW))
        .select_from(ExtractedPageModel)
        .join(VersionModel, VersionModel.id == ExtractedPageModel.version_id)
        .join(DocumentModel, DocumentModel.id == VersionModel.document_id)
        .where(DocumentModel.owner_id == owner, DocumentModel.id == document,
               VersionModel.id == version, ExtractedPageModel.page_number == page)
    )
    try:
        with session_scope() as session:
            session.execute(select(func.set_config("statement_timeout", "5000", True)))
            row = session.execute(query).one_or_none()
    except (DatabaseConfigurationError, SQLAlchemyError, OSError):
        raise RunError(503, "source_unavailable", "The source page could not be loaded. Try again shortly.") from None
    if row is None:
        raise RunError(404, "source_not_found", "The requested document version and page are unavailable.")
    name, number, status, length, content = row
    return ResearchPageWindow(
        document_id=document, document_name=name, version_id=version, version_number=number,
        page_number=page, status=status, offset=min(offset, length), total_characters=length, text=content or "",
    )


def research_router(authenticate: Callable[..., AuthenticatedPrincipal]) -> APIRouter:
    router = APIRouter(
        prefix="/documents", tags=["document research"], route_class=_ResearchRoute,
        responses={
            status: {"model": ResearchProblemResponse}
            for status in (404, 409, 410, 422, 429, 503)
        },
    )
    principal_dependency = Depends(authenticate)
    coordinator_dependency = Depends(get_research_coordinator)

    @router.post("/research", status_code=202, response_model=RunStatusResponse)
    def submit(
        body: ResearchSubmission, response: Response,
        principal: AuthenticatedPrincipal = principal_dependency,
        coordinator: ResearchCoordinator = coordinator_dependency,
        idempotency_key: Annotated[UUID | None, Header()] = None,
    ) -> RunStatusResponse:
        run = coordinator.submit(principal.user.id, principal.session.id, body, idempotency_key)
        response.headers["Location"] = f"/documents/research/{run.run_id}"
        return run

    @router.get("/research/{run_id}", response_model=RunStatusResponse)
    def status(
        run_id: UUID, principal: AuthenticatedPrincipal = principal_dependency,
        coordinator: ResearchCoordinator = coordinator_dependency,
    ) -> RunStatusResponse:
        return coordinator.status(run_id, principal.user.id)

    @router.get("/research/{run_id}/events", response_model=ActivityResponse)
    def events(
        run_id: UUID, after: Annotated[int, Query(ge=0, le=2_147_483_647)] = 0,
        limit: Annotated[int, Query(ge=1, le=128)] = 64,
        principal: AuthenticatedPrincipal = principal_dependency,
        coordinator: ResearchCoordinator = coordinator_dependency,
    ) -> ActivityResponse:
        return coordinator.events(run_id, principal.user.id, after, limit)

    @router.get("/research/{run_id}/results", response_model=ResearchPage)
    def result(
        run_id: UUID, page: ResultNumber = 1,
        principal: AuthenticatedPrincipal = principal_dependency,
        coordinator: ResearchCoordinator = coordinator_dependency,
    ) -> ResearchPage:
        return coordinator.result(run_id, principal.user.id, page).page

    def command_handler(action: Command) -> Callable:
        def command(
            run_id: UUID, body: ResearchCommand, principal: AuthenticatedPrincipal = principal_dependency,
            coordinator: ResearchCoordinator = coordinator_dependency,
        ) -> RunStatusResponse:
            return coordinator.command(run_id, principal.user.id, principal.session.id, action, body.revision)
        return command

    for action in ("continue", "next-page", "cancel"):
        router.add_api_route(
            f"/research/{{run_id}}/{action}", command_handler(action), methods=["POST"],
            name=f"research_{action.replace('-', '_')}", status_code=202, response_model=RunStatusResponse,
        )

    @router.get("/research/{run_id}/citations/{evidence_id}", response_model=ResearchPageWindow)
    def citation(
        run_id: UUID, evidence_id: Annotated[str, Path(min_length=1, max_length=128)], page: ResultNumber = 1,
        offset: Annotated[int | None, Query(ge=0, le=2_147_483_646)] = None, principal: AuthenticatedPrincipal = principal_dependency,
        coordinator: ResearchCoordinator = coordinator_dependency,
    ) -> ResearchPageWindow:
        retained = coordinator.result(run_id, principal.user.id, page)
        evidence = next((item for item in retained.page.citations if item.evidence_id == evidence_id), None)
        if evidence is None:
            raise RunError(404, "citation_not_found", "The requested citation is unavailable.")
        start = max(0, evidence.start_offset - 600) if offset is None else offset
        window = exact_page(principal.user.id, evidence.document_id, evidence.version_id, evidence.page_number, start)
        relative = evidence.start_offset - window.offset
        visible_end = evidence.end_offset - window.offset
        if window.status == "unreadable" or (
            0 <= relative and visible_end <= len(window.text)
            and window.text[relative:visible_end] != evidence.quote
        ):
            raise RunError(409, "source_changed", "The cited source changed. Submit the question again.")
        verify_page(retained)
        return window.model_copy(update={"citation": evidence})

    @router.get("/{document_id}/versions/{version_id}/pages/{page_number}", response_model=ResearchPageWindow)
    def version_page(
        document_id: CataloguePath, version_id: CataloguePath, page_number: CataloguePath, offset: Offset = 0,
        principal: AuthenticatedPrincipal = principal_dependency,
    ) -> ResearchPageWindow:
        return exact_page(principal.user.id, document_id, version_id, page_number, offset)

    return router
