"""Endpoints for managing documents_repositories -- the document collections that also act as search boundaries."""
import asyncio
import logging
import uuid
from typing import List

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import case, delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api import deps
from app.models import Chunk, ChunkEmbedding
from app.models import Document
from app.models import DocumentsRepository
from app.models import User
from app.schemas import (
    EmbeddingMap,
    EmbeddingPoint,
    DocumentsRepositoryCreate,
    DocumentsRepositoryDetail,
    DocumentsRepositoryOut,
    DocumentsRepositoryUpdate,
    RepositoryInformation,
)
from app.services import audit, embedding_map
from app.services.embedding import EmbeddingService
from app.services.repository_information import get_repository_information
from app.services.storage import get_storage

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/", response_model=List[DocumentsRepositoryOut])
async def list_documents_repositories(
    db: AsyncSession = Depends(deps.get_db),
    current_user: User = Depends(deps.get_current_active_user),
):
    """List every documents_repository belonging to the caller's organization."""
    statement = select(DocumentsRepository).where(DocumentsRepository.org_id == current_user.org_id)
    result = await db.execute(statement)

    return result.scalars().all()


@router.post("/", response_model=DocumentsRepositoryOut, status_code=status.HTTP_201_CREATED)
async def create_documents_repository(
    documents_repository_in: DocumentsRepositoryCreate,
    request: Request,
    db: AsyncSession = Depends(deps.get_db),
    current_user: User = Depends(deps.get_current_active_user),
):
    """Create a documents_repository in the signed-in account."""
    db_documents_repository = DocumentsRepository(
        name=documents_repository_in.name,
        org_id=current_user.org_id,
    )

    db.add(db_documents_repository)
    await db.flush()  # assigns db_documents_repository.id for the audit entry
    await audit.record(
        db, "documents_repository.create", org_id=current_user.org_id, user_id=current_user.id,
        request=request, details={"documents_repository_id": db_documents_repository.id, "name": db_documents_repository.name},
    )
    await db.commit()
    await db.refresh(db_documents_repository)

    return db_documents_repository


async def get_org_documents_repository(db: AsyncSession, documents_repository_id: uuid.UUID, user: User) -> DocumentsRepository:
    """Load a documents_repository, but only from the caller's own organization."""
    documents_repository = await db.get(DocumentsRepository, documents_repository_id)
    if documents_repository is None or documents_repository.org_id != user.org_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="DocumentsRepository not found.")
    return documents_repository


@router.get("/{documents_repository_id}", response_model=DocumentsRepositoryDetail)
async def get_documents_repository(
    documents_repository_id: uuid.UUID,
    db: AsyncSession = Depends(deps.get_db),
    current_user: User = Depends(deps.get_current_active_user),
):
    """One documents_repository, with how many documents it holds and how many are ready."""
    documents_repository = await get_org_documents_repository(db, documents_repository_id, current_user)

    total, ready = (
        await db.execute(select(
            func.count(Document.id), func.count(case((Document.status == "completed", 1))),
        ).where(Document.documents_repository_id == documents_repository.id))
    ).one()
    return DocumentsRepositoryDetail.model_validate(documents_repository).model_copy(
        update={"document_count": total, "ready_count": ready}
    )


@router.get("/{documents_repository_id}/information", response_model=RepositoryInformation)
async def get_information(
    documents_repository_id: uuid.UUID,
    offset: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=50),
    db: AsyncSession = Depends(deps.get_db),
    current_user: User = Depends(deps.get_current_active_user),
):
    await get_org_documents_repository(db, documents_repository_id, current_user)
    return await get_repository_information(db, current_user.org_id, documents_repository_id, offset=offset, limit=limit)


@router.get("/{documents_repository_id}/embedding-map", response_model=EmbeddingMap)
async def get_embedding_map(
    documents_repository_id: uuid.UUID,
    db: AsyncSession = Depends(deps.get_db),
    current_user: User = Depends(deps.get_current_active_user),
):
    """Every chunk of the documents_repository as a point in 3D, for the search page's cloud."""
    documents_repository = await get_org_documents_repository(db, documents_repository_id, current_user)
    model_name = EmbeddingService.current_model_name()
    in_documents_repository = (
        select(ChunkEmbedding.id)
        .join(Chunk, Chunk.id == ChunkEmbedding.chunk_id)
        .join(Document, Document.id == Chunk.document_id)
        .where(Document.documents_repository_id == documents_repository.id, ChunkEmbedding.model_name == model_name)
    )
    total = (await db.execute(select(func.count()).select_from(in_documents_repository.subquery()))).scalar_one()

    rows = (
        await db.execute(
            select(Chunk.id, Chunk.document_id, Document.filename, Chunk.content, ChunkEmbedding.embedding)
            .join(Chunk, Chunk.id == ChunkEmbedding.chunk_id)
            .join(Document, Document.id == Chunk.document_id)
            .where(Document.documents_repository_id == documents_repository.id, ChunkEmbedding.model_name == model_name)
            .order_by(Document.created_at, Document.id, Chunk.chunk_index, ChunkEmbedding.id)
            .limit(embedding_map.MAX_POINTS)
        )
    ).all()

    coords, explained = await asyncio.to_thread(embedding_map.project_3d, [row[4] for row in rows])
    points = [
        EmbeddingPoint(
            chunk_id=row[0], document_id=row[1], filename=row[2],
            snippet=" ".join((row[3] or "").split())[:160],
            x=round(float(xyz[0]), 4), y=round(float(xyz[1]), 4), z=round(float(xyz[2]), 4),
        )
        for row, xyz in zip(rows, coords, strict=True)
    ]
    return EmbeddingMap(
        points=points, total=int(total or 0), truncated=int(total or 0) > len(points),
        explained_variance=explained,
    )


@router.patch("/{documents_repository_id}", response_model=DocumentsRepositoryOut)
async def rename_documents_repository(
    documents_repository_id: uuid.UUID,
    payload: DocumentsRepositoryUpdate,
    request: Request,
    db: AsyncSession = Depends(deps.get_db),
    current_user: User = Depends(deps.get_current_active_user),
):
    """Rename a documents_repository. Its documents and conversations are untouched."""
    documents_repository = await get_org_documents_repository(db, documents_repository_id, current_user)
    old_name, new_name = documents_repository.name, payload.name.strip()
    if not new_name:
        raise HTTPException(status_code=422, detail="The name cannot be blank.")
    documents_repository.name = new_name
    await audit.record(
        db, "documents_repository.rename", org_id=current_user.org_id, user_id=current_user.id,
        request=request,
        details={"documents_repository_id": documents_repository.id, "old_name": old_name, "new_name": new_name},
    )
    await db.commit()
    await db.refresh(documents_repository)
    return documents_repository


@router.delete("/{documents_repository_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_documents_repository(
    documents_repository_id: uuid.UUID,
    request: Request,
    db: AsyncSession = Depends(deps.get_db),
    current_user: User = Depends(deps.get_current_active_user),
):
    """Delete a documents_repository and EVERYTHING in it."""
    documents_repository = await get_org_documents_repository(db, documents_repository_id, current_user)

    stored = (
        await db.execute(
            select(Document.storage_backend, Document.file_path).where(
                Document.documents_repository_id == documents_repository.id
            )
        )
    ).all()

    await audit.record(
        db, "documents_repository.delete", org_id=current_user.org_id, user_id=current_user.id,
        request=request,
        details={"documents_repository_id": documents_repository.id, "name": documents_repository.name, "documents": len(stored)},
    )
    await db.execute(delete(DocumentsRepository).where(DocumentsRepository.id == documents_repository.id))
    await db.commit()

    for backend, key in stored:
        await delete_stored_file(backend, key)
    return None


async def delete_stored_file(backend: str, key: str) -> None:
    """Best-effort removal of one stored file; a failure is logged, not raised."""
    try:
        await asyncio.to_thread(get_storage(backend).delete, key)
    except Exception as exc:  # pragma: no cover - best effort
        logger.warning(
            "Could not delete a stored file", extra={"storage_key": key, "error": repr(exc)}
        )
