"""Small SQLAlchemy examples using the same schema as Psycopg."""

from hashlib import sha256
from uuid import UUID, uuid4

from sqlalchemy import insert

from app.models import Document, Organization
from python_fundamental.database import get_engine, session_scope


def lookup_document(
    document_id: UUID | str,
    environment: str | None = None,
) -> Document | None:
    """Look up one document through a short-lived ORM session."""
    with session_scope(environment) as session:
        return session.get(Document, UUID(str(document_id)))


def insert_document(
    name: str,
    file_type: str,
    environment: str | None = None,
    *,
    documents_repository_id: UUID | str,
) -> UUID:
    """Insert a practice metadata record, commit, and close the session."""
    document_id = uuid4()
    with session_scope(environment) as session:
        document = Document(
            id=document_id, filename=name, file_type=file_type.lower(), file_size=0,
            file_path=f"practice/{document_id.hex}", status="failed",
            error_message="Practice metadata only; no original file stored.",
            duplicate_hash=sha256(document_id.bytes).hexdigest(), version=1, meta_data={},
            documents_repository_id=UUID(str(documents_repository_id)),
        )
        session.add(document)
        session.commit()
        session.refresh(document)
        return document.id


def update_document_name(
    document_id: UUID | str,
    name: str,
    environment: str | None = None,
) -> bool:
    """Update one record and commit the ORM transaction."""
    with session_scope(environment) as session:
        document = session.get(Document, UUID(str(document_id)))
        if document is None:
            return False
        document.filename = name
        session.commit()
        return True


def pooled_engine(environment: str | None = None):
    """Return the shared engine; SQLAlchemy's engine manages connection pooling."""
    return get_engine(environment)


def demonstrate_orm_rollback(environment: str | None = None) -> None:
    """Raise after duplicate organization IDs; session_scope rolls both back."""
    organization_id = uuid4()
    organization_name = f"stage4-orm-rollback-{organization_id.hex}"
    with session_scope(environment) as session:
        session.add(Organization(id=organization_id, name=organization_name))
        session.flush()
        session.execute(insert(Organization).values(id=organization_id, name=organization_name))
        session.commit()
