"""Small SQLAlchemy examples using the same schema as Psycopg."""

from uuid import uuid4

from document_agent.db.database import get_engine, session_scope
from document_agent.db.db_models import CollectionModel, DocumentModel


def lookup_document(
    document_id: int,
    environment: str | None = None,
) -> DocumentModel | None:
    """Look up one document through a short-lived ORM session."""
    with session_scope(environment) as session:
        return session.get(DocumentModel, document_id)


def insert_document(
    name: str,
    file_type: str,
    environment: str | None = None,
) -> int:
    """Insert a document, commit, and close the session."""
    with session_scope(environment) as session:
        document = DocumentModel(name=name, file_type=file_type)
        session.add(document)
        session.commit()
        session.refresh(document)
        return document.id


def update_document_name(
    document_id: int,
    name: str,
    environment: str | None = None,
) -> bool:
    """Update one record and commit the ORM transaction."""
    with session_scope(environment) as session:
        document = session.get(DocumentModel, document_id)
        if document is None:
            return False
        document.name = name
        session.commit()
        return True


def pooled_engine(environment: str | None = None):
    """Return the shared engine; SQLAlchemy's engine manages connection pooling."""
    return get_engine(environment)


def demonstrate_orm_rollback(environment: str | None = None) -> str:
    """Raise after duplicate collection writes; session_scope rolls both back."""
    collection_name = f"stage4-orm-rollback-{uuid4().hex}"
    with session_scope(environment) as session:
        session.add(CollectionModel(name=collection_name))
        session.flush()
        session.add(CollectionModel(name=collection_name))
        session.commit()
    return collection_name
