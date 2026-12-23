"""Small Psycopg 3 examples using the application's PostgreSQL schema."""

from hashlib import sha256
from typing import Any
from uuid import UUID, uuid4

from psycopg import IntegrityError

from python_fundamental.database import check_connection as check_connection
from python_fundamental.database import psycopg_connection


def find_document(document_id: UUID | str, environment: str | None = None) -> dict[str, Any] | None:
    """Fetch one row using a parameterized query."""
    with psycopg_connection(environment) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT id, filename AS name, file_type, file_size, duplicate_hash AS sha256,
                       created_at AS imported_at, status, meta_data->'page_count' AS page_count,
                       file_path AS storage_path
                FROM documents
                WHERE id = %s
                """,
                (UUID(str(document_id)),),
            )
            return cursor.fetchone()


def find_document_by_name(
    name: str,
    environment: str | None = None,
) -> dict[str, Any] | None:
    """Fetch a row by untrusted name data without interpolating SQL."""
    with psycopg_connection(environment) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT id, filename AS name, file_type FROM documents WHERE filename = %s ORDER BY version DESC, id LIMIT 1",
                (name,),
            )
            return cursor.fetchone()


def list_document_names(environment: str | None = None) -> list[dict[str, Any]]:
    """Fetch multiple rows and demonstrate cursor cleanup."""
    with psycopg_connection(environment) as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT id, filename AS name FROM documents ORDER BY id")
            return cursor.fetchall()


def insert_document(
    name: str,
    file_type: str,
    environment: str | None = None,
    *,
    documents_repository_id: UUID | str,
) -> UUID:
    """Insert a practice metadata record into an existing repository and commit."""
    document_id = uuid4()
    with psycopg_connection(environment) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO documents (
                    id, filename, file_type, file_size, file_path, status, error_message,
                    duplicate_hash, version, meta_data, documents_repository_id
                )
                VALUES (%s, %s, %s, 0, %s, 'failed', %s, %s, 1, '{}'::jsonb, %s)
                RETURNING id
                """,
                (document_id, name, file_type.lower(), f"practice/{document_id.hex}",
                 "Practice metadata only; no original file stored.", sha256(document_id.bytes).hexdigest(),
                 UUID(str(documents_repository_id))),
            )
            row = cursor.fetchone()
        connection.commit()
        return row["id"]


def update_document_name(
    document_id: UUID | str,
    name: str,
    environment: str | None = None,
) -> bool:
    """Update a record using parameters and commit the transaction."""
    with psycopg_connection(environment) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "UPDATE documents SET filename = %s, updated_at = now() WHERE id = %s",
                (name, UUID(str(document_id))),
            )
            updated = cursor.rowcount > 0
        connection.commit()
        return updated


def demonstrate_rollback(environment: str | None = None) -> bool:
    """Prove a later constraint error rolls back an earlier write."""
    organization_id = uuid4()
    organization_name = f"stage4-rollback-{organization_id.hex}"
    with psycopg_connection(environment) as connection:
        try:
            with connection.cursor() as cursor:
                cursor.execute(
                    "INSERT INTO organizations (id, name) VALUES (%s, %s)",
                    (organization_id, organization_name),
                )
                cursor.execute(
                    "INSERT INTO organizations (id, name) VALUES (%s, %s)",
                    (organization_id, organization_name),
                )
            connection.commit()
        except IntegrityError:
            connection.rollback()

    with psycopg_connection(environment) as fresh_connection:
        with fresh_connection.cursor() as cursor:
            cursor.execute("SELECT id FROM organizations WHERE id = %s", (organization_id,))
            return cursor.fetchone() is None
